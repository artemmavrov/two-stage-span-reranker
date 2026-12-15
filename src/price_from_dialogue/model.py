from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel

NEG_INF = -1e9


@dataclass
class ModelConfig:
    model_name: str = "deepvk/RuModernBERT-base"
    dropout: float = 0.1
    num_msd_samples: int = 1
    label_smoothing: float = 0.0
    aux_cls_weight: float = 0.5
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = False
    qa_head_hidden_dim: int = 0
    biaffine_dim: int = 0
    max_span_len: int = 12
    joint_span_weight: float = 0.0
    boundary_loss_weight: float = 1.0
    topk_rank_weight: float = 0.0
    topk_rank_k: int = 5
    topk_rank_margin: float = 1.5


def _multi_target_nll(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    valid_span_mask: torch.Tensor,
    label_smoothing: float = 0.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    masked = log_probs.masked_fill(~target_mask, float("-inf"))
    nll = -torch.logsumexp(masked, dim=-1)
    if label_smoothing > 0.0:
        valid_lp = log_probs.masked_fill(~valid_span_mask, 0.0)
        denom = valid_span_mask.sum(dim=-1).clamp(min=1).to(log_probs.dtype)
        smooth_loss = -valid_lp.sum(dim=-1) / denom
        nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
    if sample_weight is not None:
        w = sample_weight.float()
        return (nll * w).sum() / w.sum().clamp(min=1e-6)
    return nll.mean()


class ExtractivePriceModel(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        pretrained: bool = True,
        hf_config_path: Path | str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        config_source = str(hf_config_path) if hf_config_path is not None else cfg.model_name
        hf_config = AutoConfig.from_pretrained(config_source)
        if hasattr(hf_config, "reference_compile"):
            hf_config.reference_compile = False

        if pretrained:
            kwargs: dict[str, object] = {"config": hf_config, "use_kernels": False}
            if cfg.attn_implementation:
                kwargs["attn_implementation"] = cfg.attn_implementation
            try:
                self.encoder = AutoModel.from_pretrained(cfg.model_name, **kwargs)
            except (ValueError, TypeError):
                self.encoder = AutoModel.from_pretrained(cfg.model_name, config=hf_config)
        else:
            self.encoder = AutoModel.from_config(hf_config)

        if hasattr(self.encoder, "set_use_kernels"):
            self.encoder.set_use_kernels(False)

        # Ensure fp32 master weights for PyTorch AMP GradScaler (e.g., fp16 checkpoints).
        self.encoder.float()

        if cfg.gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(hf_config.hidden_size)
        n_drop = max(int(cfg.num_msd_samples), 1)
        self.dropouts = nn.ModuleList([nn.Dropout(cfg.dropout) for _ in range(n_drop)])
        if cfg.qa_head_hidden_dim > 0:
            self.qa_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_size, cfg.qa_head_hidden_dim),
                nn.GELU(),
            )
            self.qa_outputs = nn.Linear(cfg.qa_head_hidden_dim, 2)
        else:
            self.qa_proj = None
            self.qa_outputs = nn.Linear(hidden_size, 2)
        self.cls_head = nn.Linear(hidden_size, 1) if cfg.aux_cls_weight > 0.0 else None

        if cfg.biaffine_dim > 0:
            d = int(cfg.biaffine_dim)
            self.span_start_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_size, d),
                nn.GELU(),
                nn.LayerNorm(d),
            )
            self.span_end_proj: nn.Module | None = nn.Sequential(
                nn.Linear(hidden_size, d),
                nn.GELU(),
                nn.LayerNorm(d),
            )
            self.span_len_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(max(int(cfg.max_span_len), 1))
            )
        else:
            self.span_start_proj = None
            self.span_end_proj = None
            self.span_len_bias = None

    def _compute_banded_span_logits(
        self,
        hidden: torch.Tensor,
        start_logits: torch.Tensor,
        end_logits: torch.Tensor,
        valid_span_mask: torch.Tensor,
        token_msg_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = start_logits.shape
        device = start_logits.device
        max_l = min(max(int(self.cfg.max_span_len), 1), seq_len)

        end_padded = F.pad(end_logits, (0, max_l - 1), value=NEG_INF)
        end_banded = end_padded.unfold(dimension=1, size=max_l, step=1)
        span_scores = start_logits.unsqueeze(2) + end_banded

        if self.span_start_proj is not None and self.span_end_proj is not None:
            u = (
                sum(self.span_start_proj(drop(hidden)) for drop in self.dropouts)
                / len(self.dropouts)
            ).float()
            v = (
                sum(self.span_end_proj(drop(hidden)) for drop in self.dropouts)
                / len(self.dropouts)
            ).float()
            v_padded = F.pad(v, (0, 0, 0, max_l - 1), value=0.0)
            v_banded = v_padded.unfold(dimension=1, size=max_l, step=1)
            scale = float(self.cfg.biaffine_dim) ** -0.5
            biaffine = torch.einsum("btd,btdl->btl", u, v_banded) * scale
            span_scores = span_scores + biaffine
            if self.span_len_bias is not None:
                span_scores = span_scores + self.span_len_bias[:max_l].float().view(1, 1, max_l)

        idx_end = torch.arange(seq_len, device=device).unsqueeze(1) + torch.arange(
            max_l, device=device
        ).unsqueeze(0)
        in_bounds = (idx_end < seq_len).unsqueeze(0)
        valid_start = valid_span_mask.clone()
        valid_start[:, 0] = False
        valid_end_padded = F.pad(valid_span_mask, (0, max_l - 1), value=False)
        valid_end_banded = valid_end_padded.unfold(dimension=1, size=max_l, step=1)
        span_valid_mask = in_bounds & valid_start.unsqueeze(2) & valid_end_banded

        if token_msg_ids is not None:
            msg_end_padded = F.pad(token_msg_ids, (0, max_l - 1), value=-2)
            msg_end_banded = msg_end_padded.unfold(dimension=1, size=max_l, step=1)
            same_msg = (token_msg_ids.unsqueeze(2) < 0) | (
                token_msg_ids.unsqueeze(2) == msg_end_banded
            )
            span_valid_mask = span_valid_mask & same_msg

        span_logits = span_scores.masked_fill(~span_valid_mask, NEG_INF)
        return span_logits, span_valid_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_span_mask: torch.Tensor,
        token_msg_ids: torch.Tensor | None = None,
        start_targets: torch.Tensor | None = None,
        end_targets: torch.Tensor | None = None,
        target_span_pairs: torch.Tensor | None = None,
        has_price: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        qa_input = self.qa_proj(hidden) if self.qa_proj is not None else hidden
        qa_logits = sum(self.qa_outputs(drop(qa_input)) for drop in self.dropouts) / len(
            self.dropouts
        )
        qa_logits = qa_logits.float()
        start_logits = qa_logits[:, :, 0].masked_fill(~valid_span_mask, NEG_INF)
        end_logits = qa_logits[:, :, 1].masked_fill(~valid_span_mask, NEG_INF)

        result: dict[str, torch.Tensor] = {
            "start_logits": start_logits,
            "end_logits": end_logits,
        }

        use_span_head = (
            self.span_start_proj is not None
            or self.cfg.joint_span_weight > 0.0
            or self.cfg.topk_rank_weight > 0.0
        )
        span_logits: torch.Tensor | None = None
        span_valid_mask: torch.Tensor | None = None
        if use_span_head:
            span_logits, span_valid_mask = self._compute_banded_span_logits(
                hidden=hidden,
                start_logits=start_logits,
                end_logits=end_logits,
                valid_span_mask=valid_span_mask,
                token_msg_ids=token_msg_ids,
            )
            result["span_logits"] = span_logits

        cls_logits: torch.Tensor | None = None
        if self.cls_head is not None:
            cls_hidden = hidden[:, 0, :]
            cls_out = sum(self.cls_head(drop(cls_hidden)) for drop in self.dropouts) / len(
                self.dropouts
            )
            cls_logits = cls_out.squeeze(-1).float()
            result["cls_logits"] = cls_logits

        if start_targets is not None and end_targets is not None:
            eps = float(self.cfg.label_smoothing)
            start_loss = _multi_target_nll(
                start_logits,
                start_targets,
                valid_span_mask,
                label_smoothing=eps,
                sample_weight=sample_weight,
            )
            end_loss = _multi_target_nll(
                end_logits,
                end_targets,
                valid_span_mask,
                label_smoothing=eps,
                sample_weight=sample_weight,
            )
            boundary_loss = 0.5 * (start_loss + end_loss)
            loss = float(self.cfg.boundary_loss_weight) * boundary_loss
            result["span_loss"] = boundary_loss

            if (
                span_logits is not None
                and span_valid_mask is not None
                and (self.cfg.joint_span_weight > 0.0 or self.cfg.topk_rank_weight > 0.0)
            ):
                bsz, seq_len, max_l = span_logits.shape
                device = span_logits.device
                span_target_mask = torch.zeros(
                    (bsz, seq_len, max_l), dtype=torch.bool, device=device
                )
                if target_span_pairs is not None:
                    s_idx = target_span_pairs[:, :, 0]
                    e_idx = target_span_pairs[:, :, 1]
                    d_idx = e_idx - s_idx
                    ok = (s_idx >= 1) & (s_idx < seq_len) & (d_idx >= 0) & (d_idx < max_l)
                    b_ok, m_ok = ok.nonzero(as_tuple=True)
                    span_target_mask[b_ok, s_idx[b_ok, m_ok], d_idx[b_ok, m_ok]] = True
                else:
                    s_pos = start_targets.clone()
                    s_pos[:, 0] = False
                    e_padded = F.pad(end_targets, (0, max_l - 1), value=False)
                    e_banded = e_padded.unfold(dimension=1, size=max_l, step=1)
                    span_target_mask = s_pos.unsqueeze(2) & e_banded

                span_target_mask = span_target_mask & span_valid_mask
                has_pos_span = span_target_mask.any(dim=(1, 2))

                if self.cfg.joint_span_weight > 0.0:
                    null_score = (start_logits[:, 0] + end_logits[:, 0]).unsqueeze(1)
                    flat_logits = torch.cat([null_score, span_logits.reshape(bsz, -1)], dim=1)
                    flat_valid = torch.cat(
                        [
                            torch.ones((bsz, 1), dtype=torch.bool, device=device),
                            span_valid_mask.reshape(bsz, -1),
                        ],
                        dim=1,
                    )
                    flat_target = torch.cat(
                        [(~has_pos_span).unsqueeze(1), span_target_mask.reshape(bsz, -1)],
                        dim=1,
                    )
                    joint_loss = _multi_target_nll(
                        flat_logits,
                        flat_target,
                        flat_valid,
                        label_smoothing=eps,
                        sample_weight=sample_weight,
                    )
                    loss = loss + float(self.cfg.joint_span_weight) * joint_loss
                    result["joint_span_loss"] = joint_loss

                if self.cfg.topk_rank_weight > 0.0:
                    pos_score = span_logits.masked_fill(~span_target_mask, NEG_INF).amax(
                        dim=(1, 2)
                    )
                    neg_mask = span_valid_mask & (~span_target_mask)
                    neg_flat = span_logits.masked_fill(~neg_mask, NEG_INF).reshape(bsz, -1)
                    k_rank = min(max(int(self.cfg.topk_rank_k), 1), neg_flat.size(1))
                    kth_neg = torch.topk(neg_flat, k=k_rank, dim=-1).values[:, -1]
                    rank_active = has_pos_span & (kth_neg > (NEG_INF * 0.5))
                    if rank_active.any():
                        raw_rank = F.softplus(
                            kth_neg - pos_score + float(self.cfg.topk_rank_margin)
                        )
                        w = (
                            sample_weight.float()
                            if sample_weight is not None
                            else torch.ones(bsz, device=device, dtype=torch.float32)
                        )
                        w_act = w * rank_active.float()
                        topk_rank_loss = (raw_rank * w_act).sum() / w_act.sum().clamp(min=1e-6)
                    else:
                        topk_rank_loss = span_logits.sum() * 0.0
                    loss = loss + float(self.cfg.topk_rank_weight) * topk_rank_loss
                    result["topk_rank_loss"] = topk_rank_loss

            if cls_logits is not None and has_price is not None:
                cls_targets = has_price.float()
                if eps > 0.0:
                    cls_targets = cls_targets * (1.0 - eps) + 0.5 * eps
                cls_per_sample = F.binary_cross_entropy_with_logits(
                    cls_logits, cls_targets, reduction="none"
                )
                if sample_weight is not None:
                    w = sample_weight.float()
                    cls_loss = (cls_per_sample * w).sum() / w.sum().clamp(min=1e-6)
                else:
                    cls_loss = cls_per_sample.mean()
                loss = loss + self.cfg.aux_cls_weight * cls_loss
                result["cls_loss"] = cls_loss

            result["loss"] = loss

        return result

    def save_checkpoint(self, save_dir: Path | str) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model_config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.encoder.config.save_pretrained(out_dir)
        # Ensure contiguous tensors before safetensors serialization.
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out_dir / "model.safetensors"))

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path | str,
        map_location: str | torch.device = "cpu",
    ) -> ExtractivePriceModel:
        in_dir = Path(load_dir)
        raw_cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        cfg = ModelConfig(**raw_cfg)
        cfg.gradient_checkpointing = False
        hf_cfg_path = in_dir if (in_dir / "config.json").exists() else None
        model = cls(cfg, pretrained=False, hf_config_path=hf_cfg_path)
        state = load_file(str(in_dir / "model.safetensors"), device=str(map_location))
        model.load_state_dict(state)
        return model
