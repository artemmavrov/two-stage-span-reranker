from pathlib import Path

import torch
from transformers import BertConfig

from price_from_dialogue.model import NEG_INF, ExtractivePriceModel, ModelConfig, _multi_target_nll


def test_multi_target_nll_label_smoothing_respects_valid_mask() -> None:
    # 2 examples, 5 tokens; positions 3 and 4 are masked out (seller/pad).
    logits = torch.tensor(
        [
            [2.0, 0.5, -1.0, NEG_INF, NEG_INF],
            [-1.0, 3.0, 1.0, NEG_INF, NEG_INF],
        ],
        dtype=torch.float32,
    )
    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, False, False],
        ]
    )
    target_mask = torch.tensor(
        [
            [True, False, False, False, False],
            [False, True, True, False, False],
        ]
    )
    loss_hard = _multi_target_nll(logits, target_mask, valid_mask, label_smoothing=0.0)
    loss_smooth = _multi_target_nll(logits, target_mask, valid_mask, label_smoothing=0.05)

    assert torch.isfinite(loss_hard)
    assert torch.isfinite(loss_smooth)
    assert loss_smooth > loss_hard


def test_mlp_qa_head_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    tiny_cfg_dir = tmp_path / "tiny_hf"
    tiny_cfg_dir.mkdir()
    BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    ).save_pretrained(tiny_cfg_dir)

    cfg = ModelConfig(
        model_name="tiny-bert",
        dropout=0.15,
        num_msd_samples=3,
        qa_head_hidden_dim=16,
        aux_cls_weight=0.5,
    )
    model = ExtractivePriceModel(cfg, pretrained=False, hf_config_path=tiny_cfg_dir)
    assert model.qa_proj is not None

    input_ids = torch.randint(0, 64, (2, 8))
    attention_mask = torch.ones((2, 8), dtype=torch.long)
    valid_mask = torch.ones((2, 8), dtype=torch.bool)
    start_targets = torch.zeros((2, 8), dtype=torch.bool)
    end_targets = torch.zeros((2, 8), dtype=torch.bool)
    start_targets[0, 2] = True
    end_targets[0, 3] = True
    start_targets[1, 0] = True
    end_targets[1, 0] = True
    has_price = torch.tensor([1.0, 0.0])

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        valid_span_mask=valid_mask,
        start_targets=start_targets,
        end_targets=end_targets,
        has_price=has_price,
    )
    assert out["start_logits"].shape == (2, 8)
    assert out["end_logits"].shape == (2, 8)
    assert torch.isfinite(out["loss"])

    ckpt_dir = tmp_path / "ckpt"
    model.save_checkpoint(ckpt_dir)
    reloaded = ExtractivePriceModel.load_checkpoint(ckpt_dir, map_location="cpu")
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        out_a = model(
            input_ids=input_ids, attention_mask=attention_mask, valid_span_mask=valid_mask
        )
        out_b = reloaded(
            input_ids=input_ids, attention_mask=attention_mask, valid_span_mask=valid_mask
        )
    assert torch.allclose(out_a["start_logits"], out_b["start_logits"], atol=1e-5)
    assert torch.allclose(out_a["end_logits"], out_b["end_logits"], atol=1e-5)


def test_banded_biaffine_and_topk_ranking_loss_roundtrip(tmp_path: Path) -> None:
    tiny_cfg_dir = tmp_path / "tiny_hf_biaff"
    tiny_cfg_dir.mkdir()
    BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    ).save_pretrained(tiny_cfg_dir)

    cfg = ModelConfig(
        model_name="tiny-bert",
        dropout=0.1,
        num_msd_samples=2,
        label_smoothing=0.03,
        aux_cls_weight=0.5,
        biaffine_dim=16,
        max_span_len=6,
        joint_span_weight=1.0,
        boundary_loss_weight=0.3,
        topk_rank_weight=0.5,
        topk_rank_k=5,
        topk_rank_margin=1.5,
    )
    model = ExtractivePriceModel(cfg, pretrained=False, hf_config_path=tiny_cfg_dir)

    input_ids = torch.randint(0, 64, (2, 10))
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    valid_mask = torch.ones((2, 10), dtype=torch.bool)
    token_msg_ids = torch.tensor(
        [[-1, 0, 0, 0, 0, 1, 1, 1, 1, 1], [-1, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    start_targets = torch.zeros((2, 10), dtype=torch.bool)
    end_targets = torch.zeros((2, 10), dtype=torch.bool)
    start_targets[0, 2] = True
    end_targets[0, 3] = True
    start_targets[1, 0] = True
    end_targets[1, 0] = True
    target_span_pairs = torch.tensor([[[2, 3]], [[-1, -1]]], dtype=torch.long)
    has_price = torch.tensor([1.0, 0.0])

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        valid_span_mask=valid_mask,
        token_msg_ids=token_msg_ids,
        start_targets=start_targets,
        end_targets=end_targets,
        target_span_pairs=target_span_pairs,
        has_price=has_price,
    )
    assert out["span_logits"].shape == (2, 10, 6)
    # Cross-message span (start=3 in msg 0, end=5 in msg 1 -> delta=2) must be masked.
    assert float(out["span_logits"][0, 3, 2].detach().item()) <= NEG_INF * 0.5
    assert torch.isfinite(out["joint_span_loss"])
    assert torch.isfinite(out["topk_rank_loss"])
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    ckpt_dir = tmp_path / "ckpt_biaff"
    model.save_checkpoint(ckpt_dir)
    reloaded = ExtractivePriceModel.load_checkpoint(ckpt_dir, map_location="cpu")
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        out_a = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            valid_span_mask=valid_mask,
            token_msg_ids=token_msg_ids,
        )
        out_b = reloaded(
            input_ids=input_ids,
            attention_mask=attention_mask,
            valid_span_mask=valid_mask,
            token_msg_ids=token_msg_ids,
        )
    assert torch.allclose(out_a["span_logits"], out_b["span_logits"], atol=1e-5)
