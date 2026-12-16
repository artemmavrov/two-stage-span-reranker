from __future__ import annotations

import gc
import inspect
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

# Disable auto-downloaded Hub Triton/Liger kernels by default so inference works on hosts
# without C/CUDA dev headers; users can still opt in via USE_HUB_KERNELS=1.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)

# Linear modules inside Qwen3.5 (hybrid Gated DeltaNet + full attention + SwiGLU MLP)
# and standard Transformer decoders (Qwen3 / Qwen2.5 / T-lite / Llama).
DEFAULT_TEXT_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

VISION_MODULE_MARKERS: tuple[str, ...] = (
    ".visual.",
    "visual.",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
)


@dataclass
class LLMModelConfig:
    model_name: str = "Qwen/Qwen3.5-4B"
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    drop_vision_tower: bool = True
    keep_embeddings_bf16: bool = False
    gradient_checkpointing: bool = True
    enable_thinking: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_rslora: bool = False
    target_suffixes: list[str] = field(default_factory=lambda: list(DEFAULT_TEXT_LINEAR_SUFFIXES))


def resolve_torch_dtype(name: str) -> torch.dtype:
    key = name.lower().strip()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16"}:
        return torch.float16
    if key in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def load_llm_tokenizer(model_name: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Apply chat template with enable_thinking control when supported by the template."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                enable_thinking=enable_thinking,
                **kwargs,
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(messages, **kwargs))


def _load_base_model(cfg: LLMModelConfig, torch_dtype: torch.dtype) -> nn.Module:
    load_kwargs: dict[str, Any] = {
        "attn_implementation": cfg.attn_implementation,
        "low_cpu_mem_usage": True,
    }
    if cfg.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
    else:
        load_kwargs["dtype"] = torch_dtype
        if torch.cuda.is_available():
            # Stream weights directly to GPU so low-RAM hosts (e.g. 8 GB RAM VMs) do not OOM.
            load_kwargs["device_map"] = {"": 0}

    # Qwen3.5 checkpoints use Qwen3_5ForConditionalGeneration in transformers v5.
    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(cfg.model_name, **load_kwargs)

    if cfg.drop_vision_tower:
        dropped = drop_unused_vision_tower(model)
        if dropped:
            logger.info("Dropped unused vision tower modules: %s", dropped)

    if not cfg.load_in_4bit and torch.cuda.is_available():
        model = model.to("cuda")

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model


def drop_unused_vision_tower(model: nn.Module) -> list[str]:
    """Delete unused multimodal vision encoder parameters to save VRAM on text-only runs."""
    dropped: list[str] = []
    containers = [model]
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        containers.append(inner)

    for container in containers:
        for attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector"):
            sub = getattr(container, attr, None)
            if isinstance(sub, nn.Module):
                setattr(container, attr, None)
                del sub
                dropped.append(attr)

    if dropped:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return dropped


def discover_text_lora_target_regex(
    model: nn.Module,
    suffixes: list[str] | tuple[str, ...] = DEFAULT_TEXT_LINEAR_SUFFIXES,
) -> tuple[str, list[str]]:
    """Build an exact regex matching only linear projections inside the text decoder."""
    suffix_set = set(suffixes)
    matched: list[str] = []
    for name, module in model.named_modules():
        if any(marker in name for marker in VISION_MODULE_MARKERS):
            continue
        if name.endswith("lm_head"):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in suffix_set:
            continue
        # Accept both nn.Linear and bitsandbytes Linear4bit.
        is_linear = isinstance(module, nn.Linear) or "Linear4bit" in type(module).__name__
        if is_linear:
            matched.append(name)

    if not matched:
        raise ValueError(f"No matching text linear modules found for suffixes={sorted(suffix_set)}")

    # Group by common prefix before layer index to keep regex compact and exact.
    leaf_found = sorted({m.rsplit(".", 1)[-1] for m in matched})
    has_lang_prefix = any("language_model." in m for m in matched)
    if has_lang_prefix:
        regex = (
            r".*language_model\.layers\.\d+\.[^.]+\.("
            + "|".join(re.escape(s) for s in leaf_found)
            + r")$"
        )
    else:
        regex = r".*layers\.\d+\.[^.]+\.(" + "|".join(re.escape(s) for s in leaf_found) + r")$"

    compiled = re.compile(regex)
    regex_matched = [m for m in matched if compiled.match(m)]
    if len(regex_matched) != len(matched):
        # Fallback to exact full-name alternation if module hierarchy is non-standard.
        regex = "^(" + "|".join(re.escape(m) for m in matched) + ")$"
    return regex, matched


def load_model_for_inference(
    cfg: LLMModelConfig,
    adapter_path: str | None = None,
) -> tuple[nn.Module, Any]:
    torch_dtype = resolve_torch_dtype(cfg.dtype)
    tokenizer = load_llm_tokenizer(cfg.model_name)
    model = _load_base_model(cfg, torch_dtype)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def load_model_for_training(
    cfg: LLMModelConfig,
    resume_adapter_path: str | None = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    from peft import (
        LoraConfig,
        PeftModel,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    torch_dtype = resolve_torch_dtype(cfg.dtype)
    tokenizer = load_llm_tokenizer(cfg.model_name)
    model = _load_base_model(cfg, torch_dtype)

    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if cfg.keep_embeddings_bf16 and torch_dtype == torch.bfloat16:
            # Keep frozen vocab tables in bf16 to save 2-4 GB VRAM on large vocabularies.
            for mod in (model.get_input_embeddings(), model.get_output_embeddings()):
                if mod is not None:
                    for p in mod.parameters():
                        if not p.requires_grad and p.dtype == torch.float32:
                            p.data = p.data.to(torch.bfloat16)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_regex, matched_names = discover_text_lora_target_regex(model, cfg.target_suffixes)
    if resume_adapter_path:
        model = PeftModel.from_pretrained(model, resume_adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            use_rslora=cfg.use_rslora,
            bias="none",
            target_modules=target_regex,
        )
        model = get_peft_model(model, lora_cfg)

    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    info = {
        "target_regex": target_regex,
        "matched_linear_count": len(matched_names),
        "matched_leaf_types": sorted({n.rsplit(".", 1)[-1] for n in matched_names}),
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
    }
    return model, tokenizer, info


def _unwrap_peft_and_base(model: nn.Module) -> nn.Module:
    cur = model
    if hasattr(cur, "get_base_model"):
        cur = cur.get_base_model()
    return cur


def forward_hidden_states_and_lm_head(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, nn.Module]:
    """Run decoder backbone and return hidden states + lm_head without full-vocab logits.

    Computes lm_head only on selected token positions to save 2-3 GB VRAM on large vocabularies.
    """
    base = _unwrap_peft_and_base(model)
    lm_head = base.get_output_embeddings()
    if lm_head is None:
        lm_head = getattr(base, "lm_head", None)
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head on model.")

    # Call base.model (e.g. Qwen3_5Model or Qwen3Model) directly so mRoPE/position_ids
    # are computed identically to full forward, while skipping lm_head on non-target tokens.
    body = getattr(base, "model", None)

    if body is not None:
        sig = inspect.signature(body.forward)
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if "return_dict" in sig.parameters:
            kwargs["return_dict"] = True
        outputs = body(**kwargs)
        hidden = outputs.last_hidden_state
    else:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]

    if positions_mask is not None:
        hidden = hidden[positions_mask]
    return hidden, lm_head
