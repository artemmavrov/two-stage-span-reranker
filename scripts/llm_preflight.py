"""Preflight verification and VRAM/speed benchmark for Qwen3.5-4B on GPU."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from price_from_dialogue.data import deduplicate_train, load_csv
from price_from_dialogue.llm.modeling import (
    LLMModelConfig,
    apply_chat_template_safe,
    forward_hidden_states_and_lm_head,
    load_llm_tokenizer,
    load_model_for_training,
    resolve_torch_dtype,
)
from price_from_dialogue.llm.prompts import build_e2e_messages, format_llm_dialogue


def verify_tokenizer(model_name: str) -> dict:
    tok = load_llm_tokenizer(model_name)
    train_df, _ = deduplicate_train(load_csv("../data/train.csv"))
    pos_targets = train_df[train_df["target"] != "NONE"]["target"].astype(str).tolist()

    digit_ids = {str(d): tok.encode(str(d), add_special_tokens=False) for d in range(10)}
    assert all(len(v) == 1 for v in digit_ids.values()), f"Multi-token digits: {digit_ids}"

    none_ids = tok.encode("NONE", add_special_tokens=False)

    roundtrip_fail = []
    for t in pos_targets:
        ids = tok.encode(t, add_special_tokens=False)
        dec = tok.decode(ids, skip_special_tokens=False)
        if dec != t:
            roundtrip_fail.append((t, dec))

    sample_msgs = build_e2e_messages("Goods", "Покупатель: За 12,5к заберу.", few_shot=False)
    prompt_no_think = apply_chat_template_safe(
        tok, sample_msgs, add_generation_prompt=True, enable_thinking=False
    )

    return {
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "none_ids": none_ids,
        "digit_single_token_ok": True,
        "train_targets_checked": len(pos_targets),
        "roundtrip_failures": len(roundtrip_fail),
        "roundtrip_fail_samples": roundtrip_fail[:5],
        "prompt_tail_preview": prompt_no_think[-120:],
    }


def benchmark_config(model_name: str, load_in_4bit: bool, lora_r: int, batch_size: int = 2) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = LLMModelConfig(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        dtype="bfloat16",
        drop_vision_tower=True,
        gradient_checkpointing=True,
        lora_r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
    )
    t_load = time.time()
    model, tok, info = load_model_for_training(cfg)
    load_sec = round(time.time() - t_load, 2)
    mem_after_load_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)

    device = next(model.parameters()).device
    dtype = resolve_torch_dtype(cfg.dtype)

    # 1. Verify sliced hidden+lm_head matches full forward logits on a short input.
    probe_ids = torch.tensor(
        [tok.encode("Категория: Goods\nПокупатель: 5000", add_special_tokens=False)], device=device
    )
    probe_mask = torch.ones_like(probe_ids)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        full_logits = model(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False).logits
        hidden, lm_head = forward_hidden_states_and_lm_head(model, probe_ids, probe_mask)
        sliced_logits = lm_head(hidden[:, -1, :])
        max_diff = float((full_logits[:, -1, :].float() - sliced_logits.float()).abs().max().item())

    # 2. Benchmark training steps on real longest and typical dialogues.
    train_df, _ = deduplicate_train(load_csv("../data/train.csv"))
    texts = [format_llm_dialogue(p, max_chars=4800) for p in train_df["payload"].head(120)]
    enc_seqs = []
    for txt in texts:
        msgs = build_e2e_messages("Services", txt, few_shot=False)
        p = apply_chat_template_safe(tok, msgs, add_generation_prompt=True, enable_thinking=False)
        ids = (
            tok.encode(p, add_special_tokens=False)[-1500:]
            + tok.encode("12,5к", add_special_tokens=False)
            + [tok.eos_token_id]
        )
        enc_seqs.append(ids)
    enc_seqs.sort(key=len, reverse=True)

    model.train()
    import bitsandbytes as bnb

    opt = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    # Run 2 warmup + 6 timed micro-steps on mixed long and typical batches.
    test_batches = [
        enc_seqs[0:batch_size],  # longest (~1500+ tok)
        enc_seqs[10 : 10 + batch_size],
        enc_seqs[20 : 20 + batch_size],
        enc_seqs[30 : 30 + batch_size],
        enc_seqs[40 : 40 + batch_size],
        enc_seqs[50 : 50 + batch_size],
        enc_seqs[60 : 60 + batch_size],
        enc_seqs[70 : 70 + batch_size],
    ]

    total_toks = 0
    t_start = 0.0
    grad_nonzero = False
    nan_seen = False
    for step_i, seqs in enumerate(test_batches):
        if step_i == 2:
            torch.cuda.synchronize()
            t_start = time.time()
            total_toks = 0

        max_l = max(len(s) for s in seqs)
        max_l = ((max_l + 7) // 8) * 8
        inp = torch.full((len(seqs), max_l), int(tok.pad_token_id), dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        pos_mask = torch.zeros((len(seqs), max_l), dtype=torch.bool, device=device)
        targets = []
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[bi, : len(s)] = 1
            # Supervise last 4 tokens
            pos_mask[bi, len(s) - 5 : len(s) - 1] = True
            targets.extend(s[len(s) - 4 : len(s)])

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h, head = forward_hidden_states_and_lm_head(model, inp, msk, positions_mask=pos_mask)
            logits = head(h).float()
            loss = F.cross_entropy(logits, torch.tensor(targets, dtype=torch.long, device=device))

        if not torch.isfinite(loss):
            nan_seen = True
        loss.backward()
        if step_i == 0:
            grad_nonzero = any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in model.parameters()
                if p.requires_grad
            )
        opt.step()
        if step_i >= 2:
            total_toks += sum(len(s) for s in seqs)

    torch.cuda.synchronize()
    elapsed = time.time() - t_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    tok_per_sec = round(total_toks / max(elapsed, 1e-6), 1)

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "load_in_4bit": load_in_4bit,
        "lora_r": lora_r,
        "batch_size": batch_size,
        "load_sec": load_sec,
        "mem_after_load_gb": mem_after_load_gb,
        "peak_vram_gb": peak_vram_gb,
        "tok_per_sec": tok_per_sec,
        "logits_max_diff": round(max_diff, 6),
        "grad_nonzero": grad_nonzero,
        "nan_seen": nan_seen,
        "model_info": info,
    }


def main() -> None:
    model_name = "Qwen/Qwen3.5-4B"
    report = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tokenizer": verify_tokenizer(model_name),
        "benchmarks": [],
    }
    for load_in_4bit, r, bs in [(False, 16, 2), (False, 32, 2), (True, 16, 2)]:
        try:
            res = benchmark_config(model_name, load_in_4bit=load_in_4bit, lora_r=r, batch_size=bs)
        except Exception as exc:
            res = {"load_in_4bit": load_in_4bit, "lora_r": r, "batch_size": bs, "error": repr(exc)}
        report["benchmarks"].append(res)

    out_path = Path("outputs/llm_preflight/report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
