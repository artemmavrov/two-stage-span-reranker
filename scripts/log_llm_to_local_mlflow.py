"""Import synced remote LLM experiment artifacts and metrics into local MLflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import yaml

from price_from_dialogue.metrics import VERTICALS
from price_from_dialogue.plots import save_learning_curves
from price_from_dialogue.tracking import start_run


def log_run_dir(run_dir: Path) -> str:
    cfg_path = run_dir / "resolved_config.yaml"
    summary_path = run_dir / "summary.json"
    if not cfg_path.exists() or not summary_path.exists():
        raise FileNotFoundError(f"Missing resolved_config.yaml or summary.json in {run_dir}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    run_name = str(cfg.get("run_name", run_dir.name))
    model_cfg = cfg.get("model", {})
    params = {
        "mode": cfg.get("mode", "unknown"),
        "model_name": model_cfg.get("model_name", ""),
        "load_in_4bit": model_cfg.get("load_in_4bit", False),
        "dtype": model_cfg.get("dtype", ""),
        "lora_r": model_cfg.get("lora_r", 0),
        "lora_alpha": model_cfg.get("lora_alpha", 0),
        "lora_dropout": model_cfg.get("lora_dropout", 0.0),
        "few_shot": cfg.get("few_shot", False),
        "epochs": cfg.get("epochs", 0),
        "learning_rate": cfg.get("learning_rate", 0),
        "batch_size": cfg.get("batch_size", 0),
        "grad_accum_steps": cfg.get("grad_accum_steps", 0),
        "source": "rtx5070ti_remote",
    }

    metrics: dict[str, float] = {}
    if "final_abl2" in summary and isinstance(summary["final_abl2"], dict):
        for k, v in summary["final_abl2"].items():
            metrics[k] = float(v)
    if "final_union5" in summary and isinstance(summary["final_union5"], dict):
        for k, v in summary["final_union5"].items():
            metrics[f"union5_{k}"] = float(v)
    if "abl2" in summary and isinstance(summary["abl2"], dict):
        for k, v in summary["abl2"].items():
            metrics[k] = float(v)
    if "union5" in summary and isinstance(summary["union5"], dict):
        for k, v in summary["union5"].items():
            metrics[f"union5_{k}"] = float(v)
    if "final" in summary and isinstance(summary["final"], dict):
        for k, v in summary["final"].get("metrics", {}).items():
            metrics[k] = float(v)
    elif "metrics" in summary and isinstance(summary["metrics"], dict):
        for k, v in summary["metrics"].items():
            metrics[k] = float(v)

    for scalar_key in ("elapsed_sec", "peak_vram_gb"):
        if scalar_key in summary and summary[scalar_key] is not None:
            metrics[scalar_key] = float(summary[scalar_key])

    curves_path = run_dir / "learning_curves.png"
    history = summary.get("history")
    if isinstance(history, list) and history and not curves_path.exists():
        epoch_rows = []
        for row in history:
            epoch_rows.append(
                {
                    "epoch": float(row.get("epoch", 0.0)),
                    "train_loss": float(row.get("train_loss", 0.0)),
                    "val_macro_f1": float(row.get("val_macro_f1", row.get("macro_f1", 0.0))),
                    **{
                        f"val_f1_{v}": float(row.get(f"val_f1_{v}", row.get(f"f1_{v}", 0.0)))
                        for v in VERTICALS
                    },
                }
            )
        save_learning_curves(epoch_rows, curves_path, title=f"Learning Curves — {run_name}")

    with start_run(run_name=run_name, params=params) as run:
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cfg_path))
        mlflow.log_artifact(str(summary_path))
        if curves_path.exists():
            mlflow.log_artifact(str(curves_path))
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for rd in args.run_dirs:
        rid = log_run_dir(rd)
        print(f"Logged {rd.name} -> MLflow run {rid}")


if __name__ == "__main__":
    main()
