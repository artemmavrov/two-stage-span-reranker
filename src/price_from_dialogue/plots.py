from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient

from price_from_dialogue.metrics import VERTICALS
from price_from_dialogue.tracking import configure_mlflow

VERTICAL_COLORS: dict[str, str] = {
    "Goods": "#1f77b4",
    "Transport": "#2ca02c",
    "Realty": "#ff7f0e",
    "Services": "#d62728",
}


def save_learning_curves(
    epoch_history: Sequence[dict[str, Any]],
    output_path: Path | str,
    step_history: Sequence[tuple[int, float]] | None = None,
    title: str | None = None,
) -> Path:
    """Render train loss, val Macro-F1, and per-vertical F1 curves to PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    epochs = [float(row["epoch"]) for row in epoch_history]
    train_losses = [float(row["train_loss"]) for row in epoch_history]
    macro_f1s = [float(row["val_macro_f1"]) for row in epoch_history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    # Panel 1: Train Loss
    ax = axes[0]
    if step_history:
        steps, s_losses = zip(*step_history, strict=True)
        ax_top = ax.twiny()
        ax_top.plot(steps, s_losses, alpha=0.3, color="#1f77b4", linewidth=1.2, label="step loss")
        ax_top.set_xlabel("Optimizer step", fontsize=8, color="#666666")
        ax_top.tick_params(axis="x", labelsize=8, colors="#666666")
    ax.plot(epochs, train_losses, marker="o", linewidth=2.0, color="#1f77b4", label="epoch loss")
    for ep, val in zip(epochs, train_losses, strict=True):
        ax.annotate(
            f"{val:.3f}",
            (ep, val),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Validation Macro-F1
    ax = axes[1]
    ax.plot(epochs, macro_f1s, marker="o", linewidth=2.2, color="#111111", label="val_macro_f1")
    best_idx = max(range(len(macro_f1s)), key=lambda i: macro_f1s[i])
    ax.scatter(
        [epochs[best_idx]],
        [macro_f1s[best_idx]],
        color="#d62728",
        s=70,
        zorder=5,
        label=f"best={macro_f1s[best_idx]:.4f} (ep {epochs[best_idx]:g})",
    )
    for ep, val in zip(epochs, macro_f1s, strict=True):
        ax.annotate(
            f"{val:.4f}",
            (ep, val),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Validation Macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    # Panel 3: Per-Vertical F1
    ax = axes[2]
    for v in VERTICALS:
        key = f"val_f1_{v}"
        if all(key in row for row in epoch_history):
            vals = [float(row[key]) for row in epoch_history]
            ax.plot(
                epochs,
                vals,
                marker="o",
                linewidth=1.8,
                color=VERTICAL_COLORS[v],
                label=f"{v} ({vals[-1]:.3f})",
            )
    ax.set_title("Validation F1 by Vertical")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def log_curves_for_mlflow_run(
    run_id: str,
    output_path: Path | str,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
) -> Path:
    """Build learning_curves.png from an existing MLflow run and log it as an artifact."""
    configure_mlflow(experiment_name=experiment_name, tracking_uri=tracking_uri)
    client = MlflowClient()
    run = client.get_run(run_id)

    def _hist_map(metric_name: str) -> dict[int, float]:
        return {int(m.step): float(m.value) for m in client.get_metric_history(run_id, metric_name)}

    train_loss_hist = _hist_map("train_loss")
    macro_hist = _hist_map("val_macro_f1")
    vert_hists = {v: _hist_map(f"val_f1_{v}") for v in VERTICALS}

    epochs = sorted(set(train_loss_hist) & set(macro_hist))
    if not epochs:
        raise ValueError(f"Run {run_id} has no epoch-level train_loss/val_macro_f1 history.")

    epoch_rows: list[dict[str, Any]] = []
    for ep in epochs:
        row: dict[str, Any] = {
            "epoch": ep,
            "train_loss": train_loss_hist[ep],
            "val_macro_f1": macro_hist[ep],
        }
        for v in VERTICALS:
            if ep in vert_hists[v]:
                row[f"val_f1_{v}"] = vert_hists[v][ep]
        epoch_rows.append(row)

    step_hist_raw = client.get_metric_history(run_id, "train_loss_step")
    step_history = [(int(m.step), float(m.value)) for m in step_hist_raw] or None

    run_name = run.info.run_name or run_id
    out = save_learning_curves(
        epoch_rows,
        output_path=output_path,
        step_history=step_history,
        title=f"Learning Curves — {run_name}",
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(out))
    return out
