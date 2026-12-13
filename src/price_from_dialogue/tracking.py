from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "mlflow.db"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "mlartifacts"
DEFAULT_EXPERIMENT_NAME = "price_from_dialogue"


def get_tracking_uri(tracking_uri: str | None = None) -> str:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    if tracking_uri:
        return tracking_uri
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def get_artifact_root() -> Path:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    env_root = os.getenv("MLFLOW_ARTIFACT_ROOT")
    return Path(env_root).resolve() if env_root else DEFAULT_ARTIFACT_ROOT


def configure_mlflow(
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
) -> str:
    uri = get_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)

    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME
    experiment = mlflow.get_experiment_by_name(exp_name)
    if experiment is None:
        artifact_root = get_artifact_root()
        artifact_root.mkdir(parents=True, exist_ok=True)
        experiment_id = mlflow.create_experiment(
            name=exp_name,
            artifact_location=artifact_root.as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id

    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


@contextmanager
def start_run(
    run_name: str | None = None,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, Any] | None = None,
    nested: bool = False,
) -> Iterator[mlflow.ActiveRun]:
    configure_mlflow(experiment_name=experiment_name, tracking_uri=tracking_uri)
    with mlflow.start_run(
        run_name=run_name,
        tags=dict(tags) if tags else None,
        nested=nested,
    ) as run:
        if params:
            mlflow.log_params(dict(params))
        yield run


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hash over dataframe columns and values."""
    h = hashlib.sha256()
    h.update(("|".join(map(str, df.columns)) + "\n").encode("utf-8"))
    for row in df.itertuples(index=False, name=None):
        h.update(("\t".join(map(str, row)) + "\n").encode("utf-8"))
    return h.hexdigest()


def log_dataset_version(
    df: pd.DataFrame,
    name: str,
    context: str,
    source: str | Path,
    version: str | None = None,
    target_col: str | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Log a versioned dataset input to the active MLflow run with SHA-256 digest and manifest."""
    sha256 = compute_dataframe_sha256(df)
    short_digest = sha256[:12]
    resolved_version = version or f"sha256-{short_digest}"

    mlflow_ds = mlflow.data.from_pandas(
        df,
        source=str(source),
        name=name,
        targets=target_col if (target_col and target_col in df.columns) else None,
        digest=short_digest,
    )
    mlflow.log_input(mlflow_ds, context=context)

    manifest: dict[str, Any] = {
        "name": name,
        "version": resolved_version,
        "context": context,
        "source": str(source),
        "sha256": sha256,
        "digest": short_digest,
        "num_rows": int(len(df)),
        "columns": list(map(str, df.columns)),
    }
    if "vertical" in df.columns:
        manifest["vertical_counts"] = {
            str(k): int(v) for k, v in df["vertical"].value_counts().sort_index().items()
        }
    if target_col and target_col in df.columns:
        pos_mask = df[target_col].astype(str) != "NONE"
        manifest["num_positives"] = int(pos_mask.sum())
        manifest["positive_rate"] = round(float(pos_mask.mean()), 6) if len(df) else 0.0
        if "vertical" in df.columns:
            manifest["vertical_positives"] = {
                str(k): int(v)
                for k, v in df[pos_mask]["vertical"].value_counts().sort_index().items()
            }

    mlflow.log_params(
        {
            f"dataset_{context}_name": name,
            f"dataset_{context}_version": resolved_version,
            f"dataset_{context}_digest": short_digest,
            f"dataset_{context}_rows": len(df),
        }
    )
    mlflow.set_tags(
        {
            f"dataset.{context}.name": name,
            f"dataset.{context}.version": resolved_version,
            f"dataset.{context}.sha256": sha256,
        }
    )

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = artifact_dir / f"dataset_manifest_{context}.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(manifest_path))
    return manifest


def start_ui() -> None:
    artifact_root = get_artifact_root()
    artifact_root.mkdir(parents=True, exist_ok=True)
    uri = get_tracking_uri()
    host = os.getenv("MLFLOW_HOST", "127.0.0.1")
    port = os.getenv("MLFLOW_PORT", "5000")

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        uri,
        "--default-artifact-root",
        artifact_root.as_uri(),
        "--host",
        host,
        "--port",
        port,
    ]
    subprocess.run(cmd, check=True)
