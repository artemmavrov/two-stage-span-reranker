from pathlib import Path

import mlflow
import pandas as pd

from price_from_dialogue.tracking import configure_mlflow, log_dataset_version, start_run


def test_mlflow_tracking_sqlite(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test_mlflow.db"
    artifact_dir = tmp_path / "artifacts"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(artifact_dir))

    exp_id = configure_mlflow(experiment_name="test_exp", tracking_uri=tracking_uri)
    assert exp_id

    df = pd.DataFrame(
        {
            "chat_id": ["1", "2"],
            "vertical": ["Services", "Goods"],
            "payload": ["[]", "[]"],
            "target": ["NONE", "1000"],
        }
    )

    with start_run(
        run_name="smoke_run",
        experiment_name="test_exp",
        tracking_uri=tracking_uri,
        params={"model": "baseline"},
        tags={"stage": "test"},
    ) as run:
        manifest = log_dataset_version(
            df=df,
            name="train_v2",
            context="training",
            source="data/train_v2.csv",
            version="v2",
            target_col="target",
            artifact_dir=tmp_path / "run_out",
        )
        mlflow.log_metric("macro_f1", 0.5)
        run_id = run.info.run_id

    fetched = mlflow.get_run(run_id)
    assert fetched.data.params["model"] == "baseline"
    assert fetched.data.params["dataset_training_name"] == "train_v2"
    assert fetched.data.params["dataset_training_version"] == "v2"
    assert fetched.data.metrics["macro_f1"] == 0.5
    assert fetched.data.tags["stage"] == "test"
    assert fetched.data.tags["dataset.training.sha256"] == manifest["sha256"]
    assert len(fetched.inputs.dataset_inputs) == 1
    assert fetched.inputs.dataset_inputs[0].dataset.name == "train_v2"
    assert fetched.inputs.dataset_inputs[0].dataset.digest == manifest["digest"]
