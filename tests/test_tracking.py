from pathlib import Path

import mlflow

from price_from_dialogue.tracking import configure_mlflow, start_run


def test_mlflow_tracking_sqlite(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test_mlflow.db"
    artifact_dir = tmp_path / "artifacts"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(artifact_dir))

    exp_id = configure_mlflow(experiment_name="test_exp", tracking_uri=tracking_uri)
    assert exp_id

    with start_run(
        run_name="smoke_run",
        experiment_name="test_exp",
        tracking_uri=tracking_uri,
        params={"model": "baseline"},
        tags={"stage": "test"},
    ) as run:
        mlflow.log_metric("macro_f1", 0.5)
        run_id = run.info.run_id

    fetched = mlflow.get_run(run_id)
    assert fetched.data.params["model"] == "baseline"
    assert fetched.data.metrics["macro_f1"] == 0.5
    assert fetched.data.tags["stage"] == "test"
