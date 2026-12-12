from pathlib import Path

from price_from_dialogue.plots import save_learning_curves


def test_save_learning_curves_creates_png(tmp_path: Path) -> None:
    history = [
        {
            "epoch": 1,
            "train_loss": 0.67,
            "val_macro_f1": 0.84,
            "val_f1_Goods": 0.91,
            "val_f1_Transport": 0.93,
            "val_f1_Realty": 0.87,
            "val_f1_Services": 0.67,
        },
        {
            "epoch": 2,
            "train_loss": 0.16,
            "val_macro_f1": 0.87,
            "val_f1_Goods": 0.93,
            "val_f1_Transport": 0.94,
            "val_f1_Realty": 0.89,
            "val_f1_Services": 0.72,
        },
    ]
    out = save_learning_curves(
        history,
        output_path=tmp_path / "learning_curves.png",
        step_history=[(50, 1.8), (100, 1.1), (150, 0.5)],
        title="Test Run",
    )
    assert out.exists()
    assert out.stat().st_size > 1000
