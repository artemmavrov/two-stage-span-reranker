import torch

from price_from_dialogue.model import NEG_INF, _multi_target_nll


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
