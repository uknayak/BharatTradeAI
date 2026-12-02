from app.ml.forecasting import _split_positions


def test_long_horizon_split_purges_overlapping_forward_labels():
    splits = _split_positions(800, 30)

    assert max(splits["train"]) + 30 < min(splits["calibration"])
    assert max(splits["calibration"]) + 30 < min(splits["selection"])
    assert max(splits["selection"]) + 30 < min(splits["test"])
