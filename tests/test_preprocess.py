from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.preprocess import load_profile, scale_splits


@pytest.mark.parametrize("scaler_name", ["log1p_robust", "log1p_standard"])
def test_scale_splits_log1p_fits_on_train_and_records_metadata(scaler_name):
    record = SimpleNamespace(entity="machine-1-1", features=["a", "b"])
    raw_train = np.array([[0.0, 1.0], [1.0, 1.0], [3.0, 1.0], [7.0, 1.0]])
    raw_val = np.array([[1.0, 1.0], [15.0, 1.0]])
    splits = {
        "train": pd.DataFrame(raw_train, columns=["a", "b"]),
        "validation": pd.DataFrame(raw_val, columns=["a", "b"]),
        "test": pd.DataFrame(raw_val, columns=["a", "b"]),
    }
    profile = {"scaler": scaler_name, "missing_values": "error"}
    scaler = scale_splits(record, splits, profile)

    assert scaler["type"] == scaler_name
    assert scaler["log_transform"] == "log1p"
    assert scaler["zero_divisor_features"] == ["b"]

    u_train = np.log1p(raw_train)
    u_val = np.log1p(raw_val)
    if scaler_name == "log1p_robust":
        q25, center, q75 = np.quantile(
            u_train, [0.25, 0.5, 0.75], axis=0, method="linear"
        )
        divisor = np.where((q75 - q25) == 0, 1.0, q75 - q25)
    else:
        center = u_train.mean(axis=0)
        std = u_train.std(axis=0, ddof=0)
        divisor = np.where(std == 0, 1.0, std)

    np.testing.assert_allclose(scaler["center"], center)
    np.testing.assert_allclose(scaler["divisor"], divisor)
    np.testing.assert_allclose(
        splits["train"][["a", "b"]].to_numpy(), (u_train - center) / divisor
    )
    np.testing.assert_allclose(
        splits["validation"][["a", "b"]].to_numpy(), (u_val - center) / divisor
    )


def test_scale_splits_log1p_rejects_negative_values():
    record = SimpleNamespace(entity="machine-1-1", features=["a"])
    splits = {
        "train": pd.DataFrame({"a": [0.0, 1.0]}),
        "test": pd.DataFrame({"a": [-0.1, 1.0]}),
    }
    with pytest.raises(ValueError, match="non-negative"):
        scale_splits(
            record, splits, {"scaler": "log1p_robust", "missing_values": "error"}
        )


def test_load_profile_accepts_log1p_scalers(tmp_path):
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text("scaler: log1p_robust\n", encoding="utf-8")
    loaded = load_profile("smd", profile_path)
    assert loaded["scaler"] == "log1p_robust"
