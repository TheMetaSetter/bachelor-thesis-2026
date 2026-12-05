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


@pytest.mark.parametrize("scaler_name", ["log1p_robust", "log1p_standard"])
def test_scale_splits_signed_log1p_handles_negative_zero_and_positive(scaler_name):
    record = SimpleNamespace(entity="machine-1-1", features=["a"])
    raw_train = np.array([[-3.0], [0.0], [1.0], [7.0]])
    raw_test = np.array([[-15.0], [0.0], [15.0]])
    splits = {
        "train": pd.DataFrame(raw_train, columns=["a"]),
        "test": pd.DataFrame(raw_test, columns=["a"]),
    }
    scaler = scale_splits(
        record, splits, {"scaler": scaler_name, "missing_values": "error"}
    )
    u_train = np.sign(raw_train) * np.log1p(np.abs(raw_train))
    u_test = np.sign(raw_test) * np.log1p(np.abs(raw_test))
    c = np.asarray(scaler["center"])
    d = np.asarray(scaler["divisor"])
    np.testing.assert_allclose(splits["train"][["a"]].to_numpy(), (u_train - c) / d)
    np.testing.assert_allclose(splits["test"][["a"]].to_numpy(), (u_test - c) / d)


def test_load_profile_accepts_log1p_scalers(tmp_path):
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text("scaler: log1p_robust\n", encoding="utf-8")
    loaded = load_profile("smd", profile_path)
    assert loaded["scaler"] == "log1p_robust"
