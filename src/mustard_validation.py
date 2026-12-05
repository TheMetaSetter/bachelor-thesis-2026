"""Measure MUSTARD on separate calibration and held-out validation windows."""

import numpy as np
import torch

from .evaluation_metrics import _uncertainty_value, compute_metrics
from .offline import _scored_batches
from .prepared_data import _window_schedule, create_batch_loader

CORE_METRICS = ("segment_mean_vus_pr", "segment_mean_affiliation_f1", "fpr")
POINT_VARIANCE = "point_anomaly_score_variance"


def assume_normal_validation(split: dict) -> dict:
    """Use normal pseudo-labels without changing the prepared data."""
    return split | {"labels": np.zeros(len(split["x"]), dtype=np.int8)}


def split_validation(split: dict) -> tuple[dict, dict]:
    """Split by source position. Keep the prepared split identity."""
    length = len(split["x"])
    midpoint = length // 2
    parts = []
    for start, stop in ((0, midpoint), (midpoint, length)):
        part = split.copy()
        for field in ("x", "labels", "timestamps"):
            if field in split:
                part[field] = split[field][start:stop]
        if "segments" in split:
            part["segments"] = [
                (max(start, left) - start, min(stop, right) - start)
                for left, right in split["segments"]
                if max(start, left) < min(stop, right)
            ]
        parts.append(part)
    return parts[0], parts[1]


def _has_windows(split: dict, settings: dict, seed: int) -> bool:
    return (
        len(split["x"]) > 0
        and next(_window_schedule(split, settings, "offline", seed), None) is not None
    )


def create_validation_loaders(validation: dict, config: dict) -> tuple:
    """Create reusable calibration and held-out loaders, or empty tuples when empty."""
    calibration, held_out = split_validation(assume_normal_validation(validation))
    settings = config["data"] | {
        "limits": config.get("limits", {}),
        "shuffle_train": False,
    }
    seed = config["seed"]
    return (
        create_batch_loader(
            calibration, settings, phase="offline", seed=seed, reusable=True
        )
        if _has_windows(calibration, settings, seed)
        else (),
        create_batch_loader(
            held_out, settings, phase="offline", seed=seed, reusable=True
        )
        if _has_windows(held_out, settings, seed)
        else (),
    )


def _validation_records(
    method, split, config, options, *, synthetic=None, batch_loader=None
):
    if batch_loader is None:
        settings = config["data"] | {"limits": config.get("limits", {})}
        if not _has_windows(split, settings, config["seed"]):
            return
    elif len(batch_loader) == 0:
        return
    yield from _scored_batches(
        method,
        split,
        config,
        synthetic=synthetic,
        score_options=options,
        batch_loader=batch_loader,
    )


def _score_options(config, space, fields=()):
    return {
        "score_space": space,
        "generator": torch.Generator().manual_seed(config["seed"]),
        "uncertainty_fields": fields,
    }


def synthetic_records(
    method, held_out, config, space, *, uncertainty_fields=(), batch_loader=None
):
    """Regenerate the same windows and masks for each evaluation."""
    seed = config["seed"]
    recipe = dict(method.config["synthetic"])
    options = _score_options(config, space, uncertainty_fields)
    yield from _validation_records(
        method,
        held_out,
        config,
        options,
        synthetic=(recipe, torch.Generator().manual_seed(seed)),
        batch_loader=batch_loader,
    )


def _epoch_threshold(records, quantile):
    scores = [record["raw_scores"].ravel() for record, _ in records]
    return float(np.quantile(np.concatenate(scores), quantile)) if scores else None


def _synthetic_metrics(records, settings, threshold):
    requested = set(CORE_METRICS)
    requested.update(set(settings["metrics"]) & {"segment_mean_vus_roc", "recall"})
    windows, masks = [], []
    for record, mask in records:
        windows.extend(record["raw_scores"])
        masks.extend(mask)
    if not windows:
        return dict.fromkeys(requested)
    if threshold is None:
        requested &= {"segment_mean_vus_pr", "segment_mean_vus_roc"}
    width = len(windows[0])
    length = len(windows) * width
    scores = {
        "scores": np.concatenate(windows),
        "segments": [(start, start + width) for start in range(0, length, width)],
    }
    result = compute_metrics(
        scores,
        np.concatenate(masks),
        {
            "metrics": sorted(requested),
            "threshold": threshold,
            "vus_max_buffer_size": settings.get("vus_max_buffer_size", 20),
            "vus_num_thresholds": settings.get("vus_num_thresholds", 200),
        },
    )
    return dict.fromkeys(CORE_METRICS) | result["metrics"]


def evaluate_epoch(
    method,
    validation: dict,
    config: dict,
    *,
    stage: str,
    calibration_loader=None,
    held_out_loader=None,
) -> dict:
    """Use unsmoothed window scores to measure one completed epoch."""
    calibration, held_out = split_validation(assume_normal_validation(validation))
    settings = config["evaluation"]
    space = "raw_input" if stage == "stage_a" else settings["score_space"]
    options = _score_options(config, space)
    threshold = _epoch_threshold(
        _validation_records(
            method, calibration, config, options, batch_loader=calibration_loader
        ),
        settings["offline_threshold_quantile"],
    )
    held_out_scores = [
        record["raw_scores"].ravel()
        for record, _ in _validation_records(
            method, held_out, config, options, batch_loader=held_out_loader
        )
    ]
    count = sum(len(values) for values in held_out_scores)
    held_out_mse = (
        sum(float(values.sum()) for values in held_out_scores) / count
        if count
        else None
    )
    fpr, reason = None, "no_eligible_calibration_scores"
    if threshold is not None:
        if count:
            fpr = (
                sum(int((values > threshold).sum()) for values in held_out_scores)
                / count
            )
        reason = None if count else "no_held_out_scores"
    synthetic = synthetic_records(
        method, held_out, config, space, batch_loader=held_out_loader
    )
    return {
        "score_space": space,
        "threshold": threshold,
        "held_out_fpr": fpr,
        "held_out_mse": held_out_mse,
        "reason": reason,
        "synthetic_metrics": _synthetic_metrics(synthetic, settings, threshold),
    }


def synthetic_uncertainty(method, validation, config):
    """Summarize the selected checkpoint's synthetic validation scores."""
    _, held_out = split_validation(validation)
    batches = synthetic_records(
        method,
        held_out,
        config,
        config["evaluation"]["score_space"],
        uncertainty_fields=(POINT_VARIANCE,),
    )
    values = [
        record["uncertainty"][POINT_VARIANCE].ravel()
        for record, _ in batches
        if POINT_VARIANCE in record.get("uncertainty", {})
    ]
    data = {POINT_VARIANCE: np.concatenate(values)} if values else {}
    mean, metadata = _uncertainty_value(f"{POINT_VARIANCE}_mean", data)
    return {"mean": mean, "value_count": metadata.get("value_count", 0)}
