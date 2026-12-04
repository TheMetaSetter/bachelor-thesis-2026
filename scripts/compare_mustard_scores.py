"""Export MUSTARD test scores and held-out synthetic validation scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_tsad.artifacts import load_checkpoint, result_directory, seed_execution
from thesis_tsad.config import create_method
from thesis_tsad.mustard_validation import split_validation, synthetic_records
from thesis_tsad.prepared_data import load_entity


def save_table(frame, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / f"{name}.parquet", index=False)
    selected = frame[frame["label"].isin([0, 1]) & frame["score"].notna()]
    summary = selected.groupby("label")["score"].describe(percentiles=[0.05, 0.5, 0.95])
    summary.to_csv(directory / f"{name}-summary.csv")


def export_test(config, entity, directory):
    result_path = result_directory(config, "test") / "result.json"
    result = json.loads(result_path.read_text())
    scores = pd.read_parquet(result_path.parent / result["point_scores_path"])["score"]
    start, stop = result.get("stream_range", [0, len(entity["splits"]["test"]["x"])])
    split = entity["splits"]["test"]
    if len(scores) != stop - start:
        raise ValueError("test scores do not match the recorded stream range")
    frame = pd.DataFrame(
        {
            "point_index": np.arange(start, stop),
            "score": scores,
            "label": split["labels"][start:stop],
        }
    )
    save_table(frame, directory, "test")


def export_validation(config, entity, metadata, directory):
    seed_execution(config["seed"], config["device"])
    method = create_method(config | {"scaler": entity["scaler"]})
    path = Path(metadata["details"]["selected_checkpoint"])
    descriptor = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    state = load_checkpoint(
        path, expected_identity=descriptor["identity"] | {"role": descriptor["role"]}
    )
    method.load_state_dict(state)
    validation = entity["splits"]["validation"]
    _, held_out = split_validation(validation)
    frames = []
    for record, mask in synthetic_records(
        method, held_out, config, config["evaluation"]["score_space"]
    ):
        indices = np.asarray(record["indices"])
        scores = np.asarray(record["raw_scores"])
        labels = np.asarray(mask)
        if indices.shape != scores.shape or scores.shape != labels.shape:
            raise ValueError("synthetic scores, indices, and masks do not align")
        frames.append(
            pd.DataFrame(
                {
                    "point_index": indices.ravel() + len(validation["x"]) // 2,
                    "score": scores.ravel(),
                    "label": labels.ravel().astype(int),
                }
            )
        )
    if not frames:
        raise ValueError("no synthetic validation scores")
    save_table(pd.concat(frames, ignore_index=True), directory, "synthetic-validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path)
    args = parser.parse_args()
    paths = sorted(args.experiment_root.rglob("run.json"))
    if not paths:
        raise SystemExit("No run metadata found.")
    for path in paths:
        metadata = json.loads(path.read_text())
        if metadata.get("status") != "successful":
            continue
        config = metadata["resolved_config"]
        if config.get("method_name") != "mustard":
            continue
        entity = load_entity(Path(config["data"]["prepared_root"]), config["entity"])
        directory = path.parent / "score-comparison"
        export_test(config, entity, directory)
        if config["phase"] == "offline":
            export_validation(config, entity, metadata, directory)
        print(f"Wrote {directory}")


if __name__ == "__main__":
    main()
