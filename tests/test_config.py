from copy import deepcopy
from pathlib import Path

import pytest

from src.config import list_names, load_yaml, resolve_run


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "text", ["", "1", "[a, b]", "x: 1\nx: 2", "x:\n  y: 1\n  y: 2"]
)
def test_invalid_yaml(tmp_path, text):
    path = tmp_path / "input.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="input.yaml"):
        load_yaml(path)


def standalone():
    return load_yaml(ROOT / "configs/standalones/smd_mustard.yaml")


def test_resolution_is_read_only():
    cell = standalone()
    before = deepcopy(cell)
    resolved = resolve_run(cell, project_root=ROOT)
    assert cell == before
    assert resolved["dataset"] == "smd"
    assert resolved["project_root"] == ROOT
    assert "run_id" not in resolved
    resolved["limits"]["max_train_windows"] = 1
    assert cell == before


@pytest.mark.parametrize(
    "reference", ["../outside.yaml", "/outside.yaml", "data_profiles/missing.yaml"]
)
def test_invalid_profile_reference(reference):
    cell = standalone()
    cell["data_profile"] = reference
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve_run(cell, project_root=ROOT)


def test_unknown_field():
    cell = standalone()
    cell["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected"):
        resolve_run(cell, project_root=ROOT)


def test_max_epochs_per_stage_is_rejected():
    cell = standalone()
    cell["limits"] = {"max_epochs_per_stage": 1}
    with pytest.raises(ValueError, match="max_epochs_per_stage"):
        resolve_run(cell, project_root=ROOT)


def test_supplied_offline_epoch_totals():
    paths = sorted((ROOT / "configs/method_profiles").rglob("*.yaml"))
    totals = {}
    for path in paths:
        method = load_yaml(path)
        if method.get("training") is not None:
            totals[path.name] = (
                method["method"],
                [stage["epochs"] for stage in method["training"]["stages"]],
            )
    assert {method for method, _ in totals.values()} == {
        "mustard",
        "redlamp",
        "candi",
        "m2n2",
        "moment",
    }
    short_profiles = {f"mustard_o{variant}_offline_8_2.yaml" for variant in range(3)}
    assert short_profiles <= totals.keys()
    for name, (method, stages) in totals.items():
        if name in short_profiles:
            assert method == "mustard"
            assert stages == [8, 2]
        else:
            assert sum(stages) == 30, name


def test_discovery():
    assert set(list_names("datasets", project_root=ROOT)) == {
        "iccad",
        "smd",
        "iops",
        "nasa",
        "swat",
    }


def test_mustard_online_cell_can_choose_another_offline_variant():
    from src.config import create_method

    cell = load_yaml(ROOT / "configs/standalones/smd_mustard.yaml")
    cell.update(
        phase="online",
        method_profile="method_profiles/mustard_a1_online.yaml",
        required_offline_variant="O1",
    )
    config = resolve_run(cell, project_root=ROOT)
    assert config["required_offline_variant"] == "O1"
    assert config["source_method"]["variant"] == "O1"
    assert create_method(config).source_variant == "O1"


def test_method_resolution_rejects_an_optimizer_the_method_does_not_use(monkeypatch):
    from src import config

    read_yaml = config.load_yaml

    def wrong_optimizer(path):
        settings = read_yaml(path)
        if path.name == "mustard_o0_offline.yaml":
            settings["training"]["stages"][0]["optimizer"]["name"] = "sgd"
        return settings

    monkeypatch.setattr(config, "load_yaml", wrong_optimizer)
    with pytest.raises(ValueError, match="optimizer.*adam"):
        resolve_run(standalone(), project_root=ROOT)


@pytest.mark.parametrize("space", ["raw_input", "latent"])
def test_paired_mustard_profiles_monitor_held_out_fpr(space):
    cell = standalone()
    cell.update(
        method_profile="method_profiles/mustard_o0_offline.yaml",
        evaluation_profile=f"evaluation_profiles/mustard_{space}_q95_ewma075.yaml",
    )
    assert (
        resolve_run(cell, project_root=ROOT)["evaluation"]["offline_monitor"]
        == "held_out_fpr"
    )


def test_retained_profiles_keep_their_monitor():
    from src.config import _validate_evaluation

    for method, profile in [
        ("mustard", "raw_input_q99_ewma075.yaml"),
        ("kmeans_ad", "native_q99_ewma075.yaml"),
    ]:
        settings = load_yaml(ROOT / "configs/evaluation_profiles" / profile)
        _validate_evaluation(settings, {"method": method}, "offline", profile)
        assert "offline_monitor" not in settings
        settings["offline_monitor"] = "held_out_fpr"
        with pytest.raises(ValueError, match="offline_monitor"):
            _validate_evaluation(settings, {"method": method}, "offline", profile)
