from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.config import load_yaml
from src.methods.mustard.losses import compute_loss
from src.methods.mustard.model import Mustard
from src.methods.mustard.retrieval import retrieve


ROOT = Path(__file__).resolve().parents[1]


def configuration(variant):
    phase = "offline" if variant.startswith("O") else "online"
    path = ROOT / f"configs/method_profiles/mustard_{variant.lower()}_{phase}.yaml"
    method = load_yaml(path)
    return {
        "project_root": ROOT,
        "method": method,
        "variant": variant,
        "phase": phase,
        "seed": 6,
        "device": "cpu",
        "data": {"window_size": 2},
        "prepared_identity": {"features": ["x", "y"]},
        "encoder": {
            "input_features": 2,
            "hidden_channels": 2,
            "output_dim": 2,
            "kernel_size": 1,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "evaluation": {"score_space": "latent"},
    }


def test_dense_sparse_and_no_retrieval():
    hidden = torch.tensor([[[1.0, 0.0]]])
    bank = torch.eye(2)
    settings = {
        "continuous": {"temperature": 1.0},
        "discrete": {"temperature": 1.0, "top_k": 1},
        "memory": {"normalization_epsilon": 1e-6},
    }
    result = retrieve(hidden, {"continuous": bank, "discrete": bank}, settings)
    weights = torch.tensor([2**-0.5, 0.0]).softmax(0)
    torch.testing.assert_close(result["continuous"][0, 0], F.normalize(weights, dim=0))
    torch.testing.assert_close(result["discrete"], hidden)
    torch.testing.assert_close(retrieve(hidden, {}, settings)["continuous"], hidden)


def test_initialization_uses_kmeans_and_routes_each_branch():
    model = Mustard(configuration("O0"), encoder=nn.Identity())
    model.parameters_config["continuous"]["num_prototypes"] = 1
    model.parameters_config["discrete"]["codebook_size"] = 12
    model.parameters_config["discrete"]["top_k"] = 1
    tokens = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [-1.0, 0.0]]])
    model._initialize_memory(
        tokens, torch.tensor([0, 1]), torch.tensor([[False, False], [True, False]])
    )
    torch.testing.assert_close(
        model.memory["continuous"], F.normalize(torch.tensor([[0.5, 0.5]]), dim=-1)
    )
    model._set_stage("stage_b")
    model.network.eval()
    result = model._forward(tokens[:1])
    torch.testing.assert_close(
        result["reconstruction"], model.reconstruction_head(result["continuous"])
    )
    torch.testing.assert_close(
        result["logits"], model.classification_head(result["discrete"].flatten(1))
    )


@pytest.mark.parametrize("mask", [[[False, True]], [[False, False]], [[True, True]]])
def test_o1_point_score_loss_reduction(mask):
    parameters = configuration("O1")["method"]["parameters"]
    x = torch.zeros(1, 2, 2)
    logits = torch.zeros(1, 12)
    outputs = {
        "reconstruction": torch.tensor([[[0.0, 0.0], [1.0, 1.0]]]),
        "logits": logits,
    }
    targets = {
        "x": x,
        "classification_labels": torch.tensor([0]),
        "synthetic_anomaly_mask": torch.tensor(mask),
    }
    losses = compute_loss(
        outputs, targets, parameters | {"variant": "O1", "stage": "stage_a"}
    )
    classification = torch.log(torch.tensor(12.0))
    if any(mask[0]) and not all(mask[0]):
        assert "point_score" in losses
        torch.testing.assert_close(
            losses["classification_branch"],
            (classification + losses["point_score"]) / 2,
        )
    else:
        assert "point_score" not in losses
        torch.testing.assert_close(losses["classification_branch"], classification)


def test_a0_does_not_update():
    model = Mustard(configuration("A0"), encoder=nn.Identity())
    result = model.update({"x": torch.ones(1, 2, 2)}, {"decision": "pnn_verified"})
    assert result["did_update"] is False and model.optimizer is None


def test_stage_b_freezes_encoder_and_preserves_stage_a_heads():
    model = Mustard(configuration("O0"))
    model._set_stage("stage_a")
    assert all(p.requires_grad for p in model.encoder.parameters())
    before = [p.detach().clone() for p in model.reconstruction_head.parameters()]
    model._set_stage("stage_b")
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.reconstruction_head.parameters())
    for current, old in zip(
        model.reconstruction_head.parameters(), before, strict=True
    ):
        torch.testing.assert_close(current, old)


def test_empty_verification_mask_and_nonoverlap():
    model = Mustard(configuration("A1"), encoder=nn.Identity())
    batch = {"x": torch.ones(1, 2, 2), "indices": torch.tensor([[2, 3]])}
    empty = model.update(
        batch, {"decision": "pnn_verified", "mask": torch.zeros(1, 2, dtype=torch.bool)}
    )
    assert empty["did_update"] is False
    model.update(batch, {"decision": "gray_zone"})
    model.update(batch | {"indices": torch.tensor([[3, 4]])}, {"decision": "gray_zone"})
    assert len(model.verification_buffer) == 1


def test_state_restores_weights_and_adaptation_buffer():
    cfg = configuration("A1")
    model = Mustard(cfg)
    x = torch.ones(1, 2, 2)
    model.update(
        {"x": x, "indices": torch.tensor([[10, 11]])}, {"decision": "gray_zone"}
    )
    saved = model.state_dict()
    other = Mustard(cfg)
    other.load_state_dict(saved)
    assert len(other.verification_buffer) == 1
    for actual, expected in zip(
        other.encoder.parameters(), model.encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected)
    assert torch.equal(other.rng.get_state(), model.rng.get_state())


def test_fit_keeps_each_checkpoint_and_restores_source(tmp_path):
    import numpy as np

    cfg = configuration("O1")
    cfg["data"] = {
        "window_size": 12,
        "batch_size": 12,
        "train_stride": 12,
        "validation_stride": 12,
        "tail_policy": {"train": "drop", "validation": "drop"},
        "shuffle_train": False,
        "gap_policy": "preserve_source_rows",
        "expected_interval_seconds": None,
    }
    for stage in cfg["method"]["training"]["stages"]:
        stage["epochs"] = 1
    cfg["synthetic"] = load_yaml(
        ROOT / "configs/data_profiles/synthetic_profiles/redlamp_legacy.yaml"
    )
    rng = np.random.default_rng(71)
    data = rng.normal(size=(144, 2))
    splits = [
        {"x": data, "identity": {"dataset": "smd", "entity": "a", "split": name}}
        for name in ("train", "validation")
    ]
    model = Mustard(cfg)
    fit = model.fit(*splits, checkpoint_dir=tmp_path)
    assert [stage["name"] for stage in fit["stages"]] == ["stage_a", "stage_b"]
    assert all(
        Path(stage[key]).is_file()
        for stage in fit["stages"]
        for key in ("initial_checkpoint", "best_checkpoint")
    )
    online = configuration("A0") | {"data": cfg["data"]}
    online["method"]["required_offline_variant"] = "O1"
    child = Mustard(online)
    child.load_state_dict(model.state_dict())
    window = {"x": data[:12][None]}
    assert child.score(window)["raw_scores"].shape == (1, 12)


def test_a1_changes_only_projector():
    model = Mustard(configuration("A1"), encoder=nn.Identity())
    model.reconstruction_head = nn.Identity()
    model.memory.update(
        continuous=torch.eye(2),
        discrete=torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
    )
    before = {
        name: value.detach().clone() for name, value in model.network.named_parameters()
    }
    batch = {"x": torch.tensor([[[0.5, 1.0], [1.0, 0.5]]])}
    result = model.update(
        batch,
        {
            "decision": "pnn_verified",
            "recorded_score": 0.1,
            "mask": torch.tensor([[True, False]]),
        },
    )
    assert result["did_update"]
    changed = {
        name
        for name, value in model.network.named_parameters()
        if not torch.equal(value, before[name])
    }
    assert changed and all(name.startswith("projector.") for name in changed)


def test_uncertainty_uses_sample_axis_and_true_window_means():
    model = Mustard(configuration("O0"))
    reconstruction = [
        torch.tensor([[[0.0, 2.0], [2.0, 0.0]]]),
        torch.tensor([[[2.0, 0.0], [0.0, 2.0]]]),
    ]
    passes = [
        {
            "continuous": value,
            "discrete": value,
            "reconstruction": value,
            "logits": torch.zeros((1, 12)),
        }
        for value in reconstruction
    ]
    errors = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    fields = [
        "point_anomaly_score_variance",
        "window_anomaly_score_variance",
        "reconstruction_variance_window",
    ]
    result = model._uncertainty(passes, errors, fields)
    assert result[fields[0]].tolist() == [[2.0, 2.0]]
    assert result[fields[1]].tolist() == [0.0]
    assert result[fields[2]].tolist() == [2.0]
    assert model._uncertainty(passes[:1], errors[:, :1], fields) == {}


def test_epoch_loss_terms_use_their_own_window_count(monkeypatch):
    from src.methods.mustard import model as mustard_model

    method = Mustard(configuration("O1"), encoder=nn.Identity())
    method._set_stage("stage_a")
    monkeypatch.setattr(method, "_batches", lambda _: [32, 8])
    monkeypatch.setattr(
        method,
        "_augment",
        lambda size, *_: (
            torch.zeros(size, 2, 2),
            torch.zeros(size, 2, 2),
            {"class_rotation_offset": 0},
        ),
    )
    monkeypatch.setattr(method, "_forward", lambda values: {"size": len(values)})

    def loss(output, *_):
        if output["size"] == 32:
            return {"total": torch.tensor(5.0), "point_score": torch.tensor(3.0)}
        return {"total": torch.tensor(1.0)}

    monkeypatch.setattr(mustard_model, "compute_loss", loss)
    result = method._epoch({}, {}, fitting=False)
    assert result["total_loss"] == pytest.approx(4.2)
    assert result["loss_terms"] == {"point_score": 3.0}
    assert result["loss_term_counts"] == {"point_score": 32}


@pytest.mark.parametrize("values", [[None, 0.04, 0.04, 0.02], [None] * 4])
def test_selects_only_strictly_better_defined_fpr(tmp_path, monkeypatch, values):
    from src.methods.mustard import model as mustard_model

    config = configuration("O0")
    stage_a = config["method"]["training"]["stages"][0]
    config["method"]["training"]["stages"] = [stage_a | {"epochs": 4}]
    method = Mustard(config)
    monkeypatch.setattr(mustard_model, "create_batch_loader", lambda *a, **k: [])
    monkeypatch.setattr(method, "_epoch", lambda *_, **__: {"total_loss": 1.0})
    snapshots = []
    fpr = iter(values)

    def monitor(model, *, stage):
        assert model is method and stage == "stage_a"
        return {"held_out_fpr": next(fpr), "score_space": "raw_input"}

    def fit():
        return method.fit(
            {},
            {},
            checkpoint_dir=tmp_path,
            on_checkpoint=snapshots.append,
            monitor_epoch=monitor,
        )

    if values[-1] is None:
        with pytest.raises(ValueError, match="no defined held-out FPR"):
            fit()
        return
    result = fit()
    assert snapshots[0]["best"] is None
    assert snapshots[1]["best"] == snapshots[2]["best"]
    best = result["stages"][0]
    assert best["best_checkpoint"] == snapshots[3]["best"] != snapshots[2]["best"]
    assert best["best_held_out_fpr"] == 0.02
    assert [row["monitor"]["held_out_fpr"] for row in best["epochs"]] == values


def test_epoch_groups_loss_reads_with_uneven_batches(monkeypatch):
    expected = iter(
        [
            {"total": torch.tensor(2.0), "point_score": torch.tensor(7.0)},
            {"total": torch.tensor(5.0)},
        ]
    )
    batches = [torch.zeros(2, 1, 1), torch.zeros(1, 1, 1)]
    method = SimpleNamespace(
        network=nn.Identity(),
        stage="stage_a",
        variant="O1",
        config={"seed": 6},
        _batches=lambda split: batches,
        _augment=lambda batch, rng, offset: (
            batch,
            batch,
            {"class_rotation_offset": offset},
        ),
        _batch_loss=lambda *args: next(expected),
    )

    def reject_scalar_read(tensor):
        pytest.fail("The epoch read a separate loss scalar.")

    monkeypatch.setattr(torch.Tensor, "__float__", reject_scalar_read)
    record = Mustard._epoch(method, {}, {}, fitting=False)
    assert record["total_loss"] == 3.0
    assert record["loss_terms"] == {"point_score": 7.0}
    assert record["loss_term_counts"] == {"point_score": 2}
    assert record["point_score_unavailable_batches"] == 1


def test_equal_validation_results_keep_the_first_checkpoint():
    from src.method_runtime import _select_epoch_checkpoint

    first = {"parameter": torch.tensor(1.0)}
    second = {"parameter": torch.tensor(2.0)}
    states = iter([first, second])
    method = SimpleNamespace(state_dict=lambda: next(states))
    state = {"best_loss": float("inf"), "stage": "stage_a"}
    for epoch in (1, 2):
        record = {"epoch": epoch, "validation": {"total_loss": 1.0}}
        _select_epoch_checkpoint(method, state, record, ROOT, {}, None, False)
    assert state["best"] is first


@pytest.mark.parametrize("mask_values", [[False, True, False], [False] * 3, [True] * 3])
def test_reconstruction_reduction_matches_values_and_gradients(
    monkeypatch, mask_values
):
    parameters = configuration("O0")["method"]["parameters"]
    mask = torch.tensor([mask_values])
    original = torch.tensor([[[2.0], [4.0], [-6.0]]], requires_grad=True)
    reference = original.square().mean(dim=-1)
    expected = reference.mean() if all(mask_values) else reference[~mask].mean()
    expected_gradient = torch.autograd.grad(expected, original)[0]
    changed = original.detach().clone().requires_grad_()
    outputs = {"reconstruction": changed, "logits": torch.zeros(1, 12)}
    targets = {
        "x": torch.zeros_like(changed),
        "classification_labels": torch.tensor([0]),
        "synthetic_anomaly_mask": mask,
    }

    def reject_tensor_branch(tensor):
        pytest.fail("Reconstruction made a Python decision from a tensor.")

    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "__bool__", reject_tensor_branch)
        actual = compute_loss(
            outputs, targets, parameters | {"variant": "O0", "stage": "stage_a"}
        )["reconstruction"]
    gradient = torch.autograd.grad(actual, changed)[0]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(gradient, expected_gradient)


def test_score_groups_auxiliary_and_uncertainty_transfers(monkeypatch):
    import numpy as np

    config = configuration("A1") | {
        "evaluation": {"score_space": "raw_input"},
        "scaler": {"divisor": [1.0, 1.0]},
    }
    method = Mustard(config, encoder=nn.Identity())
    method.memory["continuous"] = torch.eye(2)
    method.source_parameters.update(stochastic_inference=True, monte_carlo_samples=2)
    x = torch.ones(1, 2, 2)
    passes = iter([x, x + 2])
    monkeypatch.setattr(
        method,
        "_forward",
        lambda *args, **kwargs: {
            "reconstruction": next(passes),
            "continuous": x,
            "discrete": x,
            "projected": x,
            "logits": torch.zeros(1, 12),
        },
    )
    calls = []
    cpu = torch.Tensor.cpu

    def read(tensor, *args, **kwargs):
        calls.append(tensor.shape)
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", read)
    field = "point_anomaly_score_variance"
    record = method.score({"x": x}, uncertainty_fields=[field])
    assert len(calls) <= 1
    assert set(record["auxiliary"]) == {"input_window_score", "latent_window_score"}
    assert list(record["uncertainty"]) == [field]
    np.testing.assert_array_equal(
        record["raw_scores"], np.array([[2, 2]], dtype="float32")
    )
    np.testing.assert_array_equal(
        record["uncertainty"][field], np.array([[8, 8]], dtype="float32")
    )
    assert (
        record["raw_scores"].dtype == record["uncertainty"][field].dtype == np.float32
    )


def test_verification_reuses_one_host_signature_copy(monkeypatch):
    from src.methods.mustard import online_update

    signatures = torch.tensor([[[0, 1], [1, 0], [1, 0]]])
    known = torch.tensor([[False, True, False]])
    method = SimpleNamespace(
        encoder=nn.Identity(),
        memory={
            "discrete": None,
            "anomalous_mask": None,
            "radii": None,
            "continuous": None,
        },
        parameters_config={"verification": {"signature_top_k": 2}},
    )
    monkeypatch.setattr(
        online_update, "ordered_continuous_signature", lambda *_, **__: signatures
    )
    monkeypatch.setattr(online_update, "filter_known_anomaly_tokens", lambda *_: known)
    reads = []
    cpu = torch.Tensor.cpu

    def read(tensor, *args, **kwargs):
        reads.append(tensor)
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", read)
    entries = [
        {"window_start": start, "window_end": start + 3, "x": torch.zeros(1, 3, 2)}
        for start in (0, 3)
    ]
    verified = list(online_update._verified_entries(method, entries))
    assert len(reads) == 2 and all(value is signatures for value in reads)
    for entry, mask, device_signatures, anomalies in verified:
        assert entry in entries
        assert device_signatures is signatures
        assert anomalies is known
        assert mask.tolist() == [[True, False, True]]


def test_fit_reuses_loader_across_epochs(tmp_path, monkeypatch):
    from src.methods.mustard import model as mustard_model

    method = Mustard(configuration("O0"))
    train, validation = {"name": "train"}, {"name": "validation"}
    loaders = {"train": [1, 2, 3], "validation": [4, 5]}
    seen = []
    monkeypatch.setattr(
        mustard_model,
        "create_batch_loader",
        lambda split, *a, **k: loaders[split["name"]],
    )
    monkeypatch.setattr(
        method,
        "_epoch",
        lambda split, settings, **kwargs: seen.append(
            (split["name"], kwargs["batch_loader"], list(kwargs["batch_loader"]))
        )
        or {"total_loss": 0.0},
    )

    def run(method, stages, **kwargs):
        kwargs["run_epoch"]({}, 0)
        kwargs["run_epoch"]({}, 1)
        return {}

    monkeypatch.setattr(mustard_model, "fit_neural_stages", run)
    method.fit(train, validation, checkpoint_dir=tmp_path)
    assert [item[0] for item in seen] == ["train", "validation", "train", "validation"]
    assert seen[0][1] is seen[2][1] is loaders["train"]
    assert seen[1][1] is seen[3][1] is loaders["validation"]
    assert seen[0][2] == seen[2][2] == [1, 2, 3]
    assert seen[1][2] == seen[3][2] == [4, 5]


def _small_mustard_config(variant="O2", *, num_workers=0):
    cfg = configuration(variant)
    cfg["synthetic"] = load_yaml(
        ROOT / "configs/data_profiles/synthetic_profiles/redlamp_legacy.yaml"
    )
    cfg["data"] = {
        "window_size": 4,
        "batch_size": 2,
        "train_stride": 2,
        "validation_stride": 2,
        "num_workers": num_workers,
        "shuffle_train": True,
        "tail_policy": {"train": "drop", "validation": "end_align"},
        "gap_policy": "preserve_source_rows",
        "expected_interval_seconds": None,
    }
    cfg["encoder"]["window_size"] = 4
    for stage in cfg["method"]["training"]["stages"]:
        stage["epochs"] = 2
    cfg["method"]["parameters"]["memory"]["initialization_batches"] = 1
    return cfg


def _small_split(name, rows=12, features=2, seed=6):
    import numpy as np

    rng = np.random.default_rng(seed)
    return {
        "x": rng.normal(size=(rows, features)).astype("float32"),
        "identity": {
            "dataset": "smd",
            "entity": "m1",
            "split": name,
            "features": ["x", "y"],
        },
    }


def test_stage_b_initializes_from_reused_loader_after_early_stop():
    from itertools import islice
    from src.prepared_data import create_batch_loader

    cfg = _small_mustard_config("O2", num_workers=2)
    split = _small_split("train", rows=14)
    data = cfg["data"] | {"limits": {}}
    loader = create_batch_loader(
        split, data, phase="offline", seed=cfg["seed"], reusable=True
    )
    try:
        # Simulate an early-ended train pass before stage-B initialization.
        early = list(islice(iter(loader), 1))
        assert len(early) == 1
        reused = Mustard(cfg)
        baseline = Mustard(cfg)
        baseline.load_state_dict(reused.state_dict())
        reused._initialize_from_training(split, loader)
        baseline._initialize_from_training(split)
        torch.testing.assert_close(
            reused.memory["continuous"], baseline.memory["continuous"]
        )
        torch.testing.assert_close(
            reused.memory["discrete"], baseline.memory["discrete"]
        )
        # Confirm a full pass after early-ended stage-B init still yields all batches.
        full_reused = [batch["x"] for batch in loader]
        full_fresh = [
            batch["x"]
            for batch in create_batch_loader(
                split, data, phase="offline", seed=cfg["seed"]
            )
        ]
        assert len(full_reused) == len(full_fresh) > 1
        for a, b in zip(full_reused, full_fresh, strict=True):
            assert (a == b).all()
    finally:
        loader = None


def test_fit_resume_matches_uninterrupted_with_reused_loaders(tmp_path):
    cfg = _small_mustard_config("O2", num_workers=2)
    train = _small_split("train", rows=14, seed=6)
    validation = _small_split("validation", rows=10, seed=7)
    full_dir = tmp_path / "full"
    resumed_dir = tmp_path / "resumed"
    torch.manual_seed(cfg["seed"])
    expected = Mustard(cfg).fit(train, validation, checkpoint_dir=full_dir)

    saved_resume = {}
    torch.manual_seed(cfg["seed"])
    interrupted = Mustard(cfg)

    def capture_and_interrupt(snapshot):
        saved_resume["snapshot"] = snapshot
        saved_resume["rng"] = torch.get_rng_state()
        if snapshot["stage"] == "stage_a" and snapshot["next_epoch"] == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        interrupted.fit(
            train,
            validation,
            checkpoint_dir=resumed_dir,
            on_checkpoint=capture_and_interrupt,
        )
    torch.manual_seed(cfg["seed"])
    actual_model = Mustard(cfg)
    torch.set_rng_state(saved_resume["rng"])
    actual = actual_model.fit(
        train,
        validation,
        checkpoint_dir=resumed_dir,
        resume=saved_resume["snapshot"],
    )
    for exp_stage, act_stage in zip(expected["stages"], actual["stages"], strict=True):
        assert exp_stage["epochs"] == act_stage["epochs"]
    assert Path(expected["selected_checkpoint"]).exists()
    assert Path(actual["selected_checkpoint"]).exists()
