from hashlib import sha256

import pytest
import torch

from src.methods.augmentation import augment


SETTINGS = {
    "min_segment_fraction": 0.3,
    "max_segment_fraction": 0.6,
    "spike_scale": 3.0,
    "anomaly_visibility_boost": 1.6,
    "family_intensity": {},
}


def sample():
    time = torch.linspace(0, 12, 48)
    features = torch.stack((time.sin(), time.cos(), (time * 1.3).sin()), dim=-1)
    return features.repeat(12, 1, 1)


def test_retained_families_labels_masks_and_provenance():
    source = sample()
    altered, record = augment(
        source, SETTINGS, generator=torch.Generator().manual_seed(92)
    )
    labels = record["classification_labels"]
    masks = record["synthetic_anomaly_mask"]
    assert sorted(labels.tolist()) == list(range(12))
    assert masks.shape == (12, 48)
    assert masks.dtype == torch.bool
    assert not masks[labels == 0].any()
    assert masks[labels != 0].any(dim=1).all()
    assert len(record["augmentation_metadata"]) == 12
    assert len(record["classification_class_names"]) == 12
    assert torch.equal(source, sample())
    assert torch.equal(altered[labels == 0], source[labels == 0])
    assert torch.equal(altered[~masks], source[~masks])


def test_explicit_generator_and_global_rng_isolation():
    source = sample()
    rng = torch.Generator().manual_seed(92)
    saved_state = rng.get_state()
    global_state = torch.random.get_rng_state()
    one, record = augment(source, SETTINGS, generator=rng)
    two, repeated = augment(
        source, SETTINGS, generator=torch.Generator().set_state(saved_state)
    )
    assert torch.equal(one, two)
    assert torch.equal(
        record["classification_labels"], repeated["classification_labels"]
    )
    assert torch.equal(global_state, torch.random.get_rng_state())
    assert not torch.equal(saved_state, rng.get_state())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fixed_seed_family_outputs_and_generator(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    source = (torch.arange(364, dtype=torch.float32).reshape(13, 7, 4) % 19 - 9) / 4
    source = source.to(device)
    original = source.clone()
    rng = torch.Generator().manual_seed(92)
    altered, record = augment(
        source, SETTINGS | {"class_rotation_offset": 4}, generator=rng
    )

    assert record["classification_labels"].tolist() == [
        3,
        10,
        4,
        0,
        9,
        1,
        6,
        5,
        2,
        4,
        11,
        7,
        8,
    ]
    assert record["class_rotation_offset"] == 5
    assert [
        (item["start_index"], item["end_index"], item["affected_channels"])
        for item in record["augmentation_metadata"]
    ] == [
        (4, 6, [1]),
        (0, 2, [2]),
        (3, 5, [1, 2]),
        (None, None, []),
        (5, 7, [2, 3]),
        (2, 5, [3]),
        (4, 7, [0, 3]),
        (3, 6, [0, 1]),
        (0, 2, [1, 3]),
        (2, 6, [0, 2]),
        (3, 5, [3]),
        (4, 7, [2]),
        (4, 7, [2, 3]),
    ]
    expected = torch.tensor(
        [
            -11.25,
            9.0,
            -8.960108,
            6.75,
            6.15,
            8.546746,
            -3.75,
            18.65,
            -1.25,
            3.010796,
            -1.15,
            -2.25,
            0.771447,
        ]
    )
    torch.testing.assert_close(altered.cpu().flatten(1).sum(dim=1), expected)
    assert torch.equal(source, original)
    mask_bytes = record["cell_mask"].cpu().numpy().tobytes()
    assert sha256(mask_bytes).hexdigest() == (
        "0410db28c3fb650b59fbffa8026392eb6b6d9ec00e5bc5650f9fddc6cbffec4d"
    )
    assert torch.equal(
        record["cell_mask"].any(dim=-1), record["synthetic_anomaly_mask"]
    )
    assert sha256(rng.get_state().numpy().tobytes()).hexdigest() == (
        "9e1ebadd01820ec25c098ad84a8f79770aa1d36da396c97ccd93d71e470a7685"
    )


def test_contextual_family_with_no_outside_segment():
    source = torch.tensor([[[2.0]]])
    altered, record = augment(
        source,
        SETTINGS | {"class_rotation_offset": 9},
        generator=torch.Generator().manual_seed(92),
    )
    torch.testing.assert_close(altered, torch.tensor([[[3.6]]]))
    assert record["classification_labels"].tolist() == [9]
    assert record["cell_mask"].all()
    assert source.item() == 2.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reduced_augmentation_preserves_supervision_and_rng(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    source = sample().to(device)
    default_rng = torch.Generator().manual_seed(92)
    reduced_rng = torch.Generator().manual_seed(92)
    expected, full = augment(source, SETTINGS, generator=default_rng)
    actual, reduced = augment(
        source, SETTINGS, generator=reduced_rng, include_metadata=False
    )

    assert "augmentation_metadata" in full
    assert "augmentation_metadata" not in reduced
    for key in ("classification_labels", "synthetic_anomaly_mask", "cell_mask"):
        assert torch.equal(full[key], reduced[key])
    assert reduced["class_rotation_offset"] == full["class_rotation_offset"]
    assert torch.equal(expected, actual)
    assert torch.equal(default_rng.get_state(), reduced_rng.get_state())
