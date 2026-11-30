"""Calculate MUSTARD training losses for the selected offline variant."""

import torch
from torch.nn import functional as F

from ...method_runtime import corrected_cross_entropy


def _balanced_score_loss(errors, mask):
    normal, anomalous = errors[~mask], errors[mask]
    if not len(normal) or not len(anomalous):
        return None
    center = normal.mean().detach()
    scale = normal.std(unbiased=False).detach().clamp_min(1e-6)
    return (
        F.softplus((normal - center) / scale).mean()
        + F.softplus((center - anomalous) / scale).mean()
    ) / 2


def _contrastive(clean, augmented, normal, temperature):
    anchor = F.normalize(clean[normal], dim=-1)
    positive = F.normalize(augmented[normal], dim=-1)
    if not len(anchor):
        return clean.new_zeros(())
    labels = torch.arange(len(anchor), device=anchor.device)
    return F.cross_entropy(anchor @ positive.T / temperature, labels)


def compute_loss(
    outputs: dict, targets: dict, settings: dict
) -> dict[str, torch.Tensor]:
    """Return the loss and each term that is defined for this batch."""
    mask = targets["synthetic_anomaly_mask"].bool()
    errors = (outputs["reconstruction"] - targets["x"]).square().mean(dim=-1)
    clean_count = (~mask).sum()
    clean_mean = errors.masked_fill(mask, 0).sum() / clean_count.clamp_min(1)
    reconstruction = torch.where(clean_count > 0, clean_mean, errors.mean())
    classification = corrected_cross_entropy(
        outputs["logits"],
        targets["classification_labels"],
        settings["label_correction"],
    )
    terms = {
        "reconstruction": reconstruction,
        "classification": classification,
        "classification_branch": classification,
    }
    weights = settings["loss_weights"]
    variant, stage = settings["variant"], settings["stage"]
    if variant == "O1" and stage == "stage_a":
        point_score = _balanced_score_loss(errors, mask)
        if point_score is not None:
            terms["point_score"] = point_score
            terms["classification_branch"] = (classification + point_score) / 2
    total = (
        weights["reconstruction"] * reconstruction
        + weights["classification"] * terms["classification_branch"]
    )
    if variant == "O2" and stage == "stage_a":
        terms["contrastive"] = _contrastive(
            outputs["clean_features"],
            outputs["query"],
            ~mask,
            settings["contrastive_temperature"],
        )
        total = total + weights["contrastive"] * terms["contrastive"]
    terms["total"] = total
    return terms
