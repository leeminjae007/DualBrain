import torch
from torch.nn import functional as F


def reconstruction_loss(prediction, target, target_valid, beta):
    pointwise = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
    sample_mask = target_valid.flatten(1).unsqueeze(-1)
    denominator = (sample_mask.sum() * prediction.shape[-1]).clamp_min(1)
    return (pointwise * sample_mask).sum() / denominator


def downstream_loss(task, logits, labels, config):
    labels = labels.reshape(-1)
    if task == "binary":
        losses = F.binary_cross_entropy_with_logits(
            logits.reshape(-1), labels.to(logits.dtype), reduction="none")
        counts = torch.as_tensor(config["class_counts"], dtype=torch.float64, device=logits.device)
        weights = counts.reciprocal()
        weights = (weights / weights.mean()).to(torch.float32).to(logits.dtype)
        return (losses * weights[labels.long()]).mean()
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.long(),
                             reduction="none", label_smoothing=config["label_smoothing"])
    return losses.mean()
