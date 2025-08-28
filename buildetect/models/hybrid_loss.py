import torch
import torch.nn as nn


class HybridFirstEventLoss(nn.Module):
    def __init__(self, item_loss: nn.Module, reg_loss: nn.Module, lam: float = 1.0, normalize: bool = True):
        super().__init__()
        self.item_loss = item_loss
        self.reg_loss = reg_loss
        self.lam = lam
        self.normalize = normalize

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, T] raw scores
        targets: [B, T] float labels (possibly soft)
        lengths: [B] valid lengths (int)
        """
        B, T = logits.shape
        device = logits.device

        # --- Mask out padding ---
        mask = torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T]
        logits_masked = logits[mask]
        targets_masked = targets[mask]

        # --- Per-item loss (already handles reduction) ---
        item_loss = self.item_loss(logits_masked, targets_masked)

        # --- First-event regression loss ---
        probs = torch.sigmoid(logits) * mask.float()  # zero out padded positions

        # normalize probs over time (distribution over first event index)
        pred_dist = probs / (probs.sum(dim=1, keepdim=True) + 1e-8)
        true_dist = targets / (targets.sum(dim=1, keepdim=True) + 1e-8)

        # expected index
        idxs = torch.arange(T, device=device).float().unsqueeze(0)  # [1, T]
        t_pred = (pred_dist * idxs).sum(dim=1)
        t_true = (true_dist * idxs).sum(dim=1)

        if self.normalize:
            t_pred = t_pred / (lengths - 1).clamp(min=1)
            t_true = t_true / (lengths - 1).clamp(min=1)

        reg_loss = self.reg_loss(t_pred, t_true)

        return item_loss + self.lam * reg_loss
