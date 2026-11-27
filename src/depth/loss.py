import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleInvariantLoss(nn.Module):
    """
    Scale-Invariant Logarithmic Loss (Eigen et al., NeurIPS 2014)
    Computes scale-invariant difference between predicted and ground truth depth:
    L(d, d*) = 1/n sum(d_i^2) - lambda / n^2 (sum d_i)^2
    where d_i = log(y_i) - log(y_i*)
    """
    def __init__(self, lambd: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.lambd = lambd
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        pred = torch.clamp(pred, min=self.eps)
        target = torch.clamp(target, min=self.eps)

        log_diff = torch.log(pred) - torch.log(target)
        if mask is not None:
            log_diff = log_diff[mask]

        n = log_diff.numel()
        if n == 0:
            return torch.tensor(0.0, device=pred.device)

        loss = torch.mean(log_diff ** 2) - self.lambd * (torch.mean(log_diff) ** 2)
        return loss


class DepthGradientLoss(nn.Module):
    """
    Gradient Difference Loss to penalize blurry depth boundaries and enforce sharp edges.
    Computes L1 difference between spatial gradients of predicted and target depth.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Spatial gradients along height and width
        pred_dy = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        pred_dx = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])

        target_dy = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        target_dx = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])

        loss_y = torch.mean(torch.abs(pred_dy - target_dy))
        loss_x = torch.mean(torch.abs(pred_dx - target_dx))
        return loss_y + loss_x


class DepthLoss(nn.Module):
    """
    Combined loss for Monocular Depth Estimation:
    Total Loss = w_l1 * L1 + w_silog * ScaleInvariantLoss + w_grad * GradientLoss
    """
    def __init__(self, w_l1: float = 1.0, w_silog: float = 0.5, w_grad: float = 0.5):
        super().__init__()
        self.w_l1 = w_l1
        self.w_silog = w_silog
        self.w_grad = w_grad
        self.silog = ScaleInvariantLoss()
        self.grad_loss = DepthGradientLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = F.l1_loss(pred, target)
        silog = self.silog(pred, target)
        grad = self.grad_loss(pred, target)
        return self.w_l1 * l1 + self.w_silog * silog + self.w_grad * grad


def compute_depth_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Standard depth estimation evaluation metrics:
    - AbsRel: Absolute Relative Error (mean |y - y*| / y*)
    - RMSE: Root Mean Squared Error
    - delta1: % of pixels where max(y/y*, y*/y) < 1.25
    - delta2: % of pixels where max(y/y*, y*/y) < 1.25^2
    - delta3: % of pixels where max(y/y*, y*/y) < 1.25^3
    """
    with torch.no_grad():
        pred = torch.clamp(pred, min=1e-3)
        target = torch.clamp(target, min=1e-3)

        abs_rel = torch.mean(torch.abs(pred - target) / target).item()
        rmse = torch.sqrt(torch.mean((pred - target) ** 2)).item()

        ratio = torch.max(pred / target, target / pred)
        delta1 = torch.mean((ratio < 1.25).float()).item()
        delta2 = torch.mean((ratio < 1.25**2).float()).item()
        delta3 = torch.mean((ratio < 1.25**3).float()).item()

    return {
        "abs_rel": abs_rel,
        "rmse": rmse,
        "delta1": delta1,
        "delta2": delta2,
        "delta3": delta3,
    }
