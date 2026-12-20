import sys
from pathlib import Path
import torch
from torch import nn
from models import network, TinyUNetRefiner
from .ppac_adapter import PPACBinaryAdapter


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 22, 7, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(22, 22, 7, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(22, 2, 7, padding=3, bias=True),
        )

    def forward(self, images, coarse):
        return self.net(torch.cat([images, coarse], dim=1))

    def predict_fg_prob(self, images, coarse):
        return self(images, coarse).float().softmax(1)[:, 1:2]


class ConfigurableR1Head(nn.Module):
    def __init__(
        self,
        channels: int,
        dilations: list[int],
        use_gn: bool,
        gn_groups: int = 8,
        num_classes: int = 2,
    ):
        super().__init__()
        self.num_classes = num_classes
        layers: list[nn.Module] = []
        in_c = 4
        for d in dilations:
            layers.append(
                nn.Conv2d(in_c, channels, kernel_size=3, padding=d, dilation=d, bias=False)
            )
            if use_gn:
                layers.append(nn.GroupNorm(gn_groups, channels))
            layers.append(nn.ReLU(inplace=True))
            in_c = channels
        layers.append(nn.Conv2d(in_c, num_classes, kernel_size=1, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor, coarse_prob: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([images, coarse_prob], dim=1))

    def predict_fg_prob(self, images: torch.Tensor, coarse_prob: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.forward(images, coarse_prob).float(), dim=1)
        return probs[:, self.num_classes - 1 : self.num_classes]


def compute_pni_masked_loss(
    patch_pred: torch.Tensor,
    patch_gt: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """PNI Section 3.3 L2 + gradient loss (0.5*L2 + 0.25*L2_dx + 0.25*L2_dy), masked to valid=1."""
    v = valid.unsqueeze(1).float()  # (B, 1, H, W)
    diff2 = (patch_pred - patch_gt) ** 2
    denom = v.sum().clamp_min(1.0)
    l_patch = (diff2 * v).sum() / denom

    pred_dx = gradient_dx(patch_pred)
    gt_dx = gradient_dx(patch_gt)
    # Valid mask for horizontal difference (both u and u+1 valid; last col replicate-padded -> valid)
    v_dx = v.clone()
    v_dx[:, :, :, :-1] = v[:, :, :, :-1] * v[:, :, :, 1:]
    l_dx = (((pred_dx - gt_dx) ** 2) * v_dx).sum() / v_dx.sum().clamp_min(1.0)

    pred_dy = gradient_dy(patch_pred)
    gt_dy = gradient_dy(patch_gt)
    v_dy = v.clone()
    v_dy[:, :, :-1, :] = v[:, :, :-1, :] * v[:, :, 1:, :]
    l_dy = (((pred_dy - gt_dy) ** 2) * v_dy).sum() / v_dy.sum().clamp_min(1.0)

    loss = 0.5 * l_patch + 0.25 * l_dx + 0.25 * l_dy
    return loss, {
        "l_patch": float(l_patch.detach().item()),
        "l_dx": float(l_dx.detach().item()),
        "l_dy": float(l_dy.detach().item()),
    }


def build(name, seed, pni=None):
    torch.manual_seed(seed)
    if name in ("R1", "Unit"):
        return network(name, seed)
    if name == "Tiny":
        return TinyUNetRefiner()
    if name == "Plain":
        return SimpleCNN()
    if name.startswith("PPAC"):
        return PPACBinaryAdapter()
    if name == "PNI":
        global gradient_dx, gradient_dy
        if not pni or not (pni / "refinement/model.py").is_file():
            raise ValueError("Pass --pni-source pointing to PNI_anomaly_detection")
        sys.path[:0] = [str(pni.resolve()), str(pni.resolve() / "refinement")]
        from refinement.loss import gradient_dx, gradient_dy
        from refinement.model import Model_DenseNet161_Early_Fusion

        return Model_DenseNet161_Early_Fusion(decoder_scale=768)
    config = {
        "NoGN": (32, [1, 1, 2, 1], False),
        "Depth3": (32, [1, 2, 1], True),
        "Width16": (16, [1, 1, 2, 1], True),
    }
    return ConfigurableR1Head(*config[name])
