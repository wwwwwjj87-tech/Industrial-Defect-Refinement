import torch
from torch import nn
from torch.nn import functional as F


class DoubleConvGN(nn.Module):
    """Two 3x3 Conv2d(bias=False) + GroupNorm(4 groups) + ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int, gn_groups: int = 4):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_groups, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_groups, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNetRefiner(nn.Module):
    """2-level encoder-decoder Tiny U-Net for full-resolution mask refinement.

    Input: 4 channels = [R, G, B, p_coarse]
    Channels: 4 -> 8 -> 16 -> 32 (bottleneck) -> 16 -> 8 -> 2 logits
    Parameters: 30,002 (+3.02% vs R1's 29,122).
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 2, gn_groups: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.enc1 = DoubleConvGN(in_channels, 8, gn_groups=gn_groups)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = DoubleConvGN(8, 16, gn_groups=gn_groups)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConvGN(16, 32, gn_groups=gn_groups)
        self.dec2 = DoubleConvGN(32 + 16, 16, gn_groups=gn_groups)
        self.dec1 = DoubleConvGN(16 + 8, 8, gn_groups=gn_groups)
        self.out_conv = nn.Conv2d(8, num_classes, kernel_size=1, bias=True)

    def forward(self, images: torch.Tensor, coarse_prob: torch.Tensor) -> torch.Tensor:
        x = torch.cat([images, coarse_prob], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.out_conv(d1)

    def predict_fg_prob(self, images: torch.Tensor, coarse_prob: torch.Tensor) -> torch.Tensor:
        logits = self.forward(images, coarse_prob)
        probs = torch.softmax(logits.float(), dim=1)
        return probs[:, self.num_classes - 1 : self.num_classes]
