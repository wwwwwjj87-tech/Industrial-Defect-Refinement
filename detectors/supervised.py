from __future__ import annotations
import sys
from pathlib import Path
from statistics import mean
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset, DataLoader

from common.loss import focal_loss
from model.supersimplenet import SuperSimpleNet
from preprocessing import binary_mask, Sample, letterbox_pair

SEED = 43
CANVAS_WH = (256, 640)
FEATURE_HW = (160, 64)
ALLOW_UPSCALE = False
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DILATE_K = 7
DT_MAX_VAL = 3.0
DT_P = 2.0
FPR_BUDGET = 7
GRID_THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


def compute_distance_transform(
    mask_bin: np.ndarray, max_val: float = DT_MAX_VAL, p: float = DT_P
) -> np.ndarray:
    """Exact replica of upstream SSNDataset.distance_transform."""
    h, w = mask_bin.shape[:2]
    dst_trf = np.zeros((h, w), dtype=np.float64)
    num_labels, labels = cv2.connectedComponents(
        (mask_bin * 255.0).astype(np.uint8), connectivity=8
    )
    for idx in range(1, num_labels):
        mask_roi = np.zeros((h, w), dtype=np.float64)
        mask_roi[labels == idx] = 255.0
        dst_trf_roi = distance_transform_edt(mask_roi)
        if dst_trf_roi.max() > 0:
            dst_trf_roi = dst_trf_roi / dst_trf_roi.max()
            dst_trf_roi = (dst_trf_roi**p) * max_val
        dst_trf += dst_trf_roi
    dst_trf[mask_bin == 0] = 1.0
    return dst_trf.astype(np.float32)


def _apply_flip(arr: np.ndarray, flip_id: int) -> np.ndarray:
    if flip_id == 0:
        return arr
    if flip_id == 1:
        return np.ascontiguousarray(np.flipud(arr))
    if flip_id == 2:
        return np.ascontiguousarray(np.fliplr(arr))
    if flip_id == 3:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    raise ValueError(f"Invalid flip_id: {flip_id}")


class MTSuperSimpleTrainDataset(Dataset):
    """Supervised SuperSimpleNet dataset with flips=True, dilate=7, dt=(3,2), and letterbox."""

    def __init__(self, samples: list[Sample], seed: int = SEED):
        self.samples = list(samples)
        self.pos_indices = [i for i, s in enumerate(self.samples) if s.is_positive]
        self.neg_indices = [i for i, s in enumerate(self.samples) if not s.is_positive]
        self.num_pos = len(self.pos_indices)
        self.num_neg = len(self.neg_indices)
        self.flips_per_sample = 4
        self.epoch_items: list[tuple[int, int]] = []
        self.rng = np.random.default_rng(seed)
        self.neg_freq = np.ones(self.num_neg, dtype=np.float64)
        self.on_epoch_start(1)

    def _generate_neg_permutation(self, n_needed: int) -> list[tuple[int, int]]:
        """Inverse-frequency sampling over negative samples + random flip_id."""
        probs = 1.0 / self.neg_freq
        probs = probs / probs.sum()
        chosen_pos = self.rng.choice(
            self.num_neg, size=n_needed, replace=(n_needed > self.num_neg), p=probs
        )
        for p_idx in chosen_pos:
            self.neg_freq[p_idx] += 1.0
        flips = self.rng.integers(0, 4, size=n_needed)
        return [(self.neg_indices[int(p_idx)], int(fl)) for p_idx, fl in zip(chosen_pos, flips)]

    def on_epoch_start(self, epoch: int) -> None:
        pos_items = [(idx, fl) for idx in self.pos_indices for fl in range(self.flips_per_sample)]
        neg_items = self._generate_neg_permutation(len(pos_items))
        combined = pos_items + neg_items
        perm = self.rng.permutation(len(combined))
        self.epoch_items = [combined[int(i)] for i in perm]

    def __len__(self) -> int:
        return len(self.epoch_items)

    def __getitem__(self, index: int) -> dict:
        sample_idx, flip_id = self.epoch_items[index]
        s = self.samples[sample_idx]
        with Image.open(s.image_path) as f:
            img_np = np.asarray(f.convert("RGB"), dtype=np.uint8)
        with Image.open(s.mask_path) as f:
            raw_mask = (np.asarray(binary_mask(f)) > 0).astype(np.uint8)

        if raw_mask.any():
            kernel = np.ones((DILATE_K, DILATE_K), dtype=np.uint8)
            train_mask = cv2.dilate(raw_mask, kernel, iterations=1)
        else:
            train_mask = raw_mask

        img_np = _apply_flip(img_np, flip_id)
        train_mask = _apply_flip(train_mask, flip_id)

        img_pil = Image.fromarray(img_np)
        msk_pil = Image.fromarray((train_mask * 255).astype(np.uint8))
        img_rs, msk_rs, x, y, w, h, oh, ow = letterbox_pair(
            img_pil, msk_pil, CANVAS_WH, allow_upscale=ALLOW_UPSCALE
        )

        tw, th = CANVAS_WH
        img_canvas = np.zeros((th, tw, 3), dtype=np.float32)
        img_arr = np.asarray(img_rs, dtype=np.float32) / 255.0
        img_norm = (img_arr - IMAGENET_MEAN) / IMAGENET_STD
        img_canvas[y : y + h, x : x + w] = img_norm

        msk_canvas = np.zeros((th, tw), dtype=np.float32)
        msk_canvas[y : y + h, x : x + w] = (np.asarray(msk_rs) > 0).astype(np.float32)

        valid = np.zeros((th, tw), dtype=np.float32)
        valid[y : y + h, x : x + w] = 1.0

        loss_mask = compute_distance_transform(msk_canvas, max_val=DT_MAX_VAL, p=DT_P)
        loss_mask = loss_mask * valid

        return {
            "image": torch.from_numpy(img_canvas.transpose(2, 0, 1)),  # (3, H, W)
            "mask": torch.from_numpy(msk_canvas),  # (H, W)
            "loss_mask": torch.from_numpy(loss_mask),  # (H, W)
            "valid": torch.from_numpy(valid),  # (H, W)
            "label": torch.tensor(1.0 if s.is_positive else 0.0, dtype=torch.float32),
            "name": s.name,
        }


def compute_ssn_loss(model: SuperSimpleNet, batch: dict, device: torch.device, amp: bool):
    images = batch["image"].to(device, non_blocking=True)
    raw_mask = batch["mask"].to(device, non_blocking=True)
    loss_mask = batch["loss_mask"].to(device, non_blocking=True)
    valid = batch["valid"].to(device, non_blocking=True)
    label = batch["label"].to(device, non_blocking=True)

    # Downsample mask, loss_mask, and valid to feature map size (fh, fw)
    mask_down = F.interpolate(
        raw_mask.unsqueeze(1), size=(model.fh, model.fw), mode="bilinear", align_corners=True
    )
    mask_down = (mask_down >= 0.5).float()

    valid_feat = F.interpolate(valid.unsqueeze(1), size=(model.fh, model.fw), mode="nearest")
    valid_feat = (valid_feat > 0.5).float()
    mask_down = mask_down * valid_feat

    loss_mask_down = F.interpolate(
        loss_mask.unsqueeze(1), size=(model.fh, model.fw), mode="bilinear", align_corners=True
    )

    model.anomaly_generator.valid_region = valid_feat
    with torch.amp.autocast("cuda", enabled=amp):
        anomaly_map, score, mask_out, label_out = model.forward(images, mask_down, label)

    # Compute losses in float32 outside autocast for numerical stability
    with torch.amp.autocast("cuda", enabled=False):
        anomaly_map_f = anomaly_map.float()
        score_f = score.float()
        mask_out_f = mask_out.float()
        label_out_f = label_out.float()

        valid_both = torch.cat([valid_feat, valid_feat], dim=0)
        valid_bool = valid_both > 0.5
        mask_out_f = mask_out_f * valid_both

        loss_mask_both = torch.cat([loss_mask_down, loss_mask_down], dim=0)

        seg_focal = focal_loss(torch.sigmoid(anomaly_map_f), mask_out_f, reduction=None)
        seg_focal = seg_focal * loss_mask_both

        th = 0.5
        normal_sel = (mask_out_f == 0) & valid_bool
        ano_sel = (mask_out_f == 1) & valid_bool

        normal_scores = anomaly_map_f[normal_sel]
        ano_scores = anomaly_map_f[ano_sel]
        seg_l1_norm = torch.clip(normal_scores + th, min=0.0) * loss_mask_both[normal_sel]
        seg_l1_ano = torch.clip(-ano_scores + th, min=0.0) * loss_mask_both[ano_sel]

        good_loss = (
            seg_l1_norm.mean() if seg_l1_norm.numel() > 0 else anomaly_map_f.new_tensor(0.0)
        )
        bad_loss = seg_l1_ano.mean() if seg_l1_ano.numel() > 0 else anomaly_map_f.new_tensor(0.0)
        focal_val = (
            seg_focal[valid_bool].mean() if valid_bool.any() else anomaly_map_f.new_tensor(0.0)
        )

        seg_loss = good_loss + bad_loss + focal_val
        cls_loss = focal_loss(torch.sigmoid(score_f), label_out_f)
        total_loss = seg_loss + cls_loss

    return total_loss, {
        "seg_loss": float(seg_loss.detach().item()),
        "cls_loss": float(cls_loss.detach().item()),
        "focal_val": float(focal_val.detach().item()),
        "good_loss": float(good_loss.detach().item()),
        "bad_loss": float(bad_loss.detach().item()),
    }


def attach_valid_generator(model):
    from model.supersimplenet import AnomalyGenerator

    class ValidAnomalyGenerator(AnomalyGenerator):
        def generate_perlin(self, batches):
            values = super().generate_perlin(batches)
            valid = getattr(self, "valid_region", None)
            if valid is None or batches != 2 * valid.shape[0]:
                raise RuntimeError(
                    "Synthetic anomaly generation requires the current batch valid region."
                )
            both = torch.cat((valid, valid), dim=0).detach().to(values.device, dtype=values.dtype)
            if both.shape != values.shape:
                raise ValueError("Valid-region geometry differs from synthesis geometry.")
            return values * both

    # Changing the Python class adds no parameters and preserves all upstream
    # random draws. It clips only the sampled Perlin mask before labels/noise.
    model.anomaly_generator.__class__ = ValidAnomalyGenerator
    return model


CFG = {
    "backbone": "wide_resnet50_2",
    "weights": "IMAGENET1K_V1",
    "layers": ["layer2", "layer3"],
    "patch_size": 3,
    "adapt_cls_feat": False,
    "stop_grad": False,
    "noise": True,
    "perlin": True,
    "noise_std": 0.015,
    "perlin_thr": 0.6,
    "no_anomaly": "empty",
    "bad": True,
    "overlap": False,
    "seg_lr": 0.0002,
    "dec_lr": 0.0002,
    "adapt_lr": 0.0001,
    "epochs": 300,
    "gamma": 0.4,
    "clip_grad": True,
    "eval_step_size": 4,
    "dilate": 7,
    "dt": [3, 2],
    "flips": True,
}
