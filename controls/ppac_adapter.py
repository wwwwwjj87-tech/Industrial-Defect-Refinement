"""Load the author's PPAC model with narrowly scoped modern-PyTorch compatibility.

The checked-out author repositories are never modified. Both author execution
paths remain available. Legacy Im2Col backward is mapped to torch.nn.functional.fold.
This is a supervised binary task adaptation.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import sys
import types
from collections import defaultdict



os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PAC_ROOT = ROOT / "upstream_pacnet"
PPAC_ROOT = ROOT / "upstream_ppac"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _FoldBackend:
    library_state = None

    @staticmethod
    def Im2Col_updateGradInput(state, cols, grad_input, ih, iw, kh, kw,
                              dh, dw, ph, pw, sh, sw):
        result = F.fold(cols, (ih, iw), (kh, kw), (dh, dw), (ph, pw), (sh, sw))
        grad_input.resize_(result.shape).copy_(result)


def _load_module(name, path, replacements, extra_globals=None):
    source = path.read_text(encoding="utf-8")
    patched = source
    for before, after, count in replacements:
        assert patched.count(before) == count, (path, before, patched.count(before))
        patched = patched.replace(before, after)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update(extra_globals or {})
    sys.modules[name] = module
    exec(compile(patched, str(path), "exec"), module.__dict__)
    return module, "".join(difflib.unified_diff(
        source.splitlines(True), patched.splitlines(True),
        fromfile=str(path), tofile=str(path) + " [runtime compatibility]"))


def load_author_modules():
    if "_mt_ppac_author_networks" in sys.modules:
        return sys.modules["_mt_ppac_author_networks"]
    _, d1 = _load_module("pac", PAC_ROOT / "pac.py", [
        ("from torch._thnn import type2backend",
         "type2backend = _modern_type2backend  # Legacy Im2Col backward maps to F.fold.", 1),
        ("grad_diff.view(bs, ch * ctx.kernel_size[0] * ctx.kernel_size[1], -1)",
         "grad_diff.reshape(bs, ch * ctx.kernel_size[0] * ctx.kernel_size[1], -1)", 1),
    ], {"_modern_type2backend": defaultdict(lambda: _FoldBackend)})
    _, d2 = _load_module("probabilistic_pac", PPAC_ROOT / "src" / "probabilistic_pac.py", [
        ("torch.tensor([1e-20]).cuda()", "normalization_factor.new_tensor([1e-20])", 2),
    ])
    module, d3 = _load_module("_mt_ppac_author_networks",
                             PPAC_ROOT / "src" / "models_refine" / "refinement_networks.py", [])

    return module


class PPACBinaryAdapter(nn.Module):
    def __init__(self, native_impl=False):
        super().__init__()
        source = load_author_modules()
        self.author_net = source.PPacNet(
            kernel_size_preprocessing=5, kernel_size_joint=7,
            conv_specification=["p", "p"], shared_filters=True,
            depth_layers_prob=[2, 5, 5, 2],
            depth_layers_guidance=[3, 15, 15, 10],
            depth_layers_joint=[2, 2, 2],
            fixed_gaussian_weights=False, bias_zero_init=False)
        for layer in self.author_net.layers_joint:
            layer.native_impl = native_impl
        self._valid = None
        # Make a padded canvas equivalent to processing the original rectangle:
        # branch convolutions see zero outside the image at every layer, and
        # padded positions never contribute confidence to either PAC sum.
        for branch in (self.author_net.network_guidance, self.author_net.network_prob):
            for module in branch:
                if isinstance(module, nn.Conv2d):
                    module.register_forward_hook(self._mask_branch)
        for layer in self.author_net.layers_joint:
            layer.register_forward_pre_hook(self._mask_confidence)

    def _mask_branch(self, module, args, output):
        return output if self._valid is None else output * self._valid

    def _mask_confidence(self, module, args):
        if self._valid is None:
            return args
        features, confidence, guidance = args
        return features, confidence * self._valid, guidance

    def forward(self, images, coarse, valid=None):
        # The existing cache contains sigmoid probabilities, not raw logits.
        # Use the author's safe_log epsilon; both classes share the spatial
        # filtering operator, so common logit shifts cancel at final softmax.
        self._valid = None if valid is None else valid.unsqueeze(1).to(images.dtype)
        try:
            p = coarse.float()
            estimates = torch.cat([1.0 - p, p], dim=1).clamp_min(1e-20).log()
            probabilities = torch.softmax(estimates, dim=1).clamp_min(1e-20).log()
            if self._valid is not None:
                images = images * self._valid
                probabilities = probabilities * self._valid
            output = self.author_net(estimates, probabilities, images)
            return output if self._valid is None else output * self._valid
        finally:
            self._valid = None

    def predict_fg_prob(self, images, coarse, valid=None):
        return self.forward(images, coarse, valid).float().softmax(dim=1)[:, 1:2]

    def optimizer_groups(self):
        # Author Pascal branch-specific Adam learning rates.
        return [
            {"params": self.author_net.network_guidance.parameters(), "lr": 1e-4},
            {"params": self.author_net.network_prob.parameters(), "lr": 1e-4},
            {"params": self.author_net.layers_joint.parameters(), "lr": 1e-5},
        ]


