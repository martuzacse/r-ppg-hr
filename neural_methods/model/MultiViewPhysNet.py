"""Multi-View PhysNet: the same periodicity-consistency framework as
MultiViewEfficientPhys, but with a PhysNet (3D-CNN) shared encoder.

Demonstrates the framework is backbone-agnostic. One weight-shared PhysNet is
applied to each ROI (3ch) -> three per-ROI rPPG waveforms -> learnable fusion.
The per-ROI waveforms feed the multi-view consistency + harmonic losses
(neural_methods/loss/MultiViewLoss.py) identically to the EfficientPhys variant.
"""

import torch
import torch.nn as nn

from neural_methods.model.PhysNet import PhysNet


class MultiViewPhysNet(nn.Module):
    def __init__(self, frames=180, roi_channels=3, n_roi=3):
        super().__init__()
        self.n_roi = n_roi
        self.roi_channels = roi_channels
        self.encoder = PhysNet(frames=frames, in_channels=roi_channels)  # shared
        self.fuse_logits = nn.Parameter(torch.zeros(n_roi))

    def forward(self, x, return_views=False):
        """x: (N, n_roi*roi_channels, T, H, W). Returns fused (N,T) (+ per-ROI list)."""
        rois = torch.split(x, self.roi_channels, dim=1)   # n_roi x (N, roi_ch, T, H, W)
        views = [self.encoder(r) for r in rois]           # each (N, T)
        w = torch.softmax(self.fuse_logits, dim=0)
        fused = sum(wi * yi for wi, yi in zip(w, views))
        if return_views:
            return fused, views
        return fused
