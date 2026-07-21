"""Multi-View EfficientPhys: a weight-shared encoder over the 3 privacy ROIs.

Instead of naively channel-stacking the 3 ROIs into a 9-channel input, we treat
each ROI (forehead, left cheek, right cheek) as an independent 3-channel view of
the SAME cardiac pulse and apply ONE shared EfficientPhys encoder to each. This
yields three per-ROI rPPG waveforms that are then fused. The per-ROI outputs are
exactly what the multi-view periodicity-consistency + harmonic losses operate on
(see neural_methods/loss/MultiViewLoss.py), and — because those losses are
label-free — the same signals drive test-time adaptation on unlabeled target data.

Weight sharing keeps the parameter count ~equal to the single-branch baseline and
makes cross-ROI agreement a meaningful constraint (one encoder must explain all
three views with the same pulse).
"""

import torch
import torch.nn as nn

from neural_methods.model.EfficientPhys import EfficientPhys


class MultiViewEfficientPhys(nn.Module):
    def __init__(self, frame_depth=10, img_size=72, roi_channels=3, n_roi=3,
                 dropout_rate1=0.25, dropout_rate2=0.5):
        super().__init__()
        self.n_roi = n_roi
        self.roi_channels = roi_channels
        # One shared single-ROI encoder applied to every view.
        self.encoder = EfficientPhys(
            in_channels=roi_channels, frame_depth=frame_depth, img_size=img_size,
            dropout_rate1=dropout_rate1, dropout_rate2=dropout_rate2, use_man=False)
        # Learnable fusion weights over ROIs (softmax); init equal -> mean fusion.
        self.fuse_logits = nn.Parameter(torch.zeros(n_roi))

    def forward(self, x, return_views=False):
        """x: (M, n_roi*roi_channels, H, W) stacked frames (as EfficientPhys expects,
        with the extra appended frame already added by the caller/trainer).

        Returns:
          fused: (L,) fused rPPG   (L = M-1 after the encoder's internal torch.diff)
          views: list of n_roi tensors (L,) per-ROI rPPG   (only if return_views)

        Default return_views=False returns ONLY the fused waveform, so the
        inherited EfficientPhys test/valid loops (which expect a single tensor)
        work unchanged; training passes return_views=True to get the per-ROI
        signals for the multi-view consistency loss.
        """
        rois = torch.split(x, self.roi_channels, dim=1)   # n_roi x (M, roi_channels, H, W)
        views = [self.encoder(r).squeeze(-1) for r in rois]  # each (L,)
        w = torch.softmax(self.fuse_logits, dim=0)
        fused = sum(wi * yi for wi, yi in zip(w, views))
        if return_views:
            return fused, views
        return fused
