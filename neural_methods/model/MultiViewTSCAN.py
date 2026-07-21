"""Multi-View TS-CAN: the multi-view periodicity-consistency framework with a
shared TS-CAN backbone (mirrors MultiViewEfficientPhys). Used to test the framework
on a second 2D-temporal-shift architecture.
"""

import torch
import torch.nn as nn

from neural_methods.model.TS_CAN import TSCAN


class MultiViewTSCAN(nn.Module):
    def __init__(self, frame_depth=10, img_size=72, roi_channels=3, n_roi=3,
                 dropout_rate1=0.25, dropout_rate2=0.5, use_tsm=True):
        super().__init__()
        self.n_roi = n_roi
        self.roi_channels = roi_channels
        self.encoder = TSCAN(in_channels=roi_channels, frame_depth=frame_depth,
                             img_size=img_size, dropout_rate1=dropout_rate1,
                             dropout_rate2=dropout_rate2, use_tsm=use_tsm)
        self.fuse_logits = nn.Parameter(torch.zeros(n_roi))

    def forward(self, x, return_views=False):
        rois = torch.split(x, self.roi_channels, dim=1)   # n_roi x (M, roi_ch, H, W)
        views = [self.encoder(r).squeeze(-1) for r in rois]  # each (L,)
        w = torch.softmax(self.fuse_logits, dim=0)
        fused = sum(wi * yi for wi, yi in zip(w, views))
        if return_views:
            return fused, views
        return fused
