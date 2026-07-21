"""TS-CAN: Temporal Shift Convolutional Attention Network (Liu et al., NeurIPS 2020).

Two-stream 2D-CNN: a MOTION branch (on frame differences, with temporal shift) whose
features are gated by attention masks from a parallel APPEARANCE branch (on raw frames).
EfficientPhys later collapsed this to a single stream; here TS-CAN is a distinct 2D-TSM
backbone used to test whether the skin-tone generalization gap is a property of the
2D-temporal-shift family (vs PhysNet's 3D-CNN).

I/O is made EfficientPhys-compatible (single standardized input stream with one appended
frame; the motion/appearance split is computed internally) so it drops into the existing
trainers with only a model swap.
"""

import torch
import torch.nn as nn

from neural_methods.model.EfficientPhys import TSM, Attention_mask


class TSCAN(nn.Module):
    def __init__(self, in_channels=3, nb_filters1=32, nb_filters2=64, kernel_size=3,
                 dropout_rate1=0.25, dropout_rate2=0.5, pool_size=(2, 2), nb_dense=128,
                 frame_depth=20, img_size=72, use_tsm=True):
        super().__init__()
        self.in_channels = in_channels
        self.nb_filters1, self.nb_filters2 = nb_filters1, nb_filters2
        self.use_tsm = use_tsm   # False -> DeepPhys (TS-CAN without temporal shift)
        ks = kernel_size
        if use_tsm:
            self.TSM_1 = TSM(n_segment=frame_depth); self.TSM_2 = TSM(n_segment=frame_depth)
            self.TSM_3 = TSM(n_segment=frame_depth); self.TSM_4 = TSM(n_segment=frame_depth)
        else:
            self.TSM_1 = self.TSM_2 = self.TSM_3 = self.TSM_4 = nn.Identity()
        # Motion branch
        self.motion_conv1 = nn.Conv2d(in_channels, nb_filters1, ks, padding=(1, 1), bias=True)
        self.motion_conv2 = nn.Conv2d(nb_filters1, nb_filters1, ks, bias=True)
        self.motion_conv3 = nn.Conv2d(nb_filters1, nb_filters2, ks, padding=(1, 1), bias=True)
        self.motion_conv4 = nn.Conv2d(nb_filters2, nb_filters2, ks, bias=True)
        # Appearance branch (parallel)
        self.apperance_conv1 = nn.Conv2d(in_channels, nb_filters1, ks, padding=(1, 1), bias=True)
        self.apperance_conv2 = nn.Conv2d(nb_filters1, nb_filters1, ks, bias=True)
        self.apperance_conv3 = nn.Conv2d(nb_filters1, nb_filters2, ks, padding=(1, 1), bias=True)
        self.apperance_conv4 = nn.Conv2d(nb_filters2, nb_filters2, ks, bias=True)
        # Attention
        self.apperance_att_conv1 = nn.Conv2d(nb_filters1, 1, kernel_size=1, bias=True)
        self.attn_mask_1 = Attention_mask()
        self.apperance_att_conv2 = nn.Conv2d(nb_filters2, 1, kernel_size=1, bias=True)
        self.attn_mask_2 = Attention_mask()
        self.avg_pooling_1 = nn.AvgPool2d(pool_size); self.avg_pooling_2 = nn.AvgPool2d(pool_size)
        self.avg_pooling_3 = nn.AvgPool2d(pool_size); self.avg_pooling_4 = nn.AvgPool2d(pool_size)
        self.dropout_1 = nn.Dropout(dropout_rate1); self.dropout_2 = nn.Dropout(dropout_rate1)
        self.dropout_3 = nn.Dropout(dropout_rate1); self.dropout_4 = nn.Dropout(dropout_rate2)
        feat = {36: 3136, 72: 16384, 96: 30976}[img_size]
        self.final_dense_1 = nn.Linear(feat, nb_dense, bias=True)
        self.final_dense_2 = nn.Linear(nb_dense, 1, bias=True)
        self.motion_bn = nn.BatchNorm2d(in_channels)
        self.apperance_bn = nn.BatchNorm2d(in_channels)

    def forward(self, inputs, params=None):
        # inputs: (M, C, H, W) standardized, with one appended frame (trainer convention).
        motion = torch.diff(inputs, dim=0)      # (M-1, C, H, W)
        raw = inputs[:-1]                        # (M-1, C, H, W) aligned appearance
        motion = self.motion_bn(motion)
        raw = self.apperance_bn(raw)

        d1 = torch.tanh(self.motion_conv1(self.TSM_1(motion)))
        d2 = torch.tanh(self.motion_conv2(self.TSM_2(d1)))
        r1 = torch.tanh(self.apperance_conv1(raw))
        r2 = torch.tanh(self.apperance_conv2(r1))
        g1 = torch.sigmoid(self.apperance_att_conv1(r2))
        g1 = self.attn_mask_1(g1)
        gated1 = d2 * g1

        d3 = self.dropout_1(self.avg_pooling_1(gated1))
        r3 = self.dropout_2(self.avg_pooling_2(r2))

        d4 = torch.tanh(self.motion_conv3(self.TSM_3(d3)))
        d5 = torch.tanh(self.motion_conv4(self.TSM_4(d4)))
        r4 = torch.tanh(self.apperance_conv3(r3))
        r5 = torch.tanh(self.apperance_conv4(r4))
        g2 = torch.sigmoid(self.apperance_att_conv2(r5))
        g2 = self.attn_mask_2(g2)
        gated2 = d5 * g2

        d6 = self.dropout_3(self.avg_pooling_3(gated2))
        d7 = d6.reshape(d6.size(0), -1)
        d8 = torch.tanh(self.final_dense_1(d7))
        out = self.final_dense_2(self.dropout_4(d8))
        return out
