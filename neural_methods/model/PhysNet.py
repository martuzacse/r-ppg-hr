"""PhysNet: 3D-CNN encoder-decoder rPPG backbone.

Yu et al., "Remote Photoplethysmograph Signal Measurement from Facial Videos
Using Spatio-Temporal Networks", BMVC 2019. Standard rPPG-toolbox implementation.

Used here as an architecturally-distinct second backbone (vs the 2D-CNN + temporal-
shift EfficientPhys) to demonstrate that the Multi-View periodicity-consistency
framework is backbone-agnostic. Maps a clip (N, C, T, H, W) -> rPPG waveform (N, T).
"""

import torch
import torch.nn as nn


class PhysNet(nn.Module):
    def __init__(self, frames=128, in_channels=3):
        super().__init__()
        self.frames = frames
        self.ConvBlock1 = nn.Sequential(
            nn.Conv3d(in_channels, 16, [1, 5, 5], stride=1, padding=[0, 2, 2]),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True))
        self.ConvBlock2 = nn.Sequential(
            nn.Conv3d(16, 32, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True))
        self.ConvBlock3 = nn.Sequential(
            nn.Conv3d(32, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock4 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock5 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock6 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock7 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock8 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))
        self.ConvBlock9 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True))

        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(64, 64, [4, 1, 1], stride=[2, 1, 1], padding=[1, 0, 0]),
            nn.BatchNorm3d(64), nn.ELU(inplace=True))
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose3d(64, 64, [4, 1, 1], stride=[2, 1, 1], padding=[1, 0, 0]),
            nn.BatchNorm3d(64), nn.ELU(inplace=True))

        self.ConvBlock10 = nn.Conv3d(64, 1, [1, 1, 1], stride=1, padding=0)

        self.MaxpoolSpa = nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2))
        self.MaxpoolSpaTem = nn.MaxPool3d((2, 2, 2), stride=2)
        # spatial global pooling, keep temporal
        self.poolspa = nn.AdaptiveAvgPool3d((frames, 1, 1))

    def forward(self, x):
        # x: (N, C, T, H, W)
        x = self.ConvBlock1(x)               # (N,16,T,H,W)
        x = self.MaxpoolSpa(x)               # spatial /2
        x = self.ConvBlock2(x)
        x = self.ConvBlock3(x)
        x = self.MaxpoolSpaTem(x)            # spatio-temporal /2
        x = self.ConvBlock4(x)
        x = self.ConvBlock5(x)
        x = self.MaxpoolSpaTem(x)            # /2
        x = self.ConvBlock6(x)
        x = self.ConvBlock7(x)
        x = self.MaxpoolSpa(x)               # spatial /2
        x = self.ConvBlock8(x)
        x = self.ConvBlock9(x)
        x = self.upsample(x)                 # temporal x2
        x = self.upsample2(x)                # temporal x2
        x = self.poolspa(x)                  # (N,64,T,1,1)
        x = self.ConvBlock10(x)              # (N,1,T,1,1)
        rPPG = x.view(x.shape[0], -1)        # (N, T)
        return rPPG
