"""Stage-2 PPG refiner: 1D conditional U-Net + optional PatchGAN discriminator."""

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, padding=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock1D(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock1D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            diff = skip.shape[-1] - x.shape[-1]
            x = nn.functional.pad(x, (0, diff))
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class PPGRefiner1D(nn.Module):
    """1D U-Net: noisy rPPG -> reconstructed PPG (same length as input)."""

    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock1D(in_channels, c)
        self.enc2 = ConvBlock1D(c, c * 2, stride=2, padding=2)
        self.enc3 = ConvBlock1D(c * 2, c * 4, stride=2, padding=2)
        self.enc4 = ConvBlock1D(c * 4, c * 8, stride=2, padding=2)
        self.bottleneck = ConvBlock1D(c * 8, c * 16, stride=2, padding=2)
        self.dec4 = UpBlock1D(c * 16, c * 8, c * 8)
        self.dec3 = UpBlock1D(c * 8, c * 4, c * 4)
        self.dec2 = UpBlock1D(c * 4, c * 2, c * 2)
        self.dec1 = UpBlock1D(c * 2, c, c)
        self.out = nn.Conv1d(c, in_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.out(d1)


class PPGDiscriminator1D(nn.Module):
    """PatchGAN-style 1D discriminator on (input, target) pairs."""

    def __init__(self, in_channels=2, base_channels=32):
        super().__init__()
        c = base_channels
        self.model = nn.Sequential(
            nn.Conv1d(in_channels, c, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c, c * 2, 4, stride=2, padding=1),
            nn.BatchNorm1d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c * 2, c * 4, 4, stride=2, padding=1),
            nn.BatchNorm1d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c * 4, 1, 4, padding=1),
        )

    def forward(self, x_in, x_target):
        x = torch.cat([x_in, x_target], dim=1)
        return self.model(x)
