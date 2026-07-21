"""Differentiable frequency-domain loss for rPPG signal estimation.

Penalises spectral-energy mismatch between predicted and ground-truth
BVP signals in the cardiac band (default 0.6 – 3.3 Hz ≈ 36 – 198 bpm).

Usage
-----
    from neural_methods.loss.FrequencyLoss import FrequencyDomainLoss
    freq_loss = FrequencyDomainLoss(fs=30)
    loss = freq_loss(pred_ppg, label_ppg)
"""

from __future__ import print_function, division

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyDomainLoss(nn.Module):
    """MSE on the magnitude spectrum within the cardiac band.

    Parameters
    ----------
    fs : int or float
        Sampling rate of the PPG signal (Hz).
    low_hz : float
        Lower bound of the cardiac band (Hz).  Default 0.6 Hz (36 bpm).
    high_hz : float
        Upper bound of the cardiac band (Hz).  Default 3.3 Hz (198 bpm).
    """

    def __init__(self, fs=30, low_hz=0.6, high_hz=3.3):
        super(FrequencyDomainLoss, self).__init__()
        self.fs = fs
        self.low_hz = low_hz
        self.high_hz = high_hz

    def forward(self, preds, labels):
        """
        Parameters
        ----------
        preds, labels : Tensor  [N, 1] or [N]
            Predicted / ground-truth BVP values (flattened temporal dim).

        Returns
        -------
        Scalar loss.
        """
        preds = preds.squeeze()
        labels = labels.squeeze()

        # Ensure 1-D
        if preds.dim() == 0:
            return torch.tensor(0.0, device=preds.device, requires_grad=True)

        n = preds.shape[0]
        # Use next power-of-2 for efficient FFT
        nfft = 1 << (n - 1).bit_length()

        # rfft → magnitude spectrum
        pred_fft = torch.fft.rfft(preds, n=nfft).abs()
        label_fft = torch.fft.rfft(labels, n=nfft).abs()

        # Frequency axis
        freqs = torch.fft.rfftfreq(nfft, d=1.0 / self.fs).to(preds.device)

        # Cardiac-band mask
        mask = (freqs >= self.low_hz) & (freqs <= self.high_hz)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=preds.device, requires_grad=True)

        # MSE on magnitude spectrum within the cardiac band
        loss = F.mse_loss(pred_fft[mask], label_fft[mask])
        return loss
