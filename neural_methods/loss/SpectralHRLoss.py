"""Differentiable soft-argmax heart-rate loss for rPPG.

Plain magnitude-spectrum MSE (``FrequencyDomainLoss``) does not force the
spectral *peak* to sit at the true heart rate, so a model can happily place its
energy at the sub-harmonic (HR / 2) — the documented high-HR failure mode of
this pipeline. This loss estimates HR by a differentiable soft-argmax over the
cardiac-band power spectrum of both prediction and label and penalises their
difference, directly discouraging sub-harmonic lock-in.
"""

from __future__ import print_function, division

import torch
import torch.nn as nn


class SpectralHRLoss(nn.Module):
    """Soft-argmax HR (in Hz) MSE between predicted and ground-truth BVP.

    Parameters
    ----------
    fs : float          Sampling rate (Hz).
    low_hz, high_hz : float   Cardiac band bounds (default 0.6-3.3 Hz).
    temperature : float  Softmax sharpness over the band; higher -> closer to a
                         hard argmax but less smooth gradient.
    """

    def __init__(self, fs=30, low_hz=0.6, high_hz=3.3, temperature=1.0):
        super().__init__()
        self.fs = float(fs)
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.temperature = temperature

    def _soft_hr(self, sig, nfft, freqs, band):
        # sig: [N, T] -> soft-argmax HR in Hz, one per row.
        sig = sig - sig.mean(dim=1, keepdim=True)
        psd = torch.fft.rfft(sig, n=nfft, dim=1).abs() ** 2
        psd = psd[:, band]
        weights = torch.softmax(self.temperature * psd, dim=1)
        return (weights * freqs[band].unsqueeze(0)).sum(dim=1)

    def forward(self, preds, labels, batch_n, batch_d):
        """preds/labels: flattened [batch_n * batch_d, 1] BVP; reshaped per clip."""
        preds = preds.reshape(batch_n, batch_d)
        labels = labels.reshape(batch_n, batch_d)
        if batch_d < 8:
            return preds.new_zeros(())

        nfft = 1 << (batch_d - 1).bit_length()
        freqs = torch.fft.rfftfreq(nfft, d=1.0 / self.fs).to(preds.device)
        band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        if band.sum() == 0:
            return preds.new_zeros(())

        hr_pred = self._soft_hr(preds, nfft, freqs, band)
        hr_true = self._soft_hr(labels, nfft, freqs, band)
        return torch.mean((hr_pred - hr_true) ** 2)
