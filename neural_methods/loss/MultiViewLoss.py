"""Multi-View Periodicity-Consistency + Harmonic-Structure losses for rPPG.

Motivation (measured on BG, see scripts/diagnose_multiview_bg.py):
  The 3 privacy ROIs (forehead, L/R cheek) are independent observations of the
  SAME cardiac pulse. Out-of-domain (dark-skin/iPhone) HR failures decompose into
    (A) ROIs DISAGREE on frequency  -> 83% of failures
    (B) ROIs AGREE but on a harmonic -> 17% (all ~2/3 f)
  These losses are LABEL-FREE (only need the model's per-ROI outputs), so the same
  objective trains the model AND adapts it at test time on unlabeled target data.

All losses operate on per-ROI predicted rPPG waveforms of shape (B, T).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _band_psd(x, fs=30.0, low=0.6, high=3.3, n_fft=None):
    """Differentiable one-sided power spectrum restricted to [low, high] Hz.

    x: (B, T) real waveform (zero-mean recommended). Returns:
      psd:   (B, K) power in the band (non-negative)
      freqs: (K,) bin-center frequencies in Hz
    """
    B, T = x.shape
    if n_fft is None:
        n_fft = max(256, 1 << (int(T - 1).bit_length()))  # >= next pow2 of T
    x = x - x.mean(dim=1, keepdim=True)
    win = torch.hann_window(T, device=x.device, dtype=x.dtype)
    spec = torch.fft.rfft(x * win, n=n_fft, dim=1)
    psd = spec.real ** 2 + spec.imag ** 2                 # (B, n_fft//2+1)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / fs).to(x.device)
    mask = (freqs >= low) & (freqs <= high)
    return psd[:, mask], freqs[mask]


def _norm_psd(psd, eps=1e-8):
    """Normalize each PSD row to a probability distribution over frequency."""
    return psd / (psd.sum(dim=1, keepdim=True) + eps)


def frequency_consistency_loss(roi_waves, fs=30.0):
    """Penalize disagreement between the ROIs' spectral distributions (method A).

    roi_waves: list of R tensors (B, T). Symmetric-KL between every pair of
    normalized band-PSDs, averaged. Zero iff all ROIs share the same spectrum.
    """
    psds = [_norm_psd(_band_psd(w, fs=fs)[0]) for w in roi_waves]
    eps = 1e-8
    loss, n = 0.0, 0
    for i in range(len(psds)):
        for j in range(i + 1, len(psds)):
            p, q = psds[i] + eps, psds[j] + eps
            skl = (p * (p / q).log()).sum(1) + (q * (q / p).log()).sum(1)
            loss = loss + skl.mean()
            n += 1
    return loss / max(n, 1)


def phase_consistency_loss(roi_waves, fs=30.0, max_lag_s=0.15):
    """Encourage ROI waveforms to be phase-locked up to a small transit delay.

    Uses max normalized cross-correlation within +/- max_lag; loss = 1 - mean(max xcorr).
    """
    max_lag = max(1, int(max_lag_s * fs))
    def znorm(w):
        w = w - w.mean(dim=1, keepdim=True)
        return w / (w.std(dim=1, keepdim=True) + 1e-8)
    zs = [znorm(w) for w in roi_waves]
    B, T = zs[0].shape
    loss, n = 0.0, 0
    for i in range(len(zs)):
        for j in range(i + 1, len(zs)):
            best = None
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    a, b = zs[i][:, lag:], zs[j][:, :T - lag]
                else:
                    a, b = zs[i][:, :T + lag], zs[j][:, -lag:]
                xc = (a * b).mean(dim=1)                  # (B,) normalized corr at this lag
                best = xc if best is None else torch.maximum(best, xc)
            loss = loss + (1.0 - best).mean()
            n += 1
    return loss / max(n, 1)


def harmonic_structure_loss(waves, fs=30.0, low=0.6, high=3.3):
    """Discourage energy leaking to harmonics of the fundamental (method B).

    For each waveform: soft-select fundamental f* (expected freq under the
    normalized band-PSD), then penalize spectral mass far from {f*} that sits at
    the classic confusers (0.5 f*, 2/3 f*, 1.5 f*, 2 f*) plus a mild spectral-
    concentration term (favor a single sharp peak). Label-free.
    """
    if not isinstance(waves, (list, tuple)):
        waves = [waves]
    loss = 0.0
    for w in waves:
        psd, freqs = _band_psd(w, fs=fs, low=low, high=high)
        p = _norm_psd(psd)                                # (B, K)
        fstar = (p * freqs[None, :]).sum(dim=1, keepdim=True)  # (B,1) expected freq
        # Gaussian bump (sigma ~ 0.15 Hz) at each harmonic-of-fundamental location.
        sigma = 0.15
        leak = 0.0
        for r in (0.5, 2.0 / 3.0, 1.5, 2.0):
            center = r * fstar                            # (B,1)
            bump = torch.exp(-0.5 * ((freqs[None, :] - center) / sigma) ** 2)
            leak = leak + (p * bump).sum(dim=1)           # mass near this harmonic
        # concentration: 1 - peak prob  (lower = sharper single peak)
        concentration = 1.0 - p.max(dim=1).values
        loss = loss + leak.mean() + 0.5 * concentration.mean()
    return loss / len(waves)


class MultiViewConsistencyLoss(nn.Module):
    """Weighted sum of the label-free multi-view + harmonic objectives.

    forward(roi_waves, fused=None) -> (total, dict of components).
    Set fused to also apply the harmonic prior to the fused waveform.
    """

    def __init__(self, fs=30.0, w_freq=1.0, w_phase=0.5, w_harm=0.5):
        super().__init__()
        self.fs = fs
        self.w_freq, self.w_phase, self.w_harm = w_freq, w_phase, w_harm

    def forward(self, roi_waves, fused=None):
        l_freq = frequency_consistency_loss(roi_waves, self.fs)
        l_phase = phase_consistency_loss(roi_waves, self.fs)
        harm_targets = list(roi_waves) + ([fused] if fused is not None else [])
        l_harm = harmonic_structure_loss(harm_targets, self.fs)
        total = self.w_freq * l_freq + self.w_phase * l_phase + self.w_harm * l_harm
        return total, {"freq": l_freq.detach(), "phase": l_phase.detach(),
                       "harm": l_harm.detach()}
