"""Melanin-Adaptive Normalization (MAN).

Physics motivation
------------------
The pulsatile rPPG signal is a tiny AC-on-DC ratio, and that ratio is *smaller*
on high-melanin skin because melanin absorbs shorter wavelengths (green/blue)
before the light reaches the dermal capillary bed. A single fixed normalization
(e.g. LAB-L) treats every skin tone identically, so darker skin is systematically
under-served — the documented failure of camera rPPG.

MAN estimates a per-ROI *melanin descriptor* directly from the appearance of the
input clip (no external skin-tone labels needed) and uses it to (1) apply a
melanin-conditioned per-channel gain that re-balances the attenuated pulsatile
channels, and (2) FiLM-condition the first motion feature map so the network can
adapt its early processing to skin tone.

The descriptor is the per-channel spatial-mean appearance. Even after the
toolbox's global-affine `Standardized` transform, the cross-channel chroma that
encodes melanin survives (empirically light-vs-dark skin separate at 2-5 sigma),
because melanin makes skin relatively more red (green/blue absorbed more).

The module is initialized to an identity (gain=1, gamma=1, beta=0) so a model
warm-started from a non-MAN checkpoint starts exactly at baseline behaviour and
then *learns* the melanin adaptation — giving a clean MAN-vs-no-MAN ablation.
"""

import torch
import torch.nn as nn


class MelaninAdaptiveNorm(nn.Module):
    def __init__(self, in_channels=9, film_channels=32, hidden=32, gain_scale=0.5):
        """
        in_channels   : number of appearance channels (9 for 3-ROI RGB stack).
        film_channels : channels of the first motion conv output to FiLM.
        gain_scale    : max fractional deviation of the per-channel gain from 1.
        """
        super().__init__()
        self.in_channels = in_channels
        self.film_channels = film_channels
        self.gain_scale = gain_scale

        # Melanin descriptor -> per-channel input gain.
        self.gain_net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels),
        )
        # Melanin descriptor -> FiLM (gamma, beta) for the first motion features.
        self.film_net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2 * film_channels),
        )
        # Identity initialization: zero the last layer of each head so at init
        # gain == 1, gamma == 1, beta == 0 (MAN == no-op).
        nn.init.zeros_(self.gain_net[-1].weight)
        nn.init.zeros_(self.gain_net[-1].bias)
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)

    def descriptor(self, x):
        """Per-channel spatial-mean appearance -> [B, in_channels] melanin cue."""
        return x.mean(dim=(2, 3))

    def input_gain(self, x):
        """Melanin-conditioned per-channel gain, applied BEFORE temporal diff.

        A per-channel gain g_c factors approximately through the frame difference
        (diff(g*x) ~= g*diff(x) since appearance is ~constant within a clip), so
        it directly rescales the pulsatile signal per channel.
        """
        d = self.descriptor(x)
        g = 1.0 + self.gain_scale * torch.tanh(self.gain_net(d))  # [B, C], ~1
        return x * g[:, :, None, None]

    def film_params(self, x):
        """FiLM (gamma, beta) for the first motion feature map, from appearance."""
        d = self.descriptor(x)
        out = self.film_net(d)
        gamma, beta = out[:, : self.film_channels], out[:, self.film_channels:]
        gamma = 1.0 + torch.tanh(gamma)
        beta = torch.tanh(beta)
        return gamma, beta
