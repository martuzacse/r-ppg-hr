"""Load preprocessed clips from explicit file-list CSVs (multi-source paths)."""

import os

import numpy as np

from dataset.data_loader.BaseLoader import BaseLoader


class MixedPreprocessedLoader(BaseLoader):
    """Merges preprocessed UBFC + African MOV/mp4 clips via merged train/valid/test CSVs."""

    def __init__(self, name, data_path, config_data, device=None):
        super().__init__(name, data_path, config_data, device)

    def get_raw_data(self, data_path):
        return []

    def split_raw_data(self, data_dirs, begin, end):
        if begin == 0 and end == 1:
            return data_dirs
        return []

    @staticmethod
    def is_ubfc_path(path):
        base = os.path.basename(path)
        return base.startswith("subject")

    @staticmethod
    def is_african_mov_path(path):
        base = os.path.basename(path)
        return base.startswith("MU_") and "_IMG_" in base

    @staticmethod
    def is_african_mp4_path(path):
        base = os.path.basename(path)
        return base.startswith("MU_") and "_IMG_" not in base

    @staticmethod
    def clip_source(path):
        if MixedPreprocessedLoader.is_ubfc_path(path):
            return "ubfc"
        if MixedPreprocessedLoader.is_african_mov_path(path):
            return "african_mov"
        if MixedPreprocessedLoader.is_african_mp4_path(path):
            return "african_mp4"
        return "other"

    def _clip_hr_bpm(self, label_path, fs):
        """FFT-based heart rate (bpm) of one preprocessed clip's BVP label.

        The stored label is DiffNormalized, but the cardiac fundamental is still
        the dominant spectral peak, so an FFT peak in the cardiac band gives a
        good-enough HR for stratifying the sampler.
        """
        try:
            y = np.load(label_path).astype(np.float64).reshape(-1)
        except Exception:
            return np.nan
        if y.size < 8 or not np.isfinite(y).all() or y.std() < 1e-8:
            return np.nan
        y = y - y.mean()
        nfft = 1 << int(max(8, y.size - 1)).bit_length()
        mag = np.abs(np.fft.rfft(y, n=nfft))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
        band = (freqs >= 0.6) & (freqs <= 3.3)  # 36-198 bpm
        if not band.any():
            return np.nan
        peak = freqs[band][np.argmax(mag[band])]
        return peak * 60.0

    def _clip_hr_array(self):
        """Per-clip HR (bpm), cached on disk next to the file list for reuse."""
        fs = float(getattr(self.config_data, "FS", 30) or 30)
        cache = None
        flist = getattr(self.config_data, "FILE_LIST_PATH", "") or ""
        if flist:
            cache = f"{flist}.hr_{self.dataset_name}.npy"
        if cache and os.path.exists(cache):
            hrs = np.load(cache)
            if hrs.shape[0] == len(self.inputs):
                return hrs
        hrs = np.array(
            [self._clip_hr_bpm(p, fs) for p in self.labels], dtype=np.float64
        )
        if cache:
            try:
                np.save(cache, hrs)
            except Exception:
                pass
        return hrs

    def balanced_sampler_weights(self, mode="source", hr_bins=4, power=1.0):
        """Inverse-frequency sample weights for imbalanced training.

        mode='source'    : equal probability per source group (UBFC / MOV / mp4).
        mode='source_hr' : equal probability per (source-group x HR-bin) cell, so
                           rare combinations (e.g. dark-skin high-HR clips) are
                           upsampled. Attacks skin-tone and HR imbalance jointly.

        power : tempering exponent in [0, 1] on the per-clip weight
                (weight ~ (1 / cell_size) ** power). power=1.0 is full inverse-
                frequency balancing, which oversamples tiny cells so hard that a
                cold-start model memorizes them (train loss down, val loss up).
                power<1 (e.g. 0.33) caps that oversampling; power=0 is natural
                sampling. Use <1 whenever the smallest cell is much smaller than
                the batch churn per epoch.
        """
        sources = np.array([self.clip_source(p) for p in self.inputs])
        active_sources = [s for s in np.unique(sources) if (sources == s).any()]
        if len(active_sources) < 2 and mode != "source_hr":
            return None

        if mode == "source_hr":
            hrs = self._clip_hr_array()
            valid = np.isfinite(hrs)
            # Quantile HR-bin edges from valid clips (equal-count bins), so the
            # binning adapts to this dataset's HR distribution.
            if valid.sum() >= hr_bins:
                edges = np.quantile(hrs[valid], np.linspace(0, 1, hr_bins + 1))
                edges[0], edges[-1] = -np.inf, np.inf
                hr_bin = np.digitize(hrs, edges[1:-1])
            else:
                hr_bin = np.zeros(len(self.inputs), dtype=int)
            hr_bin[~valid] = -1  # unknown-HR clips form their own cell per source
            cells = np.array(
                [f"{s}|{b}" for s, b in zip(sources, hr_bin)]
            )
        else:
            cells = sources

        w = np.zeros(len(self.inputs), dtype=np.float64)
        for cell in np.unique(cells):
            idx = np.where(cells == cell)[0]
            w[idx] = (1.0 / len(idx)) ** float(power)
        return w

    def balanced_sampler_group_counts(self):
        """Return {source: n_clips} for logging."""
        counts = {"ubfc": 0, "african_mov": 0, "african_mp4": 0, "other": 0}
        for p in self.inputs:
            counts[self.clip_source(p)] = counts.get(self.clip_source(p), 0) + 1
        return counts
