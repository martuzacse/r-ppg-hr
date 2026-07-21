"""On-the-fly photometric harmonization and color augmentation for face rPPG clips."""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


def normalize_lab_l_clip(frames_thwc):
    """Per-frame LAB: zero-mean unit-std on L; reduces lighting / tone differences."""
    if cv2 is None:
        return frames_thwc
    n_ch = frames_thwc.shape[-1]
    if n_ch == 9:
        parts = []
        for start in (0, 3, 6):
            parts.append(normalize_lab_l_clip(frames_thwc[..., start:start + 3]))
        return np.concatenate(parts, axis=-1)
    out = np.empty_like(frames_thwc)
    for t in range(frames_thwc.shape[0]):
        frame = frames_thwc[t]
        if frame.dtype != np.uint8:
            f = np.clip(frame, -3.0, 3.0)
            f = ((f - f.min()) / (f.max() - f.min() + 1e-7) * 255.0).astype(np.uint8)
        else:
            f = frame
        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
        l = lab[:, :, 0].astype(np.float32)
        l = (l - l.mean()) / (l.std() + 1e-6)
        lab[:, :, 0] = np.clip(l * 40.0 + 128.0, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        out[t] = rgb.astype(np.float32) / 255.0 if frame.dtype != np.uint8 else rgb
        if frame.dtype != np.uint8:
            out[t] = (out[t] - 0.5) / 0.5
    return out.astype(frames_thwc.dtype)


def normalize_lab_l_clip_float(frames_thwc):
    """LAB-L normalization done entirely in float32 — no uint8 round-trip.

    The original ``normalize_lab_l_clip`` casts to uint8 before and after the LAB
    conversion. rPPG's signal is a tiny AC-on-DC ratio that is *smallest* on
    high-melanin skin, and 8-bit quantization discards exactly the low-order bits
    where that pulse lives. Doing the whole thing in float keeps it, which is the
    point for a melanin-aware pipeline.
    """
    if cv2 is None:
        return frames_thwc
    n_ch = frames_thwc.shape[-1]
    if n_ch == 9:
        parts = []
        for start in (0, 3, 6):
            parts.append(normalize_lab_l_clip_float(frames_thwc[..., start:start + 3]))
        return np.concatenate(parts, axis=-1)

    out = np.empty_like(frames_thwc, dtype=np.float32)
    for t in range(frames_thwc.shape[0]):
        frame = frames_thwc[t].astype(np.float32)
        # Map to [0,1] float for a quantization-free LAB conversion. cv2 returns
        # L in [0,100] for float32 RGB input.
        lo, hi = float(frame.min()), float(frame.max())
        rgb01 = (frame - lo) / (hi - lo + 1e-7)
        lab = cv2.cvtColor(rgb01, cv2.COLOR_RGB2LAB)
        l = lab[:, :, 0]
        lab[:, :, 0] = (l - l.mean()) / (l.std() + 1e-6) * 20.0 + 50.0
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        # Restore the incoming clip's scale (standardized frames are ~[-1,1]).
        if frames_thwc.dtype != np.uint8:
            out[t] = (rgb - 0.5) / 0.5
        else:
            out[t] = rgb * 255.0
    return out.astype(frames_thwc.dtype)


def apply_color_jitter(frames_thwc, brightness=0.25, contrast=0.25, saturation=0.15, rng=None):
    """Symmetric jitter: simulates lighter and darker skin / exposure (train only)."""
    rng = np.random.default_rng() if rng is None else rng
    x = frames_thwc.astype(np.float32, copy=True)
    b = 1.0 + rng.uniform(-brightness, brightness)
    c = 1.0 + rng.uniform(-contrast, contrast)
    s = 1.0 + rng.uniform(-saturation, saturation)
    x = x * c + (b - 1.0) * np.mean(x)
    mean = np.mean(x, axis=-1, keepdims=True)
    x = mean + (x - mean) * s
    return np.clip(x, -4.0, 4.0).astype(frames_thwc.dtype)


def apply_photometric(frames_thwc, norm_type, color_jitter=False, jitter_cfg=None, rng=None):
    if norm_type and str(norm_type).upper() == "LAB_L":
        frames_thwc = normalize_lab_l_clip(frames_thwc)
    elif norm_type and str(norm_type).upper() == "LAB_L_FLOAT":
        frames_thwc = normalize_lab_l_clip_float(frames_thwc)
    if color_jitter:
        cfg = jitter_cfg or {}
        frames_thwc = apply_color_jitter(
            frames_thwc,
            brightness=cfg.get("brightness", 0.25),
            contrast=cfg.get("contrast", 0.25),
            saturation=cfg.get("saturation", 0.15),
            rng=rng,
        )
    return frames_thwc
