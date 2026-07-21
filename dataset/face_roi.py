"""Split a face bounding box into forehead and cheek ROIs for stacked rPPG input."""

from typing import Dict, List, Tuple


def _clamp_rect(x, y, w, h, frame_h, frame_w) -> Tuple[int, int, int, int]:
    x = max(0, int(x))
    y = max(0, int(y))
    w = max(1, int(w))
    h = max(1, int(h))
    if x + w > frame_w:
        w = frame_w - x
    if y + h > frame_h:
        h = frame_h - y
    return x, y, w, h


def regions_from_face_box(x, y, w, h, frame_h=None, frame_w=None) -> Dict[str, List[int]]:
    """Return forehead / left_cheek / right_cheek rects [x, y, w, h] inside face box."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    fh = int(y + 0.35 * h)
    fw = int(0.70 * w)
    fx = int(x + 0.15 * w)
    forehead = [fx, y, fw, fh - y]

    cheek_y = int(y + 0.35 * h)
    cheek_h = y + h - cheek_y
    left_cheek = [x, cheek_y, int(0.50 * w), cheek_h]
    right_cheek = [int(x + 0.50 * w), cheek_y, int(0.50 * w), cheek_h]

    if frame_h is not None and frame_w is not None:
        forehead = list(_clamp_rect(*forehead, frame_h, frame_w))
        left_cheek = list(_clamp_rect(*left_cheek, frame_h, frame_w))
        right_cheek = list(_clamp_rect(*right_cheek, frame_h, frame_w))
    return {
        "forehead": forehead,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
    }


def crop_region(frame, rect):
    """Crop frame to rect [x, y, w, h]."""
    x, y, w, h = rect
    return frame[y : y + h, x : x + w]
