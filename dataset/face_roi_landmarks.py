"""Landmark-based skin-only ROI extraction (forehead + both cheeks).

Uses YOLO5Face 5-point landmarks (eyes, nose, mouth corners) to place ROIs on
actual skin, scaled and positioned relative to facial geometry — far more precise
than carving fixed fractions out of a bounding box.

Landmark convention (YOLO5Face / WIDERFACE), in image coordinates:
    0: eye A      1: eye B      2: nose      3: mouth corner A    4: mouth corner B
We sort the two eyes / two mouth corners by x to get image-left / image-right,
so the result is robust to head pose and the model's left/right labeling.
"""

from typing import Dict, List, Optional, Tuple


def _clamp_rect(x, y, w, h, frame_h, frame_w) -> Tuple[int, int, int, int]:
    x = max(0, int(x))
    y = max(0, int(y))
    w = max(1, int(w))
    h = max(1, int(h))
    if x + w > frame_w:
        w = frame_w - x
    if y + h > frame_h:
        h = frame_h - y
    w = max(1, w)
    h = max(1, h)
    return x, y, w, h


def regions_from_landmarks(
    landmarks: List[Tuple[int, int]],
    frame_h: int,
    frame_w: int,
    face_box: Optional[List[int]] = None,
) -> Optional[Dict[str, List[int]]]:
    """Return forehead / left_cheek / right_cheek rects [x, y, w, h] from 5 landmarks.

    Vertical extents and the medial (inner) edges are anchored to landmarks and
    inter-ocular distance (d). The cheeks' lateral (outer) edges are anchored to
    the detected face box when available, since the 5 landmarks alone underestimate
    how far the cheeks extend toward the ears. All regions clamped to the frame.
    Returns None if landmarks are degenerate.
    """
    if landmarks is None or len(landmarks) < 5:
        return None

    eyes = sorted([landmarks[0], landmarks[1]], key=lambda p: p[0])
    eye_l, eye_r = eyes[0], eyes[1]
    nose = landmarks[2]
    mouths = sorted([landmarks[3], landmarks[4]], key=lambda p: p[0])
    mouth_l, mouth_r = mouths[0], mouths[1]

    d = (eye_r[0] - eye_l[0])  # inter-ocular distance (pixels)
    if d <= 1:
        return None

    eye_y = 0.5 * (eye_l[1] + eye_r[1])
    nose_y = nose[1]
    mouth_y = 0.5 * (mouth_l[1] + mouth_r[1])

    # Lateral face limits: use the face box edges when available, else fall back
    # to a generous landmark-based estimate (~1.0 d beyond each eye).
    if face_box is not None and len(face_box) >= 4:
        bx1, _, bx2, _ = face_box[0], face_box[1], face_box[2], face_box[3]
        face_left, face_right = float(bx1), float(bx2)
        face_w = max(1.0, face_right - face_left)
        inset = 0.06 * face_w  # stay just inside the box edge (avoid ear/hair)
        cheek_outer_l = face_left + inset
        cheek_outer_r = face_right - inset
    else:
        cheek_outer_l = eye_l[0] - 1.0 * d
        cheek_outer_r = eye_r[0] + 1.0 * d

    # ── Forehead: above eyebrows, below hairline, wider than inter-ocular span ──
    fh_left   = eye_l[0] - 0.15 * d
    fh_right  = eye_r[0] + 0.15 * d
    fh_bottom = eye_y - 0.35 * d   # just above the eyebrows
    fh_top    = eye_y - 0.95 * d   # conservative: stay below typical hairline
    forehead = [fh_left, fh_top, fh_right - fh_left, fh_bottom - fh_top]

    # Cheeks: malar band below the eyes, above the lip line, broad laterally
    # (face edge -> clear of the nostrils). Bottom stays above the mouth to avoid
    # capturing the lips / moustache.
    cheek_top    = eye_y + 0.40 * d
    cheek_bottom = mouth_y - 0.05 * d

    # ── Left cheek (image-left) ──
    lc_left  = cheek_outer_l
    lc_right = nose[0] - 0.25 * d   # clear of the nostril
    left_cheek = [lc_left, cheek_top, lc_right - lc_left, cheek_bottom - cheek_top]

    # ── Right cheek (image-right) ──
    rc_left  = nose[0] + 0.25 * d   # clear of the nostril
    rc_right = cheek_outer_r
    right_cheek = [rc_left, cheek_top, rc_right - rc_left, cheek_bottom - cheek_top]

    return {
        "forehead":    list(_clamp_rect(*forehead, frame_h, frame_w)),
        "left_cheek":  list(_clamp_rect(*left_cheek, frame_h, frame_w)),
        "right_cheek": list(_clamp_rect(*right_cheek, frame_h, frame_w)),
    }
