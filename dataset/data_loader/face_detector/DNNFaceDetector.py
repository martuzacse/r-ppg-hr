"""OpenCV DNN SSD face detector for robust cross-skin-tone face detection.

Uses the ``res10_300x300_ssd_iter_140000`` Caffe model trained on WIDER FACE,
which is significantly more robust across diverse skin tones, poses and
lighting conditions compared to the Haar cascade / center-crop heuristic.

Usage
-----
    detector = DNNFaceDetector()              # loads once
    box = detector.detect(frame_rgb_uint8)     # [x, y, w, h] or None
"""

import os
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROTOTXT = os.path.join(_THIS_DIR, "dnn_models", "deploy.prototxt")
_CAFFEMODEL = os.path.join(
    _THIS_DIR, "dnn_models", "res10_300x300_ssd_iter_140000.caffemodel"
)


class DNNFaceDetector:
    """SSD face detector running on CPU via OpenCV DNN.

    Parameters
    ----------
    conf_threshold : float
        Minimum confidence to accept a detection.  Default 0.5.
    """

    def __init__(self, conf_threshold=0.5):
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for DNNFaceDetector")
        if not os.path.isfile(_PROTOTXT):
            raise FileNotFoundError(f"Missing {_PROTOTXT}")
        if not os.path.isfile(_CAFFEMODEL):
            raise FileNotFoundError(f"Missing {_CAFFEMODEL}")

        self.net = cv2.dnn.readNetFromCaffe(_PROTOTXT, _CAFFEMODEL)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        """Detect the largest face in *frame* (H, W, 3) uint8 RGB.

        Returns
        -------
        list[int] or None
            ``[x, y, w, h]`` of the best face, or ``None`` if no face found.
        """
        h, w = frame.shape[:2]

        # OpenCV DNN expects BGR
        if frame.shape[2] == 3:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            bgr = frame

        blob = cv2.dnn.blobFromImage(
            bgr, 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        best_conf = 0.0
        best_box = None

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self.conf_threshold:
                continue
            # Coordinates are normalized [0, 1]
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            # Clamp to frame
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            area = (x2 - x1) * (y2 - y1)
            if confidence > best_conf and area > 0:
                best_conf = confidence
                # Make square (largest side), centered
                bw = x2 - x1
                bh = y2 - y1
                side = max(bw, bh)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                sx = max(0, cx - side // 2)
                sy = max(0, cy - side // 2)
                sw = min(side, w - sx)
                sh = min(side, h - sy)
                best_box = [sx, sy, sw, sh]

        return best_box
