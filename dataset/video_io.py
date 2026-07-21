"""Video I/O without OpenCV (avoids segfaults on some cluster nodes)."""

import json
import subprocess

import numpy as np


def read_video_rgb(video_file):
    """Return frames as (T, H, W, 3) uint8 RGB."""
    import imageio

    reader = imageio.get_reader(video_file, "ffmpeg")
    try:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    finally:
        reader.close()
    return np.stack(frames, axis=0)


def read_video_rgb_fps(video_file, target_fps=30.0, max_frames=0):
    """Decode video resampled to target_fps via ffmpeg (efficient for large MOVs)."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            video_file,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    frame_bytes = width * height * 3

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        video_file,
        "-vf",
        f"fps={target_fps}",
    ]
    if max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = []
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)))
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {video_file}: {stderr}")
    if not frames:
        raise ValueError(f"No frames decoded from {video_file}")
    return np.stack(frames, axis=0)


def resize_frame(frame, width, height):
    from skimage.transform import resize

    out = resize(
        frame,
        (height, width),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    return out.astype(frame.dtype)


def center_face_box(frame_h, frame_w, larger_box_coef=1.5):
    """Heuristic face box when Haar cascade is unavailable."""
    side = int(min(frame_h, frame_w) * 0.55 * larger_box_coef)
    cx, cy = frame_w // 2, frame_h // 2
    x = max(0, cx - side // 2)
    y = max(0, cy - side // 2)
    w = min(side, frame_w - x)
    h = min(side, frame_h - y)
    return [x, y, w, h]
