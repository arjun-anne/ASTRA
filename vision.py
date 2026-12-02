import base64
from io import BytesIO

import numpy as np
from PIL import Image
import cv2
import mediapipe as mp

from model import keypoints, FRAMES, CAPTURE_SECONDS


SHADOW_LUT = np.rint(255 * (np.arange(256) / 255) ** 0.8).astype(np.uint8)


def make_tracker():
    return mp.solutions.holistic.Holistic(
        model_complexity=1, static_image_mode=False,
        min_detection_confidence=0.3, min_tracking_confidence=0.3)


def process_frame(tracker, bgr, flip=False):
    if flip:
        bgr = cv2.flip(bgr, 1)
    h, w = bgr.shape[:2]
    if w > 640:
        bgr = cv2.resize(bgr, (640, round(h * 640 / w)))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if cv2.cvtColor(rgb[::8, ::8], cv2.COLOR_RGB2GRAY).mean() < 65:
        rgb = cv2.LUT(rgb, SHADOW_LUT)
    results = tracker.process(rgb)
    has_pose = results.pose_landmarks is not None
    has_hand = results.left_hand_landmarks is not None or results.right_hand_landmarks is not None
    for group in [results.left_hand_landmarks, results.right_hand_landmarks]:
        mp.solutions.drawing_utils.draw_landmarks(
            bgr, group, mp.solutions.holistic.HAND_CONNECTIONS)
    return keypoints(results), bgr, bool(has_pose and has_hand)


def extract_clip(path, start_seconds=0.0, flip=False):
    cap = cv2.VideoCapture(str(path))
    sequence, tracked, preview = [], 0, None
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode video. Try an MP4 recording.")
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)
        with make_tracker() as tracker:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                fps = 25
            stride = max(1.0, fps * CAPTURE_SECONDS / FRAMES)
            frame_index = 0
            while len(sequence) < FRAMES and frame_index < np.ceil(fps * CAPTURE_SECONDS):
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index - 1 < round(len(sequence) * stride):
                    continue
                vector, preview, valid = process_frame(tracker, frame, flip)
                sequence.append(vector)
                tracked += int(valid)
    finally:
        cap.release()
    if len(sequence) < 8:
        raise ValueError("Too few frames. Choose a start time earlier in the clip.")
    if tracked / len(sequence) < 0.5:
        raise ValueError("Tracking failed: show your upper body and hands in good lighting.")
    return sequence, preview, tracked / len(sequence)

def extract_webcam(frames, flip=False):
    if not isinstance(frames, list) or len(frames) != FRAMES:
        raise ValueError("Incomplete capture. Please capture the sign again.")
    sequence, tracked = [], 0
    with make_tracker() as tracker:
        for encoded in frames:
            if not isinstance(encoded, str) or len(encoded) > 800_000:
                raise ValueError("Invalid camera frame.")
            data = base64.b64decode(encoded, validate=True)
            with Image.open(BytesIO(data)) as image:
                if image.format != "JPEG" or max(image.size) > 640:
                    raise ValueError("Invalid camera frame.")
                frame = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            vector, preview, valid = process_frame(tracker, frame, flip)
            sequence.append(vector)
            tracked += int(valid)
    quality = tracked / len(sequence)
    if quality < 0.5:
        raise ValueError("Tracking failed: show your upper body and hands in good lighting.")
    return sequence, preview, quality
