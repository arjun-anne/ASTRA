"""Inference for the Kaggle ASL Signs pretrained Lite model."""
import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np

FRAMES = 30
ASSETS = Path(__file__).resolve().parent / "models"
STARTER = ("hello", "bye", "yes", "no", "please", "thankyou", "water", "drink", "hungry", "food")


def display_word(word):
    return "Thank you" if word == "thankyou" else word.capitalize()


def keypoints(results):
    # Kaggle parquet order. Absent landmarks are NaN before model preprocessing.
    points = np.full((543, 3), np.nan, dtype=np.float32)
    for group, start, count in ((results.face_landmarks, 0, 468),
                                (results.left_hand_landmarks, 468, 21),
                                (results.pose_landmarks, 489, 33),
                                (results.right_hand_landmarks, 522, 21)):
        if group is not None:
            points[start:start + count] = [(p.x, p.y, p.z) for p in group.landmark[:count]]
    return points


class Predictor:
    def __init__(self):
        import tensorflow as tf
        path = ASSETS / "model.tflite"
        vocab = ASSETS / "sign_to_prediction_index_map.json"
        for file, digest in ((path, "f55a2bb1ebe6d1e912a98e31c6ef3f995c9ae261f408fe115f2008099d3f0bb7"),
                             (vocab, "1fe747c2f44c68dbb396947e35193c96d363f3dede0be8defa5e08546400bf5d")):
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected contents of {file.name}")
        mapping = json.loads(vocab.read_text())
        self.labels = sorted(mapping, key=mapping.get)
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.runner = self.interpreter.get_signature_runner("serving_default")
        self.lock = Lock()

    def predict(self, sequence):
        points = np.asarray(sequence, dtype=np.float32)
        if points.ndim != 3 or points.shape[1:] != (543, 3) or len(points) < 2:
            raise ValueError("Expected a sequence of Holistic landmark frames.")
        hands = np.concatenate((points[:, 468:489, 0], points[:, 522:543, 0]), axis=1)
        visible = np.flatnonzero(np.isfinite(hands).any(axis=1))
        if len(visible) < 8:
            raise ValueError("Too few frames show a hand. Keep your hands in view throughout the sign.")
        points = points[visible[0]:visible[-1] + 1]
        # Compare the full gesture with crops that tolerate an early or late start.
        trim = max(1, len(points) // 5)
        windows = (points, points[trim:], points[:-trim])
        predictions = []
        with self.lock:
            for window in windows:
                logits = self.runner(inputs=window)["outputs"].reshape(250)
                if not np.isfinite(logits).all():
                    raise ValueError("Tracking could not produce a usable prediction. Try again.")
                weights = np.exp(logits - logits.max())
                predictions.append(weights / weights.sum())
        scores = np.average(predictions, axis=0, weights=(2, 1, 1))
        winners = np.argmax(predictions, axis=1)
        return [{"word": self.labels[i], "score": float(scores[i]),
                 "votes": int(np.count_nonzero(winners == i))}
                for i in np.argsort(scores)[-5:][::-1]]


def required_score(base, tracking):
    """Increase the acceptance threshold as landmark coverage drops."""
    return min(1.0, base + 0.20 * (1.0 - tracking))


def decide(ranked, threshold, margin):
    if len(ranked) >= 2:
        best, second = ranked[:2]
        if (best.get("votes", 3) >= 2 and best["word"] in STARTER and best["score"] >= threshold
                and best["score"] - second["score"] >= margin):
            return display_word(best["word"])
    return "Not recognized"
