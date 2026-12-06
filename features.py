"""Feature extraction and pool construction for the gesture paper (Day 2).

Frozen protocol (PROTOCOL_FREEZE.md):
- Per sample, select the TARGET hand: the hand whose label equals the sample's class.
- Clip landmark coordinates to [0, 1].
- Translate so wrist (landmark 0) is the origin; scale by wrist-to-middle-finger-MCP
  distance (landmark 0 to landmark 9); flatten to a 42-d vector.
- Samples whose target hand has no 21-point landmark list are dropped.

Pool builder loads ONLY the train and val splits (test is never touched before Day 3).
"""
import json
import zipfile

import numpy as np

KNOWN = ["call", "dislike", "fist", "four", "like", "mute", "ok", "one",
         "palm", "peace", "rock", "stop"]
UNKNOWN = ["three", "three2", "two_up", "two_up_inverted", "peace_inverted",
           "stop_inverted"]
ALL_CLASSES = KNOWN + UNKNOWN

ANN_ZIP = "/home/hatch/workspace/your_files/gesture-paper/data/annotations.zip"


def load_split_records(zf, split, cls):
    """Load one class JSON from the annotations zip. Returns dict uuid -> record."""
    name = f"annotations/{split}/{cls}.json"
    with zf.open(name) as fh:
        return json.load(fh)


def extract_features(records, cls):
    """Extract 42-d wrist-normalized features for one class file.

    Returns (X, dropped): X is (n, 42) float32, dropped is the number of samples
    whose target hand had no usable 21-point landmark list.
    """
    feats = []
    dropped = 0
    for _uuid, rec in records.items():
        labels = rec.get("labels", [])
        lms = rec.get("hand_landmarks", [])
        idx = None
        for i, lab in enumerate(labels):
            if lab == cls:
                idx = i
                break
        if idx is None or idx >= len(lms):
            dropped += 1
            continue
        pts = lms[idx]
        if not isinstance(pts, list) or len(pts) != 21:
            dropped += 1
            continue
        try:
            arr = np.array(pts, dtype=np.float64)
        except Exception:
            dropped += 1
            continue
        if arr.shape != (21, 2) or not np.isfinite(arr).all():
            dropped += 1
            continue
        arr = np.clip(arr, 0.0, 1.0)
        arr = arr - arr[0]  # wrist at origin
        scale = np.linalg.norm(arr[9])  # wrist -> middle-finger MCP
        if scale <= 1e-9:
            dropped += 1
            continue
        arr = arr / scale
        feats.append(arr.reshape(-1).astype(np.float32))
    if feats:
        return np.stack(feats), dropped
    return np.zeros((0, 42), dtype=np.float32), dropped


def build_pools(seed=31337, train_cap=5000, calib_cap=1000):
    """Build the frozen train and calibration pools (train/val splits only).

    Train pool: up to train_cap samples per KNOWN class from the train split.
    Calibration pool: calib_cap samples per KNOWN class and per UNKNOWN class
    from the val split. Sampling is seeded (31337) and recorded.
    Returns dict with arrays + per-class drop counts.
    """
    rng = np.random.default_rng(seed)
    pools = {"train": {}, "calib": {}, "dropped": {}}
    with zipfile.ZipFile(ANN_ZIP) as zf:
        for cls in KNOWN:
            records = load_split_records(zf, "train", cls)
            X, dropped = extract_features(records, cls)
            pools["dropped"][("train", cls)] = dropped
            idx = rng.permutation(len(X))[:train_cap]
            pools["train"][cls] = X[idx]
        for cls in ALL_CLASSES:
            records = load_split_records(zf, "val", cls)
            X, dropped = extract_features(records, cls)
            pools["dropped"][("val", cls)] = dropped
            idx = rng.permutation(len(X))[:calib_cap]
            pools["calib"][cls] = X[idx]
    return pools


def stack_pool(pool_dict, classes):
    """Stack per-class arrays into (X, y) with y = index into classes."""
    Xs, ys = [], []
    for ci, cls in enumerate(classes):
        X = pool_dict[cls]
        Xs.append(X)
        ys.append(np.full(len(X), ci, dtype=np.int64))
    return np.concatenate(Xs), np.concatenate(ys)
