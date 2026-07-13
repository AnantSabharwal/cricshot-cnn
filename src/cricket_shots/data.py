"""Video loading, frame extraction and dataset assembly.

This is a direct, cleaned-up port of the preprocessing cells in the
original notebook:

  - ``frames_extraction`` samples ``SEQUENCE_LENGTH`` evenly-spaced frames
    from a video, resizes them, and scales pixel values to ``[0, 1]``.
  - ``create_dataset`` walks the dataset directory (expected layout below)
    and builds the ``features``/``labels`` arrays used to train every model.

Expected directory layout (matches the Kaggle "crick-shot" dataset used in
the original notebook, including the duplicated class-name sub-folder)::

    <dataset_dir>/<class_name>/<class_name>/<video files>.avi (or .mp4)
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from .config import Config, DEFAULT_CONFIG

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")


def set_seed(seed: int) -> None:
    """Seed every source of randomness we use, mirroring the notebook's
    ``seed_constant`` cell. TensorFlow is seeded lazily (only if importable)
    so this module has no hard TF dependency."""
    np.random.seed(seed)
    random.seed(seed)
    try:
        import tensorflow as tf  # local import: keep tf optional for this module

        tf.random.set_seed(seed)
    except ImportError:
        pass


def frames_extraction(video_path: str, cfg: Config = DEFAULT_CONFIG) -> List[np.ndarray]:
    """Read ``cfg.sequence_length`` evenly spaced frames from a video,
    resize each to (image_height, image_width) and normalize to [0, 1]."""
    frames_list: List[np.ndarray] = []
    video_reader = cv2.VideoCapture(video_path)
    try:
        video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
        skip_frames_window = max(int(video_frames_count / cfg.sequence_length), 1)

        for frame_counter in range(cfg.sequence_length):
            video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
            success, frame = video_reader.read()
            if not success:
                break
            resized_frame = cv2.resize(frame, (cfg.image_width, cfg.image_height))
            normalized_frame = resized_frame / 255.0
            frames_list.append(normalized_frame)
    finally:
        video_reader.release()
    return frames_list


def _list_videos_for_class(dataset_dir: str, class_name: str) -> List[str]:
    """Original notebook assumed a duplicated `<class>/<class>/` folder
    (that's how the Kaggle dataset ships). We fall back to a flat
    `<class>/` layout too, so this also works with a re-organized dataset."""
    nested = os.path.join(dataset_dir, class_name, class_name)
    flat = os.path.join(dataset_dir, class_name)
    search_dir = nested if os.path.isdir(nested) else flat
    if not os.path.isdir(search_dir):
        return []
    return [
        os.path.join(search_dir, f)
        for f in sorted(os.listdir(search_dir))
        if f.lower().endswith(VIDEO_EXTENSIONS)
    ]


def create_dataset(cfg: Config = DEFAULT_CONFIG, verbose: bool = True):
    """Walk ``cfg.dataset_dir`` and build (features, labels, video_paths).

    features: float64 array of shape (N, sequence_length, H, W, 3)
    labels:   int array of shape (N,)
    """
    features: List[List[np.ndarray]] = []
    labels: List[int] = []
    video_files_paths: List[str] = []

    for class_index, class_name in enumerate(cfg.classes):
        if verbose:
            print(f"Extracting data of the class: {class_name}")

        for video_file_path in _list_videos_for_class(cfg.dataset_dir, class_name):
            frames = frames_extraction(video_file_path, cfg)
            if len(frames) == cfg.sequence_length:
                features.append(frames)
                labels.append(class_index)
                video_files_paths.append(video_file_path)

    features_arr = np.asarray(features)
    labels_arr = np.asarray(labels)
    return features_arr, labels_arr, video_files_paths


def one_hot_encode(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Small dependency-free stand-in for `tf.keras.utils.to_categorical`
    so this module doesn't require TensorFlow just to encode labels."""
    one_hot = np.zeros((labels.shape[0], num_classes), dtype="float32")
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return one_hot


def train_test_split_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    cfg: Config = DEFAULT_CONFIG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    one_hot_labels = one_hot_encode(labels, cfg.num_classes)
    return train_test_split(
        features,
        one_hot_labels,
        test_size=cfg.test_size,
        shuffle=True,
        random_state=cfg.seed,
    )


def make_synthetic_dataset(
    cfg: Config = DEFAULT_CONFIG,
    videos_per_class: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a tiny random dataset with the exact shape real data would
    have. Used by the test-suite and by `--smoke-test` training runs so we
    can validate every model builds/trains/saves/reloads correctly without
    needing the real (large, non-redistributable) video dataset."""
    set_seed(cfg.seed)
    n = videos_per_class * cfg.num_classes
    features = np.random.rand(n, *cfg.input_shape).astype("float32")
    labels = np.repeat(np.arange(cfg.num_classes), videos_per_class)
    perm = np.random.permutation(n)
    return features[perm], labels[perm]
