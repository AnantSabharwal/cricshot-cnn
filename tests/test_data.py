"""Tests for src/cricket_shots/data.py.
These only need OpenCV + numpy (no TensorFlow), so they run in any
environment, including this sandbox.
"""
import os

import cv2
import numpy as np

from cricket_shots.config import Config
from cricket_shots.data import (
    create_dataset,
    frames_extraction,
    make_synthetic_dataset,
    one_hot_encode,
    train_test_split_dataset,
)


def _write_dummy_video(path: str, n_frames: int = 10, size=(64, 48)):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 10, size)
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_frames_extraction_returns_expected_sequence_length(tmp_path, tiny_cfg):
    video_path = str(tmp_path / "clip.mp4")
    _write_dummy_video(video_path, n_frames=30)

    frames = frames_extraction(video_path, tiny_cfg)

    assert len(frames) == tiny_cfg.sequence_length
    for frame in frames:
        assert frame.shape == (tiny_cfg.image_height, tiny_cfg.image_width, 3)
        assert frame.min() >= 0.0 and frame.max() <= 1.0


def test_create_dataset_walks_nested_class_folders(tmp_path, tiny_cfg):
    cfg = Config(
        image_height=tiny_cfg.image_height,
        image_width=tiny_cfg.image_width,
        sequence_length=tiny_cfg.sequence_length,
        dataset_dir=str(tmp_path),
        classes=["cover", "pull"],
    )

    for class_name in cfg.classes:
        # notebook's dataset ships with a duplicated <class>/<class>/ folder
        class_dir = tmp_path / class_name / class_name
        class_dir.mkdir(parents=True)
        _write_dummy_video(str(class_dir / "clip_0.mp4"), n_frames=20)
        _write_dummy_video(str(class_dir / "clip_1.mp4"), n_frames=20)

    features, labels, paths = create_dataset(cfg, verbose=False)

    assert features.shape == (4, cfg.sequence_length, cfg.image_height, cfg.image_width, 3)
    assert sorted(labels.tolist()) == [0, 0, 1, 1]
    assert len(paths) == 4


def test_one_hot_encode_shape_and_values():
    labels = np.array([0, 2, 1])
    one_hot = one_hot_encode(labels, num_classes=3)

    assert one_hot.shape == (3, 3)
    assert (one_hot.sum(axis=1) == 1).all()
    assert one_hot[0, 0] == 1
    assert one_hot[1, 2] == 1


def test_make_synthetic_dataset_matches_config_shape(tiny_cfg):
    features, labels = make_synthetic_dataset(tiny_cfg, videos_per_class=2)

    expected_n = 2 * tiny_cfg.num_classes
    assert features.shape == (expected_n, *tiny_cfg.input_shape)
    assert labels.shape == (expected_n,)
    assert set(labels.tolist()) == set(range(tiny_cfg.num_classes))


def test_train_test_split_dataset_produces_one_hot_labels(tiny_cfg):
    features, labels = make_synthetic_dataset(tiny_cfg, videos_per_class=4)
    f_train, f_test, l_train, l_test = train_test_split_dataset(features, labels, tiny_cfg)

    assert f_train.shape[0] + f_test.shape[0] == features.shape[0]
    assert l_train.shape[1] == tiny_cfg.num_classes
    assert (l_train.sum(axis=1) == 1).all()
