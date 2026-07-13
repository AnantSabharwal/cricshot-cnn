"""Plotting / display helpers ported from the exploratory cells at the top
of the notebook."""
from __future__ import annotations

import os
import random

import cv2
import matplotlib.pyplot as plt

from .config import Config, DEFAULT_CONFIG
from .data import _list_videos_for_class


def display_cv2_image(img, figsize=(10, 10)):
    """Show a BGR OpenCV frame with matplotlib (handles the BGR->RGB swap)."""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img_rgb)
    ax.axis("off")
    return fig, ax


def plot_metric(model_training_history, metric_name_1: str, metric_name_2: str, plot_name: str):
    """Plot two metrics (e.g. loss vs val_loss) from a Keras History object."""
    metric_value_1 = model_training_history.history[metric_name_1]
    metric_value_2 = model_training_history.history[metric_name_2]
    epochs = range(len(metric_value_1))
    plt.plot(epochs, metric_value_1, "blue", label=metric_name_1)
    plt.plot(epochs, metric_value_2, "red", label=metric_name_2)
    plt.title(str(plot_name))
    plt.legend()


def show_one_frame_per_class(cfg: Config = DEFAULT_CONFIG, n_classes: int = 8, figsize=(20, 20)):
    """Grab one random frame from a random video of ``n_classes`` random
    classes and display them in a grid, mirroring the dataset-exploration
    cell in the notebook."""
    plt.figure(figsize=figsize)
    classes_to_show = random.sample(cfg.classes, min(n_classes, len(cfg.classes)))

    for counter, class_name in enumerate(classes_to_show, 1):
        video_paths = _list_videos_for_class(cfg.dataset_dir, class_name)
        if not video_paths:
            continue
        video_path = random.choice(video_paths)
        video_reader = cv2.VideoCapture(video_path)
        ok, bgr_frame = video_reader.read()
        video_reader.release()
        if not ok:
            continue
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        cv2.putText(rgb_frame, class_name, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        plt.subplot(5, 4, counter)
        plt.imshow(rgb_frame)
        plt.axis("off")
