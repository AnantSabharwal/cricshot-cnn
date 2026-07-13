"""Inference on video files."""
from __future__ import annotations

import os
from collections import deque
from typing import Optional

import cv2
import numpy as np

from .config import Config, DEFAULT_CONFIG


def predict_on_video(
    video_file_path: str,
    output_file_path: str,
    model,
    cfg: Config = DEFAULT_CONFIG,
) -> None:
    """Run a sliding-window prediction over every frame of a video and
    write a copy of the video with the current predicted class overlaid."""
    video_reader = cv2.VideoCapture(video_file_path)

    original_video_width = int(video_reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_video_height = int(video_reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video_reader.get(cv2.CAP_PROP_FPS) or 25.0

    video_writer = cv2.VideoWriter(
        output_file_path,
        cv2.VideoWriter_fourcc("m", "p", "4", "v"),
        fps,
        (original_video_width, original_video_height),
    )

    frames_queue = deque(maxlen=cfg.sequence_length)
    predicted_class_name = ""

    try:
        while video_reader.isOpened():
            ok, frame = video_reader.read()
            if not ok:
                break

            resized_frame = cv2.resize(frame, (cfg.image_width, cfg.image_height))
            normalized_frame = resized_frame / 255.0
            frames_queue.append(normalized_frame)

            if len(frames_queue) == cfg.sequence_length:
                predicted_label_probabilities = model.predict(
                    np.expand_dims(frames_queue, axis=0), verbose=0
                )[0]
                predicted_label = int(np.argmax(predicted_label_probabilities))
                predicted_class_name = cfg.classes[predicted_label]

            cv2.putText(
                frame,
                predicted_class_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            video_writer.write(frame)
    finally:
        video_reader.release()
        video_writer.release()


def predict_single_action(
    video_file_path: str,
    model,
    cfg: Config = DEFAULT_CONFIG,
) -> dict:
    """Sample ``cfg.sequence_length`` evenly spaced frames from the whole
    video and classify the clip as a single action. Returns a dict with the
    predicted class name and confidence."""
    video_reader = cv2.VideoCapture(video_file_path)

    frames_list = []
    try:
        video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
        skip_frames_window = max(int(video_frames_count / cfg.sequence_length), 1)

        for frame_counter in range(cfg.sequence_length):
            # Bug fix: was `cv2.CAP_POS_FRAMES` (doesn't exist) in the notebook.
            video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
            success, frame = video_reader.read()
            if not success:
                break
            resized_frame = cv2.resize(frame, (cfg.image_width, cfg.image_height))
            # Bug fix: was `cv2.resized_frame / 255` in the notebook (no such attribute).
            normalized_frame = resized_frame / 255.0
            # Bug fix: was `frame_list.append(...)` (undefined name) in the notebook.
            frames_list.append(normalized_frame)
    finally:
        video_reader.release()

    if len(frames_list) != cfg.sequence_length:
        raise ValueError(
            f"Could only read {len(frames_list)} frames from {video_file_path}, "
            f"expected {cfg.sequence_length}."
        )

    predicted_labels_probabilities = model.predict(np.expand_dims(frames_list, axis=0), verbose=0)[0]
    predicted_label = int(np.argmax(predicted_labels_probabilities))
    predicted_class_name = cfg.classes[predicted_label]
    confidence = float(predicted_labels_probabilities[predicted_label])

    return {
        "class_name": predicted_class_name,
        "confidence": confidence,
        "probabilities": predicted_labels_probabilities,
    }


def download_youtube_video(youtube_url: str, output_directory: str) -> str:
    """Download a YouTube video for ad-hoc testing.

    The notebook used ``pafy`` + the long-deprecated ``youtube-dl``, both of
    which routinely break against current YouTube. This uses ``yt-dlp``
    (the actively maintained fork) instead, and is an optional dependency:
    only imported when this function is actually called.
    """
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - exercised only without the optional dep
        raise ImportError(
            "Downloading YouTube videos requires the optional 'yt-dlp' package. "
            "Install it with: pip install yt-dlp"
        ) from exc

    os.makedirs(output_directory, exist_ok=True)
    output_template = os.path.join(output_directory, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "best[ext=mp4]/best",
        "outtmpl": output_template,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        return ydl.prepare_filename(info)
