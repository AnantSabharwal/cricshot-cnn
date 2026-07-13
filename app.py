"""Streamlit demo app.
Run with:  streamlit run app.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import streamlit as st

from src.cricket_shots.config import DEFAULT_CONFIG
from src.cricket_shots.evaluate import load_model
from src.cricket_shots.predict import predict_on_video


@st.cache_resource
def get_model(model_path: str):
    return load_model(model_path)


def reencode_for_browser(input_path: str, output_path: str) -> bool:
    """H.264 re-encode so the browser's <video> tag can play it. Returns
    False (and shows a warning) if ffmpeg isn't installed, rather than
    crashing."""
    if shutil.which("ffmpeg") is None:
        st.warning("ffmpeg not found on PATH; showing the raw (possibly unplayable) output instead.")
        return False
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-vcodec", "libx264", "-f", "mp4", output_path],
        check=True,
    )
    return True


def main():
    st.title("Cricket Shot Classification")
    st.caption("Upload a short clip and see the model's frame-by-frame shot prediction.")

    with st.sidebar:
        st.header("Model")
        model_path = st.text_input(
            "Path to a saved .h5 model",
            value=os.environ.get("CRICKET_MODEL_PATH", ""),
            help="Train one with `python -m cricket_shots.cli train --model lrcn`",
        )

    if not model_path:
        st.info("Enter the path to a trained model (.h5) in the sidebar to get started.")
        return

    if not os.path.exists(model_path):
        st.error(f"No file found at: {model_path}")
        return

    model = get_model(model_path)

    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mpeg", "avi", "mov"])
    if uploaded_file is None:
        st.text("Please upload a video file")
        return

    st.success("File uploaded successfully")

    if st.button("Classify the video"):
        with tempfile.TemporaryDirectory() as workdir:
            input_path = os.path.join(workdir, uploaded_file.name)
            with open(input_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            raw_output_path = os.path.join(workdir, "output_raw.mp4")
            browser_output_path = os.path.join(workdir, "output_browser.mp4")

            with st.spinner("Running inference..."):
                predict_on_video(input_path, raw_output_path, model, DEFAULT_CONFIG)

            with st.spinner("Preparing video for playback..."):
                played_path = raw_output_path
                if reencode_for_browser(raw_output_path, browser_output_path):
                    played_path = browser_output_path

            st.success("Done!")
            with open(played_path, "rb") as f:
                st.video(f.read())


if __name__ == "__main__":
    main()
