import sys
from pathlib import Path

import pytest

# Make `src/` importable without requiring the package to be installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricket_shots.config import Config  # noqa: E402


@pytest.fixture
def tiny_cfg() -> Config:
    """A Config with much smaller dimensions than production, so building
    and running one training step for every model takes seconds rather
    than minutes/hours, and fits easily on CPU.

    image size is kept >= 144 on purpose: the DCNN_GRU model uses four
    'valid'-padding, dilation=2 conv blocks that shrink the spatial size a
    lot; anything smaller collapses to a non-positive size before reaching
    the GRU layer.
    """
    return Config(
        image_height=160,
        image_width=160,
        sequence_length=6,
        batch_size=2,
        test_size=0.25,
        validation_split=0.25,
        early_stopping_patience=1,
    )
