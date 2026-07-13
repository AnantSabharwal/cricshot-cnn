"""Central configuration
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- Data / preprocessing ---------------------------------------------------
    image_height: int = 180
    image_width: int = 180
    sequence_length: int = 15
    dataset_dir: str = os.environ.get("CRICKET_DATASET_DIR", "data/cricket_shots")
    classes: List[str] = field(
        default_factory=lambda: [
            "cover",
            "defense",
            "flick",
            "hook",
            "late_cut",
            "lofted",
            "pull",
            "square_cut",
            "straight",
            "sweep",
        ]
    )

    # --- Reproducibility ----------------------------------------------------------
    seed: int = 27

    # --- Training defaults ----------------------------------------------------------
    test_size: float = 0.20
    validation_split: float = 0.20
    batch_size: int = 4
    early_stopping_patience: int = 10

    # --- Output ---------------------------------------------------------------------
    artifacts_dir: str = "artifacts"
    models_dir: str = "artifacts/models"
    logs_dir: str = "artifacts/logs"

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def input_shape(self):
        return (self.sequence_length, self.image_height, self.image_width, 3)

    def ensure_dirs(self) -> None:
        os.makedirs(self.artifacts_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)


DEFAULT_CONFIG = Config()
