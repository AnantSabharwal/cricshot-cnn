import os

import pytest

tf = pytest.importorskip("tensorflow")

from cricket_shots.cli import main  # noqa: E402


def test_cli_train_smoke_single_model(tmp_path, monkeypatch):
    monkeypatch.setenv("CRICKET_VGG_WEIGHTS", "none")
    monkeypatch.chdir(tmp_path)

    exit_code = main(["train", "--model", "lrcn", "--smoke-test", "--epochs", "1"])

    assert exit_code == 0
    saved = list((tmp_path / "artifacts" / "models").glob("lrcn__*.h5"))
    assert len(saved) == 1
