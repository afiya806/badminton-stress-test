"""Smoke tests for config and seed utilities."""

import tempfile
from pathlib import Path

from src.config import Config
from src.seed import set_seed


def test_config_from_yaml():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("seed: 123\nexperiment_name: test_exp\ncustom_key: hello\n")
        f.flush()
        cfg = Config.from_yaml(f.name)
    assert cfg.seed == 123
    assert cfg.experiment_name == "test_exp"
    assert cfg.extras["custom_key"] == "hello"


def test_set_seed_runs():
    set_seed(0)
