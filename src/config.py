"""Minimal config system: load a YAML file into a typed namespace."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    seed: int = 42
    experiment_name: str = "default"
    data_dir: str = "data"
    output_dir: str = "results"
    dataset_root: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extras = {k: v for k, v in raw.items() if k not in known}
        return cls(**kwargs, extras=extras)

    def to_dict(self) -> dict[str, Any]:
        d = copy.deepcopy(self.__dict__)
        d.update(d.pop("extras", {}))
        return d


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add --config and --seed to an argparse parser."""
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config")
    return parser


def load_config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    return cfg
