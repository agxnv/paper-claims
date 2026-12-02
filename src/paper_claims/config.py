"""Carga de config.yaml y logging de auditoría."""
import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def settings() -> dict:
    path = Path(os.environ.get("PAPER_CLAIMS_CONFIG", ROOT / "config.yaml"))
    return yaml.safe_load(path.read_text())


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def setup_logging() -> None:
    log_file = resolve(settings()["log_file"])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.FileHandler(log_file)],  # stdout queda libre para el transporte stdio
    )
