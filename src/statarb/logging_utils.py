"""Central logging setup so every module logs in the same format."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_ROOT = "statarb"


def setup_logging(cfg: dict[str, Any] | None = None, project_root: str | Path | None = None) -> logging.Logger:
    """Configure the 'statarb' logger from the config (idempotent)."""
    log_cfg = (cfg or {}).get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)

    logger = logging.getLogger(_ROOT)
    logger.setLevel(level)
    logger.propagate = False
    for h in list(logger.handlers):  # avoid duplicate handlers on repeated calls
        logger.removeHandler(h)
        h.close()

    formatter = logging.Formatter(_FORMAT)
    if log_cfg.get("console", True):
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

    if cfg is not None and log_cfg.get("file"):
        root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
        log_dir = root / cfg["paths"]["log_dir"]
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / log_cfg["file"], encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Child logger, e.g. get_logger(__name__) inside statarb.data.loader."""
    return logging.getLogger(f"{_ROOT}.{name}" if not name.startswith(_ROOT) else name)
