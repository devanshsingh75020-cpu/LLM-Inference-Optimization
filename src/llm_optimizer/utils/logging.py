"""Structured logging configuration for LLM Inference Optimizer."""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger for the llm_optimizer namespace and return it."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("llm_optimizer")
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)

    for handler in logger.handlers:
        handler.setLevel(numeric_level)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the llm_optimizer namespace."""
    if not logging.getLogger("llm_optimizer").handlers:
        setup_logging()
    clean_name = name if name.startswith("llm_optimizer") else f"llm_optimizer.{name}"
    return logging.getLogger(clean_name)
