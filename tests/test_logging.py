"""Tests for structured logging setup."""

import logging

from llm_optimizer.utils.logging import get_logger, setup_logging


def test_setup_logging_and_child_logger() -> None:
    root = setup_logging("DEBUG")
    assert root.level == logging.DEBUG
    child = get_logger("benchmark")
    assert child.name == "llm_optimizer.benchmark"
    assert child.getEffectiveLevel() == logging.DEBUG
