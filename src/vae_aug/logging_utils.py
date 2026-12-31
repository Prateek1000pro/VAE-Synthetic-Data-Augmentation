"""Centralized structured logging utility for VAE LAB (stderr, cloud-log friendly)."""

from __future__ import annotations

import logging
import os
import sys
import time

_LOG_FORMAT = "%(asctime)sZ | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"
_VALID_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
_ROOT_LOGGER_NAME = "vae_aug"


class _UTCFormatter(logging.Formatter):
    """Formats log timestamps consistently in UTC ISO-8601."""

    converter = time.gmtime


def resolve_log_level(raw_level: str | None = None) -> tuple[int, str | None]:
    """Resolves a log level name safely; falls back to INFO on invalid values."""
    env_val = os.environ.get("LOG_LEVEL", "INFO") if raw_level is None else raw_level
    normalized = str(env_val).strip().upper()
    if normalized in _VALID_LEVELS:
        return _VALID_LEVELS[normalized], None
    return logging.INFO, f"Invalid LOG_LEVEL {env_val!r}; falling back to INFO."


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configures the ``vae_aug`` package logger idempotently on stderr."""
    pkg_logger = logging.getLogger(_ROOT_LOGGER_NAME)
    numeric_level, warning_msg = resolve_log_level(level)
    pkg_logger.setLevel(numeric_level)

    has_vaelab_handler = any(getattr(h, "_vaelab_handler", False) for h in pkg_logger.handlers)
    if not has_vaelab_handler:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(_UTCFormatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        handler._vaelab_handler = True  # type: ignore[attr-defined]
        pkg_logger.addHandler(handler)

    # Keep propagation enabled so pytest caplog captures records reliably.
    pkg_logger.propagate = True
    if warning_msg:
        pkg_logger.warning(warning_msg)
    return pkg_logger


def get_logger(name: str = _ROOT_LOGGER_NAME) -> logging.Logger:
    """Returns a configured logger within the ``vae_aug`` namespace."""
    configure_logging()
    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
