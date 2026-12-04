"""Structured logging configuration for MediXAI.

WARNING: Never include patient data, PII, or PHI in log messages.
All logging should use pseudonymous identifiers (case_id, request_id).
"""
import logging
import sys


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structured logging for the application."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    logger = logging.getLogger("medixai")
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False

    # Quiet noisy libraries
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
