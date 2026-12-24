
"""
Centralized logging configuration for the customer support system.
"""

import logging
import os
from pathlib import Path


def setup_logger(name: str = "customer_support",log_level: str | None = None,) -> logging.Logger:
    """
    Configure and return the application logger.

    Logs are written to both the console and a log file.

    Args:
        name: Name of the application logger.
        log_level: Logging level such as DEBUG, INFO or ERROR.

    Returns:
        logging.Logger: Configured application logger.
    """
    logs_directory = Path("logs")
    logs_directory.mkdir(parents=True, exist_ok=True)

    selected_level = (
        log_level or os.getenv("LOG_LEVEL", "INFO")
    ).upper()

    level = getattr(logging, selected_level, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        )

        file_handler = logging.FileHandler(
            logs_directory / "application.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
