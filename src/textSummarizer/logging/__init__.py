"""Central logging configuration for the textSummarizer package.

Importing ``logger`` from anywhere in the project gives every module the same
handlers, so log lines are consistently formatted and land both on stdout and
in ``logs/running_logs.log``.
"""

from __future__ import annotations

import logging
import os
import sys

LOG_DIR = os.environ.get("TS_LOG_DIR", "logs")
LOG_FILE = os.path.join(LOG_DIR, "running_logs.log")

os.makedirs(LOG_DIR, exist_ok=True)

LOGGING_FORMAT = "[%(asctime)s: %(levelname)s: %(module)s: %(message)s]"

logging.basicConfig(
    level=os.environ.get("TS_LOG_LEVEL", "INFO").upper(),
    format=LOGGING_FORMAT,
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger("textSummarizerLogger")

__all__ = ["logger"]
