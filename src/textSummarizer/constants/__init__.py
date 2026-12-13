"""Fixed, project-wide constants.

Only paths and hard limits live here. Anything a user might reasonably want to
change belongs in ``config/config.yaml`` or ``params.yaml`` instead.
"""

from __future__ import annotations

from pathlib import Path

#: Structural settings - paths, directories, model identifiers.
CONFIG_FILE_PATH = Path("config/config.yaml")

#: Tuning settings - hyperparameters and generation lengths.
PARAMS_FILE_PATH = Path("params.yaml")

#: File extensions the document loader knows how to read.
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

#: Hard ceiling on uploaded file size (bytes), independent of config.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

#: Minimum characters before summarising is worth attempting.
MIN_INPUT_CHARS = 200

__all__ = [
    "CONFIG_FILE_PATH",
    "PARAMS_FILE_PATH",
    "SUPPORTED_EXTENSIONS",
    "MAX_UPLOAD_BYTES",
    "MIN_INPUT_CHARS",
]
