"""Stage 1 - download the training corpus and unpack it."""

from __future__ import annotations

import urllib.request
import zipfile

from textSummarizer.entity import DataIngestionConfig
from textSummarizer.logging import logger
from textSummarizer.utils.common import get_size


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def download_file(self) -> None:
        """Fetch the archive unless it is already on disk."""
        if self.config.local_data_file.exists():
            logger.info(
                "File already exists (%s); skipping download.",
                get_size(self.config.local_data_file),
            )
            return

        self.config.local_data_file.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s ...", self.config.source_url)
        filename, headers = urllib.request.urlretrieve(
            url=self.config.source_url, filename=str(self.config.local_data_file)
        )
        logger.info("Downloaded %s\n%s", filename, headers)

    def extract_zip_file(self) -> None:
        """Unpack the archive into the configured directory."""
        self.config.unzip_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file, "r") as archive:
            archive.extractall(self.config.unzip_dir)
        logger.info("Extracted archive into %s", self.config.unzip_dir)
