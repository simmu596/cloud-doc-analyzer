"""Utility functions and logging setup."""
import logging
import sys
import tempfile
import os
from datetime import datetime
from typing import Optional
import hashlib


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for cloud environments."""
    logger = logging.getLogger("cloud_doc_analyzer")
    if logger.handlers:
        return logger
    
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def get_temp_dir() -> str:
    """Get or create a temporary upload directory."""
    temp_dir = os.path.join(tempfile.gettempdir(), "cloud_doc_analyzer_uploads")
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def generate_doc_id(file_name: str) -> str:
    """Generate a unique document ID based on filename and timestamp."""
    timestamp = datetime.now().isoformat()
    return hashlib.md5(f"{file_name}_{timestamp}".encode()).hexdigest()[:12]


def format_bytes(size: int) -> str:
    """Format bytes to human readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length].rsplit(" ", 1)[0] + "..."


logger = setup_logging()

