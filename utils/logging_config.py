"""Logging configuration with credential redaction for NETRIX."""

import logging
import re
from pathlib import Path
from typing import Optional

_CREDENTIAL_URL_RE = re.compile(
    r"((?:rtsp|rtsps|http|https)://)([^:/@\s]+):([^@/\s]+)@",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Mask embedded credentials in stream URLs before logging."""
    if not text:
        return text
    return _CREDENTIAL_URL_RE.sub(r"\1***:***@", text)


class CredentialRedactingFilter(logging.Filter):
    """Logging filter that redacts URL credentials from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """Configure and return the application root logger for NETRIX."""
    logger = logging.getLogger("netrix")
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        redactor = CredentialRedactingFilter()

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(redactor)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.addFilter(redactor)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
