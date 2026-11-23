"""
Rotating file-based logging + structured token usage and chat interaction logging.
"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import settings


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)
        settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file_path: Path = settings.LOGS_DIR / "chatbot.log"

        file_handler = RotatingFileHandler(
            filename=str(log_file_path),
            maxBytes=5 * 1024 * 1024,  # 5 MB per file
            backupCount=5,
            encoding="utf-8",
        )
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_token_usage(
    logger: logging.Logger,
    portal_id: str,
    provider: str,
    model: str,
    mode: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
) -> None:
    """Write a single-line JSON record for easy parsing/ELK ingestion."""
    payload = {
        "event": "llm_token_usage",
        "portal_id": portal_id,
        "provider": provider,
        "model": model,
        "mode": mode,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    logger.info("TOKEN_USAGE %s", json.dumps(payload))


def log_chat_interaction(
    logger: logging.Logger,
    portal_id: str,
    masked_question: str,
    answer: str,
    mode: str,
    citation_urls: list[str],
    pii_redacted: list[str],
) -> None:
    """Write a single-line JSON record of the PII-masked query and bot reply."""
    payload = {
        "event": "chat_interaction",
        "portal_id": portal_id,
        "mode": mode,
        "pii_redacted": pii_redacted,
        "question": masked_question,
        "answer": answer,
        "citations": citation_urls,
    }
    logger.info("CHAT_INTERACTION %s", json.dumps(payload, ensure_ascii=False))