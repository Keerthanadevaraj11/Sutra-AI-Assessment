"""
Centralised logging configuration for the NovaTrade RAG assistant.

Usage in any module:
    from logger import get_logger
    log = get_logger(__name__)
    log.info("something happened")

Output format:
    12:34:56.789 [INFO ] rag.retriever — Stage 1 bi-encoder: 0.231s, 10 candidates
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)-5s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
