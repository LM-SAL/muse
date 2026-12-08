"""
Project-wide logger configuration.
"""

import sys

from loguru import logger

__all__ = ["change_logging_level", "logger"]


def change_logging_level(level: str) -> None:
    """
    Show Loguru messages at ``level`` and above, for scripts and notebooks.

    Loguru has one global logger: this removes **every** sink, those of the host
    application included, and adds one ``sys.stderr`` sink at ``level``. Applications
    that configure Loguru themselves should not call it; importing ``muse`` never does.

    Parameters
    ----------
    level : str
        Minimum level: ``"TRACE"``, ``"DEBUG"``, ``"INFO"``, ``"SUCCESS"``,
        ``"WARNING"``, ``"ERROR"`` or ``"CRITICAL"``.
    """
    logger.remove()
    logger.add(sys.stderr, level=level)
