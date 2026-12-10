#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Make console output safe on Windows code pages such as cp1252."""

from __future__ import annotations

import sys


def configure_console() -> None:
    """Reconfigure stdout/stderr to UTF-8 without crashing on unsupported glyphs."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass
