# -*- coding: utf-8 -*-
"""Locations that differ between machines.

The repository is expected to live anywhere; every other path is resolved from
the file that uses it. The platform (web service) checkout is the one input that
cannot be guessed, so it is taken from ``WHEATGS_PLATFORM_ROOT``.
"""
import os
from pathlib import Path


def platform_root():
    v = os.environ.get("WHEATGS_PLATFORM_ROOT")
    if not v:
        raise SystemExit("set WHEATGS_PLATFORM_ROOT to the platform checkout (see README)")
    return Path(v)
