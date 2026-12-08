"""Tolerant version parsing for driver/device version floors.

ABI identity is decided by :mod:`preflight.abi` from explicit ABI tags and
catalog policy. This module only compares ordinary version strings for
minimum-version gates such as ``driver >= 525.60.13``.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

_NUMERIC_RUN = re.compile(r"\d+")


def version_parts(text: Optional[str]) -> Tuple[int, ...]:
    """Extract numeric dot-separated components from a version string.

    Prefixes (``v``) and build/prerelease suffixes (``+cu124``, ``-rc1``)
    are ignored; non-numeric segment tails are skipped. The result is only
    used for ordering version floors, never for ABI matching.
    """
    if text is None:
        return ()
    value = str(text).strip()
    if value[:1].lower() == "v":
        value = value[1:]
    value = re.split(r"[+\-~_]", value, maxsplit=1)[0]
    parts = []
    for segment in value.split("."):
        match = _NUMERIC_RUN.search(segment)
        if match:
            parts.append(int(match.group(0)))
    return tuple(parts)


def compare_versions(left: Optional[str], right: Optional[str]) -> int:
    """Return -1/0/1 for numeric version ordering (zero-padded)."""
    a = version_parts(left)
    b = version_parts(right)
    length = max(len(a), len(b))
    a_padded = a + (0,) * (length - len(a))
    b_padded = b + (0,) * (length - len(b))
    if a_padded < b_padded:
        return -1
    if a_padded > b_padded:
        return 1
    return 0


def version_gte(actual: Optional[str], minimum: Optional[str]) -> bool:
    """True when ``actual`` is at least ``minimum``; missing floor passes."""
    if not minimum:
        return True
    if not actual:
        return False
    return compare_versions(actual, minimum) >= 0
