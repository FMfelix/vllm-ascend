# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Path-component sanitisation for Runtime Guard artifacts.

Runtime Guard writes KV dumps and anomaly reports under a configured root, using
``req_id`` as a path component. ``req_id`` is client-controlled: the OpenAI
compatible endpoints build it from the ``X-Request-Id`` header (or a request-body
``request_id``), and ``InputProcessor`` only appends a random suffix, so ``/``,
``..`` and leading separators survive into the id. Joining such an id into a path
creates directories outside the configured root and makes report writes fail.

``dump.py`` already applies ``layer_name.replace("/", "_")`` before using a layer
name in a filename; ``safe_path_component`` is the same convention, made complete
and reusable so it can be applied to ``req_id`` as well.
"""

from __future__ import annotations

import hashlib
import os
import re

# Long enough for a readable id, short enough to stay well inside the 255-byte
# limit of a single path component on the filesystems this runs on.
MAX_COMPONENT_LEN = 128

_UNSAFE_RUN = re.compile(r"[^A-Za-z0-9._-]+")


def safe_path_component(name: object, *, fallback: str = "unknown", max_len: int = MAX_COMPONENT_LEN) -> str:
    """Return ``name`` reduced to a single, safe path component.

    The result never contains a path separator, is never ``.`` or ``..``, is never
    absolute, and never exceeds ``max_len`` characters. It is not a security
    boundary on its own: callers that build paths should still verify that the
    resolved target stays inside their configured root.

    Examples:
        >>> safe_path_component("cmpl-a/b")
        'cmpl-a_b'
        >>> safe_path_component("../../etc/passwd")
        '.._.._etc_passwd'
        >>> safe_path_component("")
        'unknown'
        >>> len(safe_path_component("x" * 500)) <= MAX_COMPONENT_LEN
        True
    """
    raw = "" if name is None else str(name)

    # 1) Separators (both platforms) become underscores, matching dump.py's
    #    existing layer_name.replace("/", "_") convention.
    cleaned = raw.replace("/", "_").replace("\\", "_").replace(os.sep, "_")
    if os.altsep:
        cleaned = cleaned.replace(os.altsep, "_")

    # 2) Drop anything that is not a conservative filename character. This also
    #    removes NUL bytes, newlines and any remaining oddities in one pass.
    cleaned = _UNSAFE_RUN.sub("_", cleaned)

    # 3) Strip leading/trailing dots so the component can never be "." or "..",
    #    nor hide a trailing-dot oddity.
    cleaned = cleaned.strip(".")
    cleaned = cleaned.strip("_")

    if not cleaned:
        cleaned = fallback or "unknown"

    # 4) Cap the length, keeping a hash tail so distinct long ids stay distinct.
    if len(cleaned) > max_len:
        digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        keep = max_len - len(digest) - 1
        cleaned = f"{cleaned[:keep]}_{digest}"

    return cleaned


def is_within_root(path: object, root: object) -> bool:
    """True when ``path`` resolves inside ``root`` (defence in depth).

    Prefer sanitising with :func:`safe_path_component`; use this as a second check
    before creating directories or writing files so that a missed call site cannot
    escape the configured root.
    """
    root_real = os.path.realpath(str(root))
    path_real = os.path.realpath(str(path))
    return path_real == root_real or path_real.startswith(root_real + os.sep)
