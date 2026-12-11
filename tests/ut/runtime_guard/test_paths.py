# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for runtime_guard path-component sanitisation (#25236)."""

import os
import tempfile

import pytest

from vllm_ascend.observability.runtime_guard.paths import (
    MAX_COMPONENT_LEN,
    is_within_root,
    safe_path_component,
)


@pytest.mark.parametrize(
    "raw",
    [
        "cmpl-a/b",                      # path separator from X-Request-Id
        "..",
        "../..",
        "../../etc/passwd",              # parent-directory escape
        "/etc/passwd",                   # absolute path
        "a\\b",                          # windows separator
        "a\x00b",                        # NUL byte
        "a\nb",                          # newline
        "",                              # empty
        None,                            # missing
        "x" * 500,                       # over-long
        ".",                             # current dir
        "..\\..\\x",
    ],
)
def test_component_is_safe(raw):
    out = safe_path_component(raw)
    assert out not in ("", ".", ".."), out
    assert "/" not in out and "\\" not in out, out
    assert not os.path.isabs(out), out
    assert "\x00" not in out and "\n" not in out, out
    assert len(out) <= MAX_COMPONENT_LEN, out
    # A single component must not change the directory it is joined onto.
    with tempfile.TemporaryDirectory() as root:
        joined = os.path.join(root, out)
        assert os.path.realpath(os.path.dirname(joined)) == os.path.realpath(root)


def test_short_names_are_preserved():
    # Ordinary ids should survive unchanged so that existing dumps stay findable.
    assert safe_path_component("cmpl-abc123-4f2a1b") == "cmpl-abc123-4f2a1b"
    assert safe_path_component("cmpl-a/b") == "cmpl-a_b"  # dump.py's existing convention


def test_long_names_stay_distinct():
    a = safe_path_component("y" * 400 + "A")
    b = safe_path_component("y" * 400 + "B")
    assert len(a) <= MAX_COMPONENT_LEN and len(b) <= MAX_COMPONENT_LEN
    assert a != b, "distinct long ids must not collapse to the same component"


def test_is_within_root():
    with tempfile.TemporaryDirectory() as root:
        assert is_within_root(os.path.join(root, "a", "b.json"), root)
        assert is_within_root(root, root)
        assert not is_within_root(os.path.join(root, "..", "escape.json"), root)
        assert not is_within_root("/etc/passwd", root)
