# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Call-site tests: a client-controlled ``req_id`` must not escape the dump root (#25236).

These exercise the real writer in ``runtime_guard.dump`` rather than the helper in
isolation, so a future edit that drops ``safe_path_component`` from the join is
caught even if the helper itself still behaves.
"""

import json
import os

import pytest

from vllm_ascend.observability.runtime_guard.dump import write_kv_dump_skipped
from vllm_ascend.observability.runtime_guard.paths import is_within_root


@pytest.mark.parametrize(
    "req_id",
    [
        "cmpl-ok-1234",            # ordinary id keeps working
        "../escape",
        "../../escape",
        "/abs/escape",
        "a/b/c",
        "..",
        "x" * 400,                 # over-long
    ],
)
def test_write_kv_dump_skipped_stays_inside_root(tmp_path, req_id):
    root = tmp_path / "dump_root"
    root.mkdir()

    path = write_kv_dump_skipped(
        root,
        req_id=req_id,
        incident_type="incident",
        reason="test",
    )
    assert path is not None, "a non-empty req_id must still produce a file"

    # 1) the writer must not place anything outside the configured root
    assert is_within_root(path, root), f"wrote outside dump_root: {path}"

    # 2) and it really did write a normal file under the root
    assert path.exists()
    assert json.loads(path.read_text())["req_id"] == req_id

    # 3) nothing escaped next to the root either
    siblings = {p.name for p in tmp_path.iterdir()}
    assert siblings == {"dump_root"}, f"unexpected entries beside dump_root: {siblings}"


def test_traversal_id_cannot_reach_parent(tmp_path):
    """The classic escape: ``../`` must not land a directory above dump_root."""
    root = tmp_path / "dump_root"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()

    # req_id that would resolve to <tmp_path>/victim if joined unsanitised
    write_kv_dump_skipped(
        root,
        req_id="../victim",
        incident_type="incident",
        reason="test",
        rank_tag="rank0",
    )

    assert list(victim.iterdir()) == [], "req_id escaped dump_root via '..'"
    assert not os.path.exists(str(victim) + "/dump_skipped.json")


def test_guard_refuses_to_write_outside_root_when_sanitiser_is_bypassed(tmp_path, monkeypatch):
    """Defence in depth: if a future edit drops the sanitiser, the writer must REFUSE.

    ``is_within_root`` is the second line of defence behind ``safe_path_component``.
    Simulate the regression it exists for -- sanitisation removed -- and check that the
    writer declines to create the file instead of escaping ``dump_root``.

    NOTE the input needs TWO levels up: joined onto ``<root>/<incident>/`` a single
    ``..`` still resolves inside ``<root>``, so only ``../../victim`` actually escapes.
    """
    import vllm_ascend.observability.runtime_guard.dump as dump_mod

    monkeypatch.setattr(dump_mod, "safe_path_component", lambda value, **kwargs: str(value))

    root = tmp_path / "dump_root"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()

    out = dump_mod.write_kv_dump_skipped(
        root,
        req_id="../../victim",
        incident_type="incident",
        reason="test",
    )

    assert out is None, "writer must refuse to write outside dump_root"
    assert list(victim.iterdir()) == [], "req_id escaped dump_root with the sanitiser bypassed"


def test_guard_refuses_for_request_info_writer(tmp_path, monkeypatch):
    """The same guard must cover ``write_kv_dump_request_info`` (the other write point)."""
    import vllm_ascend.observability.runtime_guard.dump as dump_mod

    monkeypatch.setattr(dump_mod, "safe_path_component", lambda value, **kwargs: str(value))

    root = tmp_path / "dump_root"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()

    out = dump_mod.write_kv_dump_request_info(
        root,
        req_id="../../victim",
        incident_type="incident",
        detail={"note": "test"},
    )

    assert out is None, "writer must refuse to write outside dump_root"
    assert list(victim.iterdir()) == []
