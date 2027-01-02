# SPDX-License-Identifier: MIT
"""Agnes-3.1-Flash and q4_lite must keep distinct dependency hashes with identical upstream spill entries."""

import json
import pytest

from tools.ampere_gate import spill_policy as policy


def test_agnes_distinct_geometry_reference():
    agnes = policy.sm86_reference("agnes_31_flash")
    q4 = policy.sm86_reference("q4_lite")
    path = "engine/src/kernels/cuda/iq_kernels.cu"
    record = agnes["files"][path]
    assert record["deps_sha256"] != q4["files"][path]["deps_sha256"]
    assert record["entries"] == q4["files"][path]["entries"]
    signature, costs = next(iter(record["entries"].items()))
    row = {
        "source": path,
        "sm": "sm_86",
        "signature": signature,
        "deps_sha256": record["deps_sha256"],
        "spill_stores_bytes": costs[0],
        "spill_loads_bytes": costs[1],
    }
    policy.decide([row], agnes)
    assert row["policy"] == "upstream"
    policy.decide([row], q4)
    assert row["policy"] == "changed source or header"
    changed = row | {"deps_sha256": "modified"}
    policy.decide([changed], agnes)
    assert changed["policy"] == "changed source or header"
    edited = row | {"signature": "another signature"}
    policy.decide([edited], agnes)
    assert edited["policy"] == "new"


def test_agnes_digest_and_no_extra_exceptions(monkeypatch, tmp_path):
    raw = policy.AGNES86.read_bytes()
    altered = tmp_path / "reference.json"
    altered.write_bytes(raw + b" ")
    monkeypatch.setattr(policy, "AGNES86", altered)
    with pytest.raises(ValueError, match="unreviewed"):
        policy.sm86_reference("agnes_31_flash")

    data = json.loads(raw)
    first_src = next(iter(data["files"]))
    data["files"][first_src]["entries"]["new_kernel()"] = [4, 4]
    tampered = json.dumps(data).encode()
    altered.write_bytes(tampered)
    monkeypatch.setattr(policy, "AGNES86_SHA256", policy.sha256(tampered).hexdigest())
    with pytest.raises(ValueError, match="adds or alters"):
        policy.sm86_reference("agnes_31_flash")
