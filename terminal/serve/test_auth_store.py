import hashlib
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from email.message import Message

import pytest

from serve import auth_store as a
from serve import mcp, server
from serve.metering import UsageStore


def test_keys_and_storage(tmp_path):
    store = a.AuthStore(tmp_path)
    issued = store.mutate("create", fields={"name": "Client"})
    token = issued["key"]
    assert re.fullmatch("sk-tundra-[a-zA-Z0-9]{12}-[a-zA-Z0-9]{43}", token)
    assert store.records()[0].key_hash == hashlib.sha256(token.encode()).digest()
    assert all(token.encode() not in file.read_bytes() for file in tmp_path.iterdir())
    admin = store.mutate("create", fields={"name": "Admin", "scopes": ["admin"]})
    assert re.fullmatch("sk-tundra-adm-[a-zA-Z0-9]{12}-[a-zA-Z0-9]{43}", admin["key"])
    with pytest.raises(ValueError):
        store.mutate("update", admin["key_id"], {"scopes": ["inference"]})
    for storage, sync in ((store, 2), (UsageStore(store), 1)):
        with storage.write() as db:
            assert db.in_transaction and db.isolation_level is None
            for pragma, value in dict(
                journal_mode="wal",
                synchronous=sync,
                busy_timeout=5000,
                mmap_size=0,
                wal_autocheckpoint=0,
                foreign_keys=1,
            ).items():
                assert db.execute("PRAGMA " + pragma).fetchone()[0] == value
            assert not db.execute("SELECT sql FROM sqlite_master WHERE sql LIKE '% STRICT%'").fetchall()
            if storage.usage:
                assert db.execute("PRAGMA cache_size").fetchone()[0] == -16384
                assert db.execute("PRAGMA journal_size_limit").fetchone()[0] == 67108864
            for path in [tmp_path, *tmp_path.iterdir()]:
                assert a.private_files.is_private(path)
        with storage.read() as db, pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM meta")
    with store.write() as db:
        a.set_meta(db, "store_uuid", "different")
    with pytest.raises(ValueError, match="UUID"):
        UsageStore(a.AuthStore(tmp_path))


def test_cache_refresh(tmp_path):
    store = a.AuthStore(tmp_path)
    token = store.mutate("create", fields={"name": "A"})
    expired = store.mutate("create", fields={"name": "B", "expires_at": 1})
    cache = a.AuthCache(store)
    cache.start()
    try:
        assert cache.authenticate(token["key"], "inference").key_id == token["key_id"]
        for value, code, status in [
            (expired["key"], "key_expired", 401),
            (expired["key"] + "X", "invalid_api_key", 401),
            ("x" * 513, "invalid_api_key", 401),
            ("invalid\t", "invalid_api_key", 401),
            (token["key"], "insufficient_scope", 403),
        ]:
            with pytest.raises(a.Denied, match=code) as e:
                cache.authenticate(value, "admin")
            assert e.value.status == status
        old = cache.cache
        store.mutate("revoke", token["key_id"])
        deadline = time.monotonic() + 3
        while cache.cache is old and time.monotonic() < deadline:
            time.sleep(0.025)
        assert cache.cache is not old and cache.revision == 3
        with pytest.raises(a.Denied, match="key_revoked"):
            cache.authenticate(token["key"])
        with store.write() as db:
            a.set_meta(db, "revision", 1)
        with pytest.raises(ValueError, match="backwards"):
            cache.refresh()
        cache.last_ok -= 15
        with pytest.raises(a.Denied, match="auth_unavailable"):
            cache.authenticate(token["key"])
    finally:
        cache.close()


@pytest.mark.parametrize(
    "headers",
    [
        [("Authorization", "Bearer x")] * 2,
        [("x-api-key", "x")] * 2,
        [("x-api-key", "x"), ("Authorization", "Bearer x")],
        [],
        [("Authorization", "Basic x")],
    ],
)
def test_ambiguous_headers(headers):
    msg = Message()
    for k, v in headers:
        msg[k] = v
    with pytest.raises(a.Denied):
        a.credential(msg)


def test_env_and_children(monkeypatch, tmp_path):
    for bad in ("", "a" * 23, "a" * 513, "a" * 25 + " ", "b" * 25 + "!", "nonascii" + "ß" * 24):
        monkeypatch.setenv("TUNDRA_ADMIN_KEY", bad)
        with pytest.raises(ValueError):
            a.bootstrap()
    for token in ("t" * 24, "p" * 510 + "=="):
        env = dict(TUNDRA_ADMIN_KEY=token, STRATA_ADMIN_KEY=token)
        for name in env:
            monkeypatch.setenv(name, token)
        assert not env.keys() & server.child_env({"env": env}).keys()

        def popen(*args, **kwargs):
            assert not env.keys() & kwargs["env"].keys()
            raise OSError("checked")

        monkeypatch.setattr(mcp.lifeline, "popen", popen)
        with pytest.raises(mcp.McpError, match="checked"):
            mcp.StdioTransport("test", {"command": "test", "env": env}).start()
        store = a.AuthStore(tmp_path)
        cache = a.AuthCache(store, a.bootstrap())
        try:
            assert not env.keys() & os.environ.keys()
            assert cache.authenticate(token, "admin").source == "env"
            assert not store.records()
        finally:
            cache.close()


def test_lock_and_acl(tmp_path, monkeypatch):
    store = a.AuthStore(tmp_path)
    with a.file_lock(store.lock):
        with pytest.raises(TimeoutError):
            with a.file_lock(store.lock, timeout=0.02):
                pytest.fail("lock acquired twice")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with a.file_lock(store.lock):
            future = pool.submit(store.mutate, "create", None, {"name": "A"})
            time.sleep(0.05)
            assert not future.done()
        assert future.result()["name"] == "A"
    monkeypatch.setattr(a.private_files, "is_private", lambda _: False)
    with pytest.raises(PermissionError):
        a.AuthStore(tmp_path)
    assert server.main(["--engine", "mock", "--auth-dir", str(tmp_path)]) == 2


def test_reserved_slots_policy_reload_and_ticket_release():
    gate = a.KeyLimits(lambda: 4)
    p = a.KeyRecord("A", b"x", "first", frozenset({"inference"}), 1)
    policies = {k: replace(p, key_id=k, reserved_capacity=int(k == "C") * 2) for k in "ABC"}
    gate.reload(policies)
    active = []

    def take(k, timeout=0.01):
        return gate.acquire(k, lambda: active.append(k) or True, deadline=time.monotonic() + timeout)

    t1, t2 = take("A"), take("B")
    with pytest.raises(a.Denied, match="rate_limit"):
        take("A")
    assert len(active) == 2
    t3, t4 = take("C"), take("C")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(take, "B", 1)
        time.sleep(0.03)
        gate.reload(dict(policies, B=replace(policies["B"], revoked_at=1), A=replace(p, name="renamed")))
        with pytest.raises(a.Denied, match="revoked"):
            future.result()
    for t in (t1, t1, t2, t3, t4):
        gate.release(t, active.pop)
    assert not active and not gate.tickets


def test_read_only_sidecars_and_locked_writes(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    store = a.AuthStore(tmp_path)
    original_private, original_lock = a.private, a.file_lock
    locked, calls = [], []

    @contextmanager
    def checked_lock(path):
        with original_lock(path):
            locked.append(path)
            try:
                yield
            finally:
                locked.pop()

    def checked_private(path, *args, **kw):
        if kw.get("sidecar"):
            assert kw["enforce"] == bool(locked)
            calls.append((path.name, kw["enforce"]))
        original_private(path, *args, **kw)

    monkeypatch.setattr(a, "private", checked_private)
    monkeypatch.setattr(a, "file_lock", checked_lock)
    with monkeypatch.context() as windows:
        windows.setattr(a, "os", SimpleNamespace(name="nt"))
        with store.read():
            assert calls == [("auth.db-wal", False), ("auth.db-shm", False)]
    calls.clear()
    with store.write() as db:
        db.execute("SELECT 1")
        calls.clear()
    assert calls == [("auth.db-wal", True), ("auth.db-shm", True)]


def test_windows_inherited_sidecar_requires_private_parent(tmp_path, monkeypatch):
    from types import SimpleNamespace

    files = a.private_files
    child = tmp_path / "auth.db-wal"
    child.touch()
    sid = "S-1-5-21-1-2-3-1000"
    parent = f"D:PAI(A;OICI;FA;;;{sid})"
    inherited = f"D:AI(A;ID;FA;;;{sid})"
    descriptors = {tmp_path: parent, child: inherited}
    monkeypatch.setattr(a, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(files, "WINDOWS", True)
    monkeypatch.setattr(files, "volume_has_acls", lambda path: True)
    monkeypatch.setattr(files, "dacl_sddl", descriptors.__getitem__)
    monkeypatch.setattr(files, "current_user_sid", lambda: sid)
    monkeypatch.setattr(files, "_string_sid", lambda s: s)
    monkeypatch.setattr(files, "restrict_to_current_user", lambda *a, **kw: pytest.fail("unexpected ACL write"))
    assert not files.is_private(child)
    a.private(child, sidecar=True, enforce=False)
    for root, permission in (
        (parent.replace("PAI", "AI"), inherited),
        (parent, inherited + "(A;ID;FA;;;WD)"),
        (parent, inherited.replace("1000", "1001")),
        (parent, inherited.replace(";ID;", ";;")),
        (parent, inherited.replace("(A;", "(D;")),
    ):
        descriptors.update({tmp_path: root, child: permission})
        with pytest.raises(PermissionError):
            a.private(child, sidecar=True, enforce=False)


@pytest.mark.parametrize("winerror", [5, 32, 303])
def test_sidecar_transient_removal_and_persistent_failure(tmp_path, monkeypatch, winerror):
    store = a.AuthStore(tmp_path)
    store.path = tmp_path / "removed.db"
    attempts = []
    pending = PermissionError("busy")
    pending.winerror = winerror

    def transient(path, **kw):
        attempts.append(path)
        if len(attempts) == 1:
            raise pending
        raise FileNotFoundError

    monkeypatch.setattr(a, "private", transient)
    store.secure_sidecars(enforce=False)
    assert len(attempts) == 3

    def persistent(path, **kw):
        raise pending

    monkeypatch.setattr(a, "private", persistent)
    with pytest.raises(PermissionError):
        store.secure_sidecars(enforce=False)
