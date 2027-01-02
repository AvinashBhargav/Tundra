"""Private WAL files, managed API keys and admission. No engine dependencies."""

from __future__ import annotations

import collections
import errno
import hashlib
import hmac
import math
import os
import re
import secrets
import sqlite3
import stat
import string
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from strata_control import private_files

ALPHABET = string.ascii_letters + string.digits
DUMMY_32B = bytes(32)
TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
SCOPES = {"admin", "inference", "read"}


def private(path: Path, directory=False, *, enforce=True, sidecar=False):
    info = path.lstat()
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise PermissionError(f"unsafe auth path: {path}")
    if not directory and info.st_nlink != 1:
        raise PermissionError(f"shared auth file: {path}")
    if os.name == "nt":
        if not private_files.volume_has_acls(path):
            raise PermissionError("auth requires a volume with access controls")
    elif info.st_uid != os.geteuid():
        raise PermissionError(f"wrong owner: {path}")
    if enforce:
        private_files.restrict_to_current_user(path, directory=directory)
    if sidecar and not enforce:
        secure = private_files.is_private(path, allow_inherited=True)
    else:
        secure = private_files.is_private(path)
    if not secure or (os.name != "nt" and stat.S_IMODE(path.stat().st_mode) != (0o700 if directory else 0o600)):
        raise PermissionError(f"cannot secure {path}")


def touch_private(path):
    if not path.exists():
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
    private(path)


@contextmanager
def file_lock(path, timeout=5.0):
    """Independent per-file lock. Keep checkpoints and last writable close serialized too."""
    touch_private(path)
    with path.open("r+b") as f:
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(f, fcntl.LOCK_UN)

        end = time.monotonic() + timeout
        while True:
            try:
                lock()
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EDEADLK, errno.EWOULDBLOCK):
                    raise
                if time.monotonic() >= end:
                    raise TimeoutError(f"timed out locking {path.name}") from exc
                time.sleep(0.01)
        try:
            yield
        finally:
            unlock()


@contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield db
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise


def meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE name=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(db, key, value):
    db.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value", (key, str(value)))


class Database:
    def __init__(self, directory, filename, schema, store_uuid=None, *, initialize=True):
        if sqlite3.sqlite_version_info < (3, 24):
            raise ValueError("managed keys require SQLite 3.24 or later")
        root = Path(directory)
        self.path = root / filename
        self.lock = root / (filename + ".lock")
        self.usage = filename == "usage.db"
        self.store_uuid = store_uuid
        if initialize:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if root.resolve() in (Path.home(), Path.cwd(), Path(root.resolve().anchor)):
                raise ValueError("use a dedicated auth directory")
            private(root, True)
            with self.write(create=True) as db:
                db.execute("CREATE TABLE IF NOT EXISTS meta(name TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)")
                if not meta(db, "store_uuid"):
                    set_meta(db, "store_uuid", store_uuid or uuid.uuid4().hex)
                    set_meta(db, "revision", 0)
                self.identify(db)
                for statement in schema:
                    db.execute(statement)
        else:
            private(root, True, enforce=False)
            private(self.path, enforce=False)
            with self.read():
                pass

    def identify(self, db):
        found = meta(db, "store_uuid")
        if not found or (self.store_uuid and self.store_uuid != found):
            raise ValueError("auth/usage store UUID mismatch")
        self.store_uuid = found

    def secure_sidecars(self, *, enforce=True):
        for suffix in ("-wal", "-shm"):
            path = Path(str(self.path) + suffix)
            for attempt in range(4):
                try:
                    private(path, enforce=enforce, sidecar=True)
                    break
                except FileNotFoundError:
                    # Last close can remove a sidecar between stat and verification.
                    if not path.is_symlink() and not path.exists():
                        break
                    if attempt == 3:
                        raise
                except OSError as exc:
                    # Windows can report sharing violation, delete pending or
                    # access denied during unlink. A persistent error is fatal.
                    if getattr(exc, "winerror", None) not in (5, 32, 303) or attempt == 3:
                        raise
                    time.sleep(0.01)

    @contextmanager
    def read(self):
        uri = self.path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
        try:
            db.row_factory = sqlite3.Row
            self.identify(db)
            self.secure_sidecars(enforce=False)
            yield db
        finally:
            db.close()

    @contextmanager
    def write(self, *, create=False, atomic=True):
        with file_lock(self.lock):
            if create:
                touch_private(self.path)
                self.secure_sidecars()
            db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA busy_timeout=5000")
                db.execute("PRAGMA wal_autocheckpoint=0")
                if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                    raise ValueError("WAL unavailable")
                db.execute("PRAGMA mmap_size=0")
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA synchronous=" + ("NORMAL" if self.usage else "FULL"))
                if self.usage:
                    db.execute("PRAGMA journal_size_limit=67108864")
                    db.execute("PRAGMA cache_size=-16384")
                self.secure_sidecars()
                if not create:
                    self.identify(db)
                if atomic:
                    with transaction(db):
                        self.secure_sidecars()
                        yield db
                else:
                    yield db
            finally:
                db.close()
                self.secure_sidecars()


SCHEMA = [
    """CREATE TABLE IF NOT EXISTS keys(
    key_id TEXT NOT NULL PRIMARY KEY, key_hash BLOB NOT NULL UNIQUE CHECK(length(key_hash)=32),
    name TEXT NOT NULL, scopes TEXT NOT NULL, created_at INTEGER NOT NULL, expires_at INTEGER,
    revoked_at INTEGER, max_concurrent INTEGER CHECK(max_concurrent>0),
    reserved_capacity INTEGER NOT NULL CHECK(reserved_capacity>=0), source TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS admin_audit_log(
    id INTEGER PRIMARY KEY, created_at INTEGER NOT NULL, actor TEXT NOT NULL,
    action TEXT NOT NULL, key_id TEXT NOT NULL)""",
]


class Denied(Exception):
    def __init__(self, code="invalid_api_key", status=401):
        super().__init__(code)
        self.code, self.status = code, status


@dataclass(frozen=True)
class KeyRecord:
    key_id: str
    key_hash: bytes
    name: str
    scopes: frozenset
    created_at: int
    expires_at: int | None = None
    revoked_at: int | None = None
    max_concurrent: int | None = None
    reserved_capacity: int = 0
    source: str = "local"

    def active(self):
        return self.revoked_at is None and (self.expires_at is None or self.expires_at > time.time())

    def require(self, *scopes):
        if self.revoked_at is not None:
            raise Denied("key_revoked")
        if not self.active():
            raise Denied("key_expired")
        if scopes and self.scopes.isdisjoint(scopes):
            raise Denied("insufficient_scope", 403)
        return self

    def public(self):
        return dict(
            key_id=self.key_id,
            name=self.name,
            scopes=sorted(self.scopes),
            created_at=self.created_at,
            expires_at=self.expires_at,
            revoked_at=self.revoked_at,
            max_concurrent=self.max_concurrent,
            reserved_capacity=self.reserved_capacity,
            source=self.source,
            active=self.active(),
        )


def record(row):
    return KeyRecord(**dict(dict(row), scopes=frozenset(row["scopes"].split(","))))


def digest(token, minimum=1):
    if not isinstance(token, str) or not minimum <= len(token) <= 512 or not TOKEN.fullmatch(token):
        raise Denied()
    return hashlib.sha256(token.encode("ascii")).digest()


def bootstrap():
    token = os.environ.pop("TUNDRA_ADMIN_KEY", None)
    os.environ.pop("STRATA_ADMIN_KEY", None)
    if token is not None:
        try:
            return KeyRecord(
                "env", digest(token, 24), "Environment", frozenset({"admin"}), int(time.time()), source="env"
            )
        except Denied:
            raise ValueError("TUNDRA_ADMIN_KEY must be 24..512 Bearer-safe ASCII characters") from None


def credential(headers, *, bearer_only=False):
    auth = headers.get_all("Authorization", [])
    other = headers.get_all("x-api-key", [])
    if len(auth) + len(other) != 1 or (bearer_only and other):
        hmac.compare_digest(DUMMY_32B, DUMMY_32B)
        raise Denied()
    if other:
        return other[0]
    if auth[0][:7].lower() != "bearer ":
        hmac.compare_digest(DUMMY_32B, DUMMY_32B)
        raise Denied()
    return auth[0][7:]


def policy(fields):
    if fields.keys() - {"name", "scopes", "expires_at", "max_concurrent", "reserved_capacity"}:
        raise ValueError("unknown key field")
    name = fields.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 128 or not name.isprintable():
        raise ValueError("name must be 1..128 printable characters")
    scopes = fields.get("scopes", ["inference"])
    if not isinstance(scopes, list) or not scopes or not all(isinstance(s, str) and s in SCOPES for s in scopes):
        raise ValueError("choose inference, read or admin scopes")
    maximum, reserved, expires = (
        fields.get("max_concurrent"),
        fields.get("reserved_capacity", 0),
        fields.get("expires_at"),
    )
    for value, lower in ((maximum, 1), (reserved, 0), (expires, 0)):
        if value is not None and (type(value) is not int or not lower <= value < 2**63):
            raise ValueError("invalid limit or expiry")
    if reserved is None or (maximum is not None and reserved > maximum) or (reserved and "inference" not in scopes):
        raise ValueError("invalid reservation")
    return name, ",".join(sorted(set(scopes))), expires, maximum, reserved


def random_id(n):
    return "".join(secrets.choice(ALPHABET) for _ in range(n))


class AuthStore(Database):
    def __init__(self, directory, *, initialize=True):
        super().__init__(directory, "auth.db", SCHEMA, initialize=initialize)
        if (self.path.parent / "usage.db").exists():
            # Check the pair even on an offline key mutation.
            Database(self.path.parent, "usage.db", (), self.store_uuid, initialize=False)

    def records(self):
        with self.read() as db:
            return [record(row) for row in db.execute("SELECT * FROM keys ORDER BY created_at,key_id")]

    def events(self, before=2**63 - 1):
        with self.read() as db:
            return [
                dict(r)
                for r in db.execute("SELECT * FROM admin_audit_log WHERE id<? ORDER BY id DESC LIMIT 100", (before,))
            ]

    def mutate(self, action, key_id=None, fields=None, *, actor="offline", slots=None, imports=None):
        """Rotate by revoking and issuing under one lock and revision. Never log key material."""
        now = int(time.time())
        with self.write() as db:

            def log(verb, target):
                db.execute(
                    "INSERT INTO admin_audit_log(created_at,actor,action,key_id) VALUES(?,?,?,?)",
                    (now, actor, verb, target),
                )

            def get(target):
                row = db.execute("SELECT * FROM keys WHERE key_id=?", (target,)).fetchone()
                if row is None:
                    raise KeyError(target)
                return record(row)

            def issue(data, token=None):
                name, scopes, expires, maximum, reserved = policy(data)
                kid = random_id(12)
                source = "import" if token is not None else "local"
                if token is None:
                    token = "sk-tundra-" + ("adm-" if "admin" in scopes else "") + kid + "-" + random_id(43)
                try:
                    hashed = digest(token)
                except Denied:
                    raise ValueError("static key is not Bearer-safe") from None
                db.execute(
                    "INSERT INTO keys VALUES(?,?,?,?,?,?,NULL,?,?,?)",
                    (kid, hashed, name, scopes, now, expires, maximum, reserved, source),
                )
                log(action, kid)
                result = get(kid).public()
                if source == "local":
                    result["key"] = token
                return result

            if action == "import":
                result = {"keys": [issue(data, token) for token, data in imports]}
            elif action == "create":
                result = issue(fields or {})
            else:
                old = get(key_id)
                if old.revoked_at is not None:
                    raise ValueError("key already revoked")
                changes = {
                    k: old.public()[k] for k in ("name", "scopes", "expires_at", "max_concurrent", "reserved_capacity")
                }
                changes.update(fields or {})
                if action == "update":
                    values = policy(changes)
                    if ("admin" in old.scopes) != ("admin" in values[1]):
                        raise ValueError("rotate to change admin class")
                    db.execute(
                        "UPDATE keys SET name=?,scopes=?,expires_at=?,max_concurrent=?,reserved_capacity=? WHERE key_id=?",
                        (*values, key_id),
                    )
                elif action in ("rotate", "revoke"):
                    db.execute("UPDATE keys SET revoked_at=? WHERE key_id=?", (now, key_id))
                else:
                    raise ValueError("unknown key action")
                log(action, key_id)
                result = issue(changes) if action == "rotate" else get(key_id).public()
            if slots is not None:
                validate_reservations([record(r) for r in db.execute("SELECT * FROM keys")], slots)
            set_meta(db, "revision", int(meta(db, "revision")) + 1)
            return result


def validate_reservations(records, slots):
    if sum(r.reserved_capacity for r in records if r.active()) > slots:
        raise ValueError("key reservations exceed engine slots")


class AuthCache:
    def __init__(self, store, env=None, changed=None):
        self.store, self.env, self.changed = store, env, changed
        self.stop = threading.Event()
        self.guard = threading.Lock()
        self.version = self.thread = None
        self.revision = -1
        self.last_ok = -math.inf
        self.rejected = 0
        self.identity = store.path.stat().st_ino
        self.reader = store.read()
        self.db = self.reader.__enter__()
        try:
            self.refresh()
        except BaseException:
            self.reader.__exit__(None, None, None)
            raise

    def refresh(self, force=False):
        with self.guard:
            if self.store.path.stat().st_ino != self.identity:
                raise ValueError("auth store replaced")
            version = self.db.execute("PRAGMA data_version").fetchone()[0]
            reloaded = force or version != self.version
            if reloaded:
                self.db.execute("BEGIN")
                try:
                    self.store.identify(self.db)
                    rev = int(meta(self.db, "revision"))
                    if rev < self.revision:
                        raise ValueError("auth revision moved backwards")
                    rows = [record(r) for r in self.db.execute("SELECT * FROM keys")]
                finally:
                    self.db.rollback()
                if self.env:
                    rows.append(self.env)
                self.by_id = MappingProxyType({r.key_id: r for r in rows})
                self.cache = MappingProxyType({r.key_hash: r for r in rows})
                self.revision = rev
                self.version = version
            active = [r for r in self.by_id.values() if r.active()]
            if self.changed and (reloaded or len(active) != self.active):
                self.changed(self.by_id)
            self.active = len(active)
            self.admin_until = max((r.expires_at or math.inf for r in active if "admin" in r.scopes), default=0)
            self.last_ok = time.monotonic()

    def start(self):
        def poll():
            while not self.stop.wait(0.5):
                try:
                    self.refresh()
                except (sqlite3.Error, OSError, ValueError):
                    continue

        self.thread = threading.Thread(target=poll, name="tundra-key-refresh", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        self.reader.__exit__(None, None, None)

    def stale(self):
        return time.monotonic() - self.last_ok >= 15

    def authenticate(self, token, *scopes):
        try:
            hashed = digest(token)
        except Denied:
            hmac.compare_digest(DUMMY_32B, DUMMY_32B)
            raise
        rec = self.cache.get(hashed)
        if not hmac.compare_digest(hashed, rec.key_hash if rec else DUMMY_32B) or rec is None:
            raise Denied()
        if self.stale():
            raise Denied("auth_unavailable", 503)
        return rec.require(*scopes)


class KeyLimits:
    """Queue before taking HTTP capacity. A blocked tenant cannot occupy another key's slot."""

    def __init__(self, slots):
        self.slots = slots
        self.cv = threading.Condition()
        self.policies = {}
        self.reservations = {}
        self.tickets = {}
        self.waiting = 0

    def reload(self, records):
        with self.cv:
            self.policies = records
            self.reservations = {k: r for k, r in records.items() if r.reserved_capacity and r.active()}
            self.cv.notify_all()

    def acquire(self, key_id, reserve, *, deadline=None, max_queue=None, cancelled=None):
        with self.cv:
            self.waiting += 1
            try:
                while True:
                    if cancelled and cancelled():
                        raise Denied("server_draining", 503)
                    rec = self.policies.get(key_id)
                    if rec is None:
                        raise Denied()
                    rec.require("inference")
                    used = collections.Counter(self.tickets.values())
                    previous = used[key_id]
                    used[key_id] += 1
                    capacity = self.slots()
                    reserved = 0
                    for k, p in self.reservations.items():
                        if p.active():
                            reserved += p.reserved_capacity
                            used[k] = max(used[k], p.reserved_capacity)
                    # A ticket release cannot open a slot when every slot belongs to other keys.
                    if reserved + int(not rec.reserved_capacity) > capacity:
                        raise Denied("rate_limit_exceeded", 429)
                    if (not rec.max_concurrent or previous < rec.max_concurrent) and sum(used.values()) <= capacity:
                        accepted = reserve()
                        if accepted is None:
                            raise Denied("server_draining", 503)
                        if accepted:
                            ticket = object()
                            self.tickets[ticket] = key_id
                            return ticket
                    if (
                        max_queue is not None
                        and self.waiting > max_queue
                        or deadline is not None
                        and time.monotonic() >= deadline
                    ):
                        raise Denied("rate_limit_exceeded", 429)
                    self.cv.wait(0.1)
            finally:
                self.waiting -= 1

    def release(self, ticket, release):
        with self.cv:
            if self.tickets.pop(ticket, None) is not None:
                release()
                self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            counts = collections.Counter(self.tickets.values())
            return [
                dict(
                    key_id=k,
                    name=p.name,
                    active=counts[k],
                    reserved_capacity=p.reserved_capacity,
                    max_concurrent=p.max_concurrent,
                )
                for k, p in self.policies.items()
            ]
