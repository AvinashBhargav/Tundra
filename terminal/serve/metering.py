"""Logical HTTP usage, native work and aggregate-only overflow accounting."""

from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, fields

from serve.auth_store import Database, meta, set_meta

HOUR, DAY = 3600, 86400


@dataclass(slots=True)
class MeterContext:
    endpoint: str
    model: str
    key_id: str = ""
    lora_sig: str = ""
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: int = field(default_factory=lambda: int(time.time()))
    http_status: int = 0
    stream: int = 0
    engine_runs: int = 0
    dispatched_to_engine: int = 0
    submitted_prompt_tokens: int = 0
    prompt_tokens: int | None = 0
    cached_prompt_tokens: int = 0
    prefill_complete: int = 1
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    native_generated_tokens: int = 0
    native_decode_ms: float = 0
    native_complete: int = 1
    ttft_ms: float | None = None
    duration_ms: float = 0
    finish_reason: str = "stop"
    _start: float = field(default_factory=time.monotonic)

    @staticmethod
    def prefill(submitted, segments, finish, vision):
        first = segments[0] if segments else {}
        # A later cancelled pass must not change the first pass's cache and image counts.
        interrupted = first.get("finish", finish) in ("cancel", "disconnect", "error", "timeout")
        read = first.get("prompt_read")
        if read is None and finish in ("cancel", "disconnect") and first.get("generated", 0) is None:
            # Admission finished, but an asynchronous slot drain still owns the native result.
            interrupted = True
        cached = first.get("reused") or 0
        size = (first.get("prompt_tokens") or submitted) if vision else submitted
        if interrupted:
            if read is None:
                return None, min(size, cached), False
            return min(size, cached + read), min(size, cached), cached + read >= size
        if read is not None:
            cached = max(cached, size - read)
        return size, min(size, cached), True

    def add_run(
        self, submitted, dispatched, segments, stats, n, thinking, finish, ttft, *, vision=False, complete=True
    ):
        self.submitted_prompt_tokens += submitted
        self.finish_reason = finish
        self.completion_tokens += n
        self.reasoning_tokens += thinking
        if not dispatched:
            return
        self.dispatched_to_engine = 1
        self.engine_runs += 1
        if self.engine_runs == 1 and ttft is not None:
            self.ttft_ms = ttft * 1000
        size, cached, read_all = self.prefill(submitted, segments, finish, vision)
        self.prefill_complete &= int(read_all)
        if size is None:
            self.prompt_tokens = None
        elif self.prompt_tokens is not None:
            self.prompt_tokens += size
        self.cached_prompt_tokens += cached
        self.native_generated_tokens += stats.get("generated") or sum(s.get("generated") or 0 for s in segments)
        self.native_decode_ms += stats.get("decode_ms") or sum(s.get("decode_ms") or 0 for s in segments)
        if (
            not complete
            or not segments
            or any(s.get("generated") is None or s.get("decode_ms") is None for s in segments)
        ):
            self.native_complete = 0

    def seal(self, disconnected=False):
        self.duration_ms = round((time.monotonic() - self._start) * 1000, 3)
        if disconnected or not self.http_status:
            self.finish_reason = "disconnect"
        elif self.http_status >= 400:
            self.finish_reason = (
                "rate_limited"
                if self.http_status == 429
                else "rejected"
                if self.http_status in (401, 403)
                else "invalid_request"
                if self.http_status < 500
                else "error"
            )
        return self


COLUMNS = tuple(f.name for f in fields(MeterContext) if not f.name.startswith("_"))
TEXT = {"request_id", "key_id", "model", "lora_sig", "endpoint", "finish_reason"}
TOTALS = (
    "requests",
    "prompt_tokens",
    "cached_prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "errors",
    "cancelled",
    "unknown_prefills",
    "native_generated_tokens",
    "native_decode_ms",
)
DIMENSIONS = ("key_id", "model", "lora_sig")
MEASURES = TOTALS + tuple("folded_" + k for k in TOTALS)


def column(name):
    kind = "TEXT" if name in TEXT else "REAL" if name.endswith("_ms") else "INTEGER"
    nullable = name in ("prompt_tokens", "ttft_ms")
    return (
        name
        + " "
        + kind
        + ("" if nullable else " NOT NULL")
        + (" UNIQUE" if name == "request_id" else "")
        + ("" if kind == "TEXT" else f" CHECK({name}>=0)")
    )


def rollup_sql(table, bucket):
    keys = bucket + ",key_id,model,lora_sig"
    ddl = (
        f"CREATE TABLE IF NOT EXISTS {table} ({bucket} INTEGER NOT NULL,"
        + ",".join(column(k) for k in DIMENSIONS + MEASURES)
        + f",PRIMARY KEY({keys})) WITHOUT ROWID"
    )
    add = (
        f"INSERT INTO {table} VALUES("
        + ",".join("?" for _ in range(4 + len(MEASURES)))
        + f") ON CONFLICT({keys}) DO UPDATE SET "
        + ",".join(f"{k}={k}+excluded.{k}" for k in MEASURES)
    )
    return ddl, add


HOURLY, ADD_HOUR = rollup_sql("usage_hourly", "bucket_hour")
DAILY, ADD_DAY = rollup_sql("usage_daily", "bucket_day")
SCHEMA = [
    "CREATE TABLE IF NOT EXISTS requests (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
    + ",".join(column(k) for k in COLUMNS)
    + ")",
    "CREATE INDEX IF NOT EXISTS request_time ON requests(created_at,seq)",
    "CREATE INDEX IF NOT EXISTS request_key ON requests(key_id,seq)",
    HOURLY,
    DAILY,
    "CREATE TABLE IF NOT EXISTS key_last_used(key_id TEXT PRIMARY KEY NOT NULL, last_used INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS overflow_receipts(flush_id TEXT PRIMARY KEY NOT NULL, created_at INTEGER NOT NULL)",
]
INSERT = (
    "INSERT INTO requests ("
    + ",".join(COLUMNS)
    + ") VALUES ("
    + ",".join("?" for k in COLUMNS)
    + ") ON CONFLICT(request_id) DO NOTHING"
)


def dimensions(event):
    return event.created_at // HOUR * HOUR, event.key_id, event.model, event.lora_sig


def delta(event):
    rate = event.native_complete and event.native_decode_ms > 0
    return [
        1,
        event.prompt_tokens or 0,
        event.cached_prompt_tokens,
        event.completion_tokens,
        event.reasoning_tokens,
        int(event.http_status >= 400 or event.finish_reason in ("error", "timeout")),
        int(event.http_status < 400 and event.finish_reason in ("cancel", "disconnect")),
        int(event.prompt_tokens is None),
        event.native_generated_tokens if rate else 0,
        event.native_decode_ms if rate else 0,
    ]


def merge(target, values):
    for i, n in enumerate(values):
        target[i] += n


def add(db, key, values, folded):
    hour, *dims = key
    row = (*dims, *values, *(values if folded else [0] * len(TOTALS)))
    db.execute(ADD_HOUR, (hour, *row))
    db.execute(ADD_DAY, (hour // DAY * DAY, *row))


def where(params, time_column):
    filters, values = [], []
    for k in DIMENSIONS:
        if params.get(k) is not None:
            filters.append(k + "=?")
            values.append(params[k])
    for k, op in (("from", ">="), ("to", "<")):
        if params.get(k) is not None:
            filters.append(time_column + op + "?")
            values.append(int(params[k]))
    return " AND ".join(filters) or "1", values


class UsageStore(Database):
    def __init__(self, auth, *, initialize=True):
        super().__init__(auth.path.parent, "usage.db", SCHEMA, auth.store_uuid, initialize=initialize)

    def flush(self, rows, folded, flush_id, lost=0):
        last_used = {}
        now = int(time.time())
        with self.write() as db:
            for event in rows:
                cur = db.execute(INSERT, tuple(getattr(event, k) for k in COLUMNS))
                if cur.rowcount == 1:
                    add(db, dimensions(event), delta(event), False)
                    last_used[event.key_id] = max(last_used.get(event.key_id, 0), event.created_at)
            if folded or lost:
                cur = db.execute(
                    "INSERT INTO overflow_receipts(flush_id,created_at) VALUES(?,?) ON CONFLICT(flush_id) DO NOTHING",
                    (flush_id, now),
                )
                if cur.rowcount == 1:
                    for key, (values, latest) in folded.items():
                        add(db, key, values, True)
                        last_used[key[1]] = max(last_used.get(key[1], 0), latest)
                    if lost:
                        set_meta(db, "losses", int(meta(db, "losses", 0)) + lost)
            for key, stamp in last_used.items():
                if key:
                    db.execute(
                        "INSERT INTO key_last_used VALUES(?,?) ON CONFLICT(key_id) DO UPDATE "
                        "SET last_used=excluded.last_used WHERE last_used<=excluded.last_used-60",
                        (key, stamp),
                    )

    def last_used(self):
        with self.read() as db:
            return dict(db.execute("SELECT * FROM key_last_used"))

    def prune(self, days=30, raw_bytes=1 << 30, hourly_days=400):
        now = int(time.time())
        result = {}
        for table, col, cutoff in (
            ("requests", "created_at", now - days * DAY),
            ("usage_hourly", "bucket_hour", (now - hourly_days * DAY) // HOUR * HOUR),
            ("overflow_receipts", "created_at", now - DAY * 30),
        ):
            result[table] = 0
            while True:
                with self.write() as db:
                    if table == "requests":
                        count = 0
                        try:
                            size = db.execute(
                                "SELECT sum(pgsize) FROM dbstat WHERE name IN "
                                "('requests','request_key','request_time','sqlite_autoindex_requests_1')"
                            ).fetchone()[0]
                        except sqlite3.OperationalError:
                            size = (
                                db.execute("PRAGMA page_count").fetchone()[0]
                                - db.execute("PRAGMA freelist_count").fetchone()[0]
                            ) * db.execute("PRAGMA page_size").fetchone()[0]
                        if size and size > raw_bytes:
                            total = db.execute("SELECT count(*) FROM requests").fetchone()[0]
                            count = min(5000, math.ceil(total * (size - raw_bytes) / size))
                        times = db.execute(
                            "SELECT seq,created_at FROM requests WHERE created_at<? OR ? "
                            "ORDER BY created_at,seq LIMIT 5000",
                            (cutoff, count > 0),
                        ).fetchall()
                        if count:
                            times = times[: max(count, sum(r[1] < cutoff for r in times))]
                        n = len(times)
                        if n:
                            db.execute("DELETE FROM requests WHERE (created_at,seq)<=(?,?)", tuple(reversed(times[-1])))
                            set_meta(
                                db, "raw_from", max(int(meta(db, "raw_from", 0)), times[-1][1] // HOUR * HOUR + HOUR)
                            )
                    elif table == "usage_hourly":
                        n = db.execute(
                            "DELETE FROM usage_hourly WHERE (bucket_hour,key_id,model,lora_sig) IN "
                            "(SELECT bucket_hour,key_id,model,lora_sig FROM usage_hourly "
                            "WHERE bucket_hour<? LIMIT 5000)",
                            (cutoff,),
                        ).rowcount
                        if n:
                            set_meta(db, "hourly_from", max(int(meta(db, "hourly_from", 0)), cutoff))
                    else:
                        n = db.execute(
                            "DELETE FROM overflow_receipts WHERE rowid IN "
                            "(SELECT rowid FROM overflow_receipts WHERE created_at<? LIMIT 5000)",
                            (cutoff,),
                        ).rowcount
                    result[table] += n
                if n < 5000:
                    break
        self.checkpoint("PASSIVE")
        return result

    def checkpoint(self, mode):
        if mode not in ("PASSIVE", "TRUNCATE"):
            raise ValueError("invalid checkpoint mode")
        with self.write(atomic=False) as db:
            db.execute("PRAGMA optimize")
            return tuple(db.execute(f"PRAGMA wal_checkpoint({mode})").fetchone())

    def vacuum(self):
        with self.write(atomic=False) as db:
            db.execute("VACUUM")
        return {"checkpoint": self.checkpoint("TRUNCATE")}

    def verify(self):
        errors, checked = [], 0
        with self.read() as db:
            db.execute("BEGIN")
            start = max(int(meta(db, k, 0)) for k in ("raw_from", "hourly_from"))
            losses = int(meta(db, "losses", 0))
            # Merge sorted streams. Missing rollup rows must count as errors too.
            raw = db.execute(
                """SELECT created_at/3600*3600 AS h,key_id,model,lora_sig,count(*),
                sum(coalesce(prompt_tokens,0)),sum(cached_prompt_tokens),sum(completion_tokens),
                sum(reasoning_tokens),sum(http_status>=400 OR finish_reason IN ('error','timeout')),
                sum(http_status<400 AND finish_reason IN ('cancel','disconnect')),sum(prompt_tokens IS NULL),
                sum(CASE WHEN native_complete AND native_decode_ms>0 THEN native_generated_tokens ELSE 0 END),
                sum(CASE WHEN native_complete AND native_decode_ms>0 THEN native_decode_ms ELSE 0 END)
                FROM requests WHERE created_at>=? GROUP BY h,key_id,model,lora_sig ORDER BY 1,2,3,4""",
                (start,),
            )
            row = next(raw, None)
            for bucket in db.execute("SELECT * FROM usage_hourly WHERE bucket_hour>=? ORDER BY 1,2,3,4", (start,)):
                while row and row[:4] < bucket[:4]:
                    errors.append(row[:4])
                    row = next(raw, None)
                values = [0] * len(TOTALS)
                if row and row[:4] == bucket[:4]:
                    values = row[4:]
                    row = next(raw, None)
                if any(
                    not math.isclose(bucket[k], values[i] + bucket["folded_" + k], rel_tol=1e-12)
                    for i, k in enumerate(TOTALS)
                ):
                    errors.append(bucket[:4])
                checked += 1
            if row:
                errors.append(row[:4])
                errors.extend(r[:4] for r in raw)
        return dict(
            ok=not errors,
            checked=checked,
            mismatches=len(errors),
            examples=errors[:20],
            incomplete=bool(start or losses or errors),
            pruned_before=start,
            totals_dropped_db_error=losses,
        )

    def page(self, params):
        filters, values = where(params, "created_at")
        limit = min(500, max(1, int(params.get("limit", 50))))
        if params.get("cursor"):
            filters += " AND seq<?"
            values.append(int(params["cursor"]))
        if params.get("request_id"):
            filters += " AND request_id=?"
            values.append(params["request_id"])
        with self.read() as db:
            rows = [
                dict(r)
                for r in db.execute(
                    f"SELECT * FROM requests WHERE {filters} ORDER BY seq DESC LIMIT ?", (*values, limit + 1)
                )
            ]
        return {"requests": rows[:limit], "next_cursor": rows[limit - 1]["seq"] if len(rows) > limit else None}

    def summary(self, params, series=False):
        daily = params.get("interval") == "day"
        table, col = ("usage_daily", "bucket_day") if daily else ("usage_hourly", "bucket_hour")
        filters, values = where(params, col)
        sums = ",".join(f"coalesce(sum({k}),0) as {k}" for k in MEASURES)
        with self.read() as db:

            def grouped(key, order):
                return [
                    dict(r)
                    for r in db.execute(
                        f"SELECT {key},{sums} FROM {table} WHERE {filters} GROUP BY {key} ORDER BY {order}", values
                    )
                ]

            result = dict(db.execute(f"SELECT {sums} FROM {table} WHERE {filters}", values).fetchone())
            if series:
                result["series"] = grouped(col, col)
            else:
                for dim in ("key_id", "model"):
                    result["top_" + dim] = grouped(dim, "completion_tokens DESC LIMIT 10")
            result["native_tok_s"] = (
                1000 * result["native_generated_tokens"] / result["native_decode_ms"]
                if result["native_decode_ms"]
                else None
            )
            result["incomplete"] = bool(
                meta(db, "losses") or (not daily and int(meta(db, "hourly_from", 0)) > int(params.get("from", 0)))
            )
            return result

    def incomplete(self, params):
        # A range that starts inside a folded hour may be missing details from that hour.
        bounds = dict(params)
        if bounds.get("from") is not None:
            bounds["from"] = int(bounds["from"]) // HOUR * HOUR
        filters, args = where(bounds, "bucket_hour")
        with self.read() as db:
            retained = max(int(meta(db, k, 0)) for k in ("raw_from", "hourly_from"))
            return bool(
                meta(db, "losses")
                or retained > int(params.get("from", 0))
                or db.execute(
                    f"SELECT 1 FROM usage_hourly WHERE {filters} AND folded_requests>0 LIMIT 1", args
                ).fetchone()
            )

    def export(self, params, incomplete=False):
        csv_mode = params.get("format") == "csv"
        incomplete = incomplete or self.incomplete(params)
        output = io.StringIO()
        writer = csv.writer(output)
        if csv_mode:
            writer.writerow((*COLUMNS, "incomplete"))
            yield output.getvalue()
        query = dict(params, limit=500)
        while True:
            page = self.page(query)
            for row in page["requests"]:
                row.pop("seq")
                row["incomplete"] = incomplete
                if csv_mode:
                    output.seek(0)
                    output.truncate()
                    writer.writerow(safe_csv(row[k]) for k in (*COLUMNS, "incomplete"))
                    yield output.getvalue()
                else:
                    yield json.dumps(row, ensure_ascii=False) + "\n"
            if page["next_cursor"] is None:
                return
            query["cursor"] = page["next_cursor"]


def safe_csv(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


class Writer:
    def __init__(self, store, *, queue_size=4096, strict=False):
        self.store, self.capacity, self.strict = store, queue_size, strict
        self.cv = threading.Condition()
        self.queue = deque()
        self.overflow_rollups = {}
        self.folded = self.unreported = self.pending = 0
        with store.read() as db:
            self.previous_losses = int(meta(db, "losses", 0))
        self.lost = self.previous_losses
        self.detached = self.buffered = 0
        self.error = None
        self.deadline = None
        self.warn_at = 0
        self.thread = threading.Thread(target=self.run, name="tundra-meter-writer", daemon=True)

    def health(self):
        with self.cv:
            return dict(
                enabled=True,
                queue_depth=len(self.queue),
                queue_capacity=self.capacity,
                overflow_buckets=len(self.overflow_rollups) + self.detached,
                folded=self.folded,
                pending=self.pending,
                totals_dropped_db_error=self.lost,
                incomplete=bool(self.lost),
                last_error=self.error,
                strict_metering=self.strict,
            )

    def available(self):
        with self.cv:
            return not self.strict or (not self.error and len(self.queue) < self.capacity and self.thread.is_alive())

    def record(self, event):
        with self.cv:
            late = self.deadline is not None
            if late:
                self.lost += 1
            elif len(self.queue) < self.capacity:
                self.queue.append(event)
            else:
                key = dimensions(event)
                if key in self.overflow_rollups or len(self.overflow_rollups) + self.detached < 4096:
                    values, stamp = self.overflow_rollups.get(key, ([0] * len(TOTALS), 0))
                    merge(values, delta(event))
                    self.overflow_rollups[key] = values, max(stamp, event.created_at)
                    self.buffered += 1
                    self.folded += 1
                else:
                    self.lost += 1
                    self.unreported += 1
            if len(self.queue) >= 64 or self.overflow_rollups:
                self.cv.notify()

        if late:
            # The writer may already have drained and exited. Serialize the loss
            # with its final flush without keeping the queue condition locked.
            try:
                self.store.flush([], {}, uuid.uuid4().hex, 1)
                self.warn("late event after shutdown")
            except (OSError, sqlite3.Error, ValueError, OverflowError) as exc:
                self.warn("could not persist late loss: " + type(exc).__name__)

    def warn(self, message):
        if time.monotonic() >= self.warn_at:
            print(
                f"[tundra] WARNING: metering {message}, totals_dropped_db_error={self.lost}",
                file=sys.stderr,
                flush=True,
            )
            self.warn_at = time.monotonic() + 30

    def run(self):
        maintenance = 0
        batch = None
        while True:
            with self.cv:
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    missing = self.pending + len(self.queue) + self.buffered
                    self.lost += missing
                    self.unreported += missing + (batch[3] if batch else 0)
                    break
                if batch is None:
                    if self.deadline is None and len(self.queue) < 64:
                        self.cv.wait(0.25)
                    if self.queue or self.overflow_rollups or self.unreported:
                        rows = [self.queue.popleft() for _ in range(min(64, len(self.queue)))]
                        batch = rows, self.overflow_rollups, uuid.uuid4().hex, self.unreported
                        self.detached = len(self.overflow_rollups)
                        self.pending = len(rows) + self.buffered
                        self.overflow_rollups, self.unreported, self.buffered = {}, 0, 0
                    elif self.deadline is not None:
                        break
            try:
                if batch:
                    self.store.flush(*batch)
                    batch = None
                    with self.cv:
                        self.pending = self.detached = 0
                        self.error = None
                if time.monotonic() >= maintenance and self.deadline is None:
                    self.store.prune()
                    maintenance = time.monotonic() + HOUR
                    self.error = None
                if self.lost > self.previous_losses:
                    self.warn("lost totals")
            except (OSError, sqlite3.Error, ValueError, OverflowError) as exc:
                self.error = type(exc).__name__
                self.warn("write failed: " + self.error)
                time.sleep(0.25)
        try:
            if self.unreported:
                self.store.flush([], {}, uuid.uuid4().hex, self.unreported)
            if self.store.checkpoint("TRUNCATE")[0]:
                self.warn("checkpoint busy")
        except (OSError, sqlite3.Error, ValueError):
            self.warn("checkpoint failed")

    def close(self, timeout=10):
        with self.cv:
            self.deadline = time.monotonic() + timeout
            self.cv.notify()
        self.thread.join(timeout + 5.5)
        if self.lost > self.previous_losses or self.thread.is_alive():
            print(f"[tundra] WARNING: metering shutdown {self.health()}", file=sys.stderr, flush=True)
