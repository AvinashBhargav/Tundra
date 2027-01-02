import json
import socket
import sqlite3
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from serve import server
from serve.auth_store import AuthStore
from serve.metering import (
    DAY,
    HOUR,
    MeterContext,
    UsageStore,
    Writer,
    delta,
    dimensions,
    safe_csv,
)
from serve.test_admin_api import API, CHAT, PROMPT, running
from serve.test_admin_api import live_server as live_server
from serve.test_parallel import FAKE_BATCH


def test_sealing_protocols(live):
    call = live.call
    for i, options in enumerate(({}, {"stream": True}, {"stream": True, "stream_options": {"include_usage": True}})):
        code, body, h = call("POST", CHAT, "inference", {**PROMPT, **options})
        assert code == 200 and len(h["X-Request-Id"]) == 32
        if i:
            chunks = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
            assert bool(chunks[-1]["choices"]) == (i == 1)
            body = chunks[-1]
        row = live.wait(i + 1)[0]
        assert row["request_id"] == h["X-Request-Id"] and row["engine_runs"] == 1
        assert row["completion_tokens"] == body["usage"]["completion_tokens"] > 0
        assert row["prompt_tokens"] == body["usage"]["prompt_tokens"]
        assert row["reasoning_tokens"] == body["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0
        assert row["reasoning_tokens"] == live.svc.history[-1]["reasoning_tokens"]
    assert live.svc.totals["reasoning_tokens"] == 3 * row["reasoning_tokens"]
    for path, data in [
        ("/v1/messages", {**PROMPT, "model": "m"}),
        ("/v1/completions", {"prompt": "hello"}),
        ("/v1/responses", {"model": "m", "input": "hello"}),
    ]:
        status, body, h = call("POST", path, "inference", data)
        assert status == 200, body
        assert h["X-Request-Id"]
    assert all(r["engine_runs"] == 1 for r in live.wait(6))


def test_early_errors_are_metered(live):
    for path, body, key, expected in [
        (CHAT, PROMPT, None, 401),
        ("/completion", {}, "read", 403),
        (CHAT, b"bad json", "inference", 400),
        ("/v1/images/generations", {}, "inference", 404),
    ]:
        code, _, h = live.call("POST", path, key, body)
        assert code == expected and len(h["X-Request-Id"]) == 32
    assert live.call("POST", CHAT, "inference", b"xyz\r\n", {"Transfer-Encoding": "chunked"})[0] == 400
    rows = live.wait(5)
    assert sorted(r["http_status"] for r in rows) == [400, 400, 401, 403, 404]
    assert not any(r["prompt_tokens"] or r["completion_tokens"] for r in rows)
    assert live.manager.usage.verify()["ok"]


def test_title_without_native_work(live, monkeypatch):
    from serve import responses

    monkeypatch.setattr(live.svc, "codex_thread_titles", True)
    monkeypatch.setattr(responses, "_turn_body", lambda req: {"thread_source": "thread_title"})
    code, body, h = live.call("POST", "/v1/responses", "inference", {"model": "m", "input": "hello"})
    assert code == 200 and body["usage"]["total_tokens"] == 0
    row = live.wait(1)[0]
    assert row["finish_reason"] == "title" and row["engine_runs"] == 0


def test_mcp_rounds(tmp_path, monkeypatch):
    from serve.test_mcp import McpHub, ScriptedEngine, call_script, stdio

    monkeypatch.setenv("FAKE_MCP_LOG", str(tmp_path / "tools.jsonl"))
    hub = McpHub({"fake": stdio()}, {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
    hub.start(wait=True)
    engine = ScriptedEngine(server.ByteTokenizer(), [call_script("fake__echo", text="abc"), "</think>\n\nOK"])
    try:
        with running(tmp_path / "auth", engine=engine) as c:
            c.svc.mcp = hub
            code, body, _ = c.call("POST", CHAT, "admin,inference", {**PROMPT, "tundra_mcp": True, "max_tokens": 512})
            assert code == 200, body
            row = c.wait(1)[0]
            assert row["engine_runs"] == len(engine.prompts) == 2
            usage = body["usage"]
            assert row["prompt_tokens"] == sum(map(len, engine.prompts)) == usage["prompt_tokens"]
            assert row["completion_tokens"] == usage["completion_tokens"] == c.svc.totals["output_tokens"]
            assert row["reasoning_tokens"] == usage["completion_tokens_details"]["reasoning_tokens"]
            assert row["ttft_ms"] is not None
    finally:
        hub.close()


def fake(tmp_path, parallel):
    script = tmp_path / "native.py"
    script.write_text(FAKE_BATCH)
    real = server.subprocess.Popen
    with mock.patch.object(
        server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)
    ):
        return server.StrataEngine(
            "strata", ["--log", str(tmp_path / "protocol"), *(["--batch", "2", "--readfield"] if parallel else [])]
        )


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_tcp_disconnect(tmp_path, parallel, reset, monkeypatch):
    engine = fake(tmp_path, parallel)
    if parallel:
        # Exercise a real batch slot, even when there is no second client.
        monkeypatch.setattr(engine, "_turn_in_slot", lambda *args, **kwargs: True)
        monkeypatch.setattr(engine, "_may_go_solo", lambda *args, **kwargs: False)
    try:
        with running(tmp_path / "auth", engine=engine) as c:
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": "LONGREPLY"}],
                    "max_tokens": 100,
                    "stream": True,
                    "reasoning_effort": "none",
                }
            ).encode()
            sock = socket.create_connection(("127.0.0.1", c.port), timeout=6)
            token = c.keys["inference"]["key"]
            sock.sendall(
                (
                    f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{c.port}\r\nAuthorization: Bearer {token}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            data = b""
            while b'"content": "' not in data:
                piece = sock.recv(4096)
                assert piece, data
                data += piece
            assert b"X-Request-Id:" in data
            if reset:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            else:
                sock.shutdown(socket.SHUT_WR)
            sock.close()
            row = c.wait(1)[0]
            assert row["finish_reason"] == "disconnect"
            assert row["dispatched_to_engine"] and 0 < row["completion_tokens"] < 55
            assert c.svc.admission_reserved == 0 and not c.manager.limits.tickets
            assert (tmp_path / "protocol").read_text().startswith("BGEN " if parallel else "GEN ")
            if parallel:
                assert not row["native_complete"]
            else:
                assert row["prefill_complete"] == 0 and row["prompt_tokens"] is None
    finally:
        engine.close()


def test_cancel_before_dispatch(tmp_path, monkeypatch):
    engine = fake(tmp_path, True)

    def waiting(cancel, *args, **kwargs):
        cancel.set()
        yield None
        return False

    monkeypatch.setattr(engine, "_take_control", waiting)
    try:
        with running(tmp_path / "auth", engine=engine) as c:
            c.call("POST", CHAT, "inference", PROMPT)
            row = c.wait(1)[0]
            assert row["submitted_prompt_tokens"] > 0
            assert row["prompt_tokens"] == row["engine_runs"] == row["dispatched_to_engine"] == 0
    finally:
        engine.close()


def test_native_and_first_read():
    pending = [{"finish": "length", "generated": None, "decode_ms": None}]
    assert MeterContext.prefill(30, pending, "disconnect", False) == (None, 0, False)
    event = MeterContext(CHAT, "model")
    event.add_run(
        10,
        True,
        [{"finish": "stop", "prompt_read": 30, "prompt_tokens": 50}, {"finish": "cancel"}],
        {"generated": 8, "decode_ms": 120},
        5,
        2,
        "disconnect",
        0.2,
        vision=True,
    )
    assert (event.prompt_tokens, event.cached_prompt_tokens, event.ttft_ms) == (50, 20, 200)
    event.add_run(17, True, [{"finish": "cancel"}], {}, 3, 1, "cancel", 0.8)
    assert event.prompt_tokens is None and not event.prefill_complete
    assert (event.engine_runs, event.completion_tokens, event.reasoning_tokens, event.ttft_ms) == (2, 8, 3, 200)
    assert not event.native_complete and delta(event)[-2:] == [0, 0]


def test_idempotent_replay_and_partial_prune(tmp_path):
    auth = AuthStore(tmp_path)
    store = UsageStore(auth)
    r = MeterContext(CHAT, "model", "client", completion_tokens=3, native_generated_tokens=11, native_decode_ms=100)
    folded = {dimensions(r): (delta(r), r.created_at)}
    with auth.read() as db:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        for _ in range(2):
            store.flush([r, r], folded, "retry")
        assert db.execute("PRAGMA data_version").fetchone()[0] == version
    assert store.summary({})["requests"] == 2
    assert store.summary({})["folded_completion_tokens"] == 3
    assert store.summary({})["native_tok_s"] == 110
    assert store.summary({"interval": "day"})["completion_tokens"] == 6
    assert store.last_used()["client"] == r.created_at
    assert store.verify()["ok"] and store.incomplete({})
    assert store.incomplete({"from": r.created_at // HOUR * HOUR + 1})
    with pytest.raises(sqlite3.IntegrityError):
        store.flush([MeterContext(CHAT, "model", completion_tokens=-1)], {}, "bad")
    old = MeterContext(CHAT, "model", created_at=r.created_at - 31 * DAY)
    store.flush([old], {}, "old")
    assert store.prune()["requests"] == 1
    verdict = store.verify()
    assert verdict["incomplete"] and verdict["ok"] and verdict["checked"] == 1
    assert verdict["pruned_before"] == old.created_at // HOUR * HOUR + HOUR
    with store.write() as db:
        db.execute("UPDATE usage_hourly SET requests=requests+1 WHERE bucket_hour>=?", (verdict["pruned_before"],))
    assert not store.verify()["ok"]
    store.prune(raw_bytes=0)
    assert not store.page({})["requests"] and store.summary({"interval": "day"})["requests"] == 3


def test_overflow_limits_and_recovery(tmp_path):
    store = UsageStore(AuthStore(tmp_path))
    writer = Writer(store, queue_size=1)
    for i in range(4099):
        writer.record(MeterContext(CHAT, "model", str(i)))
    assert writer.health()["overflow_buckets"] == 4096 and writer.lost == 2 and writer.available()
    writer.thread.start()
    writer.close()
    assert store.verify()["incomplete"] and store.verify()["ok"]
    assert Writer(store).health()["totals_dropped_db_error"] == 2
    assert store.summary({})["requests"] == 4097 and store.summary({})["folded_requests"] == 4096
    assert '"incomplete": true' in next(store.export({}))


@pytest.mark.parametrize("strict", [True, False])
def test_disk_failure_admission(tmp_path, strict, monkeypatch):
    with running(tmp_path, strict_metering=strict) as c:
        m = c.manager
        flush = m.usage.flush
        attempted = threading.Event()

        def unavailable(*args):
            attempted.set()
            raise sqlite3.OperationalError("full")

        monkeypatch.setattr(m.usage, "flush", unavailable)
        assert c.call("POST", CHAT, "inference", PROMPT)[0] == 200
        assert attempted.wait(2)
        time.sleep(0.01)
        status, result, h = c.call("POST", CHAT, "inference", PROMPT)
        assert status == (503 if strict else 200)
        if strict:
            assert result["error"]["code"] == "metering_unavailable"
        assert c.call("GET", API + "health", "admin")[1]["metering"]["last_error"]
        monkeypatch.setattr(m.usage, "flush", flush)
        c.wait(2)
        assert m.usage.verify()["ok"]


def test_64_producers_and_shutdown(tmp_path):
    store = UsageStore(AuthStore(tmp_path))
    writer = Writer(store, queue_size=64)
    writer.thread.start()
    gate = threading.Barrier(64)

    def worker(index):
        gate.wait(timeout=10)
        for i in range(32):
            writer.record(MeterContext(CHAT, "model", str(index), completion_tokens=i))

    with ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(worker, range(64)))
    writer.close()
    assert not writer.thread.is_alive()
    result = store.summary({})
    assert result["requests"] == 2048 and result["completion_tokens"] == 64 * sum(range(32))
    assert store.verify()["ok"] and writer.lost == 0
    for char in "=+-@":
        assert safe_csv(" \t" + char + "cmd").startswith("'")


def test_raw_completion_and_images(live, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from urllib.parse import urlsplit

    from serve import images

    engine = live.svc.engine
    live.svc.model_arch = "hy4-flash"
    engine.info["hy4_flash_raw_completion"] = True

    def generate(ids, count, sampling, cancel):
        yield 65
        engine.last = dict(generated=1, prompt_tokens=len(ids), prompt_ms=1.0, decode_ms=2.0, finish="length")

    monkeypatch.setattr(engine, "generate", generate)
    status, result, headers = live.call("POST", "/completion", "inference", {"prompt": "test", "n_predict": 1})
    assert status == 200 and result["content"] == "A"
    row = live.wait(1)[0]
    assert row["request_id"] == headers["X-Request-Id"]
    assert row["native_complete"] and row["completion_tokens"] == row["native_generated_tokens"] == 1
    gen = images.ImageGen(
        {"out_dir": str(tmp_path / "png"), "exe": "fake", "diffusion_model": "fake", "vae": "fake", "llm": "fake"}
    )
    monkeypatch.setattr(images, "gpu_turn", lambda *args: nullcontext("mock"))
    monkeypatch.setattr(gen, "run", lambda *args: ([b"image data"], {"seconds": 1}))
    live.svc.images = gen
    status, body, _ = live.call(
        "POST", "/v1/images/generations", "inference", {"prompt": "image", "response_format": "url"}
    )
    assert status == 200, body
    link = urlsplit(body["data"][0]["url"]).path
    assert live.call("GET", link)[:2] == (200, b"image data")
    assert live.call("GET", link.removesuffix(".png"))[:2] == (200, b"image data")
    assert live.wait(2)[0]["model"] == gen.model
    live.manager.options["image_urls"] = False
    assert live.call("GET", link)[0] == 404


def test_handler_barrier_and_no_metering(tmp_path):
    with running(tmp_path / "off", metering=False) as c:
        assert c.call("POST", CHAT, "inference", PROMPT)[0] == 200
        assert c.manager.writer is None and not (tmp_path / "off" / "usage.db").exists()
    engine = server.MockEngine(server.ByteTokenizer(), "hello", delay_s=0.05)
    with running(tmp_path / "barrier", engine=engine) as c:
        with ThreadPoolExecutor(max_workers=1) as pool:
            response = pool.submit(c.call, "POST", CHAT, "inference", PROMPT)
            deadline = time.monotonic() + 2
            while not c.manager.active and time.monotonic() < deadline:
                time.sleep(0.005)
            assert c.manager.active
            c.manager.close()
            assert response.result()[0] == 200
        assert c.manager.usage.summary({})["requests"] == 1


@pytest.mark.parametrize("days", [0, 10])
def test_hourly_prune_keeps_boundary_and_watermark(tmp_path, monkeypatch, days):
    from serve.auth_store import meta

    store = UsageStore(AuthStore(tmp_path))
    now = 20000 * DAY + HOUR // 2
    monkeypatch.setattr(time, "time", lambda: now)
    cutoff = now - days * DAY
    keep = MeterContext(CHAT, "m", created_at=cutoff)
    previous = MeterContext(CHAT, "m", created_at=cutoff - HOUR)
    store.flush([keep, previous], {}, "first")
    result = store.prune(days=days, hourly_days=days)
    assert result["requests"] == result["usage_hourly"] == 1
    assert store.page({})["requests"][0]["request_id"] == keep.request_id
    assert store.summary({})["requests"] == 1
    assert store.verify()["ok"] and store.verify()["checked"] == 1
    store.flush([MeterContext(CHAT, "m", created_at=now - 401 * DAY)], {}, "second")
    assert store.prune(days=days, hourly_days=400)["usage_hourly"] == 1
    with store.read() as db:
        assert int(meta(db, "hourly_from")) == cutoff // HOUR * HOUR
    assert store.verify()["ok"]


@pytest.mark.parametrize("failure", [server.EngineDied, server.QueueWaitExpired, ValueError])
def test_anthropic_stream_failure(live, monkeypatch, failure):
    def events(*args, **kwargs):
        yield "message_start", {"type": "message_start"}
        raise failure("stream interrupted")

    monkeypatch.setattr(server, "anthropic_events", events)
    code, wire, _ = live.call("POST", "/v1/messages", "inference", {**PROMPT, "model": "m", "stream": True})
    assert code == 200 and b"event: message_start" in wire and b"event: error" in wire
    error = json.loads(wire.split(b"event: error\ndata: ")[1])["error"]
    if failure == server.QueueWaitExpired:
        assert error["code"] == "queue_wait_timeout" and error["type"] == "rate_limit_error"
    else:
        assert error["type"] == "api_error"
    assert live.wait(1)[0]["finish_reason"] == "error"
    assert live.manager.usage.summary({})["errors"] == 1
    assert live.manager.usage.verify()["ok"]


def test_anthropic_error_write_on_closed_connection(live):
    handler = object.__new__(server.make_handler(live.svc))
    handler.meter = MeterContext("/v1/messages", "m", http_status=200)
    handler.wfile = mock.Mock()
    handler.wfile.write.side_effect = BrokenPipeError()
    handler._anthropic_failed("timeout", "rate_limit_error", code="queue_wait_timeout")
    assert handler.disconnected and handler.meter.finish_reason == "error"
    assert handler.meter.seal(handler.disconnected).finish_reason == "disconnect"


def test_timeout_counts_as_error_after_http_200(tmp_path):
    store = UsageStore(AuthStore(tmp_path))
    event = MeterContext(CHAT, "m", http_status=200, finish_reason="timeout")
    store.flush([event], {dimensions(event): (delta(event), event.created_at)}, "timeout")
    assert store.summary({})["errors"] == 2
    assert store.summary({"interval": "day"})["folded_errors"] == 1
    assert store.verify()["ok"]


@pytest.mark.parametrize("reset", [False, True])
def test_disconnect_while_waiting_for_ticket(live, reset):
    limits = live.manager.limits
    key = live.keys["inference"]
    ticket = limits.acquire(key["key_id"], live.svc.reserve_inference)
    try:
        with socket.create_connection(("127.0.0.1", live.port), timeout=3) as sock:
            body = json.dumps(PROMPT).encode()
            sock.sendall(
                (
                    f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{live.port}\r\nAuthorization: Bearer {key['key']}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            deadline = time.monotonic() + 2
            while not limits.waiting and time.monotonic() < deadline:
                time.sleep(0.01)
            assert limits.waiting == 1
            if reset:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            else:
                sock.shutdown(socket.SHUT_WR)
        row = live.wait(1)[0]
        assert limits.waiting == 0 and list(limits.tickets) == [ticket]
        assert row["finish_reason"] == "disconnect" and not row["dispatched_to_engine"]
        assert row["prompt_tokens"] == row["completion_tokens"] == 0
        assert not live.svc.engine.seen_sampling
    finally:
        limits.release(ticket, live.svc.release_inference)


def test_shutdown_cancels_and_closes_engine_before_writer(tmp_path, monkeypatch):
    from serve.admin_api import Managed

    auth = AuthStore(tmp_path)
    key = auth.mutate("create", fields={"name": "test"})
    entered, released = threading.Event(), threading.Event()
    order = []
    original_close = Managed.close
    original_generate = server.MockEngine.generate
    cancellations = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        cancellations.append(cancel)
        entered.set()
        if not released.wait(4):
            raise ValueError("engine still running")
        yield from original_generate(self, ids, max_new, sampling, cancel, embeddings)

    def stop_engine(engine):
        order.append(("engine", cancellations[0].is_set()))
        released.set()

    def stop_writer(manager):
        order.append(("writer", manager.writer.thread.is_alive()))
        original_close(manager)

    monkeypatch.setattr(server.MockEngine, "generate", generate)
    monkeypatch.setattr(server.MockEngine, "close", stop_engine, raising=False)
    monkeypatch.setattr(Managed, "close", stop_writer)
    monkeypatch.setattr(server.Service, "start_telemetry", lambda self: None)
    with socket.socket() as sock:

        def interrupt(kind, payload):
            if kind != "ready":
                return
            port = payload["bound_port"]
            sock.connect(("127.0.0.1", port))
            body = json.dumps(PROMPT).encode()
            sock.sendall(
                (
                    f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key['key']}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            assert entered.wait(3)
            raise KeyboardInterrupt

        args = ["--engine", "mock", "--port", "0", "--auth-dir", str(tmp_path)]
        assert server.main(args, lifecycle_event=interrupt) == 0
    assert order == [("engine", True), ("writer", True)]
    store = UsageStore(auth, initialize=False)
    assert store.summary({})["requests"] == 1
    assert not store.verify()["totals_dropped_db_error"]


def test_late_records_persist_losses_after_shutdown(tmp_path, monkeypatch):
    auth = AuthStore(tmp_path)
    writer = Writer(UsageStore(auth))
    checkpoint = writer.store.checkpoint
    finishing, resume = threading.Event(), threading.Event()

    def pause_checkpoint(mode):
        if mode == "TRUNCATE":
            finishing.set()
            resume.wait(4)
        return checkpoint(mode)

    monkeypatch.setattr(writer.store, "checkpoint", pause_checkpoint)
    writer.thread.start()
    with ThreadPoolExecutor(1) as pool:
        close = pool.submit(writer.close)
        try:
            assert finishing.wait(3) and writer.thread.is_alive()
            writer.record(MeterContext(CHAT, "m"))
        finally:
            resume.set()
        close.result()
    assert not writer.thread.is_alive()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(writer.record, [MeterContext(CHAT, "m") for _ in range(4)]))
    reopened = UsageStore(auth, initialize=False)
    result = reopened.verify()
    assert result["incomplete"] and reopened.incomplete({})
    assert writer.lost == result["totals_dropped_db_error"] == Writer(reopened).lost == 5


def test_nonfinite_retry_includes_native_decode(tmp_path):
    from serve.test_request_accounting import NonFiniteOnceEngine

    engine = NonFiniteOnceEngine(server.ByteTokenizer())
    with running(tmp_path, engine=engine) as c:
        status, response, _ = c.call("POST", CHAT, "inference", {**PROMPT, "model": "m", "max_tokens": 100})
        assert status == 200 and engine.attempts == 2, response
        row = c.wait(1)[0]
        assert row["native_complete"] and row["native_decode_ms"] == 80
        assert row["native_generated_tokens"] == engine.last["generated"] > 0
        assert c.manager.usage.summary({})["native_tok_s"] == 1000 * engine.last["generated"] / 80
        assert c.manager.usage.verify()["ok"]
