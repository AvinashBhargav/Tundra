"""A real HTTP server and two WAL files per test, with no GPU dependencies."""

import http.client
import json
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from serve import server
from serve.admin_api import Managed
from serve.metering import MeterContext

API = "/v1/admin/"
CHAT = "/v1/chat/completions"
PROMPT = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}


class Client:
    def __init__(self, directory, engine=None, **options):
        tok = server.ByteTokenizer()
        self.svc = server.Service(
            engine or server.MockEngine(tok, "reason</think>\n\nok"),
            tok,
            server.ChatTemplate(Path(__file__).with_name("chat_template.jinja")),
        )
        self.svc.cors_origins = ["*"]
        self.svc.allowed_hosts = ["*"]
        self.svc.start_telemetry = lambda: None
        self.svc.managed = self.manager = Managed(dict({"state_dir": directory, "admin_ui": True}, **options))
        self.keys = {}
        for name in ["inference", "read", "admin", "admin,inference", "inference,read"]:
            self.keys[name] = self.manager.auth.mutate("create", fields={"name": name, "scopes": name.split(",")})
        self.httpd = server.serve(self.svc, port=0)
        self.port = self.httpd.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        self.origin = {"Sec-Fetch-Site": "same-origin", "Origin": self.base, "Content-Type": "application/json"}

    def call(self, verb, path, key=None, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=8)
        h = {"Content-Type": "application/json", **(headers or {})}
        if key:
            h["Authorization"] = "Bearer " + (self.keys[key]["key"] if key in self.keys else key)
        try:
            c.request(
                verb,
                path,
                body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None,
                h,
            )
            r = c.getresponse()
            raw = r.read()
            return (
                r.status,
                (json.loads(raw) if "application/json" in r.getheader("Content-Type", "") else raw),
                r.headers,
            )
        finally:
            c.close()

    def login(self, key="admin", cookie=""):
        code, result, h = self.call(
            "POST", API + "session", body={"key": self.keys[key]["key"]}, headers={**self.origin, "Cookie": cookie}
        )
        assert code == 200
        cookie = h["Set-Cookie"]
        assert f"tundra_admin_{self.port}=" in cookie and "HttpOnly; SameSite=Strict; Path=/v1/admin" in cookie
        return {**self.origin, "Cookie": cookie.split(";")[0], "X-Tundra-CSRF": result["csrf_token"]}

    def wait(self, count):
        limit = time.monotonic() + 6
        while time.monotonic() < limit:
            if self.manager.usage.summary({})["requests"] >= count:
                return self.manager.usage.page({})["requests"]
            time.sleep(0.03)
        pytest.fail(str(self.manager.health()))


@contextmanager
def running(directory, **kwargs):
    c = Client(directory, **kwargs)
    try:
        yield c
    finally:
        c.httpd.shutdown()
        c.httpd.server_close()
        c.manager.close()


@pytest.fixture(name="live")
def live_server(tmp_path):
    with running(tmp_path) as client:
        yield client


def test_crud(live):
    call = live.call
    code, r, _ = call("POST", API + "keys", "admin", {"name": "test"})
    assert code == 201 and r["key"].startswith("sk-tundra-")
    url = API + "keys/" + r["key_id"]
    assert "key" not in call("GET", url, "admin")[1]
    assert call("GET", "/v1/models", r["key"])[0] == 200
    assert call("PATCH", url, "admin", {"name": "renamed", "max_concurrent": 1})[1]["name"] == "renamed"
    assert call("PATCH", url, "admin", {"reserved_capacity": 2})[0] == 400
    code, new, _ = call("POST", url + "/rotate", "admin", {})
    assert code == 201 and new["key_id"] != r["key_id"]
    assert call("GET", "/v1/models", r["key"])[1]["error"]["code"] == "key_revoked"
    assert call("DELETE", API + "keys/" + new["key_id"], "admin")[1]["revoked_at"]
    assert call("GET", "/v1/models", new["key"])[0] == 401
    events = call("GET", API + "events", "admin")[1]["events"]
    assert events[0]["action"] == "revoke" and events[0]["actor"] == live.keys["admin"]["key_id"]
    assert r["key"] not in str(events) and new["key"] not in str(call("GET", API + "keys", "admin"))


def test_cookie_rotation_recovery_and_logout(live):
    call = live.call
    old = live.login()
    h = live.login(cookie=old["Cookie"])
    assert h["Cookie"] != old["Cookie"] and call("GET", API + "session", headers=old)[0] == 401
    code, session, headers = call("GET", API + "session", headers=h)
    assert code == 200 and session["csrf_token"] == h["X-Tundra-CSRF"] and headers["Cache-Control"] == "no-store"
    for header, value in (
        ("Origin", "https://invalid.test"),
        ("X-Tundra-CSRF", "incorrect"),
        ("Sec-Fetch-Site", "same-site"),
        ("Content-Type", "text/plain"),
        ("Host", "127.0.0.1:5"),
    ):
        for verb, path in (("POST", "keys"), ("GET", "usage/export"), ("DELETE", "session")):
            for changed in ({**h, header: value}, {k: v for k, v in h.items() if k != header}):
                if header not in changed and header in ("Content-Type", "Host"):
                    continue
                assert call(verb, API + path, body={}, headers=changed)[0] in (403, 415)
    assert call("POST", API + "keys", body={"name": "browser"}, headers=h)[0] == 201
    assert call("GET", API + "usage/export", headers=h)[0] == 200
    assert call("POST", CHAT, body=PROMPT, headers=h)[0] == 401
    assert call("DELETE", API + "session", body={}, headers=h)[0] == 200
    assert call("GET", API + "session", headers=h)[0] == 401


def test_self_scoped_reads_and_session_revocation(live):
    h = live.login("read")
    key = live.keys["read"]["key_id"]
    own = MeterContext(CHAT, "  =SUM(2)", key_id=key)
    other = MeterContext(CHAT, "other", key_id="other")
    live.manager.usage.flush([own, other], {}, "one")
    call = live.call
    for path in ("summary", "usage"):
        assert call("GET", API + path + "?key_id=other", headers=h)[1]["requests"] == 1
    assert call("GET", API + "usage/requests/" + other.request_id, headers=h)[0] == 404
    assert call("GET", API + "keys/" + key, headers=h)[0] == 200
    assert call("GET", API + "keys", headers=h)[0] == 403
    assert call("GET", API + "keys/" + live.keys["admin"]["key_id"], headers=h)[0] == 403
    code, data, _ = call("GET", API + "usage/export?format=csv", headers=h)
    assert code == 200 and b"'  =SUM(2)" in data and b"other" not in data
    assert call("DELETE", API + "keys/" + key, "admin")[0] == 200
    assert not live.manager.sessions.sessions
    assert call("GET", API + "summary", headers=h)[0] == 401


def test_throttle_and_no_cors(live):
    for i in range(9):
        code, _, h = live.call("POST", API + "session", "bad", {}, live.origin)
        assert code == (401 if i < 8 else 429)
        assert not h.get("Access-Control-Allow-Origin")
    assert h["Retry-After"]
    for verb in ("OPTIONS", "GET"):
        status, _, headers = live.call(verb, API + "keys", "admin", headers={"Origin": "http://other.test"})
        assert status == 403 and not headers.get("Access-Control-Allow-Origin")
    for host in ("localhost", "localhost:123", "other.test:" + str(live.port)):
        assert live.call("GET", API + "keys", "admin", headers={"Host": host})[0] == 403


def test_remote_refusal(tmp_path, capsys):
    from serve.auth_store import AuthStore

    args = ["--engine", "mock", "--auth-dir", str(tmp_path), "--admin-remote"]
    assert server.main(args) == 2
    store = AuthStore(tmp_path)
    store.mutate("create", fields={"name": "old", "expires_at": 1, "scopes": ["admin"]})
    assert server.main(args) == 2
    store.mutate("create", fields={"name": "new", "scopes": ["admin"]})
    with running(tmp_path, admin_remote=True) as c:
        assert b'id="plain" hidden' not in c.call("GET", "/admin")[1]
    assert "PLAIN HTTP" in capsys.readouterr().err


def test_remote_boundary_and_stale_health(live, monkeypatch):
    from serve import admin_api

    monkeypatch.setattr(admin_api, "is_loopback", lambda _: False)
    assert live.call("GET", "/admin")[0] == 403
    assert live.call("GET", API + "health", "admin")[0] == 403
    live.manager.options["admin_remote"] = True
    assert live.call("GET", API + "health", "admin")[0] == 200
    live.manager.cache.admin_until = 0
    assert live.call("GET", API + "health", "admin")[0] == 403
    monkeypatch.setattr(admin_api, "is_loopback", lambda _: True)
    live.manager.cache.stop.set()
    live.manager.cache.thread.join()
    live.manager.cache.last_ok -= 15
    status, body, h = live.call("GET", API + "health", "admin")
    assert status == 503 and body["stale"]
    assert live.call("POST", CHAT, "inference", PROMPT)[0] == 503


def peer_address(client, monkeypatch, address):
    accept = client.httpd.get_request

    def get_request():
        sock, (_, port) = accept()
        return sock, (address, port, 0, 0)

    monkeypatch.setattr(client.httpd, "get_request", get_request)


def test_mapped_loopback_and_host_case(live, monkeypatch):
    from serve.admin_api import is_loopback

    assert all(is_loopback(ip) for ip in ("::1", "127.0.0.1", "::ffff:127.0.0.1", "::ffff:7f00:1"))
    assert not any(is_loopback(ip) for ip in ("::", "192.0.2.2", "::ffff:192.0.2.2", "2001:db8::1"))
    peer_address(live, monkeypatch, "::ffff:127.0.0.1")
    assert live.call("GET", "/admin")[0] == 200
    headers = {**live.origin, "Host": f"LOCALHOST:{live.port}", "Origin": f"http://localhost:{live.port}"}
    assert live.call("POST", API + "session", body={"key": live.keys["admin"]["key"]}, headers=headers)[0] == 200


def test_remote_browser_without_fetch_metadata(tmp_path, monkeypatch):
    from serve.auth_store import AuthStore

    AuthStore(tmp_path).mutate("create", fields={"name": "owner", "scopes": ["admin"]})
    with running(tmp_path, admin_remote=True) as c:
        peer_address(c, monkeypatch, "::ffff:192.0.2.2")
        c.svc.host_names.add("lan.test")
        host = {"Host": f"LAN.TEST:{c.port}"}
        origin = {"Origin": f"http://lan.test:{c.port}"}
        login = {"key": c.keys["admin"]["key"]}
        assert c.call("POST", API + "session", body=login, headers=host)[0] == 403
        status, session, headers = c.call("POST", API + "session", body=login, headers={**host, **origin})
        assert status == 200 and "SameSite=Strict" in headers["Set-Cookie"]
        read = {**host, "Cookie": headers["Set-Cookie"].split(";")[0]}
        status, restored, headers = c.call("GET", API + "session", headers=read)
        assert status == 200 and restored["csrf_token"] == session["csrf_token"]
        assert "Access-Control-Allow-Origin" not in headers
        assert c.call("GET", API + "summary", headers=read)[0] == 200
        assert c.call("GET", API + "keys", headers={**read, **origin})[0] == 200
        write = {**read, **origin, "X-Tundra-CSRF": restored["csrf_token"]}
        for invalid in (
            {"Host": "lan.test:1"},
            {"Origin": "http://other.test"},
            {"Origin": f"https://lan.test:{c.port}"},
            {"Sec-Fetch-Site": "same-site"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "none"},
        ):
            assert c.call("GET", API + "summary", headers={**read, **invalid})[0] == 403
            assert c.call("POST", API + "keys", body={}, headers={**write, **invalid})[0] == 403
        for missing in ("Origin", "X-Tundra-CSRF"):
            bad = {k: v for k, v in write.items() if k != missing}
            assert c.call("POST", API + "usage/export", body={}, headers=bad)[0] == 403
        bad = {**write, "Content-Type": "text/plain"}
        assert c.call("POST", API + "keys", body={}, headers=bad)[0] == 415
        status, new, _ = c.call("POST", API + "keys", body={"name": "browser"}, headers=write)
        assert status == 201
        url = API + "keys/" + new["key_id"]
        assert c.call("PATCH", url, body={"name": "edited"}, headers=write)[1]["name"] == "edited"
        assert c.call("DELETE", url, body={}, headers=write)[1]["revoked_at"]
        status, csv, headers = c.call("POST", API + "usage/export?format=csv", body={}, headers=write)
        assert status == 200 and b"request_id" in csv and "Access-Control-Allow-Origin" not in headers
        assert c.call("DELETE", API + "session", body={}, headers=write)[0] == 200
        assert c.call("GET", API + "session", headers=read)[0] == 401
