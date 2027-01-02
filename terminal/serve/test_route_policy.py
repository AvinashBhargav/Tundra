import json
import os
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from serve import auth_config, server
from serve.admin_api import Denied, route
from serve.test_admin_api import API, CHAT, PROMPT
from serve.test_admin_api import live_server as live_server


def cases():
    for (verb, pattern), policy in server.ROUTE_POLICY.items():
        path = pattern.replace("{request_id}", "a" * 32).replace("{image}", "b" * 32).replace("{id}", "A" * 12)
        path = path.replace("*", "example")
        yield verb, path or "/", policy
    for alias, target in server.V1_V1_ALIASES.items():
        yield "POST", alias, route("POST", target)


def test_closed_route_matrix(live, monkeypatch):
    # Stop just after the admission check for state-changing server controls.
    cls = live.httpd.RequestHandlerClass
    monkeypatch.setattr(cls, "_post", lambda h: h._json(200, {"accepted": True}))
    monkeypatch.setattr(cls, "do_GET", lambda h: h._json(200, {"accepted": True}))
    h = live.login()
    for verb, path, policy in cases():
        normalized = server.V1_V1_ALIASES.get(path, path).rstrip("/")
        assert route(verb, normalized) == policy
        if policy == "session":
            continue
        for persona in (None, "inference", "read", "admin", "cookie"):
            cookie = persona == "cookie"
            headers = h if cookie else {}
            status, _, _ = live.call(verb, path, None if cookie else persona, {}, headers)
            if policy == "public":
                assert status == 200, (path, persona, status)
                continue
            if persona is None or cookie and not path.startswith(API):
                assert status == 401, (path, persona, status)
                continue
            role = "admin" if cookie else persona
            allowed = policy == role or policy == "self" and role in ("admin", "read") or policy == "request"
            if policy == "self" and "/keys/" in path and role == "read":
                allowed = False
            if allowed:
                assert status not in (401, 403, 429), (verb, path, persona, status)
            else:
                assert status == 403, (verb, path, persona, status)
        status, _, headers = live.call("OPTIONS", path, headers={"Access-Control-Request-Method": verb})
        assert status == (403 if path.startswith(("/admin", API)) or policy == "admin" else 204)
        if path.startswith(("/admin", API)):
            assert not headers.get("Access-Control-Allow-Origin")
    for verb in ("GET", "PATCH", "DELETE", "POST", "OPTIONS", "TRACE"):
        assert live.call(verb, "/unregistered", "admin")[0] == 404
    for method in ("GET", "POST", "PATCH", "DELETE"):
        with pytest.raises(Denied):
            route(method, "/v1/admin/bogus")
    assert live.call("GET", "/v1/images/files/123")[0] == 404


def test_control_and_mcp_scope(live):
    live.svc.api_monitor = True
    for path in ("/status", "/api/requests", "/config", "/mcp", "/tool-media/a"):
        for role in ("read", "inference"):
            assert live.call("GET", path, role)[0] == 403
    assert live.call("GET", "/status", "admin")[0] == 200
    assert live.call("GET", "/api/requests", "admin")[0] == 200
    for role in ("admin", "inference", "read"):
        assert live.call("POST", CHAT, role, {**PROMPT, "tundra_mcp": True})[0] == 403
    peer = {"Host": "proxy.example:443"}
    assert live.call("GET", "/v1/models", "inference", headers=peer)[0] == 200
    assert live.call("GET", "/status", "admin", headers=peer)[0] == 403
    assert live.call("POST", "/v1/v1/messages", "read", {})[0] == 403
    code, error, h = live.call("POST", CHAT, "inference", PROMPT, {"x-api-key": "duplicate"})
    assert code == 401 and h["WWW-Authenticate"] == "Bearer" and error["error"]["code"] == "invalid_api_key"
    for prefix in ("tundra-tool-media:", "strata-tool-media:"):
        messages = [{"role": "user", "content": [{"type": "image", "source": prefix + "x"}]}]
        with pytest.raises(server.ScopeRequired):
            live.svc._prepare(messages, None, {}, 1, None, {}, None, [])
    status, props, _ = live.call("GET", "/props", "inference")
    assert status == 200 and not {"model_path", "chat_template"} & props.keys()


def test_tenant_reasoning(live):
    s = live.svc
    s.request_trace.key_id = "one"
    s._remember_reasoning([65], True, "answer", [], "private reasoning")
    messages = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "answer"}]
    s.request_trace.key_id = "two"
    s._restore_reasoning(messages)
    assert "reasoning_content" not in messages[1]
    s.request_trace.key_id = "one"
    s._restore_reasoning(messages)
    assert messages[1]["reasoning_content"] == "private reasoning"


def test_auth_preflight(tmp_path, monkeypatch):
    for name in ("TUNDRA_AUTH", "TUNDRA_AUTH_DIR", "STRATA_API_KEY", "STRATA_TELEMETRY_KEY"):
        monkeypatch.delenv(name, raising=False)
    cfg = tmp_path / "config.json"
    for conflict in ({"api_key": "static"}, {"api_keys": {}}, {"telemetry_read_key": "x"}):
        cfg.write_text(json.dumps(conflict))
        assert server.main(["--engine", "mock", "--config", str(cfg), "--auth"]) == 2
    for switches in (["--auth", "--no-api-key"], ["--auth", "--api-key", "k"], ["--admin-ui"], ["--admin-remote"]):
        assert server.main(["--engine", "mock", *switches]) == 2
    with pytest.raises(ValueError, match="foreground"):
        auth_config.resolve({"auth": {"enabled": True}}, None, supervised=True)
    args = SimpleNamespace(config=str(cfg))
    assert auth_config.resolve({"auth": {"state_dir": "local"}}, args) is None
    opts = auth_config.resolve({"auth": {"enabled": True, "state_dir": "local"}}, args)
    assert opts["state_dir"] == tmp_path / "local"
    monkeypatch.setenv("TUNDRA_AUTH_DIR", str(tmp_path))
    assert auth_config.resolve({}, args)["state_dir"] == tmp_path
    monkeypatch.delenv("TUNDRA_AUTH_DIR")
    monkeypatch.setenv("TUNDRA_AUTH", "1")
    assert auth_config.resolve({}, args)["metering"]


def test_keyless_never_loads_storage(tmp_path):
    from serve.auth_store import AuthStore

    AuthStore(tmp_path / "strata" / "auth").mutate("create", fields={"name": "off"})
    script = """
import sys
from serve import server, auth_config
assert auth_config.resolve({},None) is None
assert 'sqlite3' not in sys.modules
assert 'serve.metering' not in sys.modules
"""
    env = {k: v for k, v in os.environ.items() if k not in ("TUNDRA_AUTH", "TUNDRA_AUTH_DIR")}
    env["XDG_STATE_HOME"] = str(tmp_path)
    env["LOCALAPPDATA"] = str(tmp_path)
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


def test_admission_reservation(live):
    c = live
    m = c.manager
    assert c.svc.max_queue is None
    url = API + "keys/" + c.keys["inference"]["key_id"]
    assert c.call("PATCH", url, "admin", {"reserved_capacity": 1})[0] == 200
    for path in (CHAT, "/completion", "/v1/images/generations"):
        status, err, h = c.call("POST", path, "inference,read", PROMPT)
        assert status == 429 and err["error"]["code"] == "rate_limit_exceeded" and h["Retry-After"]
    assert c.svc.admission_reserved == 0
    assert c.call("POST", CHAT, "inference", PROMPT)[0] == 200
    assert not m.limits.tickets


def test_keyless_policy_compatibility(tmp_path):
    from pathlib import Path

    tok = server.ByteTokenizer()
    svc = server.Service(
        server.MockEngine(tok, "done"), tok, server.ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
    )
    svc.start_telemetry = lambda: None
    httpd = server.serve(svc, port=0)
    try:
        from http.client import HTTPConnection

        for path in ("/admin", "/admin/admin.js", API + "keys", "/web/admin.css"):
            with closing(HTTPConnection("127.0.0.1", httpd.server_port)) as conn:
                conn.request("GET", path)
                assert conn.getresponse().status == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_session_policy_matrix(live):
    path = API + "session"
    for persona in (None, "inference", "read", "admin", "cookie"):
        cookie = persona == "cookie"
        headers = live.login() if cookie else live.origin
        for method in ("GET", "POST", "DELETE"):
            result = live.call(method, path, None if cookie else persona, {}, headers)[0]
            if method == "POST":
                expected = {"inference": 403, "admin": 200, "read": 200}.get(persona, 401)
            else:
                expected = 200 if cookie else 401
            assert result == expected, (persona, method)
            status, _, h = live.call("OPTIONS", path, headers={"Access-Control-Request-Method": method})
            assert status == 403 and not h.get("Access-Control-Allow-Origin")


def test_handler_route_literals_have_policy():
    import ast
    import inspect
    import textwrap

    handler = server.make_handler(None)
    for verb, method in [("GET", handler.do_GET), ("POST", handler._post)]:
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        for test in ast.walk(tree):
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "path":
                for value in ast.walk(test.comparators[0]):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        assert route(verb, value.value)
            if (
                isinstance(test, ast.Call)
                and isinstance(test.func, ast.Attribute)
                and test.func.attr == "startswith"
                and isinstance(test.func.value, ast.Name)
                and test.func.value.id == "path"
            ):
                for node in ast.walk(test.args[0]):
                    if isinstance(node, ast.Constant) and node.value != "/v1/":
                        suffix = "a" * 32 if node.value.endswith("/files/") else "example"
                        assert route(verb, node.value + suffix)


def test_tokenize_blocks_local_images_before_expansion(live, tmp_path, monkeypatch):
    def expand(*args, **kwargs):
        pytest.fail("unauthorized image reached the reader")

    monkeypatch.setattr(live.svc, "expand_image_tokens", expand)
    for path in ("/tokenize", "/v1/tokenize"):
        for src in (str(tmp_path / "local.png"), "tundra-tool-media:sample", "strata-tool-media:sample"):
            image = {"type": "image_url", "image_url": {"url": src}}
            messages = [{"role": "user", "content": [image, {"type": "text", "text": "describe"}]}]
            status, response, _ = live.call("POST", path, "inference", {"messages": messages})
            assert status == 403 and response["error"]["code"] == "insufficient_scope"


def test_managed_rejects_http_09(live, monkeypatch):
    import socket

    errors = []
    monkeypatch.setattr(live.httpd, "handle_error", lambda *_: errors.append(sys.exc_info()[1]))
    for path in ("/admin", "/v1/admin/session", "/v1/models"):
        with socket.create_connection(("127.0.0.1", live.port), timeout=3) as sock:
            sock.sendall(f"GET {path}\r\n".encode())
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as response:
                assert b"HTTP/1.0 or newer required" in response.read()
    assert not errors


@pytest.mark.parametrize(
    "cfg,flags,slots",
    [
        ({"args": ["--batch", "4"]}, [], 4),
        ({"args": ["--slots", "3"]}, [], 3),
        ({"args": ["--parallel", "2"]}, [], 2),
        ({"gpu": [0, 1], "replicas": 2}, [], 2),
        ({"parallel": 2, "replicas": [{"gpus": [0]}, {"gpus": [1]}]}, [], 4),
        ({"parallel": 1}, ["--parallel", "3"], 3),
    ],
)
def test_reservation_preflight_and_runtime(tmp_path, monkeypatch, cfg, flags, slots):
    from serve.auth_store import AuthStore

    config = tmp_path / "model.json"
    config.write_text(json.dumps(cfg))
    store = AuthStore(tmp_path / "auth")
    key = store.mutate("create", fields={"name": "reserved", "reserved_capacity": slots})
    args = ["--engine", "mock", "--port", "0", "--config", str(config), "--auth-dir", str(store.path.parent), *flags]
    serve = server.serve
    actual = []

    def start(svc, **kwargs):
        httpd = serve(svc, **kwargs)
        actual.append((svc.requested_slots, svc.managed.slots()))
        return httpd

    def stop(kind, payload):
        if kind == "ready":
            raise KeyboardInterrupt

    monkeypatch.setattr(server, "serve", start)
    monkeypatch.setattr(server.Service, "start_telemetry", lambda self: None)
    assert server.main(args, lifecycle_event=stop) == 0
    assert actual == [(slots, slots)]
    store.mutate("update", key["key_id"], {"reserved_capacity": slots + 1})
    assert server.main(args, lifecycle_event=stop) == 2
    assert len(actual) == 1
