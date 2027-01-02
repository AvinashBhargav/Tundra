import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

from serve.auth_store import AuthStore
from serve.metering import MeterContext, UsageStore
from serve.test_admin_api import CHAT, PROMPT
from serve.test_admin_api import live_server as live_server
from strata_cli import cli


def command(*words, code=0, env=None):
    result = subprocess.run(
        [sys.executable, "-S", "-c", "from strata_cli.cli import main; import sys; sys.exit(main())", *map(str, words)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == code, result.stderr
    return result.stdout, result.stderr


def test_keys_local_stdlib(tmp_path):
    root = tmp_path / "keys dir"
    out, err = command("keys", "create", "--name", "Root", "--scope", "admin", "--dir", root, "-q")
    assert out.startswith("sk-tundra-adm-") and out.count("\n") == 1
    assert "tundra serve --auth" in err

    def cmd(*args):
        return json.loads(command("keys", "--auth-dir", root, "--output", "json", *args)[0])

    row = cmd("list")["keys"][0]
    assert "key" not in row
    kid = row["key_id"]
    assert cmd("show", kid) == row
    assert cmd("update", kid, "--name", "new")["name"] == "new"
    new = cmd("rotate", kid, "--scope", "inference,read")
    assert new["scopes"] == ["inference", "read"] and new["key"] != out.strip()
    assert cmd("revoke", new["key_id"])["revoked_at"]
    assert not any(r["active"] for r in cmd("list")["keys"])


def test_import_config(tmp_path):
    cfg = tmp_path / "launch.json"
    cfg.write_text(
        json.dumps(
            {
                "api_key": "first,second",
                "api_keys": {"third": {"max_concurrent": 3}},
                "telemetry_read_key": "fourth",
                "auth": {"state_dir": "relative"},
            }
        )
    )
    out, _ = command("keys", "import-config", "--config", cfg, "--output", "json")
    assert not any(k in out for k in ("first", "second", "third", "fourth"))
    rows = AuthStore(tmp_path / "relative").records()
    assert len(rows) == 4 and sum("read" in r.scopes for r in rows) == 1
    assert sum(r.max_concurrent == 3 for r in rows) == 1
    command("keys", "import-config", cfg, code=2)
    assert len(AuthStore(tmp_path / "relative").records()) == 4


def test_usage_local_stdlib(tmp_path):
    u = UsageStore(AuthStore(tmp_path))
    rows = [MeterContext(CHAT, "test", "key", prompt_tokens=3) for _ in range(511)]
    u.flush(rows, {}, "batch")

    def usage(*args):
        return command("usage", "--dir", tmp_path, *args, "--output", "json")[0]

    assert json.loads(usage("summary"))["prompt_tokens"] == 1533
    assert json.loads(usage("requests", "--limit", "4"))["next_cursor"]
    assert len(usage("export", "--format", "csv").splitlines()) == 512
    assert len(usage("export", "--format", "jsonl").splitlines()) == 511
    assert json.loads(usage("verify"))["ok"]
    assert json.loads(usage("prune"))["requests"] == 0
    assert "checkpoint" in json.loads(usage("vacuum"))


def test_live_cli(live, tmp_path):
    env = dict(os.environ, TUNDRA_ADMIN_KEY=live.keys["admin"]["key"])

    def run(*args):
        return command(*args, "--url", live.base, "--output", "json", env=env)[0]

    row = json.loads(run("keys", "create", "--name", "client"))
    assert live.call("POST", CHAT, row["key"], PROMPT)[0] == 200
    live.wait(1)
    assert json.loads(run("usage", "summary"))["requests"] == 1
    assert json.loads(run("usage", "requests"))["requests"][0]["key_id"] == row["key_id"]
    assert json.loads(run("usage", "export"))["key_id"] == row["key_id"]
    run("keys", "revoke", row["key_id"])
    assert live.call("POST", CHAT, row["key"], PROMPT)[0] == 401
    missing = tmp_path / "missing"
    command("keys", "list", "--url", live.base, "--dir", missing, code=2, env=dict(env, TUNDRA_ADMIN_KEY="invalid"))
    command("usage", "vacuum", "--url", live.base, "--dir", missing, code=2, env=env)
    assert not missing.exists()


def test_no_redirect(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from strata_cli.keys_cmd import remote

    monkeypatch.setenv("TUNDRA_ADMIN_KEY", "a" * 32)
    with mock.patch("http.client.HTTPConnection") as cls:
        cls.return_value.getresponse.return_value.__enter__.return_value.status = 302
        with pytest.raises(ValueError, match="302"):
            remote(SimpleNamespace(url="http://127.0.0.1:9998"), "GET", "keys")
        cls.assert_called_once()


def test_glimmer_after_resolution_and_flag_parity(tmp_path, monkeypatch):
    cfg = {"exe": "original", "args": []}
    monkeypatch.setattr(cli, "_source", lambda *a, **kw: (tmp_path / "launch.json", None, None, cfg))
    monkeypatch.setattr(cli, "_glimmer_runner", lambda value: dict(value, exe="tundra-glimmer-sm86.exe"))
    with mock.patch("subprocess.call") as launch:
        assert cli.main(["serve", "--config", "test", "--auth"]) == 2
        launch.assert_not_called()
    monkeypatch.setattr(cli, "_glimmer_runner", lambda v: v)
    parser = cli.parser()
    a = parser.parse_args(
        ["serve", "--config", "test", "--auth-dir", str(tmp_path), "--admin-ui", "--admin-remote", "--no-metering"]
    )
    plan, args = cli._launch_plan("test", a)
    for word in ("--auth-dir", "--admin-ui", "--admin-remote", "--no-metering"):
        assert word in args
    a = parser.parse_args(["serve", "--config", "test", "--api-key", "secret-value"])
    plan, args = cli._launch_plan("test", a)
    assert "secret-value" in args and "secret-value" not in json.dumps(plan)


def test_runtime_requires_foreground(tmp_path, monkeypatch):
    import pytest
    from strata_control import runtime

    cfg = {"exe": "example", "args": [], "auth": {"enabled": True, "state_dir": "local"}}
    monkeypatch.setattr(cli, "_source", lambda *a, **kw: (tmp_path / "launch.json", None, None, cfg))
    with pytest.raises(ValueError, match="foreground"):
        runtime._start_candidate("local")
    assert not (tmp_path / "local").exists()


def test_import_rejects_invalid_limits_and_malformed_keys(tmp_path):
    config = tmp_path / "static.json"
    for value in ({"api_keys": {"secret": {"scopes": ["admin"]}}}, {"api_keys": {"secret": 3}}, {"api_key": [1]}):
        config.write_text(json.dumps(value))
        out, err = command("keys", "import-config", config, "--dir", tmp_path / "state", code=2)
        assert "secret" not in out + err
    assert not AuthStore(tmp_path / "state").records()


def test_live_inference_request_lookup(live):
    key, other = (live.keys[k] for k in ("inference", "inference,read"))
    events = [MeterContext(CHAT, "m", key_id=k["key_id"]) for k in (key, other)]
    live.manager.usage.flush(events, {}, "test")
    env = dict(os.environ, TUNDRA_ADMIN_KEY=key["key"])
    args = ["usage", "requests", "--url", live.base, "--output", "json", "--request-id"]
    result = json.loads(command(*args, events[0].request_id, env=env)[0])
    assert result["next_cursor"] is None
    assert [r["request_id"] for r in result["requests"]] == [events[0].request_id]

    def error(*words):
        stdout, _ = command(*args, *words, env=env, code=2)
        return json.loads(stdout)["error"]["message"]

    assert "HTTP 404" in error(events[1].request_id)
    assert "HTTP 403" in error(events[0].request_id, "--limit", "1")
    assert "invalid request ID" in error("malformed")


def test_config_reservations_include_replicas(tmp_path):
    cfg = tmp_path / "model.json"
    cfg.write_text(json.dumps({"auth": {"state_dir": "state"}, "parallel": 2, "replicas": 2, "gpu": [0, 1]}))
    args = ["keys", "create", "--config", cfg, "--name", "owner", "--reserved-capacity"]
    assert command(*args, "4", "-q")[0].startswith("sk-tundra-")
    assert "reservations exceed" in command(*args, "1", code=2)[1]
    cfg.write_text(json.dumps({"auth": {"state_dir": "other"}}))
    assert command(*args, "2", "-q")[0].startswith("sk-tundra-")
