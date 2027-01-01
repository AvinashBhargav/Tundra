# SPDX-License-Identifier: MIT
"""Run profiles, launch plans and request overrides for GGUF LoRA adapters."""
from __future__ import annotations

import http.client
import json
import os
import struct
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from unittest import mock

import pytest

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import modular_flags as flags
from serve import dsv41_kind, modular_env, server
from strata_cli import cli


@pytest.fixture
def profile(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    run = root / "profiles" / "model.json"
    run.parent.mkdir()
    for name in ("domain.lora.gguf", "style.gguf"):
        (run.parent / name).write_bytes(b"GGUF")
    monkeypatch.chdir(root)
    for name in flags.ENV_NAMES:
        for prefix in ("TUNDRA_", "STRATA_"):
            monkeypatch.delenv(prefix + name, raising=False)
    cfg = {"exe": str(root / "tundra-dsv41"), "arch": dsv41_kind.ARCH, "tokenizer": str(root / "tok"),
           "args": ["--model", str(root / "base.gguf")], "lora": [{"path": "domain.lora.gguf"}]}
    return run, cfg


def specs(words):
    return [words[i + 1] for i, word in enumerate(words) if word == "--lora"]


def test_paths_defaults_and_stacking(profile, monkeypatch):
    run, cfg = profile
    domain = run.parent / "domain.lora.gguf"
    assert specs(modular_env.apply(cfg, {}, config_path=run)["args"]) == [str(domain)]
    third = run.parent / "third adapter.gguf"
    third.touch()
    monkeypatch.setenv("HOME", str(run.parent))
    monkeypatch.setenv("USERPROFILE", str(run.parent))
    cfg["lora"] += [{"path": "~/style.gguf", "scale": 0, "alias": "editor"},
                    {"path": str(third), "scale": -0.25}]
    before = json.dumps(cfg)
    out = modular_env.apply(cfg, {}, config_path=run.relative_to(Path.cwd()))
    assert json.dumps(cfg) == before
    assert specs(server.engine_args(out)) == [str(domain), str(run.parent / "style.gguf") + ":0.0", f"{third}:-0.25"]
    bindings = out[modular_env.MARK]["lora_adapters"]
    assert server.lora_adapter_signature(bindings) == (("domain", 1.0), ("style", 0.0), ("third adapter", -0.25))
    assert "editor" in bindings[1]["aliases"]


def test_saved_profile_uses_source_directory(profile, monkeypatch):
    from strata_control import profiles

    run, cfg = profile
    monkeypatch.setenv("STRATA_PROFILE_DIR", str(run.parent.parent / "saved"))
    run.write_text(json.dumps(cfg))
    profiles.create("work", str(run))
    plan, _ = cli._launch_plan("work")
    assert specs(plan["engine_argv"]) == [str(run.parent / "domain.lora.gguf")]


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks may require elevated Windows privileges")
def test_adapter_symlink_keeps_its_gguf_name(profile):
    run, cfg = profile
    blob = run.parent / "blob"
    blob.write_bytes(b"GGUF")
    named = run.parent / "latest.gguf"
    named.symlink_to(blob)
    cfg["lora"] = [{"path": named.name}]
    applied = modular_env.apply(cfg, {}, config_path=run)
    assert specs(applied["args"]) == [str(named)]
    assert applied[modular_env.MARK]["lora_adapters"][0]["name"] == "latest"


def test_config_and_cli_keep_native_hidden_file_names(profile):
    run, cfg = profile
    adapter = run.parent / ".lora.gguf"
    adapter.touch()
    cfg["lora"] = [{"path": adapter.name}]
    out = modular_env.apply(cfg, {}, config_path=run)
    assert out[modular_env.MARK]["lora_adapters"][0]["name"] == ".lora"
    assert server.lora_adapters_from_args(out["args"])[0]["name"] == ".lora"


@pytest.mark.parametrize("name,slot", [
    ("0.gguf", 1), ("1.lora.gguf", 0), ("+0.gguf", 1), ("-0.gguf", 1), ("01.gguf", 0),
])
def test_numeric_name_cannot_shadow_another_slot(profile, name, slot):
    run, cfg = profile
    (run.parent / name).touch()
    cfg["lora"].insert(slot, {"path": name, "alias": "extra"})
    with pytest.raises(flags.ModularFlagError, match="index"):
        modular_env.apply(cfg, {}, config_path=run)


def test_numeric_name_in_its_own_slot_preserves_positional_requests(profile):
    run, cfg = profile
    (run.parent / "1.gguf").touch()
    cfg["lora"].append({"path": "1.gguf", "alias": "extra"})
    adapters = modular_env.apply(cfg, {}, config_path=run)[modular_env.MARK]["lora_adapters"]
    assert server.resolve_lora_scales({"0": 0.25, "1": 0.5}, adapters) == ((0.25, 0.5), True)
    with pytest.raises(ValueError, match="duplicate override"):
        server.resolve_lora_scales({"1": 0.25, "extra": 0.5}, adapters)


@pytest.mark.parametrize("raw", [r"C:adapter.gguf", r"\adapters\adapter.gguf"])
def test_partial_windows_anchors_cannot_escape_config_directory(profile, raw):
    run, cfg = profile
    path = PureWindowsPath(raw)
    assert not path.is_absolute() and (path.drive or path.root)
    cfg["lora"] = [{"path": raw}]
    with pytest.raises(flags.ModularFlagError, match="drive"):
        modular_env.apply(cfg, {}, config_path=run)


@pytest.mark.parametrize("raw", ["bad\nname.gguf", "bad\rname.gguf", "bad\tname.gguf", "bad\x1fname.gguf",
                                 "bad\x7fname.gguf", "adapter:v2.gguf"])
def test_unrepresentable_paths_are_rejected_before_file_access(profile, raw):
    run, cfg = profile
    cfg["lora"] = [{"path": raw}]
    with mock.patch.object(flags, "check_lora_file") as check:
        with pytest.raises(flags.ModularFlagError, match=r"lora\[0\]\.path"):
            modular_env.apply(cfg, {}, config_path=run)
        check.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="Windows reserves colons in directory names")
def test_colon_in_a_parent_directory_is_not_a_scale(profile):
    run, cfg = profile
    adapter = run.parent / "run:1" / "style.gguf"
    adapter.parent.mkdir()
    adapter.touch()
    cfg["lora"] = [{"path": "run:1/style.gguf", "scale": 0.5}]
    applied = modular_env.apply(cfg, {}, config_path=run)
    spec, = specs(applied["args"])
    assert flags.parse_lora(spec).path == str(adapter)


def test_empty_list_clears_legacy_sources(profile):
    run, cfg = profile
    cfg["args"] += ["--lora=stale.gguf"]
    cfg.update(user_args=["--lora", "stale-user.gguf"], env={"TUNDRA_LORA": "stale-env.gguf"}, lora=[])
    out = modular_env.apply(cfg, {}, config_path=run)
    assert not any(a.startswith("--lora") for a in server.engine_args(out))
    assert not any(k.endswith("_LORA") for k in server.child_env(out))
    del cfg["lora"]
    assert modular_env.apply(cfg, {}) is cfg


def test_workers_cannot_append_or_drop_the_selected_stack(profile):
    from serve import replicas, split

    run, cfg = profile
    cfg["replicas"] = [{"gpus": [0], "args": ["--lora", "extra.gguf", "--tp", "1"],
                        "env": {"STRATA_LORA": "extra.gguf"}}, {"gpus": [1]}]
    applied = modular_env.apply(cfg, {}, config_path=run)
    replica = replicas.replica_cfg(applied, 0, [0])
    assert specs(replica["args"]) == [str(run.parent / "domain.lora.gguf")]
    assert replica["args"][-2:] == ["--tp", "1"]
    assert "STRATA_LORA" not in server.child_env(replica)
    assert cfg["replicas"][0]["args"][0] == "--lora"
    del cfg["replicas"]
    cfg["split_serve"] = {"prefill_gpu": 0, "decode_gpu": 1, "prefill_args": ["--lora=extra.gguf"]}
    applied = modular_env.apply(cfg, {}, config_path=run)
    assert split.split_spec(applied)["prefill_args"] == []
    applied["split_fallback"] = {"exe": "base", "args": []}
    with mock.patch.object(server, "StrataEngine", side_effect=server.EngineDied("incompatible adapter")) as start:
        with pytest.raises(server.EngineDied, match="incompatible adapter"):
            server.start_engine_or_fallback(applied, applied["exe"], [], {}, False, None)
        start.assert_called_once()


@pytest.mark.parametrize("entries,problem", [
    (None, "array"), ({}, "array"), ("x.gguf", "array"), (["x.gguf"], "object"),
    ([{}], "path"), ([{"path": "domain.lora.gguf", "scales": 1}], "unknown"),
    *[([{"path": value}], "path") for value in (None, 4, True, "", " ", "x.bin", "x.gguf:1", "x;z.gguf", "\0.gguf")],
    *[([{"path": "domain.lora.gguf", "scale": value}], "scale")
      for value in (True, None, [], "1", float("nan"), float("inf"), float("-inf"), 1e39, 1e-49, 10**400)],
    *[([{"path": "domain.lora.gguf", "alias": value}], "alias")
      for value in (None, 1, "", "0", "-1", "a b", "a/b", "a\n", "ф")],
    ([{"path": "domain.lora.gguf", "alias": "a"}, {"path": "style.gguf", "alias": "a"}], "duplicate"),
    ([{"path": "domain.lora.gguf", "alias": "style"}, {"path": "style.gguf"}], "duplicate"),
    ([{"path": "domain.lora.gguf"}, {"path": "domain.lora.gguf"}], "duplicate"),
])
def test_bad_schema(profile, entries, problem):
    run, cfg = profile
    with pytest.raises(flags.ModularFlagError, match=problem):
        modular_env.apply({**cfg, "lora": entries}, {}, config_path=run)


@pytest.mark.parametrize("body,problem", [
    ('"lora": [], "lora": []', "duplicate"),
    ('"lora": [{"path": "bad.gguf", "path": "style.gguf"}]', "duplicate"),
    ('"lora": [{"path": "style.gguf", "scale": 1e-400}]', "underflows"),
])
def test_lossy_json_is_refused_by_both_readers(profile, body, problem):
    run, cfg = profile
    del cfg["lora"]
    text = json.dumps(cfg)[:-1] + ", " + body + "}"
    run.write_text(text)
    with pytest.raises(ValueError, match=problem):
        cli._launch_plan(str(run))
    with pytest.raises(SystemExit, match=problem):
        server.parse_config_text(text, run)
    if "1e-400" in text:
        assert server.parse_config_text(text.replace("1e-400", "0e-400"), run)["lora"][0]["scale"] == 0


@pytest.mark.parametrize("source", ["cli", "TUNDRA_LORA", "STRATA_LORA"])
@pytest.mark.parametrize("body", [
    '"lora": [{"path":"domain.lora.gguf","scale":1e-49}]',
    '"lora": [{"path":"domain.lora.gguf","scale":1e-400}]',
    '"lora": [], "lora": []',
    '"lora": [{"path":"domain.lora.gguf","scale":0,"scale":1}]',
])
def test_launch_checks_only_the_selected_list(profile, capsys, source, body):
    run, cfg = profile
    del cfg["lora"]
    text = json.dumps(cfg)[:-1] + ", " + body + "}"
    run.write_text(text)
    override = str(run.parent / "style.gguf")
    args = ["--lora", override] if source == "cli" else []
    with mock.patch.dict(os.environ, {} if source == "cli" else {source: override}):
        assert cli.main(["serve", "--config", str(run), "--plan", "--output", "json", *args]) == 0
        assert specs(json.loads(capsys.readouterr().out)["plan"]["engine_argv"]) == [override]
        applied = modular_env.apply(server.parse_config_text(text, run), config_path=run)
        assert specs(applied["args"]) == [override]
    assert run.read_text() == text


@pytest.mark.parametrize("legacy,expected", [
    ({}, ""), ({"STRATA_LORA_SCALE": "0.5"}, ":0.5"), ({"STRATA_LORA_SCALE_FLAG": "1"}, ":1.0"),
])
def test_empty_public_variables_preserve_legacy_values_at_import(profile, legacy, expected):
    run, cfg = profile
    run.write_text(json.dumps(cfg))
    path = str(run.parent / "style.gguf")
    env = dict(os.environ, TUNDRA_LORA="", TUNDRA_LORA_SCALE="", TUNDRA_LORA_SCALE_FLAG="",
               STRATA_LORA=path, **legacy)
    # Import the CLI in a fresh process so brand.init_env() sees the original environment.
    cmd = [sys.executable, "-c", "from strata_cli import cli; raise SystemExit(cli.main())",
           "serve", "--config", str(run), "--plan", "--output", "json"]
    result = subprocess.run(cmd, cwd=TERMINAL, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert specs(json.loads(result.stdout)["plan"]["engine_argv"]) == [path + expected]


@pytest.mark.parametrize("env", [
    {"TUNDRA_LORA": ";"}, {"STRATA_LORA": " ; ; "}, {"TUNDRA_LORA": " ; ", "TUNDRA_LORA_SCALE": "0.5"},
])
def test_separator_only_env_cannot_select_the_profile(profile, env):
    run, cfg = profile
    with pytest.raises(flags.ModularFlagError, match="LORA.*file"):
        modular_env.apply(cfg, env, config_path=run)
    with pytest.raises(flags.ModularFlagError, match="LORA.*file"):
        flags.apply(["serve"], env)
    path = str(run.parent / "style.gguf")
    flags.apply(["serve", "--lora", path], env)
    assert specs(modular_env.apply(cfg, env, config_path=run)["args"]) == [path]


def test_missing_unreadable_or_unavailable(profile):
    run, cfg = profile
    with mock.patch.object(Path, "open", side_effect=PermissionError("access denied")):
        with pytest.raises(flags.ModularFlagError, match="cannot read") as error:
            modular_env.apply(cfg, {}, config_path=run)
    assert str(run.parent / "domain.lora.gguf") in str(error.value)
    with mock.patch.object(modular_env, "flags", return_value=None), pytest.raises(ValueError, match="unavailable"):
        modular_env.apply(cfg, {}, config_path=run)
    with pytest.raises(flags.ModularFlagError, match="native engine"):
        modular_env.apply(cfg, {}, engine=False, config_path=run)
    cfg["lora"] = [{"path": "missing.gguf", "scale": 0}]
    run.write_text(json.dumps(cfg))
    with pytest.raises(flags.ModularFlagError, match="file not found") as error:
        cli._launch_plan(str(run))
    assert str(run.parent / "missing.gguf") in str(error.value)


@pytest.mark.parametrize("source", ["profile", "env", "legacy", "cli"])
def test_serve_plan_precedence(profile, capsys, source):
    run, cfg = profile
    domain, style = (str(run.parent / name) for name in ("domain.lora.gguf", "style.gguf"))
    cfg["args"] += ["--lora=old.gguf"]
    cfg.update(user_args=["--lora", "old-user.gguf"], env={"TUNDRA_LORA": "old-env.gguf"})
    env, extra, expected = {}, [], [domain]
    if source != "profile":
        cfg["lora"] = [{"path": "missing.gguf", "alias": "ignored"}]
        env = {"STRATA_LORA": style}
        expected = [style]
    if source in ("env", "cli"):
        env.update(TUNDRA_LORA=f"{style};{domain}:0", TUNDRA_LORA_SCALE="0.25;0.75")
        expected = [style + ":0.25", domain + ":0.0"]
    if source == "cli":
        env["TUNDRA_LORA"] = "missing.gguf"
        extra = ["--lora", domain, "--lora=" + style + ":0.75"]
        expected = [domain, style + ":0.75"]
    run.write_text(json.dumps(cfg))
    with mock.patch.dict(os.environ, env):
        assert cli.main(["serve", "--config", str(run), "--plan", "--output", "json", *extra]) == 0
        plan = json.loads(capsys.readouterr().out)["plan"]
        assert specs(plan["engine_argv"]) == expected
        assert not any(word.startswith("--lora=") for word in plan["engine_argv"])
        applied = modular_env.apply(cfg, config_path=run)
        assert ("lora_adapters" in applied[modular_env.MARK]) == (source == "profile")
        assert not any(k.endswith(("_LORA", "_LORA_SCALE", "_LORA_SCALE_FLAG")) for k in server.child_env(applied))


def test_native_qwen_architecture_and_frost_handoff(profile):
    run, cfg = profile
    native = run.parent / "model.gguf"
    cfg.update(exe="tundra", arch="qwen4exp_q4_lite",
               args=["--pack", str(run.parent / "pack-frost4"), "--native", str(native)])
    path = str(run.parent / "domain.lora.gguf")
    env = {}
    flags.apply(["serve", "--lora", path], env)
    sources = ({}, {"TUNDRA_LORA": path}, env)

    def string(s):
        return struct.pack("<Q", len(s)) + s

    def header(arch):
        native.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + string(b"general.architecture")
                           + struct.pack("<I", 8) + string(arch))

    header(b"qwen35moe")
    for source in sources:
        with pytest.raises(flags.ModularFlagError, match="only confirmed"):
            modular_env.apply(cfg, source, config_path=run)
    # The native loader checks tensor dimensions and routed expert layouts (lora_gguf_test, frost_host_test).
    header(b"qwen4exp")
    for source in sources:
        out = modular_env.apply(cfg, source, config_path=run)
        assert out["args"] == [*cfg["args"], "--lora", path]


def test_direct_server_rejects_invalid_config_before_start(profile, capsys):
    run, cfg = profile
    cfg["lora"][0]["scale"] = float("nan")
    run.write_text(json.dumps(cfg))
    with mock.patch.object(server.lifeline, "install_stop_handlers"), mock.patch.object(server, "Server") as listener:
        with pytest.raises(SystemExit) as exc:
            server._main(["--engine", "strata", "--config", str(run), "--port", "0"])
        assert exc.value.code == 2
        assert "lora[0].scale" in capsys.readouterr().err
        listener.assert_not_called()


def test_config_aliases_require_live_matching_metadata(profile):
    run, cfg = profile
    cfg["lora"] = [{"path": "domain.lora.gguf", "alias": "work", "scale": 0.1}, {"path": "style.gguf", "scale": 0}]
    run.write_text(json.dumps(cfg))
    tokenizer = Path(cfg["tokenizer"])
    tokenizer.mkdir()
    for name, text in (("vocab.json", "{}"), ("merges.txt", ""), ("token_type.json", "[]")):
        (tokenizer / name).write_text(text)
    tok = server.ByteTokenizer()
    engine = server.MockEngine(tok, "ok", lora_adapters=[("domain", 0.100000001), ("style", 0)])
    engine.spawn = (cfg["exe"], [])
    # Let the real server read the file and construct the service, then drive its HTTP loop here.
    class Ready(Exception):
        pass

    with mock.patch.object(server.lifeline, "install_stop_handlers"), \
            mock.patch("strata_tokenizer.Tokenizer", return_value=tok), \
            mock.patch.object(server, "start_engine_or_fallback", return_value=engine) as start, \
            mock.patch.object(server, "serve", side_effect=Ready) as listen, pytest.raises(Ready):
        server._main(["--engine", "strata", "--config", str(run), "--port", "0"])
    assert specs(server.engine_args(start.call_args.args[0])) == [
        str(run.parent / "domain.lora.gguf") + ":0.1", str(run.parent / "style.gguf") + ":0.0"]
    svc = listen.call_args.args[0]
    httpd = server.serve(svc, port=0)

    def post(scales, status=200):
        client = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            body = {"prompt": "hi", "max_tokens": 8}
            if scales is not None:
                body["lora_scales"] = scales
            client.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = client.getresponse()
            assert response.status == status, response.read()
            response.read()
        finally:
            client.close()
        return server.effective_lora_key(engine.seen_sampling[-1])

    try:
        for key in ("work", "domain", "domain.lora.gguf", str(run.parent / "domain.lora.gguf"), "0"):
            assert post({key: 0.25}) == (0.25, 0)
        assert post([0, 1]) == (0, 1)
        assert post(None) == (0.100000001, 0)
        post({"work": 1, "0": 0}, 400)
        engine.info["lora_adapters_list"].reverse()
        post({"work": 1}, 400)
        engine.info["lora_adapters_list"].reverse()
        engine.info["lora_adapters_list"][0]["default_scale"] = 0.5
        post({"work": 1}, 400)
        engine.info["lora_dynamic_scales"] = 0
        post({"work": 1}, 400)
    finally:
        httpd.shutdown()
        httpd.server_close()
