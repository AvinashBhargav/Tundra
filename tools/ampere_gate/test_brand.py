import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
from serve import server
from strata_cli import cli, update_cmd
from strata_control import brand_names as brand


def test_names():
    assert not brand.UPDATE_FEED_URL or "niko1221/strata" not in brand.UPDATE_FEED_URL.lower()
    assert update_cmd.default_feed() == brand.UPDATE_FEED_URL
    assert cli.parser().prog == brand.CLI_PROG
    assert brand.APP_NAME.encode() in brand.render_index(
        (ROOT / "terminal/serve/web/index.html").read_bytes()
    )
    assert server.make_handler(None).server_version == brand.CLI_PROG
    assert brand.engine_name("mock") == "mock"


@pytest.mark.parametrize("engine", ["strata", brand.CLI_PROG])
@pytest.mark.parametrize(
    "legacy,current,inherited,expected",
    [
        ("7", None, {}, "7"),
        ("7", "0", {}, "0"),
        (None, "3", {}, "3"),
        ("7", "8", {"STRATA_TEST_SETTING": "5"}, "5"),
        (
            "7",
            "8",
            {"STRATA_TEST_SETTING": "5", brand.ENV_PREFIX + "TEST_SETTING": "0"},
            "0",
        ),
    ],
)
def test_real_child(engine, legacy, current, inherited, expected, tmp_path, monkeypatch):
    for k, v in inherited.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(brand.ENV_PREFIX + "OWNER_ATTEST_KEY", "do-not-propagate")
    # No hardware probe, process cleanup or server loop. Actual server parser,
    # engine selection, config loader, StrataEngine, lifeline and OS child.
    exe = tmp_path / "probe"
    key = brand.ENV_PREFIX + "TEST_SETTING"
    exe.write_text(f"""#!{sys.executable}
import json, os, sys
assert sys.argv[1] == '--serve'
assert not any(k.endswith('_OWNER_ATTEST_KEY') for k in os.environ)
with open('observed','w') as out:
    json.dump([os.environ['STRATA_TEST_SETTING'], os.environ[{key!r}]],out)
print('READY 4096',flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT': break
""")
    exe.chmod(0o700)
    if sys.platform == "win32":
        script = exe
        exe = script.with_suffix(".cmd")
        exe.write_text(f'@"{sys.executable}" "{script}" %*\n')
    env = {k: v for k, v in (("STRATA_TEST_SETTING", legacy), (key, current)) if v is not None}
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "exe": str(exe),
                "cwd": str(tmp_path),
                "env": env,
                "args": [],
                "tokenizer": str(tmp_path),
                "model_name": "probe",
                "backend": "cpu",
            }
        )
    )
    (tmp_path / "vocab.json").write_text('{"A":0}')
    (tmp_path / "merges.txt").write_text("")
    (tmp_path / "token_type.json").write_text("[1]")
    args = cli.parser().parse_args(["serve", "--engine", engine, "--config", str(config), "--port", "0"])
    assert args.engine == "strata"
    for func in (
        "card_note",
        "engine_arch_note",
        "igpu_split_warning",
        "end_leftover_engines",
        "engine_nice",
    ):
        monkeypatch.setattr(server, func, lambda *a, **k: None)
    monkeypatch.setattr(server.oomd_pacer, "make_room", lambda a: None)
    monkeypatch.setattr(server.lifeline, "install_stop_handlers", lambda *a: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    start = server.start_engine_or_fallback

    class Done(Exception):
        pass

    def exercise(*a, **k):
        process = start(*a, **k)
        try:
            assert isinstance(process, server.StrataEngine)
            assert process.proc.pid != os.getpid()
            assert json.loads((tmp_path / "observed").read_text()) == [expected] * 2
        finally:
            process.close()
        raise Done

    monkeypatch.setattr(server, "start_engine_or_fallback", exercise)
    plan, server_args = cli._launch_plan(args.config, args)
    assert plan["engine_exe"] == str(exe)
    with pytest.raises(Done):
        cli._serve_foreground(server._main, server_args, plan, output=args.output, quiet=False)


@pytest.mark.parametrize("alias_first", [False, True])
def test_cpp(tmp_path, alias_first):
    win = sys.platform == "win32"
    exe = tmp_path / ("brand.exe" if win else "brand")
    sources = [Path(__file__).with_name("test_brand.cpp"), ROOT / "downstream/brand/env_alias.cpp"]
    if alias_first:
        sources.reverse()
    prefix = f'STRATA_BRAND_PREFIX="{brand.ENV_PREFIX}"'
    if win:
        cmd = ["cl", "/EHsc", "/std:c++17", "/I", ROOT / "engine/include", "/D" + prefix,
               *sources, "/Fe:" + str(exe)]
    else:
        cmd = ["c++", "-std=c++17", "-I", ROOT / "engine/include", "-D" + prefix, *sources, "-o", exe]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", brand.ENV_PREFIX))}
    env.pop("CUDA_MODULE_LOADING", None)
    env["STRATA_EARLY"] = "old"
    env[brand.ENV_PREFIX + "EARLY"] = "current"
    env[brand.ENV_PREFIX + "RTX30_Q4_EXACT"] = "1"
    proc = subprocess.run([exe], env=env, capture_output=True, text=True, check=True)
    assert proc.stderr.count("deprecated") == 1


def test_rtx30_lazy_not_clobbered_by_hy4_startup():
    # Linking strata_hy4_flash into the unified binary must not pre-set CUDA_MODULE_LOADING=EAGER
    # via a global constructor, and dedicated-engine dispatch must happen before Qwen4 LAZY setup.
    for rel in ("engine/src/hy4flash_gguf/engine.cpp", "downstream/hy41/src/hy4flash_gguf/engine.cpp"):
        src = (ROOT / rel).read_text()
        assert "__attribute__((constructor" not in src, f"global constructor in {rel}"
        assert "kEnsureEagerCudaModulesInit" not in src, f"Windows static init in {rel}"
        entry = "int run_impl(int argc, char** argv, SessionPort* port) {" if rel.startswith("downstream/") else "int run(int argc, char** argv) {"
        body = src.split(entry, 1)[1]
        first_use = "LaunchSettings settings;" if rel.startswith("downstream/") else "return run_impl(argc, argv);"
        assert body.index("ScopedEagerCudaModules modules;") < body.index(first_use)
    adapter = (ROOT / "engine/src/modular/adapters/hy41/hy41_adapter.cpp").read_text()
    assert adapter.index("NativeLease lease_;") < adapter.index("ScopedEagerCudaModules modules_;") < adapter.index("DeviceScope device(")
    gen = (ROOT / "engine/src/program/generate.cpp").read_text()
    lazy_pos = gen.index("strata::core::rtx30_apply_lazy_module_loading()")
    for engine in ("hy41_flash", "hy4_flash", "qwen35"):
        assert gen.rindex(f"strata::{engine}::run(") < lazy_pos
    assert lazy_pos < gen.index("strata::core::apply_default_cuda_module_loading()")


def test_old_cache(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(probe NONE)
include("{ROOT.as_posix()}/engine/cmake/BrandShell.cmake")
file(WRITE "${{CMAKE_BINARY_DIR}}/value" "${{STRATA_GEOMETRY}}")
""")
    key = brand.ENV_PREFIX + "GEOMETRY"
    for flags, expected in [
        (["-DSTRATA_GEOMETRY=old"], "old"),
        (["-DSTRATA_GEOMETRY=bad", f"-D{key}=new"], "new"),
        (["-DSTRATA_GEOMETRY=rollback"], "rollback"),
    ]:
        subprocess.run(["cmake", "-S", tmp_path, "-B", tmp_path, *flags], check=True)
        assert (tmp_path / "value").read_text() == expected
        assert f"{key}:STRING={expected}" in (tmp_path / "CMakeCache.txt").read_text()


def test_remembered_upstream_is_not_reused(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from strata_cli import handover
    from strata_control import engine_component, updater

    for name in (brand.ENV_PREFIX + "UPDATE_FEED", "STRATA_UPDATE_FEED"):
        monkeypatch.delenv(name, raising=False)
    state = updater.State(tmp_path)
    state.data["feed"] = {
        "source": "https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json"
    }
    state.save()
    assert update_cmd._feed_source(SimpleNamespace(feed=None), tmp_path) == brand.UPDATE_FEED_URL
    assert handover.components_dir({}) == engine_component.components_dir({})
    assert brand.CLI_PROG in handover.components_dir({}).parts


@pytest.mark.parametrize("legacy", [True, False])
def test_independent_signer(legacy, monkeypatch, tmp_path):
    from strata_control import signing

    key = signing.generate_key()
    path = tmp_path / "public.json"
    path.write_text(json.dumps({"keys": [signing.public_part(key)]}))
    monkeypatch.setenv("STRATA_UPDATE_TRUSTED_KEYS", str(path if legacy else tmp_path / "wrong"))
    current = brand.ENV_PREFIX + "UPDATE_TRUSTED_KEYS"
    monkeypatch.delenv(current, raising=False)
    if not legacy:
        monkeypatch.setenv(current, str(path))
    brand.init_env()
    trusted = signing.load_trusted_keys()
    payload = b"fixture"
    signature = signing.sign_bytes(key, payload)
    assert signing.verify_bytes(trusted, payload, signature) == key["key_id"]
    with pytest.raises(signing.SignatureError):
        signing.verify_bytes(trusted, b"changed", signature)


def test_http_brand():
    from http.client import HTTPConnection
    from http.server import HTTPServer
    from threading import Thread
    from types import SimpleNamespace

    tok = server.ByteTokenizer()
    svc = server.Service(server.MockEngine(tok, "", max_context=4096), tok, None, model_name="text", vision=object())
    svc.config_output_cap = 128
    svc.images = SimpleNamespace(model="image")
    svc.aliases = ["alias"]
    with HTTPServer(("127.0.0.1", 0), server.make_handler(svc)) as httpd:
        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            for path in ("/", "/v1/models", "/web/locales/en.json", "/web/tokens.css"):
                client = HTTPConnection(*httpd.server_address, timeout=5)
                try:
                    client.request("GET", path)
                    resp = client.getresponse()
                    assert resp.status == 200
                    assert resp.getheader("Server").strip() == brand.CLI_PROG
                    body = resp.read()
                    assert b"Niko1221/Strata" not in body
                    if path == "/":
                        assert f"<title>{brand.APP_NAME}</title>".encode() in body
                        assert brand.TAGLINE.encode() in body
                    elif path == "/web/tokens.css":
                        assert all(value.encode() in body for value in brand.PALETTE.values())
                    elif path == "/v1/models":
                        models = json.loads(body)["data"]
                        assert [m["id"] for m in models] == ["text", "alias", "image"]
                        assert all(m["owned_by"] == brand.API_OWNED_BY for m in models)
                    else:
                        assert brand.APP_NAME in json.loads(body)["header.github"]
                finally:
                    client.close()
        finally:
            httpd.shutdown()
            thread.join()


def test_change_manifest_once(tmp_path):
    import shutil

    bundle = tmp_path / "terminal" / "strata_control"
    bundle.mkdir(parents=True)
    shutil.copy(brand.__file__, bundle)
    manifest = tmp_path / "brand" / "brand.json"
    manifest.parent.mkdir()
    cfg = {
        "app_name": "Test Product",
        "env_prefix": "TESTPRODUCT_",
        "cli_prog": "test-product",
        "repo_slug": "owner/test-product",
        "update_feed_url": "https://example.org/releases/feed.json",
        "api_owned_by": "example",
    }
    manifest.write_text(json.dumps(cfg))
    code = """from strata_control import brand_names as b
assert b.engine_name('test-product') == b.engine_name('strata') == 'strata'
assert b.APP_NAME == 'Test Product' and b.API_OWNED_BY == 'example'
assert b.export_env({'TESTPRODUCT_FOO':'0'})['STRATA_FOO']=='0'
assert b.UPDATE_FEED_URL=='https://example.org/releases/feed.json'
"""
    subprocess.run([sys.executable, "-c", code], cwd=bundle.parent, check=True)
    cmake = tmp_path / "engine" / "cmake"
    cmake.mkdir(parents=True)
    shutil.copy(ROOT / "engine/cmake/BrandShell.cmake", cmake)
    (bundle.parent / "strata.py").write_text("print('probe')")
    (cmake.parent / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\nproject(verify NONE)\ninclude(cmake/BrandShell.cmake)\n"
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", cmake.parent, "-B", build, "-DTESTPRODUCT_GEOMETRY=q4_lite"], check=True)
    assert "STRATA_GEOMETRY:STRING=q4_lite" in (build / "CMakeCache.txt").read_text()
    if sys.platform != "win32":
        assert (build / "cli/strata").resolve() == build / "cli/test-product"
        assert subprocess.check_output([build / "cli/test-product"], text=True).strip() == "probe"
    cfg["update_feed_url"] = "https://github.com/Niko1221/Strata/releases/latest/download/x"
    manifest.write_text(json.dumps(cfg))
    err = subprocess.run(
        [sys.executable, "-c", "from strata_control import brand_names"],
        cwd=bundle.parent,
        capture_output=True,
        check=False,
    )
    assert err.returncode and b"Invalid brand manifest" in err.stderr


@pytest.mark.parametrize("source", ["env", "cache"])
def test_arch_conflict(tmp_path, source):
    env = dict(os.environ)
    env.pop("CUDAARCHS", None)
    command = ["cmake", "--preset", "ampere-first", "-B", tmp_path]
    if source == "env":
        env["CUDAARCHS"] = "80-real"
    else:
        command += ["-DCMAKE_CUDA_ARCHITECTURES=80-real"]
    proc = subprocess.run(command, cwd=ROOT / "engine", env=env, capture_output=True, check=False)
    assert proc.returncode and b"AMPERE_FIRST requires '86-real'" in proc.stderr


def test_terminal_bundle(tmp_path):
    import shutil

    for directory in ("strata_control", "strata_cli"):
        shutil.copytree(ROOT / "terminal" / directory, tmp_path / directory)
    (tmp_path / "bin").mkdir()
    suffix = ".cmd" if sys.platform == "win32" else ""
    launcher = "strata" + suffix
    shutil.copy2(ROOT / "terminal/bin" / launcher, tmp_path / "bin" / launcher)
    (tmp_path / "bin" / launcher).chmod(0o755)
    shutil.copy2(ROOT / "terminal/strata.py", tmp_path / "strata.py")
    brand.stage_package(tmp_path, [launcher])
    env = dict(os.environ, STRATA_PYTHON="/missing")
    env.pop("PYTHONPATH", None)
    env[brand.ENV_PREFIX + "PYTHON"] = sys.executable
    command = tmp_path / "bin" / (brand.CLI_PROG + suffix)
    output = subprocess.check_output([command, "--version"], env=env, text=True)
    assert output.startswith(brand.CLI_PROG + " ")
    for args in ([], ["keys"], ["usage"]):
        help_text = subprocess.check_output([command, *args, "--help"], env=env, text=True)
        assert " ".join([brand.CLI_PROG, *args]) in help_text
    for args in (["keys", "list"], ["usage", "summary"]):
        result = subprocess.run([command, *args, "--output", "json"], env=env, text=True, capture_output=True)
        assert result.returncode == 2 and "full terminal package" in json.loads(result.stdout)["error"]["message"]
    assert brand.package_name("1", "linux") == brand.CLI_PROG + "-terminal-1-linux"
    assert (tmp_path / "bin" / launcher).exists()
    assert (tmp_path / "strata_control/brand.json").read_bytes() == (ROOT / "brand/brand.json").read_bytes()
