"""Local key administration or an explicit connection to the running server."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit


def flags(parser, nested=False):
    default = argparse.SUPPRESS if nested else None
    parser.add_argument("--dir", "--auth-dir", dest="auth_dir", default=default)
    parser.add_argument("--config", default=default)
    parser.add_argument("--url", default=default, help="live server URL, authenticated with TUNDRA_ADMIN_KEY")
    parser.add_argument("-q", "--quiet", action="store_true", default=default)
    parser.add_argument("--output", choices=("human", "json"), default=default if nested else "human")


def register(sp):
    parser = sp.add_parser("keys", help="manage serving API keys")
    flags(parser)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "list", "show", "update", "revoke", "rotate", "import-config"):
        p = commands.add_parser(action)
        flags(p, True)
        if action in ("show", "update", "revoke", "rotate"):
            p.add_argument("key_id")
        if action in ("create", "update", "rotate"):
            p.add_argument("--name", required=action == "create")
            p.add_argument("--scope", action="append", help="inference, read or admin (repeatable)")
            p.add_argument("--expires-at", help="Unix timestamp or none")
            p.add_argument("--max-concurrent", help="positive integer or none")
            p.add_argument("--reserved-capacity", type=int)
        if action == "import-config":
            p.add_argument("source", nargs="?")


def local(a):
    from serve.auth_config import directory
    from serve.auth_store import AuthStore

    path = a.config or getattr(a, "source", None)
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(cfg, dict) or not isinstance(cfg.get("auth", {}), dict):
        raise ValueError("invalid config")
    if not isinstance(cfg.get("auth", {}).get("state_dir") or "", str) or a.auth_dir == "":
        raise ValueError("invalid auth directory")
    root = directory(cfg.get("auth", {}), path, a.auth_dir)
    return AuthStore(root, initialize=a.action in ("create", "import-config")), cfg


def remote(a, method, path, payload=None, *, stream=False):
    from serve.auth_store import TOKEN

    url = urlsplit(a.url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/") not in ("", "/v1")
    ):
        raise ValueError("use the server base URL")
    token = os.environ.get("TUNDRA_ADMIN_KEY", "")
    if not 1 <= len(token) <= 512 or not TOKEN.fullmatch(token):
        raise ValueError("set TUNDRA_ADMIN_KEY for --url")
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = cls(url.hostname, url.port, timeout=30)
    try:
        conn.request(
            method,
            "/v1/admin/" + path,
            json.dumps(payload) if payload is not None else None,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        with conn.getresponse() as res:
            if not 200 <= res.status < 300:
                raise ValueError(f"admin request failed (HTTP {res.status})")
            if stream:
                if res.getheader("X-Tundra-Incomplete") == "true":
                    print("Warning: incomplete export", file=sys.stderr)
                for line in res:
                    sys.stdout.write(line.decode())
                return None
            return json.load(res)
    except http.client.HTTPException as exc:
        raise ValueError("admin connection failed") from exc
    finally:
        conn.close()


def import_config(store, cfg):
    def keys(value):
        if not value or isinstance(value, str) and value.strip().lower() == "none":
            return []
        if not isinstance(value, (str, list)) or (
            isinstance(value, list) and not all(isinstance(k, str) for k in value)
        ):
            raise ValueError("expected a key or list of keys")
        return [k.strip() for k in (value if isinstance(value, list) else value.split(","))]

    if not isinstance(cfg, dict) or not isinstance(cfg.get("api_keys") or {}, dict):
        raise ValueError("expected a static key config")
    entries = {}
    for i, key in enumerate(keys(cfg.get("api_key")), 1):
        entries[key] = {"name": f"Inference {i}"}
    for i, (key, limits) in enumerate((cfg.get("api_keys") or {}).items(), 1):
        key = key.strip()
        if key.lower() == "none":
            raise ValueError("invalid static key")
        if limits is not None and (
            not isinstance(limits, dict) or limits.keys() - {"name", "max_concurrent", "reserved_capacity"}
        ):
            raise ValueError("invalid static key limits")
        entries[key] = {"name": f"Client {i}", **(limits or {})}
    for i, key in enumerate(keys(cfg.get("telemetry_read_key")), 1):
        if key in entries:
            raise ValueError("telemetry key must be distinct")
        entries[key] = {"name": f"Telemetry {i}", "scopes": ["read"]}
    if not entries:
        raise ValueError("no static keys in config")
    return store.mutate("import", imports=entries.items())


def keys(a):
    action, kid = a.action, getattr(a, "key_id", None)
    if kid and not re.fullmatch("[A-Za-z0-9]{12}|env", kid):
        raise ValueError("expected a public key ID")
    fields = {}
    if action in ("create", "update", "rotate"):
        if a.scope:
            fields["scopes"] = [s.strip() for group in a.scope for s in group.split(",")]
        if a.name is not None:
            fields["name"] = a.name
        for field in ("expires_at", "max_concurrent", "reserved_capacity"):
            v = getattr(a, field)
            if v is not None:
                fields[field] = None if v == "none" else int(v)
    if a.url is not None:
        if action == "import-config":
            raise ValueError("import-config requires local access")
        verb = {"create": "POST", "rotate": "POST", "revoke": "DELETE", "update": "PATCH"}.get(action, "GET")
        path = "keys" + ("/" + kid if kid else "") + ("/rotate" if action == "rotate" else "")
        return remote(a, verb, path, fields if verb != "GET" else None)
    store, cfg = local(a)
    if action == "import-config":
        if a.source and a.config:
            cfg = json.loads(Path(a.source).read_text(encoding="utf-8-sig"))
        return import_config(store, cfg)
    if action in ("list", "show"):
        used = {}
        if (store.path.parent / "usage.db").exists():
            from serve.metering import UsageStore

            used = UsageStore(store, initialize=False).last_used()
        rows = [dict(r.public(), last_used=used.get(r.key_id)) for r in store.records() if not kid or r.key_id == kid]
        if kid and not rows:
            raise ValueError("unknown key ID")
        return rows[0] if kid else {"keys": rows}
    from serve.auth_config import requested_slots

    # Without an explicit limit, the launch command may still supply --parallel.
    slots = requested_slots(cfg) if cfg.get("parallel") is not None else None
    return store.mutate(action, kid, fields, slots=slots)


def run(a):
    import sqlite3

    from strata_cli import usage_cmd

    try:
        result = keys(a) if a.command == "keys" else usage_cmd.usage(a)
    except ModuleNotFoundError as exc:
        if exc.name != "serve":
            raise
        raise ValueError(f"{a.command} requires the full terminal package with server modules") from None
    except sqlite3.IntegrityError:
        raise ValueError("duplicate key or invalid record") from None
    except (sqlite3.Error, OSError) as exc:
        raise ValueError(f"storage or connection error: {exc}") from exc
    except KeyError:
        raise ValueError("unknown key ID") from None
    if result is None:
        return 0
    if a.output == "json":
        print(json.dumps(result, ensure_ascii=False))
    elif a.quiet:
        if "key" in result:
            print(result["key"])
        elif "keys" in result:
            for r in result["keys"]:
                print(r["key_id"])
        elif "key_id" in result:
            print(result["key_id"])
    else:
        rows = result.get("keys", [result])
        for row in rows:
            if "scopes" in row:
                print(row["key_id"], row["name"], ",".join(row["scopes"]), "active" if row["active"] else "inactive")
                if "key" in row:
                    print("Save this key now. It will not be shown again.")
                    print(row["key"])
                print(
                    "  "
                    + "  ".join(
                        f"{k}={row.get(k)}" for k in ("expires_at", "max_concurrent", "reserved_capacity", "last_used")
                    )
                )
            else:
                print(json.dumps(row, indent=2, ensure_ascii=False))
    if a.action == "create":
        print("Start the server with tundra serve --auth.", file=sys.stderr)
    return 1 if result.get("ok") is False else 0
