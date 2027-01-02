"""Shared launch checks. Keep storage imports out of unmanaged processes."""

import os
from pathlib import Path


def add_options(parser):
    import argparse

    parser.add_argument("--auth", action="store_true", help="require managed API keys")
    parser.add_argument("--auth-dir", help="enable managed keys in this private directory")
    parser.add_argument("--admin-ui", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--admin-remote", action="store_true", help="allow remote administration over plain HTTP")
    parser.add_argument("--no-metering", action="store_true")


def directory(options, config=None, override=None):
    value = override or os.getenv("TUNDRA_AUTH_DIR")
    if value:
        return Path(value).expanduser().absolute()
    if options.get("state_dir"):
        base = Path(config).absolute().parent if config else Path.cwd()
        return base / Path(options["state_dir"]).expanduser()
    from strata_control.paths import state_base

    return state_base() / "auth"


def requested_slots(cfg, parallel=None, groups=None):
    """Total requested capacity before the engine reports its actual batch size."""
    if groups is None and cfg.get("replicas"):
        from serve.replicas import gpu_groups

        groups = gpu_groups(cfg)
    requested = cfg.get("parallel") if parallel is None else parallel
    if requested is None:
        args = cfg.get("args") or []
        for flag in ("--batch", "--slots", "--parallel"):
            if flag in args and args.index(flag) + 1 < len(args):
                try:
                    requested = int(args[args.index(flag) + 1])
                except (ValueError, TypeError):
                    pass
    per_replica = requested if type(requested) is int and requested > 0 else 1
    return per_replica * (len(groups) if groups else 1)


def resolve(cfg, args, *, supervised=False):
    options = cfg.get("auth", {})
    if not isinstance(options, dict):
        raise ValueError("auth must be an object")
    for field in ("enabled", "admin_ui", "admin_remote", "metering", "strict_metering", "image_urls"):
        if field in options and type(options[field]) is not bool:
            raise ValueError(f"auth.{field} must be boolean")
    if getattr(args, "auth_dir", None) == "":
        raise ValueError("--auth-dir must name a private directory")
    enabled = (
        options.get("enabled")
        or getattr(args, "auth", False)
        or getattr(args, "auth_dir", None)
        or os.getenv("TUNDRA_AUTH") == "1"
        or os.getenv("TUNDRA_AUTH_DIR")
    )
    ui = getattr(args, "admin_ui", None)
    ui = options.get("admin_ui", False) if ui is None else ui
    remote = getattr(args, "admin_remote", False) or options.get("admin_remote", False)
    if not enabled:
        if ui or remote or getattr(args, "no_metering", False):
            raise ValueError("admin and metering switches require --auth")
        return None
    if supervised or getattr(args, "owner_fd", None) is not None:
        raise ValueError("managed keys require foreground serve, not runtime start")
    if (
        getattr(args, "api_key", None)
        or getattr(args, "no_api_key", False)
        or any(k in cfg for k in ("api_key", "api_keys", "telemetry_read_key"))
        or os.getenv("STRATA_API_KEY")
        or os.getenv("STRATA_TELEMETRY_KEY")
    ):
        raise ValueError("remove static keys and --no-api-key before --auth (see tundra keys import-config)")
    exe = str(cfg.get("exe", "")).replace("\\", "/").rsplit("/", 1)[-1]
    if exe.lower().removesuffix(".exe") == "tundra-glimmer-sm86":
        raise ValueError("Glimmer SM86 does not support managed keys")
    if options.get("state_dir") is not None and not isinstance(options["state_dir"], str):
        raise ValueError("auth.state_dir must be a path")
    metering = options.get("metering", True) and not getattr(args, "no_metering", False)
    if options.get("strict_metering") and not metering:
        raise ValueError("strict_metering requires metering")
    return dict(
        options,
        admin_ui=ui,
        admin_remote=remote,
        metering=metering,
        state_dir=directory(options, getattr(args, "config", None), getattr(args, "auth_dir", None)),
    )


GENERATIONS = frozenset(
    (
        "/completion",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
        "/v1/images/generations",
    )
)
ADMIN = "/v1/admin/"
ASSETS = {
    "/admin": "admin.html",
    "/admin/admin.css": "admin.css",
    "/admin/admin.js": "admin.js",
    "/admin/admin-charts.js": "admin-charts.js",
}
ROUTE_POLICY = {}


def routes(method, scope, *paths):
    for path in paths:
        ROUTE_POLICY[method, path] = scope


routes(
    "GET",
    "public",
    "",
    "/api-monitor",
    "/health",
    "/api/health",
    "/style.css",
    "/monitor.html",
    "/app.js",
    "/web/*",
    "/fonts/*",
    "/v1/images/files/{image}",
    *ASSETS,
)
routes("GET", "inference", "/props", "/models", "/models/*", "/v1/models", "/v1/models/*")
routes("GET", "read", "/metrics", "/metrics/prometheus", "/v1/telemetry", "/v1/status", "/slots", "/api/expert-heat")
routes("GET", "admin", "/status", "/config", "/settings", "/api/requests", "/mcp", "/tool-media/*")
routes(
    "POST",
    "inference",
    *GENERATIONS,
    "/tokenize",
    "/v1/tokenize",
    "/detokenize",
    "/v1/detokenize",
    "/v1/messages/count_tokens",
    "/v1/responses/*",
)
routes("POST", "admin", "/config", "/settings", "/load", "/unload", "/v1/load", "/v1/unload", "/v1/vram", "/slots/*")
routes("GET", "session", ADMIN + "session")
routes("POST", "session", ADMIN + "session")
routes("DELETE", "session", ADMIN + "session")
routes("GET", "admin", ADMIN + "keys", ADMIN + "events", ADMIN + "health")
routes(
    "GET",
    "self",
    ADMIN + "keys/{id}",
    ADMIN + "summary",
    ADMIN + "usage",
    ADMIN + "usage/requests",
    ADMIN + "usage/export",
)
routes("GET", "request", ADMIN + "usage/requests/{request_id}")
# Browsers omit Origin on a same-origin GET. The UI uses POST to supply it for export.
routes("POST", "self", ADMIN + "usage/export")
routes("POST", "admin", ADMIN + "keys", ADMIN + "keys/{id}/rotate")
routes("PATCH", "admin", ADMIN + "keys/{id}")
routes("DELETE", "admin", ADMIN + "keys/{id}")
