"""Managed HTTP policy, session state and administration endpoints."""

from __future__ import annotations

import collections
import hmac
import ipaddress
import json
import re
import secrets
import sqlite3
import sys
import threading
import time
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from serve.auth_config import ADMIN, ASSETS, GENERATIONS, ROUTE_POLICY
from serve.auth_store import (
    AuthCache,
    AuthStore,
    Denied,
    KeyLimits,
    bootstrap,
    credential,
    validate_reservations,
)
from serve.metering import MeterContext, UsageStore, Writer
from serve.server_parts.http_api import BadBody

CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
SECURITY = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
SCOPES = {
    "inference": ("inference",),
    "admin": ("admin",),
    "read": ("read",),
    "self": ("admin", "read"),
    "request": ("admin", "read", "inference"),
    "session": ("admin", "read"),
}
PATTERNS = [
    (
        method,
        re.compile(
            re.escape(path)
            .replace(r"\*", ".+")
            .replace(r"\{id\}", "(?:[A-Za-z0-9]{12}|env)")
            .replace(r"\{request_id\}", "[0-9a-f]{32}")
            .replace(r"\{image\}", r"[0-9a-f]{32}(?:\.png)?")
        ),
        policy,
    )
    for (method, path), policy in ROUTE_POLICY.items()
    if "*" in path or "{" in path
]


def route(method, path):
    found = ROUTE_POLICY.get((method, path))
    if found and "{" not in path and "*" not in path:
        return found
    for verb, pattern, policy in PATTERNS:
        if method == verb and pattern.fullmatch(path):
            return policy
    raise Denied("not_found", 404)


def deny(handler, exc):
    headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else {}
    if exc.status in (429, 503):
        headers["Retry-After"] = "1"
    handler._json(
        exc.status,
        {"error": {"code": exc.code, "type": exc.code, "message": exc.code.replace("_", " ")}},
        headers=headers,
    )


def single(headers, name):
    values = headers.get_all(name, [])
    if len(values) > 1:
        raise Denied("ambiguous_header", 403)
    return values[0] if values else None


def is_loopback(peer):
    address = ipaddress.ip_address(peer)
    mapped = getattr(address, "ipv4_mapped", None)
    return address.is_loopback or (mapped is not None and mapped.is_loopback)


def boundary(h, svc, site):
    host = single(h.headers, "Host")
    names = {f"[{n}]" if ":" in n else n for n in svc.host_names if "*" not in n}
    if not host or host.lower() not in {f"{n}:{h.server.server_port}" for n in names}:
        raise Denied("invalid_host", 403)
    if site:
        origin = single(h.headers, "Origin")
        if origin is not None and origin.lower() != "http://" + host.lower():
            raise Denied("invalid_origin", 403)
        if single(h.headers, "Sec-Fetch-Site") not in (None, "same-origin"):
            raise Denied("cross_site", 403)


def same_origin(h, *, admin_remote, mutation):
    # Browsers may omit Fetch Metadata on plain HTTP outside localhost.
    site = single(h.headers, "Sec-Fetch-Site")
    if site != "same-origin" and not (admin_remote and site is None):
        raise Denied("cross_site", 403)
    if mutation:
        if (single(h.headers, "Origin") or "").lower() != "http://" + single(h.headers, "Host").lower():
            raise Denied("invalid_origin", 403)
        if (single(h.headers, "Content-Type") or "").partition(";")[0].strip().lower() != "application/json":
            raise Denied("json_required", 415)


def body(h):
    data = json.loads(h._body() or b"{}")
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


class Sessions:
    def __init__(self, metering, admin_remote):
        self.admin_remote = admin_remote
        self.metering = metering
        self.guard = threading.Lock()
        self.sessions = collections.OrderedDict()
        self.failures = collections.OrderedDict()

    def purge(self, records):
        with self.guard:
            for sid, (kid, _, _, _) in list(self.sessions.items()):
                rec = records.get(kid)
                if not rec or not rec.active() or rec.scopes.isdisjoint(("admin", "read")):
                    del self.sessions[sid]

    def login(self, h, cache, name, old):
        addr = h.client_address[0]
        now = time.monotonic()
        with self.guard:
            since, count = self.failures.get(addr, (now, 0))
            if now - since >= 60:
                since, count = now, 0
            if count >= 8:
                raise Denied("rate_limit_exceeded", 429)
            self.failures[addr] = since, count + 1
            if len(self.failures) > 1024:
                self.failures.popitem(last=False)
        data = body(h)
        if "Authorization" in h.headers or "x-api-key" in h.headers:
            if "key" in data:
                raise Denied()
            token = credential(h.headers, bearer_only=True)
            if "Origin" in h.headers or "Sec-Fetch-Site" in h.headers:
                same_origin(h, admin_remote=self.admin_remote, mutation=True)
        else:
            same_origin(h, admin_remote=self.admin_remote, mutation=True)
            token = data.get("key")
        rec = cache.authenticate(token, "admin", "read")
        sid, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        with self.guard:
            self.failures.pop(addr, None)
            self.sessions.pop(old, None)
            cache.by_id[rec.key_id].require("admin", "read")
            self.sessions[sid] = rec.key_id, csrf, now, now
            if len(self.sessions) > 256:
                self.sessions.popitem(last=False)
        h._json(
            200,
            dict(key=rec.public(), csrf_token=csrf, metering=self.metering),
            headers={"Set-Cookie": f"{name}={sid}; HttpOnly; SameSite=Strict; Path=/v1/admin"},
        )

    def resume(self, h, cache, sid, mutation):
        now = time.monotonic()
        with self.guard:
            if sid not in self.sessions:
                raise Denied()
            kid, csrf, born, last = self.sessions[sid]
            rec = cache.by_id.get(kid)
            if now - last >= 900 or now - born >= 28800 or not rec or not rec.active():
                self.sessions.pop(sid)
                raise Denied()
            if cache.stale():
                raise Denied("auth_unavailable", 503)
            same_origin(h, admin_remote=self.admin_remote, mutation=mutation)
            if mutation and not hmac.compare_digest(csrf.encode(), (single(h.headers, "X-Tundra-CSRF") or "").encode()):
                raise Denied("invalid_csrf", 403)
            self.sessions[sid] = kid, csrf, born, now
            self.sessions.move_to_end(sid)
            return rec, csrf


class Managed:
    def __init__(self, options, slots=None):
        self.options = options
        self.env = bootstrap()
        self.auth = AuthStore(options["state_dir"])
        records = self.auth.records()
        if slots:
            validate_reservations(records, slots)
        if options.get("admin_remote"):
            if not self.env and not any(r.active() and "admin" in r.scopes for r in records):
                raise ValueError("--admin-remote requires an active admin key")
            print(
                "[tundra] WARNING: REMOTE ADMIN OVER PLAIN HTTP. Keys and sessions can be intercepted. "
                "Use a trusted network or an encrypted tunnel.",
                file=sys.stderr,
                flush=True,
            )
        self.usage = UsageStore(self.auth) if options.get("metering", True) else None
        self.writer = Writer(self.usage, strict=options.get("strict_metering", False)) if self.usage else None
        self.sessions = Sessions(self.writer is not None, options.get("admin_remote", False))
        self.barrier = threading.Condition()
        self.active = 0
        self.closing = False

    def start(self, svc):
        self.slots = svc.inference_slots
        self.limits = KeyLimits(self.slots)
        self.cache = AuthCache(self.auth, self.env, self.changed)
        try:
            validate_reservations(self.cache.by_id.values(), self.slots())
        except Exception:
            self.cache.close()
            raise
        self.cache.start()
        if self.writer:
            self.writer.thread.start()

    def changed(self, records):
        self.limits.reload(records)
        self.sessions.purge(records)

    def close(self, timeout=10):
        with self.barrier:
            if self.closing:
                return
            self.closing = True
            if not self.barrier.wait_for(lambda: not self.active, timeout):
                print(f"[tundra] WARNING: {self.active} handlers missed metering shutdown", file=sys.stderr)
        self.cache.close()
        if self.writer:
            self.writer.close()

    def finish(self, h, svc):
        try:
            if h.meter is not None and self.writer:
                self.writer.record(h.meter.seal(h.disconnected))
        finally:
            if h.ticket:
                self.limits.release(h.ticket, svc.release_inference)
            svc.request_trace.key_id = None
            svc.request_trace.admin = False
            if h.registered:
                with self.barrier:
                    self.active -= 1
                    self.barrier.notify_all()

    def health(self):
        m = self.writer.health() if self.writer else {"enabled": False}
        return dict(
            auth_keys_active=self.cache.active,
            auth_rejected_total=self.cache.rejected,
            revision=self.cache.revision,
            stale=self.cache.stale(),
            refresh_age_s=round(time.monotonic() - self.cache.last_ok, 3),
            metering=m,
            totals_dropped_db_error=m.get("totals_dropped_db_error", 0),
        )

    def dispatch(self, h, svc, path):
        try:
            verb = h.command
            if verb == "OPTIONS":
                verb = single(h.headers, "Access-Control-Request-Method") or "GET"
            scope = route(verb, path)
            admin = path in ASSETS or path.startswith(ADMIN)
            if path.lower().startswith("/web/admin") or (path in ASSETS and not self.options.get("admin_ui")):
                raise Denied("not_found", 404)
            if (
                admin
                and not is_loopback(h.client_address[0])
                and (
                    not self.options.get("admin_remote") or self.cache.stale() or self.cache.admin_until <= time.time()
                )
            ):
                raise Denied("admin_local_only", 403)
            if admin or scope == "admin":
                h.no_cors = True
                boundary(h, svc, path.startswith(ADMIN) or scope == "admin")
            if path.startswith("/v1/images/files/") and not self.options.get("image_urls", True):
                raise Denied("not_found", 404)
            if h.command == "OPTIONS":
                if admin or scope == "admin":
                    raise Denied("forbidden", 403)
                return True
            with self.barrier:
                if self.closing:
                    raise Denied("server_draining", 503)
                self.active += 1
                h.registered = True
            if path in ASSETS:
                self.asset(h, path)
                return False
            if path.startswith(ADMIN):
                self.api(h, path[len(ADMIN) :], scope)
                return False
            if scope == "public":
                return True
            if path in GENERATIONS:
                h.meter = MeterContext(path, svc.model)
            rec = self.cache.authenticate(credential(h.headers))
            h.key_id = svc.request_trace.key_id = rec.key_id
            if h.meter:
                h.meter.key_id = rec.key_id
            rec.require(*SCOPES[scope])
            h.is_admin = svc.request_trace.admin = "admin" in rec.scopes
            if h.is_admin and scope == "inference":
                try:
                    boundary(h, svc, True)
                except Denied:
                    svc.request_trace.admin = False
            h.managed_allowed = True
            if path in GENERATIONS:

                def cancelled():
                    if h._peer_closed():
                        h.disconnected = h.close_connection = True
                        return True
                    if self.cache.stale():
                        raise Denied("auth_unavailable", 503)
                    if self.writer and not self.writer.available():
                        raise Denied("metering_unavailable", 503)
                    return self.closing or svc.draining

                timeout = svc.queue_timeout_s
                h.ticket = self.limits.acquire(
                    rec.key_id,
                    svc.reserve_inference,
                    deadline=time.monotonic() + timeout if timeout is not None else None,
                    max_queue=svc.max_queue,
                    cancelled=cancelled,
                )
            return True
        except Denied as exc:
            if h.disconnected:
                return False
            if exc.status in (401, 403, 429):
                self.cache.rejected += 1
            if exc.code == "auth_unavailable" and path == ADMIN + "health":
                h._json(503, {"stale": True, "error": {"code": exc.code}}, retry_after=1)
            else:
                deny(h, exc)
        except BadBody as exc:
            deny(h, Denied("bad_body", exc.status))
        except KeyError:
            deny(h, Denied("not_found", 404))
        except (ValueError, OverflowError, CookieError, sqlite3.IntegrityError):
            if not h.answer_started:
                deny(h, Denied("invalid_request", 400))
        except (sqlite3.Error, OSError):
            if not h.answer_started:
                deny(h, Denied("storage_unavailable", 503))
        return False

    def asset(self, h, path):
        name = ASSETS[path]
        data = (Path(__file__).parent / "web" / name).read_bytes()
        if self.options.get("admin_remote") and name == "admin.html":
            data = data.replace(b'id="plain" hidden', b'id="plain"')
        h.send_response(200)
        mime = {"html": "text/html", "css": "text/css", "js": "text/javascript"}
        h.send_header("Content-Type", mime[name.split(".")[-1]] + "; charset=utf-8")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def api(self, h, path, scope):
        verb = h.command
        name = f"tundra_admin_{h.server.server_port}"
        cookies = SimpleCookie()
        try:
            cookies.load(h.headers.get("Cookie", ""))
        except CookieError:
            if path != "session" or verb != "POST":
                raise
        sid = cookies[name].value if name in cookies else None
        if path == "session" and verb == "POST":
            return self.sessions.login(h, self.cache, name, sid)
        if path == "session" or not ("Authorization" in h.headers or "x-api-key" in h.headers):
            rec, csrf = self.sessions.resume(h, self.cache, sid, verb != "GET" or path == "usage/export")
            if path == "session":
                if verb == "DELETE":
                    with self.sessions.guard:
                        self.sessions.sessions.pop(sid, None)
                    return h._json(
                        200,
                        {"ok": True},
                        headers={"Set-Cookie": f"{name}=; Max-Age=0; HttpOnly; SameSite=Strict; Path=/v1/admin"},
                    )
                return h._json(200, dict(key=rec.public(), csrf_token=csrf, metering=self.sessions.metering))
        else:
            rec = self.cache.authenticate(credential(h.headers))
        rec.require(*SCOPES[scope])
        admin = "admin" in rec.scopes
        params = {k: v[-1] for k, v in parse_qs(urlsplit(h.path).query).items()}
        if not admin:
            params["key_id"] = rec.key_id
        if path == "health":
            return h._json(200, self.health())
        if path == "events":
            return h._json(200, {"events": self.auth.events(int(params.get("cursor", 2**63 - 1)))})
        if path == "keys" or path.startswith("keys/"):
            kid = path.split("/")[1] if "/" in path else None
            if not admin and kid != rec.key_id:
                raise Denied("insufficient_scope", 403)
            if verb == "GET":
                used = self.usage.last_used() if self.usage else {}

                def public(r):
                    return dict(r.public(), last_used=used.get(r.key_id))

                return h._json(
                    200,
                    public(self.cache.by_id[kid]) if kid else {"keys": [public(r) for r in self.cache.by_id.values()]},
                )
            action = {"DELETE": "revoke", "PATCH": "update", "POST": "rotate" if kid else "create"}[verb]
            result = self.auth.mutate(action, kid, body(h), actor=rec.key_id, slots=self.slots())
            try:
                self.cache.refresh(force=True)
            except Exception:
                self.cache.last_ok = -float("inf")
                raise
            return h._json(201 if verb == "POST" else 200, result)
        if not self.usage:
            raise Denied("metering_disabled", 404)
        if path in ("usage", "summary"):
            result = self.usage.summary(params, series=path == "usage")
            result["incomplete"] |= bool(self.writer.lost)
            return h._json(200, result)
        if path == "usage/requests":
            return h._json(200, self.usage.page(params))
        if path.startswith("usage/requests/"):
            params.update(request_id=path.rsplit("/", 1)[1], limit=1, cursor=None)
            rows = self.usage.page(params)["requests"]
            if not rows:
                raise Denied("not_found", 404)
            return h._json(200, rows[0])
        if path == "usage/export":
            if params.get("format", "jsonl") not in ("csv", "jsonl"):
                raise ValueError("invalid export format")
            if verb == "POST":
                body(h)
            csv = params.get("format") == "csv"
            incomplete = bool(self.writer.lost) or self.usage.incomplete(params)
            h.send_response(200)
            h.send_header("Content-Type", "text/csv" if csv else "application/x-ndjson")
            h.send_header("X-Tundra-Incomplete", str(incomplete).lower())
            h.end_headers()
            for line in self.usage.export(params, incomplete):
                h.wfile.write(line.encode())
            return
        raise Denied("not_found", 404)
