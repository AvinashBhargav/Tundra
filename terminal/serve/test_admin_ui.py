from pathlib import Path

from serve.admin_api import CSP, SECURITY
from serve.test_admin_api import live_server as live_server
from serve.test_admin_api import running


def test_ui_assets_and_csp(live):
    for path in ("/admin", "/admin/admin.css", "/admin/admin.js", "/admin/admin-charts.js"):
        status, data, h = live.call("GET", path)
        assert status == 200 and data
        for k, v in SECURITY.items():
            assert h[k] == v
        assert not h.get("Access-Control-Allow-Origin")
        assert b"https://" not in data and b"innerHTML" not in data
        assert b"sessionStorage" not in data and b"localStorage" not in data
        if path == "/admin":
            assert data.count(b"<script") == 1 and b'<script type="module" src="/admin/admin.js"></script>' in data
            assert b'id="plain" hidden' in data
    assert "'unsafe-inline'" not in CSP
    for path in ("/admin/../server.py", "/admin/app.js", "/web/admin.js", "/web/Admin.js"):
        assert live.call("GET", path)[0] == 404
    for path in ("/web/tokens.css", "/web/components.css", "/web/favicon.svg", "/fonts/outfit-latin-wght.woff2"):
        assert live.call("GET", path)[0] == 200


def test_ui_disabled(tmp_path):
    with running(tmp_path, admin_ui=False) as c:
        assert c.call("GET", "/admin")[0] == 404
        assert c.call("GET", "/admin/admin.js")[0] == 404
        assert c.call("GET", "/v1/admin/health", "admin")[0] == 200


def test_read_scope_degradation(live):
    assert b'data-managed="true"' in live.call("GET", "/")[1]
    web = Path(__file__).with_name("web")
    app = (web / "app.js").read_text()
    monitor = (web / "monitor.js").read_text()
    assert "r.status === 403 && managedAuth" in app and 'managedAuth ? ""' in app
    assert "if (!managedAuth) try" in monitor and "forbidden(error)" in monitor
    assert live.call("GET", "/metrics", "inference")[0] == 403
    assert live.call("GET", "/metrics", "invalid")[0] == 401
    for url in ("/metrics?format=prometheus", "/metrics/prometheus"):
        status, data, _ = live.call("GET", url, "read")
        assert status == 200
        for k in ("auth_keys_active", "auth_rejected_total", "metering_queue_depth", "metering_dropped_total"):
            assert ("tundra:" + k).encode() in data
        assert b"__other__" not in data


def test_admin_expiry_and_export_inputs():
    js = (Path(__file__).with_name("web") / "admin.js").read_text()
    assert 'Math.floor(Date.parse($("expiry").value)/1000)' in js
    export = js.split('document.querySelectorAll("[data-export]")', 1)[1].split("async function view", 1)[0]
    assert 'const lookup = $("lookup").value.trim()' in export
    assert 'if (lookup) q.set("request_id",lookup)' in export
