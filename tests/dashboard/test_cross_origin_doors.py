"""The dashboard answers only its own page, and draws every value as text.

Each row asks for the safe answer.  Nothing here reaches a real tmux:
subprocess.run is replaced by a recorder for any tmux argv.  Every row runs in
a fresh HOME and working folder under tmp_path, so the channel store is made
up and lives inside the test's own folder.  Clients use a real base_url
(127.0.0.1:8420); the TestClient default host "testserver" is refused like any
other unknown name.
"""

import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import http.client
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

import synapt.dashboard.app as dash
from synapt.dashboard import gate
from synapt.recall.core import project_data_dir

OWN = "http://127.0.0.1:8420"
EVIL = "http://evil.example"
SESSION = "rowsess"
TEMPLATE = Path(dash.__file__).parent / "template.html"
RENDER_JS = Path(__file__).parent / "page_render.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH, so the page's drawing code cannot run")
posix_names = pytest.mark.skipif(sys.platform == "win32", reason="Windows folder names cannot hold < > \" so these names cannot be made there")


@pytest.fixture
def box(tmp_path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    (proj / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(proj)
    data = project_data_dir(Path.cwd()).resolve()
    assert data.is_relative_to(tmp_path.resolve()), data

    calls: list[list[str]] = []
    real_run = subprocess.run

    def run(cmd, *a, **kw):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "tmux":
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="" if kw.get("text") else b"", stderr=b"")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(dash.subprocess, "run", run)

    class Box:
        pass

    b = Box()
    b.root, b.home, b.proj, b.calls = tmp_path, home, proj, calls
    b.store = home / ".synapt" / "channels"
    return b


def snapshot(root: Path) -> dict:
    out = {}
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            out[p] = (st.st_size, st.st_mtime_ns)
    return out


def changed(before: dict, root: Path) -> list[Path]:
    after = snapshot(root)
    return sorted(p for p, v in after.items() if before.get(p) != v)


def client(tmux=True, base=OWN, allow_hosts=()):
    app = dash.create_app(tmux_session=SESSION if tmux else None, allow_hosts=allow_hosts)
    return TestClient(app, base_url=base)


def hdr(origin=None, **extra):
    h = {} if origin is None else {"Origin": origin}
    h.update({k.replace("_", "-"): v for k, v in extra.items()})
    return h


def asgi(app, headers, method="GET", path="/", kind="http"):
    """Send one raw request through the app; return (status, body) or ('ws', first message)."""
    sent = []
    scope = {
        "type": kind, "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http" if kind == "http" else "ws",
        "method": method, "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers],
        "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8420),
    }
    first = {"type": "websocket.connect"} if kind == "websocket" else {"type": "http.request", "body": b"", "more_body": False}
    queue = [first]

    async def receive():
        if queue:
            return queue.pop(0)
        await asyncio.sleep(3600)

    async def send(message):
        sent.append(message)

    async def go():
        await asyncio.wait_for(app(scope, receive, send), 5)

    try:
        asyncio.run(go())
    except asyncio.TimeoutError:
        pass
    if kind == "websocket":
        return sent[0]["type"] if sent else None
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], body, dict((k.decode(), v.decode()) for k, v in start["headers"])


def render(part, data, tmp: Path) -> str:
    path = tmp / f"{part}.json"
    path.write_text(json.dumps(data))
    out = subprocess.run(["node", str(RENDER_JS), str(TEMPLATE), part, str(path)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout


# === the writing routes, from another site ====================================

def test_r1_input_foreign_origin_refused(box):
    r = client().post("/api/agent/w1/input", data={"text": "echo hi"}, headers=hdr(EVIL))
    assert r.status_code == 403 and box.calls == [], (r.status_code, box.calls)


@pytest.mark.parametrize("origin", [OWN, None], ids=["own-origin", "no-origin"])
def test_c1_input_control_goes_through(box, origin):
    r = client().post("/api/agent/w1/input", data={"text": "echo hi"}, headers=hdr(origin))
    assert r.status_code == 200
    assert box.calls == [["tmux", "send-keys", "-t", f"{SESSION}:w1", "echo hi", "Enter"]]


def test_r2_post_foreign_origin_writes_nothing(box):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/post/dev", data={"message": "planted"}, headers=hdr(EVIL))
    written = changed(before, box.root)
    assert r.status_code == 403 and written == [], (r.status_code, written)


@pytest.mark.parametrize("origin", [OWN, None], ids=["own-origin", "no-origin"])
def test_c2_post_control_writes(box, origin):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/post/dev", data={"message": "planted"}, headers=hdr(origin))
    assert r.status_code == 200
    assert any(p.suffix == ".jsonl" and "planted" in p.read_text() for p in changed(before, box.root))


def test_r2_join_foreign_origin_writes_nothing(box):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/join/dev", data={"name": "visitor"}, headers=hdr(EVIL))
    written = changed(before, box.root)
    assert r.status_code == 403 and written == [], (r.status_code, written)


def test_c2_join_control_writes(box):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/join/dev", data={"name": "visitor"}, headers=hdr(OWN))
    assert r.status_code == 200 and changed(before, box.root)


def _uploads():
    d = Path(tempfile.gettempdir()) / "synapt-uploads"
    return set(d.iterdir()) if d.is_dir() else set()


def test_r2_upload_foreign_origin_refused(box):
    c = client()
    before = _uploads()
    r = c.post("/api/agent/w1/upload", files={"file": ("note.txt", b"x", "text/plain")}, headers=hdr(EVIL))
    new = _uploads() - before
    for p in new:
        p.unlink()
    assert r.status_code == 403 and box.calls == [] and not new, (r.status_code, box.calls, new)


def test_c2_upload_control(box):
    c = client()
    before = _uploads()
    r = c.post("/api/agent/w1/upload", files={"file": ("note.txt", b"x", "text/plain")}, headers=hdr(OWN))
    new = _uploads() - before
    for p in new:
        p.unlink()
    assert r.status_code == 200 and len(new) == 1 and box.calls[0][:4] == ["tmux", "send-keys", "-t", f"{SESSION}:w1"]


def test_r2_key_foreign_origin_refused(box):
    r = client().post("/api/agent/w1/key", data={"key": "C-c"}, headers=hdr(EVIL))
    assert r.status_code == 403 and box.calls == [], (r.status_code, box.calls)


def test_c2_key_control(box):
    r = client().post("/api/agent/w1/key", data={"key": "C-c"}, headers=hdr(OWN))
    assert r.status_code == 200 and box.calls == [["tmux", "send-keys", "-t", f"{SESSION}:w1", "C-c"]]


def _memento_name(c):
    # The memento roster is built into the app; read one name from its page.
    page = c.get("/memento", headers=hdr(OWN)).text
    return re.search(r'class="talk" data-agent="([a-z]+)"', page).group(1)


def test_r2_memento_say_foreign_origin_refused(box):
    c = client()
    name = _memento_name(c)
    r = c.post(f"/memento/say/{name}", data={"text": "echo hi"}, headers=hdr(EVIL))
    assert r.status_code == 403 and box.calls == [], (r.status_code, box.calls)


def test_c2_memento_say_control(box):
    c = client()
    name = _memento_name(c)
    r = c.post(f"/memento/say/{name}", data={"text": "echo hi"}, headers=hdr(OWN))
    assert r.status_code == 200 and box.calls[0] == ["tmux", "send-keys", "-t", f"{SESSION}:{name}", "echo hi", "Enter"]


# === websockets: a small one that exists only in this test =====================

def _probe_ws_app(**kw):
    app = dash.create_app(**kw)
    seen = []

    @app.websocket("/ws/probe")
    async def probe(websocket: WebSocket):
        await websocket.accept()
        seen.append(await websocket.receive_text())
        await websocket.close()

    return app, seen


def _ws(origin=None, base=OWN):
    app, seen = _probe_ws_app()
    try:
        # websocket_connect needs the full URL, or it says Host: testserver.
        url = base.replace("http", "ws", 1) + "/ws/probe"
        with TestClient(app, base_url=base).websocket_connect(url, headers=hdr(origin)) as ws:
            ws.send_text("typed")
        return True, seen
    except WebSocketDisconnect:
        return False, seen


def test_r3_websocket_foreign_origin_refused_before_accept(box):
    accepted, seen = _ws(EVIL)
    assert not accepted and seen == [], (accepted, seen)


def test_r3_websocket_null_origin_refused(box):
    accepted, seen = _ws("null")
    assert not accepted and seen == []


def test_r3_websocket_foreign_host_refused(box):
    accepted, seen = _ws(None, base="http://evil.example")
    assert not accepted and seen == []


def test_r3_websocket_refused_with_close_before_accept(box):
    app, _ = _probe_ws_app()
    first = asgi(app, [("Host", "127.0.0.1:8420"), ("Origin", EVIL)], path="/ws/probe", kind="websocket")
    assert first == "websocket.close", first


@pytest.mark.parametrize("origin", [OWN, None], ids=["own-origin", "no-origin"])
def test_c3_websocket_own_origin_or_none_accepted(box, origin):
    accepted, seen = _ws(origin)
    assert accepted and seen == ["typed"]


# === Host: names a page can rebind are refused ================================

def test_r4_foreign_host_refused(box):
    r = client(base="http://evil.example").get("/")
    assert r.status_code == 400, r.status_code


def test_r4_foreign_host_api_refused(box):
    r = client(base="http://evil.example").get("/api/nav")
    assert r.status_code == 400, (r.status_code, r.text[:200])


def test_r4_foreign_host_openapi_refused(box):
    r = client(base="http://evil.example").get("/openapi.json")
    assert r.status_code == 400, r.status_code


def test_r4_testserver_is_just_another_name(box):
    r = TestClient(dash.create_app()).get("/")
    assert r.status_code == 400


def test_c4_own_host_served(box):
    assert client().get("/").status_code == 200


@pytest.mark.parametrize("host", [
    "127.0.0.1:8420", "127.0.0.1", "localhost:8420", "LocalHost:8420", "[::1]:8420", "[::1]",
    "192.168.1.5:8420", "10.0.0.7", "[fe80::1]:8420",
])
def test_c4_ip_addresses_and_localhost_served(box, host):
    status, _, _ = asgi(dash.create_app(), [("Host", host)], path="/api/channels")
    assert status == 200, (host, status)


@pytest.mark.parametrize("headers", [
    [],
    [("Host", "127.0.0.1:8420"), ("Host", "127.0.0.1:8420")],
    [("Host", "evil.example")],
    [("Host", "evil.example:8420")],
    [("Host", "user@127.0.0.1:8420")],
    [("Host", "localhost.:8420")],
    [("Host", "127.0.0.1.:8420")],
    [("Host", "::1")],
    [("Host", "127.0.0.1:84x0")],
    [("Host", "127.0.0.1:")],
    [("Host", "localhost.evil.example")],
    [("Host", "127.1")],
    [("Host", "")],
], ids=["missing", "doubled", "name", "name-port", "user-part", "trailing-dot", "ip-trailing-dot",
        "v6-without-brackets", "bad-port", "empty-port", "localhost-prefix", "short-ip", "empty"])
def test_r4_odd_host_refused(box, headers):
    status, body, h = asgi(dash.create_app(), headers, path="/api/channels")
    assert status == 400, (headers, status)
    assert h["content-type"].startswith("text/plain")


def test_r4_refusal_is_plain_and_does_not_repeat_the_header(box):
    status, body, h = asgi(dash.create_app(), [("Host", "<b>x</b>.example")], path="/")
    assert status == 400 and h["content-type"].startswith("text/plain")
    assert b"<b>" not in body and b"--allow-host NAME" in body
    assert h.get("x-content-type-options") == "nosniff"


def test_c4_allowed_name_served(box):
    app = dash.create_app(allow_hosts=("MyBox.local",))
    assert asgi(app, [("Host", "mybox.local:8420")], path="/api/channels")[0] == 200
    assert asgi(app, [("Host", "MYBOX.local")], path="/api/channels")[0] == 200
    assert asgi(app, [("Host", "other.local")], path="/api/channels")[0] == 400


# === Origin, on every method ==================================================

@pytest.mark.parametrize(("host", "origin"), [
    ("127.0.0.1:8420", "http://127.0.0.1:8421"),
    ("127.0.0.1:8420", "http://localhost:8420"),
    ("127.0.0.1:8420", "null"),
    ("127.0.0.1:8420", "http://evil.example"),
    ("127.0.0.1:8420", "file://"),
    ("127.0.0.1:8420", "http://127.0.0.1:8420/path"),
    ("localhost", "http://localhost:8080"),
    ("localhost", "https://localhost:80"),
], ids=["other-port", "other-name", "null", "foreign", "file", "with-path", "no-port-vs-8080", "https-on-80"])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_r9_origin_not_this_host_and_port_refused(box, host, origin, method):
    status, body, h = asgi(dash.create_app(), [("Host", host), ("Origin", origin)], method=method, path="/api/channels")
    assert status == 403, (host, origin, method, status)
    assert h["content-type"].startswith("text/plain") and origin.encode() not in body


def test_r9_two_origins_refused(box):
    status, _, _ = asgi(dash.create_app(), [("Host", "127.0.0.1:8420"), ("Origin", OWN), ("Origin", OWN)], path="/api/channels")
    assert status == 403


@pytest.mark.parametrize(("host", "origin"), [
    ("127.0.0.1:8420", "http://127.0.0.1:8420"),
    ("localhost:8420", "http://LOCALHOST:8420"),
    ("localhost", "http://localhost"),
    ("localhost:80", "http://localhost"),
    ("localhost", "https://localhost"),
    ("[::1]:8420", "http://[::1]:8420"),
], ids=["same", "case", "default-port", "explicit-80", "https-default", "v6"])
def test_c9_same_host_and_port_served(box, host, origin):
    status, _, _ = asgi(dash.create_app(), [("Host", host), ("Origin", origin)], method="POST", path="/api/channels")
    assert status == 405, (host, origin, status)  # through the gate; the route itself is GET only


def test_c9_allowed_name_origin_served(box):
    app = dash.create_app(allow_hosts=("box.example",))
    status, _, _ = asgi(app, [("Host", "127.0.0.1:8420"), ("Origin", "https://box.example")], path="/api/channels")
    assert status == 200


# === no Origin: scripts pass, a write the browser marks as another site's does not

@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_r10_write_marked_by_another_site_refused(box, site):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/post/dev", data={"message": "planted"}, headers=hdr(Sec_Fetch_Site=site))
    assert r.status_code == 403 and changed(before, box.root) == [], r.status_code
    r = c.post("/api/agent/w1/input", data={"text": "x"}, headers=hdr(Sec_Fetch_Site=site))
    assert r.status_code == 403 and box.calls == []


@pytest.mark.parametrize("site", [None, "same-origin", "none"], ids=["no-sec-fetch-site", "same-origin", "none"])
def test_c10_write_from_own_page_or_typed_goes_through(box, site):
    headers = {} if site is None else hdr(Sec_Fetch_Site=site)
    r = client().post("/api/post/dev", data={"message": "mine"}, headers=headers)
    assert r.status_code == 200


# === another site's GET: refused, except a person opening one of the pages

def visit(site="cross-site", mode="navigate", dest="document", origin=None):
    return hdr(origin, Sec_Fetch_Site=site, Sec_Fetch_Mode=mode, Sec_Fetch_Dest=dest)


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
@pytest.mark.parametrize("path", ["/", "/console", "/memento"])
def test_c19_link_from_another_page_opens_each_page(box, path, site):
    r = client().get(path, headers=visit(site))
    assert r.status_code == 200, (path, r.status_code, r.text[:200])


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
@pytest.mark.parametrize("dest", ["image", "script", "empty"])
@pytest.mark.parametrize("path", ["/memento/leonard/w1?smart=1", "/api/agents"])
def test_r19_get_that_acts_loaded_by_another_site_refused(box, path, dest, site):
    r = client().get(path, headers=visit(site, mode="no-cors", dest=dest))
    assert r.status_code == 403 and r.text.strip() == gate.CROSS_SITE_REFUSED, (r.status_code, r.text[:200])


def test_r19_refused_with_an_own_origin_too(box):
    # "Origin or not": the Sec-Fetch-Site word decides even beside a same-host Origin.
    r = client().get("/api/agents", headers=visit(mode="cors", dest="empty", origin=OWN))
    assert r.status_code == 403


@pytest.mark.parametrize("path", ["/api/agents", "/api/channels", "/memento/leonard/w1", "/console/feed", "/api/stream"])
def test_r19_visit_to_a_route_that_is_not_a_page_refused(box, path):
    r = client().get(path, headers=visit())
    assert r.status_code == 403, (path, r.status_code)


@pytest.mark.parametrize("path", ["/", "/console", "/memento"])
def test_r19_page_inside_another_sites_frame_refused(box, path):
    r = client().get(path, headers=visit(dest="iframe"))
    assert r.status_code == 403


@pytest.mark.parametrize("path", ["/console/", "/memento/", "//", "/console/x"])
def test_r19_visit_to_a_near_page_path_refused(box, path):
    headers = [("Host", "127.0.0.1:8420"), *visit().items()]
    status, _, _ = asgi(dash.create_app(), headers, path=path)
    assert status == 403, (path, status)


def test_r19_form_post_navigation_from_another_site_refused(box):
    before = snapshot(box.root)
    r = client().post("/api/post/dev", data={"message": "planted"}, headers=visit())
    assert r.status_code == 403 and changed(before, box.root) == []
    r = client().post("/", headers=visit())
    assert r.status_code == 403


def test_r19_head_navigation_from_another_site_refused(box):
    assert client().head("/", headers=visit()).status_code == 403


@pytest.mark.parametrize("headers", [
    [("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Site", "same-origin")],
    [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")],
    [("Sec-Fetch-Site", " Cross-Site ")],
    [("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "navigate"), ("Sec-Fetch-Mode", "navigate"), ("Sec-Fetch-Dest", "document")],
    [("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "cors"), ("Sec-Fetch-Dest", "document")],
], ids=["cross-then-same", "same-then-cross", "case-and-space", "mode-twice", "mode-cors"])
def test_r19_odd_sec_fetch_values_refused(box, headers):
    status, _, _ = asgi(dash.create_app(), [("Host", "127.0.0.1:8420"), *headers], path="/")
    assert status == 403


@pytest.mark.parametrize("site", ["same-origin", "none"])
@pytest.mark.parametrize("dest", ["image", "script", "empty"])
def test_c19_own_page_or_typed_address_loads_a_get(box, site, dest):
    r = client().get("/api/agents", headers=visit(site, mode="no-cors", dest=dest))
    assert r.status_code == 200


def test_c19_no_sec_fetch_headers_at_all_loads_a_get(box):
    r = client().get("/api/agents")
    assert r.status_code == 200
    r = client().get("/memento/leonard/w1?smart=0")
    assert r.status_code == 200


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_c19_allowed_name_origin_passes_with_cross_site(box, method):
    app = dash.create_app(allow_hosts=("box.example",))
    headers = [("Host", "127.0.0.1:8420"), ("Origin", "https://box.example"), ("Sec-Fetch-Site", "cross-site"),
               ("Sec-Fetch-Mode", "cors"), ("Sec-Fetch-Dest", "empty")]
    status, _, _ = asgi(app, headers, method=method, path="/api/channels")
    assert status in (200, 405) and status != 403, status


def test_r19_websocket_from_another_site_without_origin_refused(box):
    # The made-up websocket sits on a page path, so only the websocket rule can refuse it.
    app = dash.create_app()
    accepted = []

    @app.websocket("/console")
    async def probe(websocket: WebSocket):
        accepted.append(True)
        await websocket.accept()
        await websocket.close()

    page_like = [("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "navigate"), ("Sec-Fetch-Dest", "document")]
    first = asgi(app, [("Host", "127.0.0.1:8420"), *page_like], path="/console", kind="websocket")
    assert first == "websocket.close" and accepted == [], (first, accepted)
    first = asgi(app, [("Host", "127.0.0.1:8420")], path="/console", kind="websocket")
    assert first == "websocket.accept" and accepted == [True], (first, accepted)  # the probe itself answers


# === frames: every http answer forbids another site's frame ===================

FRAME = {"x-frame-options": "SAMEORIGIN", "content-security-policy": "frame-ancestors 'self'"}


def _frame_headers(headers) -> dict:
    return {k.lower(): v for k, v in headers.items() if k.lower() in FRAME}


@pytest.mark.parametrize(("method", "path", "headers", "status"), [
    ("GET", "/", [], 200),
    ("GET", "/console", [], 200),
    ("GET", "/memento", [], 200),
    ("GET", "/api/channels", [], 200),
    ("GET", "/no/such/route", [], 404),
    ("POST", "/api/post/dev", [], 400),
    ("GET", "/", [("Origin", EVIL)], 403),
    ("GET", "/api/agents", [("Sec-Fetch-Site", "cross-site")], 403),
    ("GET", "/", [("Origin", "http://[abc")], 403),
], ids=["page", "console", "memento", "api", "not-found", "bad-form", "origin-refused", "cross-site-refused", "broken-origin"])
def test_r20_every_answer_forbids_a_foreign_frame(box, method, path, headers, status):
    got, _, h = asgi(dash.create_app(tmux_session=SESSION), [("Host", "127.0.0.1:8420"), *headers], method=method, path=path)
    assert got == status and _frame_headers(h) == FRAME, (got, h)


def test_r20_host_refusal_forbids_a_foreign_frame(box):
    got, _, h = asgi(dash.create_app(), [("Host", "evil.example")], path="/")
    assert got == 400 and _frame_headers(h) == FRAME


def test_r20_frame_headers_sent_once_through_the_client(box):
    r = client().get("/")
    assert r.headers.get_list("x-frame-options") == ["SAMEORIGIN"]
    assert r.headers.get_list("content-security-policy") == ["frame-ancestors 'self'"]


def test_c20_route_that_sets_its_own_frame_headers_keeps_them(box):
    from fastapi.responses import PlainTextResponse

    app = dash.create_app()

    @app.get("/probe/own-frame")
    async def own():
        return PlainTextResponse("x", headers={"X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'"})

    r = TestClient(app, base_url=OWN).get("/probe/own-frame")
    assert r.headers.get_list("x-frame-options") == ["DENY"]
    assert r.headers.get_list("content-security-policy") == ["frame-ancestors 'none'"]


def test_c20_event_stream_keeps_streaming_through_the_gate(box):
    """The stream answers with its headers and a first event while it stays open."""
    c = client()
    assert c.post("/api/post/dev", data={"message": "first line"}, headers=hdr(OWN)).status_code == 200
    app = dash.create_app()
    sent = []
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http", "method": "GET",
        "path": "/api/stream", "raw_path": b"/api/stream", "query_string": b"channel=dev", "root_path": "",
        "headers": [(b"host", b"127.0.0.1:8420")], "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8420),
    }
    got_event = asyncio.Event()
    queue = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        if queue:
            return queue.pop(0)
        await asyncio.sleep(3600)

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and b"first line" in message.get("body", b""):
            got_event.set()

    async def go():
        task = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(got_event.wait(), 10)
        finally:
            still_open = not task.done()
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        return still_open

    still_open = asyncio.run(go())
    start = next(m for m in sent if m["type"] == "http.response.start")
    headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    assert still_open and got_event.is_set()
    assert headers["content-type"].startswith("text/event-stream") and _frame_headers(headers) == FRAME


# === a broken Origin or Host is refused, never a traceback =====================

@pytest.mark.parametrize("origin", ["http://[abc", "http://[::1", "http://]", "https://[fe80::1%", "http://ª½"],
                         ids=["open-bracket", "open-v6", "close-bracket", "open-v6-zone", "latin-1-letters"])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_r21_broken_origin_refused_with_the_sentence(box, origin, method):
    status, body, _ = asgi(dash.create_app(), [("Host", "127.0.0.1:8420"), ("Origin", origin)], method=method, path="/api/channels")
    assert status == 403 and body.decode().strip() == gate.ORIGIN_REFUSED, (status, body)


def test_r21_broken_origin_refused_through_the_client(box):
    r = client().get("/api/channels", headers=hdr("http://[abc"))
    assert r.status_code == 403 and r.text.strip() == gate.ORIGIN_REFUSED


_ODD_PIECES = [
    "", "localhost", "LOCALHOST", "127.0.0.1", "[::1]", "::1", "box.example", "evil.example", "[", "]", "[abc",
    "[::1", "::", ":", "8420", ":8420", ":0", ":99999", ":-1", "@", "user@", "%", "%00", "%2e", ".", "..", "/", "\\",
    "?", "#", " ", "\t", "\x00", "\x7f", "\xa0", "\xaa", "\xbd", "\xff", "http://", "https://", "ws://", "null",
    "xn--", "0x7f.1", "127.1", "2130706433", "[fe80::1%25eth0]", "[v1.x]", "*", ",", ";", "é",
]


_GOOD_HOSTS = ["127.0.0.1:8420", "localhost:8420", "localhost", "[::1]:8420", "box.example", "10.0.0.2"]


def _odd(rng) -> str:
    return "".join(rng.choice(_ODD_PIECES) for _ in range(rng.randint(1, 5)))


def _odd_host(rng) -> str:
    # A third start from a host that passes, so the sweep reaches the passing side.
    return rng.choice(_GOOD_HOSTS) + (_odd(rng) if rng.random() < 0.5 else "") if rng.random() < 0.33 else _odd(rng)


def _odd_origin(rng, host) -> str:
    roll = rng.random()
    if roll < 0.3:
        return rng.choice(["http://", "https://"]) + host + (_odd(rng) if rng.random() < 0.5 else "")
    return _odd(rng)


def test_r21_sweep_odd_host_and_origin_never_raise_and_let_through_only_allowed_hosts():
    import ipaddress
    import random

    rng = random.Random(20261226)
    allow = frozenset({"box.example"})
    let_through = 0
    for _ in range(6000):
        host = _odd_host(rng)
        headers = [(b"host", host.encode("latin-1", "replace"))]
        if rng.random() < 0.7:
            headers.append((b"origin", _odd_origin(rng, host).encode("latin-1", "replace")))
        if rng.random() < 0.3:
            headers.append((b"sec-fetch-site", rng.choice([b"cross-site", b"same-origin", b"none", b"same-site"])))
        method = rng.choice(["GET", "POST", "HEAD", "PUT"])
        got = gate.refusal(method=method, headers=headers, allow_hosts=allow, path=rng.choice(["/", "/api/agents"]))
        if got is not None:
            assert got[0] in (400, 403), got
            continue
        let_through += 1
        name = headers[0][1].decode("latin-1").lower()
        if name.startswith("["):
            name = name[: name.index("]") + 1]
            assert isinstance(ipaddress.ip_address(name[1:-1]), ipaddress.IPv6Address), host
        else:
            name = name.split(":")[0]
            assert name in ("localhost", "box.example") or isinstance(ipaddress.ip_address(name), ipaddress.IPv4Address), host
        origins = [v.decode("latin-1") for k, v in headers if k == b"origin"]
        if origins:
            netloc = origins[0].strip().split("://", 1)[1].lower()
            assert netloc.split(":")[0] == "box.example" or netloc.rstrip("/") in (
                host.lower(), host.lower().rsplit(":", 1)[0]), (host, origins)
    assert let_through > 300, let_through  # the sweep reached the passing side too


# === --allow-host: one bare name, handed on to the background process =========

@pytest.mark.parametrize("value", ["", "  ", "http://box.local", "box.local/x", "*.local", "*", "box.local:8420",
                                   "user@box", "box local", "box.local."])
def test_r11_allow_host_refuses_what_is_not_a_bare_name(value):
    with pytest.raises(ValueError) as refused:
        gate.check_allow_host(value)
    sentence = str(refused.value)
    assert sentence.startswith("--allow-host") and sentence.endswith(".") and "\n" not in sentence
    with pytest.raises(ValueError):
        dash.create_app(allow_hosts=(value,))


def test_c11_allow_host_takes_a_bare_name():
    assert gate.check_allow_host(" MyBox.Local ") == "mybox.local"
    assert gate.check_allow_host("box-1") == "box-1"


def test_r11_cli_refuses_a_bad_allow_host_in_one_sentence(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["synapt dashboard", "--foreground", "--no-open", "--allow-host", "*"])
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: pytest.fail("the server started"))
    with pytest.raises(SystemExit) as stop:
        dash.main()
    assert stop.value.code == 2
    assert "--allow-host takes a bare host name" in capsys.readouterr().err


def test_c11_cli_foreground_hands_allow_host_to_the_app(box, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["synapt dashboard", "--foreground", "--no-open", "--allow-host", "box.local"])
    import uvicorn

    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: started.update(app=app, **k))
    dash.main()
    assert started["host"] == "127.0.0.1" and started["port"] == 8420
    c = TestClient(started["app"], base_url="http://box.local:8420")
    assert c.get("/api/channels").status_code == 200


def test_r12_background_command_carries_allow_host():
    cmd = dash._background_command("127.0.0.1", 8420, allow_hosts=("a.local", "b.local"), tmux_session="s")
    assert cmd[cmd.index("--allow-host") :] == ["--allow-host", "a.local", "--allow-host", "b.local", "--tmux-session", "s"]
    assert "--allow-host" not in dash._background_command("127.0.0.1", 8420)


def test_r12_background_start_hands_allow_host_on(box, monkeypatch):
    seen = {}

    class Proc:
        pid = 4242
        returncode = None

        def poll(self):
            return None

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(dash.subprocess, "Popen", popen)
    monkeypatch.setattr(dash.time, "sleep", lambda _s: None)
    dash._start_dashboard_background("127.0.0.1", 8420, no_open=True, project_dir=box.proj, allow_hosts=("a.local",))
    assert seen["cmd"][seen["cmd"].index("--allow-host") + 1] == "a.local"


# === every value drawn as text ================================================

EVIL_NAME = '<img src=x onerror="alert(1)">\'"'


@needs_node
def test_r6_agent_values_escaped_in_page(box):
    c = client(tmux=False)
    assert c.post("/api/join/dev", data={"name": EVIL_NAME}, headers=hdr(OWN)).status_code == 200
    agents = c.get("/api/agents").json()
    assert any(a.get("display_name") == EVIL_NAME for a in agents), agents
    out = render("agents", agents, box.root)
    assert "<img" not in out and 'onerror="' not in out, out[:300]
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&#39;&quot;" in out


@needs_node
@pytest.mark.parametrize("field", ["role", "griptree", "status", "last_seen", "channels"])
def test_r6c_every_agent_field_escaped_in_page(box, field):
    agent = {"agent_id": "a", "display_name": "a", "griptree": "g", "role": "r", "status": "online",
             "last_seen": "2026-12-26T10:00:00", "channels": ["dev"]}
    agent[field] = [EVIL_NAME] if field == "channels" else ("2026-12-26T" + EVIL_NAME if field == "last_seen" else EVIL_NAME)
    out = render("agents", [agent], box.root)
    assert "<img" not in out and "<b" not in out.replace("<br", ""), (field, out[:400])


def _plant_store(box, org, project, channel):
    folder = box.store / org / project
    folder.mkdir(parents=True)
    (folder / f"{channel}.jsonl").write_text("")


@needs_node
@posix_names
@pytest.mark.parametrize("which", ["org", "project", "channel"])
def test_r6b_store_names_escaped_in_nav(box, which):
    names = {"org": "o", "project": "p", "channel": "c"}
    names[which] = '<img src=x onerror="alert(2)">'
    _plant_store(box, names["org"], names["project"], names["channel"])
    _plant_store(box, "o2", "p2", "dev")
    nav = client(tmux=False).get("/api/nav").json()
    assert any(names[which] in (p["org"], p["project"], *p["channels"]) for p in nav["projects"]), nav
    out = render("nav", nav, box.root)
    assert "<img" not in out and 'onerror="' not in out, out[:400]
    out = render("targets", nav, box.root)
    if which != "channel":
        assert "<img" not in out and 'onerror="' not in out, out[:400]


@needs_node
def test_r6d_option_list_escaped(box):
    nav = {"org": "o", "project": "p", "projects": [
        {"org": 'o"><img src=x onerror=alert(4)>', "project": "p", "channels": ["dev"], "active": True}]}
    out = render("targets", nav, box.root)
    assert "<img" not in out and 'value="o"' not in out, out


@needs_node
def test_r13_popout_window_escapes_the_agent_name(box):
    name = '"</script><img src=x onerror=alert(3)>\'x'
    out = render("popout", {"name": name}, box.root)
    assert "<img" not in out and out.count("</script>") == 1, out[:300]
    assert "<title>Terminal: &quot;&lt;/script&gt;&lt;img" in out
    assert 'placeholder="Send to &quot;&lt;/script&gt;' in out
    line = next(l for l in out.splitlines() if l.startswith("var name="))
    js = subprocess.run(["node", "-e", line + ";process.stdout.write(decodeURIComponent(name))"],
                        capture_output=True, text=True, timeout=30)
    assert js.returncode == 0 and js.stdout == name, (line, js.stderr)


def test_r14_org_label_escaped():
    src = TEMPLATE.read_text()
    line = next(l for l in src.splitlines() if "lbl.innerHTML" in l)
    assert "esc(data.org)" in line and "esc(data.project)" in line, line


def test_r15_server_tile_escapes_status_and_seen():
    html = dash._render_agent_tile({"status": "<b>s", "display_name": "n", "griptree": "", "agent_id": "a",
                                    "role": "agent", "channels": [], "last_seen": "2026-12-26T<i>xx"})
    assert "<b>" not in html and "<i>" not in html, html


def test_r15_message_time_escaped():
    html = dash._render_message({"timestamp": "2026-12-26T<b>x</b>", "from": "a", "body": "hi"})
    assert "<b>" not in html, html


# === attachments ==============================================================

def _post_attachment(c, name, data, ctype):
    r = c.post("/api/post/dev", data={"message": "see"}, files={"attachment": (name, data, ctype)}, headers=hdr(OWN))
    assert r.status_code == 200
    page = c.get("/api/messages/dev").text
    return re.findall(r'(?:href|src)="(/api/attachments/[^"]+)"', page)[-1]


@pytest.mark.parametrize("name", ["page.html", "draw.svg", "notes.txt", "x.htm", "pic.bmp"])
def test_r8_non_picture_attachment_is_a_download(box, name):
    c = client()
    a = c.get(_post_attachment(c, name, b"<script>1</script>", "text/html"))
    assert a.status_code == 200
    assert a.headers["content-type"] == "application/octet-stream", a.headers
    assert a.headers["content-disposition"].startswith("attachment;")
    assert a.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(("name", "ctype"), [("p.png", "image/png"), ("p.JPG", "image/jpeg"), ("p.jpeg", "image/jpeg"),
                                             ("p.gif", "image/gif"), ("p.webp", "image/webp")])
def test_c8_picture_attachment_shown_with_its_type(box, name, ctype):
    c = client()
    url = _post_attachment(c, name, b"\x89PNG\r\n\x1a\n", "image/png")
    page = c.get("/api/messages/dev").text
    assert f'<img class="attachment-image" src="{url}"' in page
    a = c.get(url)
    assert a.headers["content-type"] == ctype and a.headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in a.headers


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a double quote")
def test_r8_odd_name_does_not_break_the_header(box):
    path = box.root / 'a"b; é\r.txt'.replace("\r", "")
    path.write_text("x")
    resp = dash._attachment_response(path)
    disp = dict(resp.headers)["content-disposition"]
    assert disp == "attachment; filename=\"a_b___.txt\"; filename*=UTF-8''a%22b%3B%20%C3%A9.txt", disp


def test_r8_upload_name_letters_kept_plain():
    assert dash._safe_upload_name('..\\..\\a"b<c>.h"tml') == ("a_b_c", ".html")
    assert dash._safe_upload_name("../../.bashrc") == ("bashrc", "")
    assert dash._safe_upload_name("../x/..") == ("upload", "")


# === org, project and channel held inside the store ===========================

def _outside_store(paths, b):
    stores = (b.proj / ".synapt", b.home / ".synapt")
    return [p for p in paths if not any(p.is_relative_to(s) for s in stores)]


@pytest.mark.parametrize(("org", "project"), [("..", ".."), (".", "p"), ("o/..", "p"), ("o", "a\\b"), ("C:", "p"),
                                              ("o", "p\0"), ("o:x", "p")])
def test_r7_post_odd_org_project_refused(box, org, project):
    c = client()
    before = snapshot(box.root)
    r = c.post("/api/post/dev", data={"message": "planted", "org": org, "project": project}, headers=hdr(OWN))
    out = _outside_store(changed(before, box.root), box)
    assert r.status_code == 400 and out == [], (r.status_code, out)


def test_r7b_post_absolute_org_refused(box):
    c = client()
    target = box.root / "elsewhere"
    target.mkdir()
    before = snapshot(box.root)
    r = c.post("/api/post/dev", data={"message": "planted", "org": str(target), "project": "p"}, headers=hdr(OWN))
    out = _outside_store(changed(before, box.root), box)
    assert r.status_code == 400 and out == [], (r.status_code, out)


def test_r7_messages_dotdot_refused(box):
    c = client()
    # A channel log outside the store, where org=..&project=.. points (HOME).
    # Planted by a function of the store, not by the route under test.
    from synapt.recall.channel import channel_post

    channel_post(channel="dev", message="outside-the-store", agent_name="dashboard",
                 channels_dir=box.home / ".synapt" / "channels" / ".." / "..")
    assert (box.home / "dev.jsonl").is_file()
    assert "outside-the-store" not in c.get("/api/messages/dev").text
    r = c.get("/api/messages/dev", params={"org": "..", "project": ".."})
    assert r.status_code == 400 and "outside-the-store" not in r.text, (r.status_code, r.text[:200])


def _stream(channel, org=None, project=None):
    # The stream route is called as a function: a route that let a bad name
    # through would answer with an endless stream, and a client would wait on it.
    route = next(r for r in dash.create_app().routes if getattr(r, "path", "") == "/api/stream")

    class Req:
        async def is_disconnected(self):
            return True

    try:
        asyncio.run(route.endpoint(Req(), channel=channel, org=org, project=project))
    except dash.HTTPException as exc:
        return exc.status_code
    return 200


def test_r7d_stream_odd_org_refused(box):
    assert _stream("dev", "..", "..") == 400


def test_r7e_folder_not_in_store_is_404_and_not_made(box):
    c = client()
    _plant_store(box, "o", "p", "dev")
    r = c.post("/api/post/dev", data={"message": "m", "org": "o2", "project": "p2"}, headers=hdr(OWN))
    assert r.status_code == 404 and not (box.store / "o2").exists()
    assert c.get("/api/messages/dev", params={"org": "o2", "project": "p2"}).status_code == 404


def test_r7f_link_pointing_out_of_the_store_refused(box):
    outside = box.root / "outside" / "p"
    outside.mkdir(parents=True)
    (box.store / "o").mkdir(parents=True)
    try:
        (box.store / "o" / "p").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"this system will not make a symlink here: {exc}")
    c = client()
    r = c.post("/api/post/dev", data={"message": "m", "org": "o", "project": "p"}, headers=hdr(OWN))
    assert r.status_code == 404 and not any(outside.iterdir())


def test_c7_existing_pair_reads_and_posts(box):
    c = client()
    _plant_store(box, "o", "p", "dev")
    r = c.post("/api/post/dev", data={"message": "into-o-p", "org": "o", "project": "p"}, headers=hdr(OWN))
    assert r.status_code == 200 and "into-o-p" in (box.store / "o" / "p" / "dev.jsonl").read_text()
    assert "into-o-p" in c.get("/api/messages/dev", params={"org": "o", "project": "p"}).text


@pytest.mark.parametrize(("org", "project"), [("local", "local"), ("unknown", "unknown"), ("", ""), ("o", ""), ("", "p")])
def test_c7_fallback_and_lone_names_mean_the_current_store(box, org, project):
    # No gripspace here, so the nav offers "local"/"local"; the page's org
    # label says "unknown". Both, and one name given alone, mean the current store.
    c = client()
    r = c.post("/api/post/dev", data={"message": "here", "org": org, "project": project}, headers=hdr(OWN))
    assert r.status_code == 200
    assert "here" in c.get("/api/messages/dev").text
    if org and project:
        assert "here" in c.get("/api/messages/dev", params={"org": org, "project": project}).text


def test_c7_current_pair_before_its_folder_exists(box, monkeypatch):
    monkeypatch.setattr(dash, "_resolve_org_id", lambda _v: "acme")
    monkeypatch.setattr(dash, "_resolve_project_id", lambda _v: "web")
    c = client()
    r = c.post("/api/post/dev", data={"message": "first", "org": "acme", "project": "web"}, headers=hdr(OWN))
    assert r.status_code == 200 and "first" in c.get("/api/messages/dev").text


@pytest.mark.parametrize("channel", ["..", "%2E%2E", "a%5Cb", "a\\b", "%2E", "#.."])
def test_r16_odd_channel_refused_at_every_route(box, channel):
    c = client()
    before = snapshot(box.root)
    assert c.post(f"/api/post/{channel}", data={"message": "m"}, headers=hdr(OWN)).status_code in (400, 404)
    assert c.post(f"/api/join/{channel}", data={"name": "n"}, headers=hdr(OWN)).status_code in (400, 404)
    assert c.get(f"/api/messages/{channel}").status_code in (400, 404)
    assert _outside_store(changed(before, box.root), box) == []


@pytest.mark.parametrize("channel", ["..", "../../x", "..\\..\\x", "a/b", "a\\b", "x\0"])
def test_r16_stream_channel_from_the_query_refused(box, channel):
    assert _stream(channel) == 400


def test_c16_stream_plain_channel_answers(box):
    assert _stream("dev") == 200


@pytest.mark.parametrize("channel", ["a%5Cb", "%2E%2E"])
def test_r16_path_channel_percent_coded_refused(box, channel):
    r = client().post(f"/api/post/{channel}", data={"message": "m"}, headers=hdr(OWN))
    assert r.status_code == 400, r.status_code


def test_c16_dm_style_channel_still_works(box):
    c = client()
    assert c.post("/api/post/dm:a:b", data={"message": "dm-line"}, headers=hdr(OWN)).status_code == 200
    assert "dm-line" in c.get("/api/messages/dm:a:b").text


@pytest.mark.parametrize("name", ["%2E%2E", "a%5Cb", "%2E"])
def test_r17_agent_output_name_refused(box, name):
    r = client().get(f"/api/agent/{name}/output")
    assert r.status_code == 400, r.status_code


def test_r17_upload_name_stays_in_the_upload_folder(box):
    c = client()
    before = _uploads()
    r = c.post("/api/agent/w1/upload", files={"file": ("..\\..\\evil<x>.sh", b"x", "text/plain")}, headers=hdr(OWN))
    new = _uploads() - before
    for p in new:
        p.unlink()
    assert r.status_code == 200 and len(new) == 1
    (made,) = new
    assert re.fullmatch(r"evil_x-\d+\.sh", made.name), made.name


# === the model is asked only for the page's own request ======================
# Over plain http to an address other than this machine a browser may send no
# Sec-Fetch-Site, and a picture sends no Origin, so the gate cannot tell
# another site's picture from the page; the page's own header decides.

LAN = "http://192.168.1.5:8420"
PAGE_HEADER = "X-Synapt-Page"


@pytest.fixture
def model(box, monkeypatch):
    """A stand-in for the model behind the Leonard Test; returns its list of calls."""
    import synapt.recall._model_router as router

    calls: list[str] = []

    class Stub:
        def chat(self, model_name, messages, **kw):
            calls.append(messages[-1].content)
            return "Q: What colour stays?\nA: The gizmo stays blue."

    monkeypatch.setattr(router, "get_client", lambda *a, **kw: Stub())
    wt = project_data_dir(Path.cwd()) / "worktrees" / "wt-a"
    wt.mkdir(parents=True)
    entry = {"timestamp": "2026-05-13T10:00:00+00:00", "session_id": "olddead1xyz", "agent_id": "opus-001",
             "decisions": ["Coin a name for the framework", "Keep the gizmo blue"],
             "next_steps": ["Collect the sign-offs"]}
    (wt / "journal.jsonl").write_text(json.dumps(entry) + "\n")
    return calls


def own_page():
    return {PAGE_HEADER: "1"}


@pytest.mark.parametrize("base,allow", [(LAN, ()), ("http://mybox.local:8420", ("mybox.local",)), (OWN, ())],
                         ids=["lan-address", "allowed-name", "this-machine"])
def test_r20_leonard_without_the_page_header_asks_no_model(box, model, base, allow):
    r = client(base=base, allow_hosts=allow).get("/memento/leonard/opus?smart=1")
    d = r.json()
    assert r.status_code == 200 and d["act3"] and d["generated"] == [], (r.status_code, d)
    assert model == []


@pytest.mark.parametrize("base", [LAN, OWN], ids=["lan-address", "this-machine"])
def test_c20_page_request_with_its_header_asks_the_model(box, model, base):
    r = client(base=base).get("/memento/leonard/opus?smart=1", headers=own_page())
    d = r.json()
    assert r.status_code == 200 and d["generated"], (r.status_code, d)
    assert len(model) == 1 and "Keep the gizmo blue" in model[0]


@pytest.mark.parametrize("headers", [{}, own_page()], ids=["no-header", "page-header"])
def test_c20_smart_0_asks_no_model(box, model, headers):
    r = client().get("/memento/leonard/opus?smart=0", headers=headers)
    d = r.json()
    assert r.status_code == 200 and d["act1"] and d["act3"] and d["generated"] == [], d
    assert model == []


@needs_node
def test_c20_page_sends_its_header_with_each_leonard_fetch(box):
    page = client(tmux=False).get("/memento").text
    assert page.count("fetch(leoURL") == page.count("const leoGet = s => fetch(leoURL(s)") == 1
    start = page.index("const leoURL")
    code = page[start:page.index("\n", page.index("const leoGet"))]
    script = ("const agent = 'opus', _asof = ''; const seen = [];"
              "const fetch = (u, o) => { seen.push([u, o]); return Promise.resolve(); };"
              + code + ";leoGet(1); leoGet(0); process.stdout.write(JSON.stringify(seen))")
    js = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert js.returncode == 0, js.stderr
    seen = json.loads(js.stdout)
    assert [u for u, _ in seen] == ["/memento/leonard/opus?smart=1", "/memento/leonard/opus?smart=0"]
    assert all((o or {}).get("headers", {}).get(PAGE_HEADER) == "1" for _, o in seen), seen


# === the terminal page is gone ================================================

def test_r5_terminal_page_gone(box):
    c = client(tmux=False)
    assert c.get("/terminal/a%27%3Cb%3E%22").status_code == 404
    assert c.get("/terminal/w1").status_code == 404
    assert "_TERMINAL_HTML" not in vars(dash)


def test_r5_terminal_websocket_gone(box):
    with pytest.raises(WebSocketDisconnect):
        with client().websocket_connect("ws://127.0.0.1:8420/ws/terminal/w1", headers=hdr(OWN)):
            pass
    assert box.calls == []


# === GETs that change something ==============================================

def test_r18_gets_write_no_channel_line(box, model):
    c = client(tmux=False)
    assert c.post("/api/post/dev", data={"message": "m"}, headers=hdr(OWN)).status_code == 200
    before = snapshot(box.root)
    for path in ("/", "/api/agents", "/api/org", "/api/channels", "/api/nav", "/api/messages/dev", "/console/feed",
                 "/memento/timerange", "/memento/leonard/opus", "/console", "/memento"):
        assert c.get(path).status_code == 200, path
    lines = [p for p in changed(before, box.root) if p.suffix == ".jsonl"]
    assert lines == [], lines


# === the real process, as its own command builds it ===========================

def test_real_process_default_settings(box):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = dash._background_command("127.0.0.1", port)
    env = dict(os.environ, HOME=str(box.home), USERPROFILE=str(box.home))
    log = open(box.root / "server.log", "wb")
    proc = subprocess.Popen(cmd, cwd=box.proj, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    try:
        for _ in range(150):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)

        def req(method, path, headers, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read()
            conn.close()
            return r.status, data

        form = {"Content-Type": "application/x-www-form-urlencoded"}
        assert req("POST", "/api/post/dev", {**form, "Origin": EVIL}, "message=from-a-foreign-page")[0] == 403
        assert req("GET", "/api/nav", {"Host": f"evil.example:{port}"})[0] == 400
        own = {**form, "Origin": f"http://127.0.0.1:{port}"}
        assert req("POST", "/api/post/dev", own, "message=from-my-page")[0] == 200
        status, page = req("GET", "/api/messages/dev", {})
        assert status == 200 and b"from-my-page" in page and b"from-a-foreign-page" not in page
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log.close()
    assert proc.poll() is not None
