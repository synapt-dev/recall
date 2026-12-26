"""The dashboard's front door: who may talk to it, checked before any route.

The dashboard listens on this machine and has no login, so a page open in the
user's browser on any other site could otherwise reach it: post a form to a
writing route, open a websocket, or point a name of its own at 127.0.0.1 (DNS
rebinding) and read the answers.  This raw ASGI layer stands in front of every
route, http and websocket alike, and refuses:

- a Host that is not an IP address, ``localhost`` or a name given with
  ``--allow-host`` (a page can rebind only a name, never an address);
- an Origin that is not this same host and port, or an allowed name;
  ``Origin: null`` included;
- any request the browser marks as sent by another site
  (``Sec-Fetch-Site: cross-site`` or ``same-site``), with or without Origin,
  unless the Origin is an allowed name or the request is a person opening one
  of the dashboard's pages (a top-level GET navigation to /, /console or
  /memento), so a link from elsewhere still opens the dashboard.

Requests with no Origin and no Sec-Fetch-Site (curl, scripts, the CLI) pass.
A browser sends Sec-Fetch-Site only to an https address or to this machine, so
over plain http to a LAN address or a machine name another site's picture or
script tag may come with neither and pass; the one GET that asks a model also
wants the page's own header (see memento_leonard in app.py).
X-Forwarded-* headers are not trusted.  Every answer of a route and every
refusal carries X-Frame-Options and a frame-ancestors policy so no other site
can show the dashboard in a frame, unless the route set those headers itself.
A crash's bare 500, which is made outside this layer, carries none.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

_PAGES = {"/", "/console", "/memento"}
_OTHER_SITE = {"cross-site", "same-site"}
_FRAME_HEADERS = (
    (b"x-frame-options", b"SAMEORIGIN"),
    (b"content-security-policy", b"frame-ancestors 'self'"),
)
_HOST_NAME = re.compile(r"^[a-z0-9]([a-z0-9._-]*[a-z0-9])?$")
_PORT = re.compile(r"^[0-9]{1,5}$")

HOST_REFUSED = (
    "The synapt dashboard refused this request because it was addressed to a "
    "host name the dashboard does not serve; if you open the dashboard by that "
    "name on purpose, restart it with --allow-host NAME."
)
ORIGIN_REFUSED = (
    "The synapt dashboard refused this request because it came from a page on "
    "another site or another port; if that page is yours, restart the dashboard "
    "with --allow-host NAME, NAME being that page's host."
)
NULL_ORIGIN_REFUSED = (
    "The synapt dashboard refused this request because it came from a page with "
    "no origin (a local file or a sandboxed frame); open the dashboard's own "
    "address instead."
)
CROSS_SITE_REFUSED = (
    "The synapt dashboard refused this request because the browser says another "
    "site sent it; open the dashboard's own address and use it from there."
)


def check_allow_host(value: str) -> str:
    """Return ``value`` as an allowed host name, or raise ValueError saying why not."""
    name = (value or "").strip().lower()
    if not name:
        raise ValueError("--allow-host needs a host name, such as mybox.local.")
    if "://" in name or "/" in name or "*" in name or ":" in name or "@" in name:
        raise ValueError(
            f"--allow-host takes a bare host name with no scheme, port, path or "
            f"star, such as mybox.local, not {value!r}."
        )
    if not _HOST_NAME.match(name):
        raise ValueError(
            f"--allow-host takes a host name of letters, digits, dots and dashes, "
            f"such as mybox.local, not {value!r}."
        )
    return name


def _split_host(value: str) -> tuple[str, str] | None:
    """Split a Host value into (name, port); None when it is not well formed."""
    if "@" in value or any(ch.isspace() for ch in value) or not value:
        return None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        name, rest = value[: end + 1], value[end + 1 :]
        if rest and not rest.startswith(":"):
            return None
        port = rest[1:]
    elif value.count(":") > 1:
        return None
    else:
        name, _, port = value.partition(":")
        if ":" in value and not port:
            return None
    if port and not _PORT.match(port):
        return None
    return name.lower(), port


def _is_ip_literal(name: str) -> bool:
    if name.startswith("[") and name.endswith("]"):
        inner = name[1:-1]
        try:
            return isinstance(ipaddress.ip_address(inner), ipaddress.IPv6Address)
        except ValueError:
            return False
    try:
        return isinstance(ipaddress.ip_address(name), ipaddress.IPv4Address)
    except ValueError:
        return False


def _host_allowed(name: str, allow_hosts: frozenset[str]) -> bool:
    return _is_ip_literal(name) or name == "localhost" or name in allow_hosts


def _without_default_port(name: str, port: str, default_ports: tuple[str, ...]) -> str:
    return name if not port or port in default_ports else f"{name}:{port}"


def _values(headers: list[tuple[bytes, bytes]], name: bytes) -> list[str]:
    return [v.decode("latin-1").strip().lower() for k, v in headers if k.lower() == name]


def _is_page_visit(method: str, path: str, headers: list[tuple[bytes, bytes]]) -> bool:
    """True for a person opening one of the dashboard's pages from a link."""
    return (
        method.upper() == "GET"
        and path in _PAGES
        and _values(headers, b"sec-fetch-mode") == ["navigate"]
        and _values(headers, b"sec-fetch-dest") == ["document"]
    )


def refusal(
    *,
    method: str,
    headers: list[tuple[bytes, bytes]],
    allow_hosts: frozenset[str],
    path: str = "/",
    websocket: bool = False,
) -> tuple[int, str] | None:
    """Return (status, sentence) when the request must be refused, else None."""
    hosts = [v for k, v in headers if k.lower() == b"host"]
    origins = [v for k, v in headers if k.lower() == b"origin"]

    if len(hosts) != 1:
        return 400, HOST_REFUSED
    host = _split_host(hosts[0].decode("latin-1"))
    if host is None or not _host_allowed(host[0], allow_hosts):
        return 400, HOST_REFUSED

    if origins:
        if len(origins) != 1:
            return 403, ORIGIN_REFUSED
        origin = origins[0].decode("latin-1").strip()
        if origin.lower() == "null":
            return 403, NULL_ORIGIN_REFUSED
        try:
            parts = urlsplit(origin)
        except ValueError:  # "http://[abc" and the like
            return 403, ORIGIN_REFUSED
        if parts.scheme not in ("http", "https") or parts.path or parts.query:
            return 403, ORIGIN_REFUSED
        origin_host = _split_host(parts.netloc)
        if origin_host is None:
            return 403, ORIGIN_REFUSED
        if origin_host[0] in allow_hosts:
            return None
        default = ("80",) if parts.scheme == "http" else ("443",)
        same = _without_default_port(*origin_host, default) == _without_default_port(
            *host, ("80", "443")
        )
        if not same:
            return 403, ORIGIN_REFUSED

    if _OTHER_SITE.intersection(_values(headers, b"sec-fetch-site")):
        if websocket or not _is_page_visit(method, path, headers):
            return 403, CROSS_SITE_REFUSED
    return None


def _with_frame_headers(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    have = {k.lower() for k, _ in headers}
    return list(headers) + [(k, v) for k, v in _FRAME_HEADERS if k not in have]


class HostOriginGate:
    """Raw ASGI middleware applying :func:`refusal` to every http and websocket scope."""

    def __init__(self, app, allow_hosts: frozenset[str] = frozenset()) -> None:
        self.app = app
        self.allow_hosts = frozenset(allow_hosts)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        websocket = scope["type"] == "websocket"
        refused = refusal(
            method=scope.get("method", "GET"),
            headers=list(scope.get("headers") or []),
            allow_hosts=self.allow_hosts,
            path=scope.get("path", "/"),
            websocket=websocket,
        )
        if refused is None and websocket:
            await self.app(scope, receive, send)
            return
        if refused is None:

            async def send_framed(message) -> None:
                # Only the start message is touched; the body, an endless
                # event stream included, goes on as it comes.
                if message["type"] == "http.response.start":
                    message = {**message, "headers": _with_frame_headers(message.get("headers") or [])}
                await send(message)

            await self.app(scope, receive, send_framed)
            return
        status, sentence = refused
        if websocket:
            # Closed before accept: the server answers the handshake with 403.
            await receive()
            await send({"type": "websocket.close", "code": 1008, "reason": sentence[:120]})
            return
        body = (sentence + "\n").encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": _with_frame_headers(
                    [
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"x-content-type-options", b"nosniff"),
                    ]
                ),
            }
        )
        await send({"type": "http.response.body", "body": body})
