"""Public portfolio demo: signed sessions and bounded workflow admission."""

import hashlib
import hmac
import logging
import os
import re
import secrets
import time
from collections import deque
from datetime import datetime, time as day_time, timedelta, timezone
from threading import Lock

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

COOKIE = "impacttrace_visitor"
SESSION_AGE = 7 * 24 * 60 * 60
MAX_BODY_BYTES = 64 * 1024
HEALTH_PATHS = {"/health", "/api/health"}
WRITE_PATHS = {"/chat", "/jobs", "/api/chat", "/api/jobs"}

CREATE_QUOTA = """
CREATE TABLE IF NOT EXISTS impacttrace_demo_daily_quota (
    day DATE PRIMARY KEY,
    used INTEGER NOT NULL CHECK (used >= 0)
)
"""

RESERVE_QUOTA = """
INSERT INTO impacttrace_demo_daily_quota (day, used)
VALUES (%s, 1)
ON CONFLICT (day) DO UPDATE SET used =
    impacttrace_demo_daily_quota.used + 1
WHERE impacttrace_demo_daily_quota.used < %s
RETURNING used
"""


def flag(name, default):
    value = os.getenv(name, default)
    if value not in {"0", "1"}:
        raise RuntimeError(f"{name} must be 0 or 1")
    return value == "1"


def positive_int(name, default):
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise RuntimeError(f"{name} must be positive")
    return value


def utc_now():
    return datetime.now(timezone.utc)


def reserve_daily(conn, limit, now):
    row = conn.execute(RESERVE_QUOTA, (now.date(), limit)).fetchone()
    if row is None:
        midnight = datetime.combine(
            now.date() + timedelta(days=1), day_time.min, tzinfo=timezone.utc
        )
        raise HTTPException(
            429,
            "The daily demo request budget has been reached. Try again tomorrow (UTC).",
            headers={"Retry-After": str(max(1, int((midnight - now).total_seconds()) + 1))}
        )


class PostgresDailyQuota:
    """A separate connection from LangGraph; atomic reservations survive restarts."""

    def __init__(self, uri, limit):
        self.uri = uri
        self.limit = limit
        self.conn = None

    def start(self):
        import psycopg

        self.conn = psycopg.connect(
            self.uri, autocommit=True, connect_timeout=10,
            prepare_threshold=None
        )
        try:
            self.conn.execute("SET statement_timeout = '5s'")
            self.conn.execute(CREATE_QUOTA)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def reserve(self):
        import psycopg

        # Called under PublicDemo's admission lock. Reconnect on the next
        # request after an error; never retry an ambiguous committed write.
        try:
            if self.conn is None or self.conn.closed:
                self.start()
            reserve_daily(self.conn, self.limit, utc_now())
        except psycopg.Error as exc:
            self.close()
            logger.warning("Public demo quota DB unavailable: %s", type(exc).__name__)
            raise HTTPException(503, "Demo quota service unavailable. Try again later.") from exc


class PublicDemo:
    def __init__(self, secret, quota, *, per_visitor=5, per_peer=20, secure=True):
        if len(secret) < 32:
            raise RuntimeError("IMPACTTRACE_SESSION_SECRET must contain at least 32 characters")
        self.secret = secret.encode("utf-8")
        self.quota = quota
        self.per_visitor = per_visitor
        self.per_peer = per_peer
        self.secure = secure
        self._guard = Lock()
        self._visitors = {}
        self._peers = {}

    def sign(self, payload):
        return hmac.new(self.secret, payload.encode("ascii"), hashlib.sha256).hexdigest()

    def issue(self):
        visitor = secrets.token_hex(16)
        payload = f"{visitor}.{int(time.time())}"
        return visitor, f"{payload}.{self.sign(payload)}"

    def verify(self, token):
        if not token or len(token) > 120:
            return None
        parts = token.split(".")
        if len(parts) != 3:
            return None
        visitor, created, supplied = parts
        if not re.fullmatch(r"[a-f0-9]{32}", visitor):
            return None
        if not re.fullmatch(r"[0-9]{1,12}", created):
            return None
        if not re.fullmatch(r"[a-f0-9]{64}", supplied):
            return None
        age = time.time() - int(created)
        if not 0 <= age < SESSION_AGE:
            return None
        if not hmac.compare_digest(supplied, self.sign(f"{visitor}.{created}")):
            return None
        return visitor

    def visitor(self, request):
        owner = self.verify(request.cookies.get(COOKIE))
        if owner is None:
            raise HTTPException(401, "Open or refresh the demo to start a visitor session.")
        return owner

    def admit(self, request, owner):
        # request.client has already been resolved by the ASGI server.
        # Do NOT parse untrusted X-Forwarded-For or X-Real-IP here.
        peer = request.client.host if request.client else "unknown"
        with self._guard:
            now = time.monotonic()
            for buckets in (self._visitors, self._peers):
                for key, events in list(buckets.items()):
                    while events and events[0] <= now - 60:
                        events.popleft()
                    if not events:
                        del buckets[key]

            for buckets, key, limit in (
                (self._visitors, owner, self.per_visitor),
                (self._peers, peer, self.per_peer),
            ):
                events = buckets.get(key)
                if events and len(events) >= limit:
                    retry = max(1, int(60 - (now - events[0])) + 1)
                    raise HTTPException(
                        429, "Demo rate limit reached. Please wait and retry.",
                        headers={"Retry-After": str(retry)}
                    )

            self.quota.reserve()
            self._visitors.setdefault(owner, deque()).append(now)
            self._peers.setdefault(peer, deque()).append(now)

    async def protect(self, request, call_next):
        path = request.url.path.rstrip("/") or "/"
        method = request.method

        def reject(status, detail):
            return JSONResponse(
                status_code=status, content={"detail": detail},
                headers={"Cache-Control": "no-store"}
            )

        if method not in {"GET", "HEAD", "OPTIONS"}:
            if request.headers.get("X-ImpactTrace-Request") != "1":
                return reject(403, "Missing request protection header.")
            if request.headers.get("sec-fetch-site") == "cross-site":
                return reject(403, "Cross-site requests are not allowed.")
            if path in WRITE_PATHS:
                # Browser fetch with a JSON string has a known body size.
                # Require a bounded Content-Length rather than buffering
                # potentially unlimited chunked bodies.
                if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                    return reject(415, "Expected application/json.")
                length = request.headers.get("content-length", "")
                if not re.fullmatch(r"[0-9]{1,10}", length):
                    return reject(411, "A valid Content-Length is required.")
                if int(length) > MAX_BODY_BYTES:
                    return reject(413, "Request body is too large.")

        # Issue sessions only at health (already called by the frontend).
        # A write or job lookup never creates a new identity silently.
        if method == "GET" and path in HEALTH_PATHS:
            if self.verify(request.cookies.get(COOKIE)) is None:
                _, token = self.issue()
                response = await call_next(request)
                response.set_cookie(
                    COOKIE, token, max_age=SESSION_AGE,
                    httponly=True, secure=self.secure,
                    samesite="strict", path="/"
                )
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)

        response.headers["Cache-Control"] = "no-store"
        return response


def load_public_demo():
    enabled = flag("IMPACTTRACE_PUBLIC_DEMO", "0")
    if not enabled:
        # Local unauthenticated development remains available but Render
        # must never silently enter it.
        if os.getenv("RENDER", "").lower() == "true" and not flag("IMPACTTRACE_AUTH_REQUIRED", "1"):
            raise RuntimeError("Render requires Basic auth or explicit public-demo mode")
        return None
    if flag("IMPACTTRACE_AUTH_REQUIRED", "1"):
        raise RuntimeError("Public demo requires IMPACTTRACE_AUTH_REQUIRED=0")
    secure = flag("IMPACTTRACE_COOKIE_SECURE", "1")
    if os.getenv("RENDER", "").lower() == "true" and not secure:
        raise RuntimeError("Render public-demo cookies must be Secure")
    return PublicDemo(
        os.environ.get("IMPACTTRACE_SESSION_SECRET", ""),
        PostgresDailyQuota(os.environ["POSTGRES_URI"],
                           positive_int("IMPACTTRACE_DAILY_LIMIT", 50)),
        per_visitor=positive_int("IMPACTTRACE_VISITOR_PER_MINUTE", 5),
        per_peer=positive_int("IMPACTTRACE_PEER_PER_MINUTE", 20),
        secure=secure
    )


def request_owner(request: Request):
    demo = getattr(request.app.state, "public_demo", None)
    return demo.visitor(request) if demo is not None else None


def admit_workflow(request: Request, owner):
    demo = getattr(request.app.state, "public_demo", None)
    if demo is not None:
        if owner is None:
            raise HTTPException(401, "Visitor session required.")
        demo.admit(request, owner)


def checkpoint_id(role, thread_id, owner):
    # No public visitor can access an existing private or CLI checkpoint.
    if owner is None:
        return f"api:{role}:{thread_id}"
    return f"public-api:{role}:{owner}:{thread_id}"
