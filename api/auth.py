import base64
import binascii
import os
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse


def load_demo_auth():

    required = os.getenv(
        "IMPACTTRACE_AUTH_REQUIRED",
        "1"
    )

    if required not in {"0", "1"}:
        raise RuntimeError(
            "IMPACTTRACE_AUTH_REQUIRED must be 0 or 1"
        )

    if required == "0":
        return None

    username = os.getenv(
        "IMPACTTRACE_DEMO_USERNAME",
        ""
    )

    password = os.getenv(
        "IMPACTTRACE_DEMO_PASSWORD",
        ""
    )

    if (
        not username
        or ":" in username
        or len(password) < 24
    ):
        raise RuntimeError(
            "Configure demo credentials "
            "(password: at least 24 characters)"
        )

    return f"{username}:{password}".encode("utf-8")


async def protect_request(
    request: Request,
    call_next
):

    # Public, non-sensitive deployment health probe.
    if (
        request.method == "GET"
        and request.url.path == "/livez"
    ):
        return await call_next(request)

    public_demo = getattr(request.app.state, "public_demo", None)

    if public_demo is not None:
        return await public_demo.protect(request, call_next)

    expected = request.app.state.demo_auth

    # Explicit local development mode.
    if expected is None:
        return await call_next(request)

    authorization = request.headers.get(
        "authorization",
        ""
    )

    scheme, _, token = authorization.partition(" ")

    try:

        supplied = (
            base64.b64decode(token, validate=True)
            if scheme.lower() == "basic"
            else b""
        )

    except (ValueError, binascii.Error):

        supplied = b""

    if not secrets.compare_digest(supplied, expected):

        return JSONResponse(
            status_code=401,
            content={
                "detail": "Authentication required."
            },
            headers={
                "WWW-Authenticate":
                    'Basic realm="ImpactTrace", charset="UTF-8"',
                "Cache-Control": "no-store"
            }
        )

    # CSRF protection for state-changing API requests.
    if (
        request.method not in {"GET", "HEAD", "OPTIONS"}
        and request.headers.get(
            "X-ImpactTrace-Request"
        ) != "1"
    ):

        return JSONResponse(
            status_code=403,
            content={
                "detail": "Missing request protection header."
            },
            headers={
                "Cache-Control": "no-store"
            }
        )

    response = await call_next(request)

    response.headers["Cache-Control"] = "no-store"

    return response
