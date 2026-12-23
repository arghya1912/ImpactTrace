import random
import re
import time

import httpx

from google.genai import errors
from langsmith import trace


RETRYABLE_STATUS_CODES = {
    408,
    500,
    502,
    503,
    504
}


def get_retry_delay(error, attempt):

    if isinstance(error, errors.APIError):

        code = error.code

        if code == 429:

            message = str(error).lower()

            # Do not retry daily or permanent quota limits
            if (
                "per minute" not in message
                or "per day" in message
                or "daily" in message
            ):
                return None

            match = re.search(
                r"retry in\s+(\d+(?:\.\d+)?)s",
                message
            )

            delay = (
                float(match.group(1))
                if match else 60
            )

            return delay + 2 + random.uniform(0, 0.5)

        if code not in RETRYABLE_STATUS_CODES:
            return None

    elif not isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError
        )
    ):

        return None

    # Exponential backoff with jitter
    return min(
        2 ** (attempt - 1),
        8
    ) + random.uniform(0, 0.5)


def call_with_retry(
    operation,
    *,
    stage,
    max_attempts=3,
    max_wait_seconds=8,
    retry_budget_seconds=45
):

    if max_attempts < 1:
        raise ValueError("Invalid attempt count")

    started = time.perf_counter()

    for attempt in range(1, max_attempts + 1):

        attempt_started = time.perf_counter()

        print(
            f"[Retry] {stage} | "
            f"Attempt {attempt}/{max_attempts}",
            flush=True
        )

        try:

            with trace(
                name=f"gemini_{stage}_attempt_{attempt}",
                run_type="chain",
                inputs={
                    "attempt": attempt
                }
            ) as run:

                response = operation()

                latency = (
                    time.perf_counter()
                    - attempt_started
                )

                if run is not None:

                    run.end(outputs={
                        "success": True,
                        "latency_seconds": latency
                    })

            print(
                f"[Retry] {stage} | "
                f"Success in {latency:.3f}s",
                flush=True
            )

            return response

        except Exception as error:

            latency = (
                time.perf_counter()
                - attempt_started
            )

            print(
                f"[Retry] {stage} | "
                f"{type(error).__name__} | "
                f"Status: {getattr(error, 'code', None)} | "
                f"Attempt latency: {latency:.3f}s",
                flush=True
            )

            if attempt == max_attempts:
                raise

            delay = get_retry_delay(error, attempt)

            if delay is None:
                raise

            elapsed = time.perf_counter() - started

            if (
                delay > max_wait_seconds
                or elapsed + delay >= retry_budget_seconds
            ):

                print(
                    "[Retry] Retry budget exhausted",
                    flush=True
                )

                raise

            print(
                f"[Retry] Waiting {delay:.2f}s",
                flush=True
            )

            time.sleep(delay)