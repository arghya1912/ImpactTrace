import os
import json

from time import perf_counter
from google.genai import types
from langsmith import trace
from generation.retry_policy import (
    call_with_retry
)

def generate_content_traced(
    client,
    *,
    model,
    contents,
    config,
    stage
):

    diagnostic_mode = (
        stage == "routing"
        and os.getenv("GEMINI_DIAGNOSTIC_MODE") == "1"
    )

    timeout_ms = (
        45000
        if diagnostic_mode
        else int(
            os.getenv(
                "GEMINI_LLM_TIMEOUT_MS",
                "30000"
            )
        )
    )

    if timeout_ms <= 0:
        raise ValueError("Invalid Gemini timeout")

    http_options = (
        config.http_options
        or types.HttpOptions()
    )

    http_options = http_options.model_copy(
        update={
            "timeout": timeout_ms,
            "retry_options": types.HttpRetryOptions(
                attempts=1
            )
        }
    )

    config = config.model_copy(
        update={
            "http_options": http_options
        }
    )

    print(
        f"[Gemini] Request timeout: {timeout_ms} ms",
        flush=True
    )

    messages = [
        {
            "role": "system",
            "content": config.system_instruction
        },
        {
            "role": "user",
            "content": contents
        }
    ]

    with trace(
        name=f"gemini_{stage}_llm",
        run_type="llm",
        inputs={"messages": messages},
        metadata={
            "ls_provider": "google_genai",
            "ls_model_name": model,
            "stage": stage,
            "diagnostic_mode": diagnostic_mode
        }
    ) as run:

        print(
            f"[Gemini] Stage: {stage} | Model: {model}",
            flush=True
        )

        start = perf_counter()

        try:

            response = call_with_retry(
                lambda: client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config
                ),
                stage=stage,
                max_attempts=(
                    1 if diagnostic_mode else 3
                ),
                max_wait_seconds=8,
                retry_budget_seconds=45
            )

        except Exception as exc:

            print(
                f"[Gemini Error] {type(exc).__name__} | "
                f"Status: {getattr(exc, 'code', None)}",
                flush=True
            )

            raise

        finally:

            elapsed = perf_counter() - start

            print(
                f"[Gemini] {stage} API latency: "
                f"{elapsed:.3f} seconds",
                flush=True
            )

        function_calls = response.function_calls or []

        assistant_message = {
            "role": "assistant",
            "content": (
                ""
                if function_calls
                else response.text or ""
            )
        }

        if function_calls:

            assistant_message["tool_calls"] = [
                {
                    "id": (
                        getattr(call, "id", None)
                        or f"call_{i}"
                    ),
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.args or {}
                        )
                    }
                }
                for i, call in enumerate(function_calls)
            ]

        outputs = {
            "choices": [
                {
                    "message": assistant_message
                }
            ]
        }

        usage = response.usage_metadata

        if usage is not None:

            prompt_tokens = usage.prompt_token_count
            candidate_tokens = usage.candidates_token_count
            thinking_tokens = usage.thoughts_token_count or 0

            if (
                prompt_tokens is not None
                and candidate_tokens is not None
            ):

                outputs["usage_metadata"] = {
                    "input_tokens": prompt_tokens,
                    "output_tokens": (
                        candidate_tokens + thinking_tokens
                    ),
                    "output_token_details": {
                        "reasoning": thinking_tokens
                    },
                    "total_tokens": (
                        usage.total_token_count
                        if usage.total_token_count is not None
                        else (
                            prompt_tokens
                            + candidate_tokens
                            + thinking_tokens
                        )
                    )
                }

            print("[Gemini] Input tokens:", prompt_tokens)
            print("[Gemini] Response tokens:", candidate_tokens)
            print("[Gemini] Thinking tokens:", thinking_tokens)
            print(
                "[Gemini] Total tokens:",
                usage.total_token_count
            )

        if run is not None:
            run.end(outputs=outputs)

        return response