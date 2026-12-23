import os
import logging
import httpx

from contextlib import asynccontextmanager, ExitStack
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

from fastapi import FastAPI, HTTPException, Request
from google.genai import errors

from api.schemas import (
    ChatRequest,
    ChatResponse,
    JobAccepted,
    JobStatus
)

from api.jobs import JobManager
from uuid import UUID, uuid4

from graph.graph_db import get_driver
from graph.graph_ingestion import get_commit

from memory.checkpoint_db import open_checkpointer

from embeddings.gemini_embedding import (
    get_gemini_client
)

from vector_store.qdrant_db import (
    get_qdrant_client
)

from retrieval.qdrant_retrieval import (
    load_index_manifest
)

from orchestration.entity_registry import (
    load_entity_registry
)

from orchestration.workflow import (
    build_workflow
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("[API] Initializing ImpactTrace...", flush=True)

    role = os.getenv(
        "IMPACTTRACE_MCP_ROLE",
        "guest"
    )

    if role not in {"developer", "support", "guest"}:
        raise ValueError("Invalid ImpactTrace role")

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        f"astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    manifest = load_index_manifest()

    with ExitStack() as stack:

        gemini_client = get_gemini_client()
        stack.callback(gemini_client.close)

        qdrant_client = get_qdrant_client()
        stack.callback(qdrant_client.close)

        driver = stack.enter_context(
            get_driver()
        )

        checkpointer = stack.enter_context(
            open_checkpointer()
        )

        registry = load_entity_registry(
            driver,
            repo_id
        )

        workflow = build_workflow(
            graph_driver=driver,
            qdrant_client=qdrant_client,
            gemini_client=gemini_client,
            registry=registry,
            index_manifest=manifest,
            repo_id=repo_id,
            checkpointer=checkpointer,
            role=role
        )

        app.state.workflow = workflow
        app.state.role = role
        app.state.workflow_lock = Lock()

        app.state.jobs = JobManager(
            app.state.workflow_lock
        )

        stack.callback(app.state.jobs.shutdown)

        print("[API] Workflow initialized")
        print("[API] Active role:", role)
        print("[API] ImpactTrace ready", flush=True)

        try:
            yield
        finally:
            print("[API] Closing resources...", flush=True)

    print("[API] Shutdown complete", flush=True)


app = FastAPI(
    title="ImpactTrace API",
    description=(
        "Graph-enhanced codebase intelligence "
        "and change impact analysis"
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health(request: Request):

    return {
        "status": "ready",
        "service": "ImpactTrace",
        "role": request.app.state.role
    }


def execute_chat(
    body,
    app_state,
    thread_id,
    on_node=None
):

    role = app_state.role
    workflow = app_state.workflow

    checkpoint_thread_id = (
        f"api:{role}:{thread_id}"
    )

    config = {
        "configurable": {
            "thread_id": checkpoint_thread_id
        },
        "run_name": "ImpactTrace-API",
        "tags": [
            "impacttrace",
            "api",
            role
        ],
        "metadata": {
            "role": role
        }
    }

    inputs = {
        "question": body.question,
        "resolved_question": body.question,
        "decision": {},
        "retrieval_result": {},
        "result": {}
    }

    start = perf_counter()

    try:

        if on_node is None:

            state = workflow.invoke(
                inputs,
                config=config
            )

        else:

            for update in workflow.stream(
                inputs,
                config=config,
                stream_mode="updates"
            ):

                for node_name in update:

                    if not node_name.startswith("__"):

                        print(
                            "[Job] Completed node:",
                            node_name,
                            flush=True
                        )

                        on_node(node_name)

            snapshot = workflow.get_state(config)

            if snapshot.next:
                raise RuntimeError(
                    "Workflow did not finish."
                )

            state = snapshot.values

        result = state["result"]

        return ChatResponse(
            thread_id=thread_id,
            role=role,
            decision=state["decision"],
            answer=result["answer"],
            evidence=result["evidence"],
            latency_seconds=round(
                perf_counter() - start,
                3
            )
        )

    except httpx.TimeoutException as exc:

        raise HTTPException(
            status_code=504,
            detail="An upstream service timed out."
        ) from exc

    except httpx.TransportError as exc:

        raise HTTPException(
            status_code=503,
            detail="An upstream service is unavailable."
        ) from exc

    except errors.APIError as exc:

        status = getattr(exc, "code", None)

        logger.warning(
            "Gemini API error: %s",
            status
        )

        if status in {408, 504}:
            http_status = 504

        elif status in {429, 500, 502, 503}:
            http_status = 503

        else:
            http_status = 502

        raise HTTPException(
            status_code=http_status,
            detail=(
                "The model provider could not "
                "complete the request."
            )
        ) from exc

    except Exception as exc:

        logger.exception("ImpactTrace workflow failed")

        raise HTTPException(
            status_code=500,
            detail=(
                "ImpactTrace could not complete "
                "the request."
            )
        ) from exc


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):

    app_state = request.app.state

    thread_id = body.thread_id or uuid4()

    lock = app_state.workflow_lock

    if not lock.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail="ImpactTrace is busy."
        )

    try:

        return execute_chat(
            body,
            app_state,
            thread_id
        )

    finally:

        lock.release()


@app.post(
    "/jobs",
    response_model=JobAccepted,
    status_code=202
)
def submit_job(
    body: ChatRequest,
    request: Request
):

    app_state = request.app.state

    def run(thread_id, report_node):

        return execute_chat(
            body,
            app_state,
            thread_id,
            on_node=report_node
        )

    return app_state.jobs.submit(
        body,
        run
    )


@app.get(
    "/jobs/{job_id}",
    response_model=JobStatus
)
def get_job(
    job_id: UUID,
    request: Request
):

    return request.app.state.jobs.get(job_id)