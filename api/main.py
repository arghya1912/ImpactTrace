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
from runtime_metadata import load_repo_id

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

from api.auth import (
    load_demo_auth,
    protect_request
)

from api.public_demo import (
    load_public_demo,
    request_owner,
    admit_workflow,
    checkpoint_id
)

from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("[API] Initializing ImpactTrace...", flush=True)

    app.state.demo_auth = load_demo_auth()
    app.state.public_demo = load_public_demo()

    print(
        "[API] Authentication:",
        "public demo"
        if app.state.public_demo is not None
        else ("disabled" if app.state.demo_auth is None else "enabled")
    )

    role = os.getenv(
        "IMPACTTRACE_MCP_ROLE",
        "guest"
    )

    if role not in {"developer", "support", "guest"}:
        raise ValueError("Invalid ImpactTrace role")

    manifest = load_index_manifest()

    repo_id = load_repo_id(manifest)

    with ExitStack() as stack:

        if app.state.public_demo is not None:
            quota = app.state.public_demo.quota
            stack.callback(quota.close)
            quota.start()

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

app.middleware("http")(protect_request)


@app.get("/livez", include_in_schema=False)
def livez():

    return {"status": "ready"}


@app.get("/api/health", include_in_schema=False)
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
    on_node=None,
    owner_id=None
):

    role = app_state.role
    workflow = app_state.workflow

    checkpoint_thread_id = checkpoint_id(
        role, thread_id, owner_id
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


@app.post(
    "/api/chat",
    response_model=ChatResponse,
    include_in_schema=False
)
@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):

    app_state = request.app.state

    owner_id = request_owner(request)
    thread_id = body.thread_id or uuid4()

    lock = app_state.workflow_lock

    if not lock.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail="ImpactTrace is busy."
        )

    try:

        admit_workflow(request, owner_id)

        return execute_chat(
            body,
            app_state,
            thread_id,
            owner_id=owner_id
        )

    finally:

        lock.release()


@app.post(
    "/api/jobs",
    response_model=JobAccepted,
    status_code=202,
    include_in_schema=False
)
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
    owner_id = request_owner(request)

    def run(thread_id, report_node):

        return execute_chat(
            body,
            app_state,
            thread_id,
            on_node=report_node,
            owner_id=owner_id
        )

    return app_state.jobs.submit(
        body,
        run,
        owner_id=owner_id,
        admit=lambda: admit_workflow(request, owner_id)
    )


@app.get(
    "/api/jobs/{job_id}",
    response_model=JobStatus,
    include_in_schema=False
)
@app.get(
    "/jobs/{job_id}",
    response_model=JobStatus
)
def get_job(
    job_id: UUID,
    request: Request
):

    return request.app.state.jobs.get(
        job_id, owner_id=request_owner(request)
    )


FRONTEND_DIST = (
    Path(__file__).resolve().parents[1]
    / "frontend"
    / "dist"
)

if (FRONTEND_DIST / "index.html").is_file():

    app.mount(
        "/",
        StaticFiles(
            directory=FRONTEND_DIST,
            html=True
        ),
        name="frontend"
    )
