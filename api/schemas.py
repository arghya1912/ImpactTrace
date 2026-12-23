from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints
)

from generation.answer_generator import GroundedAnswer


class ChatRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=4000
        )
    ]

    thread_id: UUID | None = None


class ChatResponse(BaseModel):

    thread_id: UUID

    role: Literal[
        "developer",
        "support",
        "guest"
    ]

    decision: dict[str, Any]

    answer: GroundedAnswer

    evidence: list[dict[str, Any]]

    latency_seconds: float


class JobAccepted(BaseModel):

    job_id: UUID
    thread_id: UUID
    status: Literal["accepted"] = "accepted"


class JobError(BaseModel):

    status_code: int
    detail: str


class JobStatus(BaseModel):

    job_id: UUID
    thread_id: UUID

    status: Literal[
        "queued",
        "running",
        "succeeded",
        "failed"
    ]

    completed_nodes: list[str]

    elapsed_seconds: float

    result: ChatResponse | None = None

    error: JobError | None = None