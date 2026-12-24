import logging

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import HTTPException

from api.schemas import (
    ChatResponse,
    JobAccepted,
    JobError,
    JobStatus
)


logger = logging.getLogger(__name__)


@dataclass
class JobRecord:

    job_id: UUID
    thread_id: UUID
    owner_id: str | None = None

    status: str = "queued"

    completed_nodes: list[str] = field(
        default_factory=list
    )

    created_at: float = field(
        default_factory=perf_counter
    )

    finished_at: float | None = None

    result: ChatResponse | None = None

    error: JobError | None = None


class JobManager:

    def __init__(self, execution_lock):

        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="impacttrace"
        )

        self._execution_lock = execution_lock

        self._guard = Lock()

        self._jobs = {}

        self._max_jobs = 50

    def submit(self, body, run, *, owner_id=None, admit=None):

        if not self._execution_lock.acquire(
            blocking=False
        ):

            raise HTTPException(
                status_code=503,
                detail="ImpactTrace is busy."
            )

        job = None
        try:

            # Reserve quota only once the workflow slot is available.
            if admit is not None:
                admit()

            job = JobRecord(
                job_id=uuid4(),
                thread_id=body.thread_id or uuid4(),
                owner_id=owner_id
            )

            with self._guard:

                # Bound the in-memory job registry.
                while len(self._jobs) >= self._max_jobs:

                    oldest = next(iter(self._jobs))
                    del self._jobs[oldest]

                self._jobs[job.job_id] = job

            self._executor.submit(
                self._run,
                job,
                run
            )

        except Exception:

            if job is not None:
                with self._guard:
                    self._jobs.pop(job.job_id, None)

            self._execution_lock.release()

            raise

        return JobAccepted(
            job_id=job.job_id,
            thread_id=job.thread_id
        )

    def _run(self, job, run):

        with self._guard:
            job.status = "running"

        def report_node(node_name):

            with self._guard:
                job.completed_nodes.append(node_name)

        result = None
        error = None

        try:

            result = run(
                job.thread_id,
                report_node
            )

        except HTTPException as exc:

            error = JobError(
                status_code=exc.status_code,
                detail=str(exc.detail)
            )

        except Exception:

            logger.exception("Background job failed")

            error = JobError(
                status_code=500,
                detail="Workflow execution failed."
            )

        finally:

            with self._guard:

                job.result = result
                job.error = error

                job.status = (
                    "succeeded"
                    if result is not None
                    else "failed"
                )

                job.finished_at = perf_counter()

                self._execution_lock.release()

    def get(self, job_id, *, owner_id=None):

        with self._guard:

            job = self._jobs.get(job_id)

            if job is None or job.owner_id != owner_id:

                raise HTTPException(
                    status_code=404,
                    detail="Job not found."
                )

            end = (
                job.finished_at
                if job.finished_at is not None
                else perf_counter()
            )

            return JobStatus(
                job_id=job.job_id,
                thread_id=job.thread_id,
                status=job.status,
                completed_nodes=list(
                    job.completed_nodes
                ),
                elapsed_seconds=round(
                    end - job.created_at,
                    3
                ),
                result=job.result,
                error=job.error
            )

    def shutdown(self):

        self._executor.shutdown(wait=True)
