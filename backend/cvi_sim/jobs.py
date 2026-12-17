from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from threading import Event, Lock
from time import monotonic, time as wall_time
from typing import Any, Literal
from uuid import uuid4

from .config import ArrangementObject, SimulationRequest
from .persistence import get_platform_store
from .runtime import SimulationCancelledError, SimulationRuntime


logger = logging.getLogger(__name__)


@dataclass
class Job:
    arrangement: list[ArrangementObject] | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    user_id: str = "anonymous"
    kind: str = "simulate"
    title: str = ""
    actor: str = "anonymous"
    cancel: Event = field(default_factory=Event)
    state: Literal["queued", "running", "cancelling", "cancelled", "failed", "complete"] = "queued"
    progress: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    finished: float | None = None


class JobRegistry:
    """Single-process, bounded simulation jobs independent of HTTP connection lifetime."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.jobs: OrderedDict[str, Job] = OrderedDict()

    def prune(self) -> None:
        now = monotonic()
        finished = [(job.finished, job.id) for job in self.jobs.values() if job.finished is not None]
        for completed, job_id in finished:
            if now - completed > 1800:
                del self.jobs[job_id]
        completed_ids = [job_id for _, job_id in sorted(finished) if job_id in self.jobs]
        for job_id in completed_ids[:-4]:
            del self.jobs[job_id]

    def submit(
        self,
        runtime: SimulationRuntime,
        request: SimulationRequest,
        *,
        user_id: str = "anonymous",
        actor: str = "anonymous",
        title: str = "",
    ) -> str | None:
        def simulate(job: Job, on_progress: Callable[[dict], None]) -> dict[str, Any]:
            result, _ = runtime.run_cached_simulation(request.config, request.arrangement, on_progress, job.cancel)
            return result

        return self._submit(
            runtime,
            Job(arrangement=request.arrangement, user_id=user_id, kind="simulate", title=title, actor=actor),
            simulate,
        )

    def submit_study(
        self,
        runtime: SimulationRuntime,
        study: Callable[[Event], dict[str, Any]],
        *,
        user_id: str = "anonymous",
        actor: str = "anonymous",
        kind: str = "study",
        title: str = "",
    ) -> str | None:
        return self._submit(
            runtime,
            Job(user_id=user_id, kind=kind, title=title, actor=actor),
            lambda job, _: study(job.cancel),
        )

    def _submit(
        self, runtime: SimulationRuntime, job: Job, work: Callable[[Job, Callable[[dict], None]], dict[str, Any]]
    ) -> str | None:
        if not runtime.try_acquire_slot():
            return None
        with self.lock:
            self.prune()
            self.jobs[job.id] = job
        try:
            get_platform_store().upsert_job(
                job.id,
                "queued",
                actor=job.actor,
                user_id=job.user_id,
                kind=job.kind,
                title=job.title,
            )
        except Exception:
            pass
        try:
            runtime.executor.submit(self.run, runtime, job, work)
        except RuntimeError:
            runtime.release_slot()
            with self.lock:
                del self.jobs[job.id]
            raise
        return job.id

    def run(
        self, runtime: SimulationRuntime, job: Job, work: Callable[[Job, Callable[[dict], None]], dict[str, Any]]
    ) -> None:
        def on_progress(progress: dict) -> None:
            with self.lock:
                job.progress = progress

        runtime.mark_active(1)
        try:
            with self.lock:
                if job.cancel.is_set():
                    raise SimulationCancelledError("作业已取消")
                job.state = "running"
            try:
                if not get_platform_store().claim_job_running(job.id):
                    if get_platform_store().is_cancel_requested(job.id):
                        job.cancel.set()
                        raise SimulationCancelledError("作业已取消")
            except SimulationCancelledError:
                raise
            except Exception:
                pass
            result = work(job, on_progress)
            with self.lock:
                if job.cancel.is_set():
                    raise SimulationCancelledError("作业已取消")
                job.result = result
                job.state = "complete"
            try:
                get_platform_store().complete_job_if_active(job.id, progress=job.progress, finished_at=wall_time())
            except Exception:
                pass
        except SimulationCancelledError:
            runtime.record_outcome(cancelled=True)
            with self.lock:
                job.state = "cancelled"
            try:
                get_platform_store().upsert_job(job.id, "cancelled", finished_at=wall_time())
            except Exception:
                pass
        except Exception as error:
            runtime.record_outcome(failed=True)
            if not isinstance(error, ValueError):
                logger.exception("Background simulation failed id=%s", job.id)
            with self.lock:
                job.state = "failed"
                job.error = str(error) if isinstance(error, ValueError) else "后台作业求解失败"
            try:
                get_platform_store().upsert_job(job.id, "failed", error=job.error, finished_at=wall_time())
            except Exception:
                pass
        finally:
            with self.lock:
                job.finished = monotonic()
                self.prune()
            runtime.mark_active(-1)
            runtime.release_slot()

    def snapshot(
        self,
        job_id: str,
        include_result: bool = False,
        cancel: bool = False,
        *,
        force: bool = False,
        requester_id: str | None = None,
        is_admin: bool = False,
    ) -> dict[str, Any] | None:
        with self.lock:
            self.prune()
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if requester_id and not is_admin and requester_id != "anonymous" and job.user_id not in (requester_id, "anonymous"):
                return None
            if cancel and job.state in ("queued", "running", "cancelling"):
                job.cancel.set()
                if force or job.state == "queued":
                    job.state = "cancelled"
                elif job.state == "running":
                    job.state = "cancelling"
            data = {"id": job.id, "state": job.state, "progress": job.progress, "error": job.error}
            if include_result and job.state == "complete":
                data["result"] = job.result
                if job.arrangement is not None:
                    data["arrangement"] = [item.model_dump() for item in job.arrangement]
            return data
