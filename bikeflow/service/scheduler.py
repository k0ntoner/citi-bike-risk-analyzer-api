"""Automatic pipeline runs on a cron schedule (APScheduler 3.x).

The scheduler is a thread inside the API process, started and stopped by the
app ``lifespan``. Every uvicorn worker process would start its own scheduler,
and the guard against parallel runs only works within one process, so the
service must run with a single worker (the default of ``uvicorn``; do not pass
``--workers``).
"""

import logging
from datetime import datetime

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from bikeflow.service.bikeflow_pipeline_service import BikeFlowPipelineService, RunAlreadyActiveError
from bikeflow.service.dto import PipelineRunDto, ScheduleDto
from bikeflow.storage.models import Trigger

log = logging.getLogger(__name__)

_JOB_ID = "pipeline-run"
# A tick missed while the process was down or busy still fires if it is at most this late.
_MISFIRE_GRACE_SECONDS = 60 * 60


def run_scheduled(pipeline: BikeFlowPipelineService) -> PipelineRunDto | None:
    """The scheduled job: start a SCHEDULER run and execute it in the calling thread.

    The same path as a manual run, so the same guard applies: if a run is
    still active, this tick is skipped. Returns the finished run, or None if
    the tick was skipped or the run could not be created.
    """
    try:
        run = pipeline.start_run(Trigger.SCHEDULER)
    except RunAlreadyActiveError as error:
        log.info("Scheduled run skipped: %s", error)
        return None
    except Exception:
        log.exception("Scheduled run could not be created")
        return None
    return pipeline.execute(run)


class PipelineScheduler:
    """Starts pipeline runs on a cron schedule, in a background thread.

    Args:
        pipeline: The orchestrator whose runs are started.
        cron: Crontab expression (minute hour day month weekday).
        timezone: IANA time zone the expression is read in.
        enabled: If False, ``start`` does nothing; ``info`` still describes the schedule.

    Raises:
        ValueError: The expression or the time zone is invalid.
    """

    def __init__(self, pipeline: BikeFlowPipelineService, cron: str, timezone: str, enabled: bool = True) -> None:
        self._pipeline = pipeline
        self._cron = cron
        self._timezone = timezone
        self._enabled = enabled
        self._trigger = CronTrigger.from_crontab(cron, timezone=timezone)  # fails early on a bad value
        self._scheduler: BackgroundScheduler | None = None

    def start(self) -> None:
        """Start the scheduler thread, if enabled, and log the next run time."""
        if not self._enabled:
            log.info("Scheduler disabled")
            return
        self._scheduler = BackgroundScheduler(timezone=self._timezone)
        self._scheduler.add_job(
            run_scheduled,
            self._trigger,
            args=[self._pipeline],
            id=_JOB_ID,
            coalesce=True,  # several missed ticks run once
            max_instances=1,
            misfire_grace_time=_MISFIRE_GRACE_SECONDS,
        )
        self._scheduler.start()
        log.info(
            "Scheduler started: cron %r (%s), next run at %s",
            self._cron, self._timezone, self._next_run_time(),
        )

    def shutdown(self) -> None:
        """Stop the scheduler thread without waiting for a run in progress."""
        if self._scheduler is not None and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            log.info("Scheduler stopped")
        self._scheduler = None

    def info(self) -> ScheduleDto:
        """The schedule and when the next run starts."""
        return ScheduleDto(
            enabled=self._enabled,
            cron=self._cron,
            timezone=self._timezone,
            next_run_time=self._next_run_time(),
        )

    def _next_run_time(self) -> datetime | None:
        """Next fire time of the job; None if the scheduler is not running."""
        if self._scheduler is None:
            return None
        job = self._scheduler.get_job(_JOB_ID)
        return job.next_run_time if job else None
