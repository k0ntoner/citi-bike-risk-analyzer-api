"""Only one run at a time, recovery of interrupted runs and the scheduler job."""

import threading
import time
from datetime import datetime, timezone

import pytest
from apscheduler.triggers.cron import CronTrigger

from bikeflow import config
from bikeflow.service.bikeflow_pipeline_service import (
    INTERRUPTED_ERROR,
    BikeFlowPipelineService,
    RunAlreadyActiveError,
)
from bikeflow.service.dto import PipelineRunDto
from bikeflow.service.mapper import _STEP_DTO_BY_TYPE
from bikeflow.service.scheduler import PipelineScheduler, run_scheduled
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger


class MemoryRuns:
    """Run service keeping runs in a dict; ``find_active`` is slow to widen race windows."""

    def __init__(self, delay=0.0):
        self.runs: dict[int, PipelineRunDto] = {}
        self.delay = delay

    def create(self, trigger, window_months):
        run_id = len(self.runs) + 1
        steps = [_STEP_DTO_BY_TYPE[t]() for t in StepType]
        self.runs[run_id] = PipelineRunDto(id=run_id, trigger=trigger, window_months=window_months, steps=steps)
        return self.runs[run_id]

    def find_active(self):
        active = [r for r in self.runs.values() if r.status in (RunStatus.CREATED, RunStatus.RUNNING)]
        time.sleep(self.delay)
        return active

    def update(self, dto):
        self.runs[dto.id] = dto
        return dto


def make_pipeline(runs):
    pipeline = BikeFlowPipelineService(runs, None, None, None, None, None)
    pipeline._handlers = {t: (lambda run: run) for t in StepType}  # steps that do nothing
    return pipeline


def test_second_start_while_a_run_is_active_is_rejected():
    runs = MemoryRuns()
    pipeline = make_pipeline(runs)
    first = pipeline.start_run(Trigger.MANUAL)

    with pytest.raises(RunAlreadyActiveError) as error:
        pipeline.start_run(Trigger.SCHEDULER)

    assert error.value.active_run_id == first.id
    assert len(runs.runs) == 1


def test_a_run_can_start_after_the_previous_one_finished():
    runs = MemoryRuns()
    pipeline = make_pipeline(runs)

    assert pipeline.run(Trigger.MANUAL).status == RunStatus.COMPLETED
    assert pipeline.run(Trigger.MANUAL).status == RunStatus.COMPLETED
    assert len(runs.runs) == 2


def test_simultaneous_starts_create_only_one_run():
    runs = MemoryRuns(delay=0.05)
    pipeline = make_pipeline(runs)
    results = []

    def start():
        try:
            results.append(pipeline.start_run(Trigger.MANUAL))
        except RunAlreadyActiveError as error:
            results.append(error)

    threads = [threading.Thread(target=start) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(runs.runs) == 1
    assert sum(isinstance(r, PipelineRunDto) for r in results) == 1


def test_recover_interrupted_runs():
    runs = MemoryRuns()
    pipeline = make_pipeline(runs)
    done = pipeline.run(Trigger.MANUAL)
    # Run 2 stopped in PROCESS; run 3 was created but never started.
    running = runs.create(Trigger.SCHEDULER, 12)
    steps = [
        s.model_copy(update={"status": StepStatus.COMPLETED}) if s.order < 3
        else s.model_copy(update={"status": StepStatus.RUNNING}) if s.order == 3 else s
        for s in running.steps
    ]
    runs.update(running.model_copy(update={"status": RunStatus.RUNNING, "steps": steps}))
    runs.create(Trigger.MANUAL, 12)

    assert pipeline.recover_interrupted_runs() == [2, 3]

    assert runs.runs[done.id] == done  # finished runs are untouched
    second, third = runs.runs[2], runs.runs[3]
    assert second.status == third.status == RunStatus.FAILED
    assert second.completed_at is not None
    assert [s.status for s in second.steps] == [
        StepStatus.COMPLETED, StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.SKIPPED, StepStatus.SKIPPED,
    ]
    assert second.steps[2].error_message == INTERRUPTED_ERROR
    assert [s.status for s in third.steps] == [StepStatus.FAILED] + [StepStatus.SKIPPED] * 4
    assert third.steps[0].error_message == INTERRUPTED_ERROR
    assert pipeline.recover_interrupted_runs() == []
    pipeline.start_run(Trigger.MANUAL)  # no longer blocked


def test_scheduled_job_runs_with_scheduler_trigger():
    runs = MemoryRuns()

    run = run_scheduled(make_pipeline(runs))

    assert run.trigger == Trigger.SCHEDULER
    assert run.status == RunStatus.COMPLETED


def test_scheduled_job_is_skipped_while_a_run_is_active(caplog):
    runs = MemoryRuns()
    pipeline = make_pipeline(runs)
    active = pipeline.start_run(Trigger.MANUAL)

    with caplog.at_level("INFO"):
        assert run_scheduled(pipeline) is None

    assert list(runs.runs) == [active.id]
    assert "Scheduled run skipped: Pipeline run 1 is still active" in caplog.text


def test_default_schedule_fires_at_3_am_on_the_5th_in_new_york():
    trigger = CronTrigger.from_crontab(config.SCHEDULE_CRON, timezone=config.SCHEDULE_TIMEZONE)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

    first = trigger.get_next_fire_time(None, now)
    second = trigger.get_next_fire_time(first, first)

    assert (config.SCHEDULE_CRON, config.SCHEDULE_TIMEZONE) == ("0 3 5 * *", "America/New_York")
    assert first.isoformat() == "2027-01-05T03:00:00-05:00"
    assert first.astimezone(timezone.utc) == datetime(2027, 1, 5, 8, 0, tzinfo=timezone.utc)
    assert second.isoformat() == "2027-02-05T03:00:00-05:00"
    # In summer New York is UTC-4.
    june = trigger.get_next_fire_time(None, datetime(2027, 5, 6, tzinfo=timezone.utc))
    assert june.isoformat() == "2027-06-05T03:00:00-04:00"


def test_scheduler_start_reports_next_run_and_disabled_scheduler_does_nothing():
    pipeline = make_pipeline(MemoryRuns())
    scheduler = PipelineScheduler(pipeline, "0 3 5 * *", "America/New_York")
    disabled = PipelineScheduler(pipeline, "0 3 5 * *", "America/New_York", enabled=False)

    scheduler.start()
    disabled.start()
    try:
        info = scheduler.info()
    finally:
        scheduler.shutdown()

    assert info.enabled and info.next_run_time.day == 5 and info.next_run_time.hour == 3
    assert disabled.info().model_dump() == {
        "enabled": False, "cron": "0 3 5 * *", "timezone": "America/New_York", "next_run_time": None,
    }
    assert scheduler.info().next_run_time is None  # stopped


def test_invalid_cron_fails_early():
    with pytest.raises(ValueError):
        PipelineScheduler(None, "every day", "America/New_York")
