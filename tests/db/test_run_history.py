"""Run history, active runs and recovery against a real PostgreSQL."""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.exc import InvalidRequestError

from bikeflow.service.bikeflow_pipeline_service import (
    INTERRUPTED_ERROR,
    BikeFlowPipelineService,
    RunAlreadyActiveError,
)
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger
from bikeflow.storage.repositories import PipelineRunRepository

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def service(session_factory):
    return PipelineRunService(session_factory)


def finish(service, run, status, failed_step=None):
    """Save the run as finished 35 s after it started, with all steps done or the given one failed."""
    steps = []
    for step in run.steps:
        if failed_step is None or step.order < failed_step.order:
            changes = {"status": StepStatus.COMPLETED, "started_at": T0, "completed_at": T0 + timedelta(seconds=5)}
        elif step.step_type == failed_step:
            changes = {"status": StepStatus.FAILED, "started_at": T0, "completed_at": T0, "error_message": "boom"}
        else:
            changes = {"status": StepStatus.SKIPPED}
        steps.append(step.model_copy(update=changes))
    return service.update(run.model_copy(update={
        "status": status, "started_at": T0, "completed_at": T0 + timedelta(seconds=35), "steps": steps,
    }))


def test_find_page_newest_first_with_total(service):
    ids = [service.create(Trigger.MANUAL, window_months=12).id for _ in range(5)]

    first = service.find_page(page=1, size=2)
    third = service.find_page(page=3, size=2)
    beyond = service.find_page(page=4, size=2)

    assert [r.id for r in first.items] == ids[::-1][:2]
    assert (first.total, first.page, first.size) == (5, 1, 2)
    assert [r.id for r in third.items] == [ids[0]]
    assert beyond.items == () and beyond.total == 5


def test_find_page_orders_by_created_at(service, engine):
    older = service.create(Trigger.MANUAL, window_months=12)
    newer = service.create(Trigger.MANUAL, window_months=12)
    with engine.begin() as connection:  # make the first run the newest
        connection.execute(text("UPDATE pipeline_run SET created_at = now() + interval '1 hour' WHERE id = :id"),
                           {"id": older.id})

    assert [r.id for r in service.find_page().items] == [older.id, newer.id]


def test_find_page_filters_by_status_and_trigger(service):
    failed = finish(service, service.create(Trigger.SCHEDULER, window_months=12), RunStatus.FAILED, StepType.PROCESS)
    finish(service, service.create(Trigger.MANUAL, window_months=12), RunStatus.COMPLETED)
    service.create(Trigger.SCHEDULER, window_months=12)

    page = service.find_page(status=RunStatus.FAILED)
    scheduled = service.find_page(trigger=Trigger.SCHEDULER)
    both = service.find_page(status=RunStatus.COMPLETED, trigger=Trigger.SCHEDULER)

    assert [r.id for r in page.items] == [failed.id] and page.total == 1
    assert scheduled.total == 2
    assert both.items == () and both.total == 0


def test_summary_has_durations_and_failed_step(service):
    run = finish(service, service.create(Trigger.MANUAL, window_months=12), RunStatus.FAILED, StepType.PROCESS)

    summary = service.find_page().items[0]

    assert summary.id == run.id and summary.status == RunStatus.FAILED
    assert summary.duration_seconds == 35.0
    assert (summary.failed_step, summary.error_message) == (StepType.PROCESS, "boom")
    assert [s.step_type for s in summary.steps] == list(StepType)
    assert [s.duration_seconds for s in summary.steps] == [5.0, 5.0, 0.0, None, None]


def test_summary_of_a_run_not_started_has_no_durations(service):
    service.create(Trigger.MANUAL, window_months=12)

    summary = service.find_page().items[0]

    assert summary.duration_seconds is None and summary.failed_step is None
    assert all(s.duration_seconds is None for s in summary.steps)


def test_find_summaries_does_not_load_step_data(service, session_factory, engine):
    run = finish(service, service.create(Trigger.MANUAL, window_months=12), RunStatus.COMPLETED)
    ingest = run.steps[0].model_copy(update={"period_start": T0.date()})
    service.update(run.model_copy(update={"steps": [ingest, *run.steps[1:]]}))
    statements = []

    def record(connection, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        with session_factory.begin() as session:
            runs = PipelineRunRepository(session).find_summaries()
            step = runs[0].steps[0]

            assert "step_data" in inspect(step).unloaded
            with pytest.raises(InvalidRequestError):
                step.step_data  # deferred with raiseload: no hidden query
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert not any("step_data" in s for s in statements)


def test_count_with_filters(session_factory, service):
    finish(service, service.create(Trigger.SCHEDULER, window_months=12), RunStatus.COMPLETED)
    service.create(Trigger.MANUAL, window_months=12)

    with session_factory.begin() as session:
        repository = PipelineRunRepository(session)
        assert repository.count() == 2
        assert repository.count([RunStatus.CREATED, RunStatus.RUNNING]) == 1
        assert repository.count(trigger=Trigger.SCHEDULER) == 1
        assert repository.count([RunStatus.FAILED], Trigger.MANUAL) == 0


def test_find_active(service):
    finish(service, service.create(Trigger.MANUAL, window_months=12), RunStatus.COMPLETED)
    created = service.create(Trigger.MANUAL, window_months=12)
    running = service.update(service.create(Trigger.SCHEDULER, window_months=12).model_copy(
        update={"status": RunStatus.RUNNING},
    ))

    assert service.find_active() == [created, running]


def test_guard_and_recovery_with_the_database(service):
    pipeline = BikeFlowPipelineService(service, None, None, None, None, None)
    active = pipeline.start_run(Trigger.MANUAL)
    with pytest.raises(RunAlreadyActiveError):
        pipeline.start_run(Trigger.SCHEDULER)

    assert pipeline.recover_interrupted_runs() == [active.id]

    recovered = service.find_by_id(active.id)
    assert recovered.status == RunStatus.FAILED and recovered.completed_at is not None
    assert recovered.steps[0].status == StepStatus.FAILED
    assert recovered.steps[0].error_message == INTERRUPTED_ERROR
    assert [s.status for s in recovered.steps[1:]] == [StepStatus.SKIPPED] * 4
    assert service.find_active() == []
    assert pipeline.start_run(Trigger.SCHEDULER).trigger == Trigger.SCHEDULER


def test_migration_v0002_creates_the_created_at_index(engine):
    with engine.connect() as connection:
        applied = connection.execute(text("SELECT migration_id FROM _yoyo_migration")).scalars().all()
        definition = connection.execute(text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'idx_pipeline_run_created_at'"
        )).scalar_one()

    assert "V0002_index_pipeline_run_created_at" in applied
    assert definition.endswith("(created_at DESC)")
