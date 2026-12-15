"""Schedule endpoint: when the next automatic pipeline run starts."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from bikeflow.service.dto import ScheduleDto
from bikeflow.service.scheduler import PipelineScheduler

router = APIRouter(tags=["schedule"])


def get_scheduler(request: Request) -> PipelineScheduler:
    """The scheduler built in ``create_app``; overridden in tests."""
    return request.app.state.scheduler


@router.get("/schedule", response_model=ScheduleDto)
def get_schedule(scheduler: Annotated[PipelineScheduler, Depends(get_scheduler)]) -> ScheduleDto:
    """Cron expression and time zone of the automatic runs, and when the next one starts.

    ``next_run_time`` is None when the scheduler is disabled.
    """
    return scheduler.info()
