"""Controllers of the web UI: risk map, run history and run details.

They use the same services as the JSON API, reached through the same
dependency functions (so tests override both at once), and pass DTOs to the
Jinja2 templates. Interactive parts (the map, the station table, starting a
run) call the JSON API from the browser.
"""

import math
from datetime import datetime, timezone
from pathlib import Path
from enum import StrEnum
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, Depends, Request
from fastapi import status as http_status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from bikeflow.api.risk import get_what_if_enabled
from bikeflow.api.runs import get_run_files_service, get_run_service
from bikeflow.api.schedule import get_scheduler
from bikeflow.service.dto import (
    AnalyzeFeaturesStepDto,
    AnalyzeRawStepDto,
    IngestStepDto,
    PipelineRunDto,
    ProcessStepDto,
    RunFileDto,
    TrainStepDto,
)
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.service.run_files_service import RunFilesService
from bikeflow.service.scheduler import PipelineScheduler
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger
from bikeflow.web import view_models
from bikeflow.web.formatting import FILTERS, seconds_between

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"
"""Folder of the CSS and JS files, mounted at ``/static`` by ``create_app``."""

PAGE_SIZES = (10, 20, 50)
"""Page sizes offered in the run history."""

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
AUTO_REFRESH_SECONDS = 5
"""How often a page with an active run reloads itself."""

ACTIVE_RUN_STATUSES = (RunStatus.CREATED, RunStatus.RUNNING)

STEP_LABELS = {
    StepType.INGEST: "Ingest",
    StepType.ANALYZE_RAW: "Analyze raw",
    StepType.PROCESS: "Process",
    StepType.ANALYZE_FEATURES: "Analyze features",
    StepType.TRAIN: "Train",
}
"""Display names of the steps."""

STEP_DESCRIPTIONS = {
    StepType.INGEST: "Download the monthly trip files of the data window.",
    StepType.ANALYZE_RAW: "Describe the raw trips: quality, anomalies, distributions.",
    StepType.PROCESS: "Clean the trips and aggregate them into station × hour rows with features.",
    StepType.ANALYZE_FEATURES: "Describe the training dataset: target profiles, histograms, correlations.",
    StepType.TRAIN: "Fit the departure and arrival models and compare them with a calendar baseline.",
}
"""One-line description of what each step does."""

TRIGGER_LABELS = {Trigger.MANUAL: "Manual", Trigger.SCHEDULER: "Scheduler"}
"""Display names of the triggers."""


def _asset_version() -> str:
    """Version tag of the static files for cache busting: the latest modification time."""
    times = [p.stat().st_mtime for p in STATIC_DIR.iterdir() if p.is_file()]
    return str(int(max(times))) if times else "0"


templates = Jinja2Templates(directory=WEB_DIR / "templates")
"""Jinja2 environment of the UI with the formatting filters and display labels."""
templates.env.filters.update(FILTERS)
templates.env.globals.update(
    asset_version=_asset_version(),
    step_labels=STEP_LABELS,
    trigger_labels=TRIGGER_LABELS,
)

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse)
def risk_map_page(
    request: Request,
    what_if_enabled: Annotated[bool, Depends(get_what_if_enabled)],
) -> Response:
    """The risk map; station data is loaded by ``static/map.js`` from ``GET /risk``.

    The what-if sliders are rendered only when the what-if mode is enabled.
    """
    return templates.TemplateResponse(
        request, "map.html", {"active_nav": "map", "what_if_enabled": what_if_enabled},
    )


@router.get("/ui", response_class=RedirectResponse)
def ui_root() -> RedirectResponse:
    """``/ui`` itself has no page: go to the run history."""
    return RedirectResponse("/ui/runs", status_code=http_status.HTTP_307_TEMPORARY_REDIRECT)


@router.get("/ui/runs", response_class=HTMLResponse)
def runs_page(
    request: Request,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    scheduler: Annotated[PipelineScheduler, Depends(get_scheduler)],
    page: str | None = None,
    size: str | None = None,
    status: str | None = None,
    trigger: str | None = None,
) -> Response:
    """Run history: one page of runs with filters, the schedule and a button to start a run.

    Query parameters are read leniently (an empty or invalid value means "no
    filter" or the default), because they come from a plain HTML form.
    """
    page_number = max(_int_or(page, 1), 1)
    page_size = min(max(_int_or(size, DEFAULT_PAGE_SIZE), 1), MAX_PAGE_SIZE)
    run_status = _enum_or_none(RunStatus, status)
    run_trigger = _enum_or_none(Trigger, trigger)

    result = run_service.find_page(page_number, page_size, run_status, run_trigger)
    total_pages = max(math.ceil(result.total / page_size), 1)
    has_active = any(run.status in ACTIVE_RUN_STATUSES for run in result.items)
    filters = {"status": run_status.value if run_status else "", "trigger": run_trigger.value if run_trigger else ""}
    return templates.TemplateResponse(request, "runs.html", {
        "active_nav": "runs",
        "result": result,
        "total_pages": total_pages,
        "page_sizes": sorted({*PAGE_SIZES, page_size}),
        "filters": filters,
        "statuses": list(RunStatus),
        "triggers": list(Trigger),
        "schedule": scheduler.info(),
        "auto_refresh": AUTO_REFRESH_SECONDS if has_active else None,
        "prev_url": _runs_url(page_number - 1, page_size, filters) if page_number > 1 else None,
        "next_url": _runs_url(page_number + 1, page_size, filters) if page_number < total_pages else None,
    })


@router.get("/ui/runs/{run_id}", response_class=HTMLResponse)
def run_page(
    request: Request,
    run_id: str,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    files_service: Annotated[RunFilesService, Depends(get_run_files_service)],
) -> Response:
    """Details of one run: timeline, files and the results of every completed step."""
    run = run_service.find_by_id(int(run_id)) if run_id.isdigit() else None
    if run is None:
        return templates.TemplateResponse(
            request, "not_found.html",
            {"active_nav": "runs", "message": f"Pipeline run {run_id} does not exist."},
            status_code=http_status.HTTP_404_NOT_FOUND,
        )
    return templates.TemplateResponse(request, "run_detail.html", _run_context(run, files_service))


def _run_context(run: PipelineRunDto, files_service: RunFilesService) -> dict[str, Any]:
    """Template context of the run details page."""
    steps = sorted(run.steps, key=lambda s: s.order)
    completed = {s.step_type: s for s in steps if s.status == StepStatus.COMPLETED}
    active = run.status in ACTIVE_RUN_STATUSES
    files = [
        file.model_copy(update={"url": f"/runs/{run.id}/files/{file.name}"})
        for file in files_service.list_files(run)
    ]
    context: dict[str, Any] = {
        "active_nav": "runs",
        "run": run,
        "steps": steps,
        "step_descriptions": STEP_DESCRIPTIONS,
        "step_durations": {s.step_type: _step_seconds(s.started_at, s.completed_at, s.status) for s in steps},
        "run_seconds": _step_seconds(run.started_at, run.completed_at, StepStatus.RUNNING if active else None),
        "active": active,
        "auto_refresh": AUTO_REFRESH_SECONDS if active else None,
        "files": files,
        "files_by_step": _files_by_step(files),
        "charts": {},
    }

    ingest = completed.get(StepType.INGEST)
    if isinstance(ingest, IngestStepDto):
        context["ingest"] = ingest
    raw = completed.get(StepType.ANALYZE_RAW)
    if isinstance(raw, AnalyzeRawStepDto):
        context["raw"] = raw
        context["charts"].update(view_models.raw_charts(raw))
    process = completed.get(StepType.PROCESS)
    if isinstance(process, ProcessStepDto):
        context["process"] = process
        context["dropped_total"] = sum((process.dropped_rows or {}).values())
    features = completed.get(StepType.ANALYZE_FEATURES)
    if isinstance(features, AnalyzeFeaturesStepDto):
        context["features"] = features
        context["charts"].update(view_models.feature_charts(features))
        context["weather_columns"] = view_models.numeric_feature_columns(features)
        context["zero_shares"] = view_models.target_zero_shares(features)
        context["correlations"] = view_models.correlation_rows(features)
    train = completed.get(StepType.TRAIN)
    if isinstance(train, TrainStepDto):
        context["train"] = train
        context["metric_rows"] = view_models.metric_rows(train)
        context["net_flow_improvement"] = view_models.net_flow_improvement(train)
        context["estimators"] = view_models.estimator_params(train)
    return context


def _step_seconds(started: datetime | None, completed: datetime | None, step_status: StepStatus | None) -> float | None:
    """Duration of a finished step, or the time so far of a running one."""
    if completed is None and started is not None and step_status == StepStatus.RUNNING:
        return seconds_between(started, datetime.now(timezone.utc))
    return seconds_between(started, completed)


def _files_by_step(files: list[RunFileDto]) -> dict[StepType, list[RunFileDto]]:
    """Files grouped by the step that produced them."""
    grouped: dict[StepType, list[RunFileDto]] = {}
    for file in files:
        grouped.setdefault(file.step_type, []).append(file)
    return grouped


def _runs_url(page: int, size: int, filters: dict[str, str]) -> str:
    """URL of a page of the run history that keeps the size and filters."""
    query = f"page={page}&size={size}"
    for name, value in filters.items():
        if value:
            query += f"&{name}={value}"
    return f"/ui/runs?{query}"


def _int_or(value: str | None, default: int) -> int:
    """``value`` as an int; ``default`` if it is missing or not a number."""
    try:
        return int(value) if value not in (None, "") else default
    except ValueError:
        return default


_E = TypeVar("_E", bound=StrEnum)


def _enum_or_none(enum: type[_E], value: str | None) -> _E | None:
    """``value`` as a member of ``enum``; None if it is empty or not a member."""
    if not value:
        return None
    try:
        return enum(value.upper())
    except ValueError:
        return None
