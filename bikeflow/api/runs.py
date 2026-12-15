"""Pipeline run endpoints."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse

from bikeflow.service.bikeflow_pipeline_service import BikeFlowPipelineService, RunAlreadyActiveError
from bikeflow.service.dto import PipelineRunDto, RunFileDto, RunPageDto, StationActivityDto
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.service.run_files_service import RunFileNotFoundError, RunFilesService
from bikeflow.storage.models import RunStatus, Trigger

router = APIRouter(prefix="/runs", tags=["runs"])


def get_pipeline(request: Request) -> BikeFlowPipelineService:
    """The orchestrator built in ``create_app``; overridden in tests."""
    return request.app.state.pipeline


def get_run_service(request: Request) -> PipelineRunService:
    """The run service built in ``create_app``; overridden in tests."""
    return request.app.state.run_service


def get_run_files_service(request: Request) -> RunFilesService:
    """The run files service built in ``create_app``; overridden in tests."""
    return request.app.state.run_files_service


@router.get("", response_model=RunPageDto)
def list_runs(
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    page: Annotated[int, Query(ge=1, description="Page number, from 1.")] = 1,
    size: Annotated[int, Query(ge=1, le=100, description="Runs per page.")] = 20,
    run_status: Annotated[RunStatus | None, Query(alias="status", description="Only runs with this status.")] = None,
    trigger: Annotated[Trigger | None, Query(description="Only runs started this way.")] = None,
) -> RunPageDto:
    """Run history, newest run first, one page at a time.

    Each run carries the state and timing of its steps, but not their
    results; get those with ``GET /runs/{id}``.
    """
    return run_service.find_page(page, size, run_status, trigger)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PipelineRunDto,
    responses={status.HTTP_409_CONFLICT: {"description": "Another run is still active"}},
)
def start_run(
    response: Response,
    background_tasks: BackgroundTasks,
    pipeline: Annotated[BikeFlowPipelineService, Depends(get_pipeline)],
) -> PipelineRunDto:
    """Start the pipeline manually.

    Creates the run and returns it at once with status CREATED; the steps are
    executed in the background after the response is sent. Follow the progress
    with ``GET /runs/{id}`` (URL in the ``Location`` header).

    Raises:
        HTTPException: 409 if another run is CREATED or RUNNING: only one run
            executes at a time.
    """
    try:
        run = pipeline.start_run(Trigger.MANUAL)
    except RunAlreadyActiveError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    background_tasks.add_task(pipeline.execute, run)
    response.headers["Location"] = f"{router.prefix}/{run.id}"
    return run


# The /latest routes are declared before /{run_id}, which would reject "latest" as not an int.
@router.get("/latest", response_model=PipelineRunDto)
def get_latest_run(run_service: Annotated[PipelineRunService, Depends(get_run_service)]) -> PipelineRunDto:
    """The latest completed run with all its steps and their results: the one the risk forecast uses.

    Raises:
        HTTPException: 404 if no run has completed yet.
    """
    return _find_latest_run(run_service)


@router.get("/latest/files", response_model=list[RunFileDto])
def list_latest_run_files(
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    files_service: Annotated[RunFilesService, Depends(get_run_files_service)],
) -> list[RunFileDto]:
    """Files of the latest completed run; see ``GET /runs/{id}/files``."""
    return _list_files(_find_latest_run(run_service), files_service)


@router.get("/latest/files/{name}", response_class=FileResponse)
def download_latest_run_file(
    name: str,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    files_service: Annotated[RunFilesService, Depends(get_run_files_service)],
) -> Response:
    """Download a file of the latest completed run; see ``GET /runs/{id}/files/{name}``."""
    return _download(_find_latest_run(run_service), name, files_service)


@router.get("/{run_id}", response_model=PipelineRunDto)
def get_run(
    run_id: int,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
) -> PipelineRunDto:
    """A run with all its steps and their results.

    Raises:
        HTTPException: 404 if the run does not exist.
    """
    return _find_run(run_id, run_service)


@router.get("/{run_id}/analyze-raw/stations", response_model=list[StationActivityDto])
def get_station_activity(
    run_id: int,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    pipeline: Annotated[BikeFlowPipelineService, Depends(get_pipeline)],
) -> list[StationActivityDto]:
    """Departures and arrivals of every station found in the raw trips of a run.

    ``in_network`` separates our stations (Jersey City / Hoboken) from New York
    stations that appear only because a trip crossed the river.

    Raises:
        HTTPException: 404 if the run does not exist or its ANALYZE_RAW step
            has not completed.
    """
    stations = pipeline.station_activity(_find_run(run_id, run_service))
    if stations is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"ANALYZE_RAW of run {run_id} has not completed")
    return stations


@router.get("/{run_id}/files", response_model=list[RunFileDto])
def list_run_files(
    run_id: int,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    files_service: Annotated[RunFilesService, Depends(get_run_files_service)],
) -> list[RunFileDto]:
    """Files the run produced, in pipeline order, with download URLs.

    Trip files of INGEST, the station table of ANALYZE_RAW, the dataset of
    PROCESS (as Parquet and as CSV converted on download) and the models of
    TRAIN; steps that have not completed have no files. A file recorded in the
    run but missing on disk is listed with ``available: false`` and cannot be
    downloaded.

    Raises:
        HTTPException: 404 if the run does not exist.
    """
    return _list_files(_find_run(run_id, run_service), files_service)


@router.get("/{run_id}/files/{name}", response_class=FileResponse)
def download_run_file(
    run_id: int,
    name: str,
    run_service: Annotated[PipelineRunService, Depends(get_run_service)],
    files_service: Annotated[RunFilesService, Depends(get_run_files_service)],
) -> Response:
    """Download a file of the run by its name from ``GET /runs/{id}/files``.

    Only files listed there can be downloaded. ``dataset.csv`` is converted
    from the Parquet dataset while it is sent.

    Raises:
        HTTPException: 404 if the run does not exist, has no such file, or the
            file is missing on disk.
    """
    return _download(_find_run(run_id, run_service), name, files_service)


def _list_files(run: PipelineRunDto, files_service: RunFilesService) -> list[RunFileDto]:
    """Files of the run with their download URLs."""
    return [
        file.model_copy(update={"url": f"{router.prefix}/{run.id}/files/{file.name}"})
        for file in files_service.list_files(run)
    ]


def _download(run: PipelineRunDto, name: str, files_service: RunFilesService) -> Response:
    """Response with one file of the run, sent as an attachment.

    Raises:
        HTTPException: 404 if the run has no such file or it is missing on disk.
    """
    try:
        content = files_service.open(run, name)
    except RunFileNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    file = content.file
    if content.path is not None:
        return FileResponse(content.path, media_type=file.media_type, filename=file.name)
    return StreamingResponse(
        content.chunks,
        media_type=file.media_type,
        headers={"Content-Disposition": f'attachment; filename="{file.name}"'},
    )


def _find_latest_run(run_service: PipelineRunService) -> PipelineRunDto:
    """The latest completed run.

    Raises:
        HTTPException: 404 if no run has completed yet.
    """
    run = run_service.find_latest_completed()
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No completed pipeline run")
    return run


def _find_run(run_id: int, run_service: PipelineRunService) -> PipelineRunDto:
    """The run with this id.

    Raises:
        HTTPException: 404 if the run does not exist.
    """
    run = run_service.find_by_id(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Pipeline run {run_id} not found")
    return run
