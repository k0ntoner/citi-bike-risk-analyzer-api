"""Composition root: builds every service and wires them into the FastAPI app.

This is the Python counterpart of a Spring application context: all objects are
created here explicitly, once, and handed to their users through constructors.
Routes reach them via ``request.app.state``.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from bikeflow import config
from bikeflow.api import health, risk, runs, schedule
from bikeflow.service.bikeflow_pipeline_service import BikeFlowPipelineService
from bikeflow.service.gbfs_source import GbfsSource
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.service.risk_service import RiskService
from bikeflow.service.run_files_service import RunFilesService
from bikeflow.service.scheduler import PipelineScheduler
from bikeflow.service.weather_source import (
    REGIONAL_WEATHER_LATITUDE,
    REGIONAL_WEATHER_LONGITUDE,
    OpenMeteoArchiveSource,
    OpenMeteoForecastSource,
)
from bikeflow.steps.analyze_features import AnalyzeFeaturesService
from bikeflow.steps.analyze_raw import AnalyzeRawService
from bikeflow.steps.ingest.source import S3HttpTripDataSource
from bikeflow.steps.ingest_service import IngestService
from bikeflow.steps.process import ProcessService
from bikeflow.steps.train import TrainService
from bikeflow.storage.migrations import apply_migrations
from bikeflow.web import router as web


def create_app(
    database_url: str = config.DATABASE_URL,
    migrate: bool = config.MIGRATE_ON_STARTUP,
    scheduler_enabled: bool = config.SCHEDULER_ENABLED,
    what_if_enabled: bool = config.WHAT_IF_ENABLED,
) -> FastAPI:
    """Build the application with all its services.

    On startup pending SQL migrations are applied, like Flyway in Spring Boot,
    runs left active by a stopped process are marked FAILED, and the scheduler
    of automatic runs starts. Apart from that the database engine is lazy: no
    connection is opened until the first query.

    Args:
        database_url: SQLAlchemy URL of the database; tests can pass their own.
        migrate: Prepare the database on startup: apply migrations and mark
            interrupted runs FAILED. Tests without a database pass False.
        scheduler_enabled: Start the scheduler of automatic runs; tests pass False.
        what_if_enabled: Allow what-if weather in ``GET /risk`` and show its
            sliders on the map.
    """
    engine = create_engine(database_url, pool_pre_ping=True)
    session_factory = sessionmaker(engine, expire_on_commit=False)

    run_service = PipelineRunService(session_factory)
    pipeline = BikeFlowPipelineService(
        run_service,
        IngestService(S3HttpTripDataSource(config.TRIPDATA_URL)),
        AnalyzeRawService(),
        ProcessService(),
        AnalyzeFeaturesService(),
        TrainService(),
        weather_source=OpenMeteoArchiveSource(REGIONAL_WEATHER_LATITUDE, REGIONAL_WEATHER_LONGITUDE),
    )
    risk_service = RiskService(
        run_service,
        GbfsSource(
            config.GBFS_STATION_INFORMATION_URL,
            config.GBFS_STATION_STATUS_URL,
            config.NETWORK_STATION_PREFIXES,
        ),
        # The same regional point as the training weather.
        OpenMeteoForecastSource(REGIONAL_WEATHER_LATITUDE, REGIONAL_WEATHER_LONGITUDE),
        data_root=config.DATA_ROOT,
        default_minutes=config.PREDICTION_HORIZON_MINUTES,
    )

    run_files_service = RunFilesService(config.DATA_ROOT)
    scheduler = PipelineScheduler(
        pipeline, config.SCHEDULE_CRON, config.SCHEDULE_TIMEZONE, enabled=scheduler_enabled,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if migrate:
            apply_migrations(database_url)
            # No run can be active yet in this process: any active run is left
            # over from a stopped one and would block new runs forever.
            pipeline.recover_interrupted_runs()
        scheduler.start()
        yield
        scheduler.shutdown()
        engine.dispose()  # close pooled connections on shutdown

    app = FastAPI(title="BikeFlow", lifespan=lifespan)
    app.state.run_service = run_service
    app.state.pipeline = pipeline
    app.state.risk_service = risk_service
    app.state.run_files_service = run_files_service
    app.state.scheduler = scheduler
    app.state.what_if_enabled = what_if_enabled
    app.include_router(health.router)
    app.include_router(runs.router)
    app.include_router(risk.router)
    app.include_router(schedule.router)
    # Web UI: pages at / and /ui/..., their CSS and JS at /static.
    app.include_router(web.router)
    app.mount("/static", StaticFiles(directory=web.STATIC_DIR), name="static")
    return app


app = create_app()
"""Instance used by uvicorn."""
