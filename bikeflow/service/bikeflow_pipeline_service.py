"""Pipeline orchestrator."""

import dataclasses
import logging
import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bikeflow import config
from bikeflow.contracts.analyze_features import AnalyzeFeaturesInput
from bikeflow.contracts.analyze_raw import AnalyzeRawInput
from bikeflow.contracts.ingest import IngestInput
from bikeflow.contracts.process import ProcessInput
from bikeflow.contracts.raw_trips import read_raw_trips_csv
from bikeflow.contracts.train import TrainInput
from bikeflow.service.dto import (
    AnalyzeRawStepDto,
    IngestedFileDto,
    IngestStepDto,
    PipelineRunDto,
    ProcessStepDto,
    StationActivityDto,
)
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.service.weather_source import OpenMeteoArchiveSource
from bikeflow.steps.analyze_features import AnalyzeFeaturesService
from bikeflow.steps.analyze_raw import AnalyzeRawService
from bikeflow.steps.ingest_service import IngestService
from bikeflow.steps.process import ProcessService
from bikeflow.steps.train import TrainService
from bikeflow.storage.dataset_store import LocalDatasetStore
from bikeflow.storage.layout import cache_dir, run_dir, step_dir
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger

log = logging.getLogger(__name__)

# Trip timestamps are New York local time without a zone.
_TRIP_TIMEZONE = ZoneInfo("America/New_York")
_STATIONS_FILE = "stations.csv"
_DATASET_FILE = "dataset.parquet"
_MODEL_FILE = "{target}.joblib"
# What the calendar-profile baseline of TRAIN predicts; stored instead of its tables.
_TRAIN_BASELINE = (
    "mean by station_id × weekday × hour over the train period, "
    "falling back to station × hour, hour, overall mean"
)


# Error stored on the step a run was executing when the process stopped.
INTERRUPTED_ERROR = "interrupted: the service stopped while the run was active"


class RunAlreadyActiveError(RuntimeError):
    """Raised when a run is started while another one is CREATED or RUNNING."""

    def __init__(self, active_run_id: int) -> None:
        super().__init__(f"Pipeline run {active_run_id} is still active; wait until it finishes")
        self.active_run_id = active_run_id


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _trip_time_to_utc(value: datetime | None) -> datetime | None:
    """Trip time (New York local, no zone) as timezone-aware UTC, for storing in the DB.

    In the repeated hour of the autumn DST change the first occurrence is taken.
    """
    if value is None:
        return None
    return value.replace(tzinfo=_TRIP_TIMEZONE).astimezone(timezone.utc)


def _months_to_utc(months: tuple[date, ...]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC bounds [start, end) of whole New York local months, from the first to the last."""
    start = pd.Timestamp(months[0]).tz_localize(_TRIP_TIMEZONE)
    end = (pd.Timestamp(months[-1]) + pd.DateOffset(months=1)).tz_localize(_TRIP_TIMEZONE)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def _validation_start(timestamps: pd.Series, weeks: int) -> datetime:
    """First hour of the validation period: the last ``weeks`` weeks of the dataset.

    The last hour of the dataset covers [last, last + 1 h), so the period starts
    ``weeks`` weeks before its end. Timezone-aware UTC, as TRAIN requires.
    """
    end = timestamps.max() + pd.Timedelta(hours=1)
    return (end - timedelta(weeks=weeks)).to_pydatetime()


class BikeFlowPipelineService:
    """Runs the whole pipeline.

    Steps: ingest -> analyze raw -> process -> analyze features -> train.

    Started by a user or by the scheduler. Creates a run with all steps PENDING,
    executes the steps in order and saves every status change right away, so the
    history shows the progress of a run while it executes. If a step fails, the
    remaining steps are SKIPPED and the run is FAILED.

    This is the only place that reads the configuration and talks to storage;
    the step services get their input through method arguments.
    """

    def __init__(
        self,
        pipeline_service: PipelineRunService,
        ingest_service: IngestService,
        analyze_raw_service: AnalyzeRawService,
        process_service: ProcessService,
        analyze_features_service: AnalyzeFeaturesService,
        train_service: TrainService,
        data_root: str | Path = config.DATA_ROOT,
        inflow_file_regex: str | None = config.INFLOW_FILE_REGEX,
        weather_source: OpenMeteoArchiveSource | None = None,
    ) -> None:
        self._pipeline_service = pipeline_service
        self._data_root = Path(data_root)
        self._inflow_file_regex = inflow_file_regex
        # Hourly weather for PROCESS; a fake in tests. Required only by PROCESS.
        self._weather_source = weather_source
        self._ingest_service = ingest_service
        self._analyze_raw_service = analyze_raw_service
        self._process_service = process_service
        self._analyze_features_service = analyze_features_service
        self._train_service = train_service
        # Raw trips of the runs being executed, by run id: read once from the
        # INGEST files and shared by ANALYZE_RAW and PROCESS. Dropped when the run ends.
        self._raw_trips: dict[int, pd.DataFrame] = {}
        # Makes "no active run? then create one" atomic within the process, so
        # two near-simultaneous starts (HTTP and scheduler) cannot both pass.
        self._start_lock = threading.Lock()
        # Handler of each step type; the execution order comes from StepType.order.
        # Every handler takes the current run and returns it with its step's
        # result filled in. It builds the step input (from the configuration and
        # earlier steps), calls the step service and maps the result back.
        self._handlers: dict[StepType, Callable[[PipelineRunDto], PipelineRunDto]] = {
            StepType.INGEST: self._handle_ingest_step,
            StepType.ANALYZE_RAW: self._handle_analyze_raw_step,
            StepType.PROCESS: self._handle_process_step,
            StepType.ANALYZE_FEATURES: self._handle_analyze_features_step,
            StepType.TRAIN: self._handle_train_step,
        }

    def run(self, trigger: Trigger) -> PipelineRunDto:
        """Start a run and execute it right away; returns the finished run.

        Raises:
            RunAlreadyActiveError: Another run has not finished yet.
        """
        return self.execute(self.start_run(trigger))

    def start_run(self, trigger: Trigger) -> PipelineRunDto:
        """Create a run like ``create_run``, but only if no other run is active.

        Only one run may execute at a time: a run needs a lot of memory, and
        runs share the INGEST cache files. The check and the creation hold a
        lock, so it is safe against parallel calls within this process; the
        service must run as a single process (one uvicorn worker).

        Raises:
            RunAlreadyActiveError: A run is CREATED or RUNNING.
        """
        with self._start_lock:
            active = self._pipeline_service.find_active()
            if active:
                raise RunAlreadyActiveError(active[0].id)
            return self.create_run(trigger)

    def create_run(self, trigger: Trigger) -> PipelineRunDto:
        """Create a run with all steps PENDING, without executing it or checking for active runs.

        Lets a caller return the run id at once and execute it later, e.g. in
        the background of an HTTP request. Callers should use ``start_run``.
        """
        run = self._pipeline_service.create(
                trigger=trigger,
                window_months=config.TRIPDATA_WINDOW_MONTHS,
        )
        log.info("Run %s created by %s", run.id, trigger)
        return run

    def execute(self, run: PipelineRunDto) -> PipelineRunDto:
        """Execute the steps of a created run and return the finished run.

        A failing step does not raise: the error is stored in the step and the
        returned run has status FAILED.
        """
        try:
            return self._execute_steps(run)
        finally:
            self._raw_trips.pop(run.id, None)  # free the memory of the run's trips

    def _execute_steps(self, run: PipelineRunDto) -> PipelineRunDto:
        """Run the steps in order, saving every status change; see ``execute``."""
        run = self._update(run, status=RunStatus.RUNNING, started_at=_now())

        # Do not rely on the order steps come back from the database.
        for step in sorted(run.steps, key=lambda s: s.order):
            step_type = step.step_type
            handler = self._handlers[step_type]
            run = self._save_step(run, step_type, status=StepStatus.RUNNING, started_at=_now())
            try:
                run = handler(run)
            except Exception as e:
                log.exception("Run %s: step %s failed", run.id, step_type)
                run = self._save_step(
                    run, step_type,
                    status=StepStatus.FAILED, completed_at=_now(), error_message=str(e) or type(e).__name__,
                )
                return self._fail(run)
            run = self._save_step(run, step_type, status=StepStatus.COMPLETED, completed_at=_now())

        log.info("Run %s completed", run.id)
        return self._update(run, status=RunStatus.COMPLETED, completed_at=_now())

    def recover_interrupted_runs(self) -> list[int]:
        """Mark runs left CREATED or RUNNING by a stopped process as FAILED; return their ids.

        Called on startup, before any run can start: an active run at that
        moment can only belong to a process that is gone, and would block new
        runs forever. The step that was RUNNING becomes FAILED with
        ``INTERRUPTED_ERROR``; if none was running (the run never started), the
        first PENDING step gets that error instead, so the history shows why
        the run failed. The other PENDING steps are SKIPPED.
        """
        recovered = []
        for run in self._pipeline_service.find_active():
            steps = sorted(run.steps, key=lambda s: s.order)
            failing = next((s for s in steps if s.status == StepStatus.RUNNING), None) or next(
                (s for s in steps if s.status == StepStatus.PENDING), None,
            )
            if failing is not None:
                run = self._with_step(
                    run, failing.step_type,
                    status=StepStatus.FAILED, completed_at=_now(), error_message=INTERRUPTED_ERROR,
                )
            self._fail(run)
            log.warning("Run %s was %s when the service stopped; marked FAILED", run.id, run.status)
            recovered.append(run.id)
        return recovered

    def _fail(self, run: PipelineRunDto) -> PipelineRunDto:
        """Mark the remaining PENDING steps SKIPPED and the run FAILED."""
        steps = [
            step.model_copy(update={"status": StepStatus.SKIPPED})
            if step.status == StepStatus.PENDING else step
            for step in run.steps
        ]
        return self._update(run, status=RunStatus.FAILED, completed_at=_now(), steps=steps)

    def _save_step(self, run: PipelineRunDto, step_type: StepType, **changes) -> PipelineRunDto:
        """Apply changes to one step of the run and save the run."""
        return self._update(self._with_step(run, step_type, **changes))

    @staticmethod
    def _with_step(run: PipelineRunDto, step_type: StepType, **changes) -> PipelineRunDto:
        """Copy of the run with changes applied to one step; nothing is saved."""
        steps = [
            step.model_copy(update=changes) if step.step_type == step_type else step
            for step in run.steps
        ]
        return run.model_copy(update={"steps": steps})

    def _update(self, run: PipelineRunDto, **changes) -> PipelineRunDto:
        """Apply changes to the run and save it."""
        return self._pipeline_service.update(run.model_copy(update=changes))

    def _handle_ingest_step(self, run: PipelineRunDto) -> PipelineRunDto:
        """INGEST: download the trip files of the window into the run folder.

        Downloads are cached in ``{data_root}/cache/ingest`` by the ETag of the
        source file, so a repeated run copies them instead of downloading.
        The files go to ``{data_root}/runs/<run>/steps/ingest``; their keys are
        stored relative to the data root, so later steps can read them. With
        the inflow on, every month has two files: ours and the trips from New
        York into our network. Later steps read all of them as one dataset.
        """
        folder = step_dir(run_dir(run.id, run.created_at), StepType.INGEST)
        result = self._ingest_service.ingest(IngestInput(
            window_months=run.window_months,
            file_regex=config.TRIPDATA_FILE_REGEX,
            target=LocalDatasetStore(self._data_root / folder),
            inflow_file_regex=self._inflow_file_regex,
            network_station_prefixes=config.NETWORK_STATION_PREFIXES,
            cache=LocalDatasetStore(self._data_root / cache_dir(StepType.INGEST)),
        ))
        files = tuple(
            IngestedFileDto(
                key=f"{folder}/{file.key}",
                month=file.month,
                source_url=file.source_url,
                etag=file.etag,
                size=file.size,
                downloaded_at=file.downloaded_at,
                scanned_trips=file.scanned_trips,
                kept_trips=file.kept_trips,
                cached=file.cached,
            )
            for file in result.files
        )
        log.info(
            "Run %s: ingested %d files (%d from the cache), %s .. %s",
            run.id, len(files), sum(f.cached for f in files), result.period_start, result.period_end,
        )
        return self._with_step(
            run, StepType.INGEST,
            period_start=result.period_start, period_end=result.period_end, files=files,
        )

    def _handle_analyze_raw_step(self, run: PipelineRunDto) -> PipelineRunDto:
        """ANALYZE_RAW: describe the raw trips of the run for the UI.

        The summary groups go to ``step_data``; the per-station table is a
        table, so it goes to ``{data_root}/runs/<run>/steps/analyze_raw/stations.csv``
        and only its key is stored.
        """
        result = self._analyze_raw_service.analyze_raw(AnalyzeRawInput(self._load_raw_trips(run)))

        folder = step_dir(run_dir(run.id, run.created_at), StepType.ANALYZE_RAW)
        stations = pd.DataFrame(
            [dataclasses.asdict(s) for s in result.station_analysis.stations],
            columns=["station_id", "station_name", "departures", "arrivals"],
        )
        with LocalDatasetStore(self._data_root / folder).open_write(_STATIONS_FILE) as f:
            stations.to_csv(f, index=False)

        general = result.general_statistics
        general = dataclasses.replace(
            general,
            period_start=_trip_time_to_utc(general.period_start),
            period_end=_trip_time_to_utc(general.period_end),
        )
        log.info("Run %s: analyzed %d raw trips", run.id, general.total_trips)
        return self._with_step(
            run, StepType.ANALYZE_RAW,
            general_statistics=general,
            data_quality=result.data_quality,
            trip_anomalies=result.trip_anomalies,
            distributions=result.distributions,
            total_stations=result.station_analysis.total_stations,
            stations_key=f"{folder}/{_STATIONS_FILE}",
        )

    def station_activity(self, run: PipelineRunDto) -> list[StationActivityDto] | None:
        """Station table of the run's ANALYZE_RAW step; None if the step has not completed.

        Each station is marked as ours or outside the network by its id prefix,
        so the UI can show the network stations without knowing the prefixes.
        """
        step = next(s for s in run.steps if isinstance(s, AnalyzeRawStepDto))
        if step.stations_key is None:
            return None
        stations = pd.read_csv(
            self._data_root / step.stations_key, dtype={"station_id": str, "station_name": str},
        )
        return [
            StationActivityDto(
                station_id=row.station_id,
                station_name=None if pd.isna(row.station_name) else row.station_name,
                departures=row.departures,
                arrivals=row.arrivals,
                in_network=row.station_id.startswith(config.NETWORK_STATION_PREFIXES),
            )
            for row in stations.itertuples(index=False)
        ]

    def _load_raw_trips(self, run: PipelineRunDto) -> pd.DataFrame:
        """All trips downloaded by INGEST as one DataFrame, read once per run.

        ANALYZE_RAW and PROCESS get this same object; neither may change it.
        """
        if run.id not in self._raw_trips:
            ingest = next(s for s in run.steps if isinstance(s, IngestStepDto))
            frames = [read_raw_trips_csv(self._data_root / file.key) for file in ingest.files]
            self._raw_trips[run.id] = pd.concat(frames, ignore_index=True)
            log.info("Run %s: read %d raw trips from %d files", run.id, len(self._raw_trips[run.id]), len(frames))
        return self._raw_trips[run.id]

    def _handle_process_step(self, run: PipelineRunDto) -> PipelineRunDto:
        """PROCESS: build the training dataset from the raw trips and weather.

        Gets the same raw trips as ANALYZE_RAW, the months of the INGEST files
        and the hourly weather of those months. The dataset is a table, so it
        goes to ``{data_root}/runs/<run>/steps/process/dataset.parquet``; only
        its key and a summary are stored. The raw trips are released after
        this step: no later step needs them.
        """
        if self._weather_source is None:
            raise RuntimeError("PROCESS needs a weather source")
        ingest = next(s for s in run.steps if isinstance(s, IngestStepDto))
        # Two files a month with the inflow, so the months repeat.
        loaded_months = tuple(sorted({file.month for file in ingest.files}))
        start, end = _months_to_utc(loaded_months)
        weather = self._weather_source.fetch(start, end)
        log.info("Run %s: fetched %d weather hours, %s .. %s", run.id, len(weather), start, end)

        result = self._process_service.process(ProcessInput(
            trips=self._load_raw_trips(run),
            loaded_months=loaded_months,
            weather=weather,
            departure_buffer_hours=config.PROCESS_DEPARTURE_BUFFER_HOURS,
        ))
        self._raw_trips.pop(run.id, None)

        folder = step_dir(run_dir(run.id, run.created_at), StepType.PROCESS)
        dataset = result.dataset
        with LocalDatasetStore(self._data_root / folder).open_write(_DATASET_FILE) as f:
            dataset.to_parquet(f, index=False)

        times = dataset["timestamp"]
        log.info(
            "Run %s: processed %d station-hours of %d stations, dropped trips %s",
            run.id, len(dataset), dataset["station_id"].nunique(), result.dropped_rows,
        )
        return self._with_step(
            run, StepType.PROCESS,
            dataset_key=f"{folder}/{_DATASET_FILE}",
            rows=len(dataset),
            stations=int(dataset["station_id"].nunique()),
            period_start=None if dataset.empty else times.min().to_pydatetime(),
            period_end=None if dataset.empty else times.max().to_pydatetime(),
            feature_columns=result.feature_columns,
            target_columns=result.target_columns,
            dropped_rows=result.dropped_rows,
            weather_excluded_station_hours=result.weather_excluded_station_hours,
            loaded_months=result.loaded_months,
            departure_buffer_hours=result.departure_buffer_hours,
            weather_latitude=self._weather_source.latitude,
            weather_longitude=self._weather_source.longitude,
            station_activity_assumption=result.station_activity_assumption,
            coverage_policy=result.coverage_policy,
            holiday_calendar=result.holiday_calendar,
        )

    def _handle_analyze_features_step(self, run: PipelineRunDto) -> PipelineRunDto:
        """ANALYZE_FEATURES: describe the training dataset of PROCESS for the UI.

        Reads the dataset from the Parquet file of PROCESS (it is not kept in
        memory between steps) and takes its feature and target columns from the
        PROCESS summary. The result is small (tens of KB), so all of it goes to
        ``step_data``; no file is written.
        """
        process = next(s for s in run.steps if isinstance(s, ProcessStepDto))
        dataset = pd.read_parquet(self._data_root / process.dataset_key)
        result = self._analyze_features_service.analyze_features(AnalyzeFeaturesInput(
            dataset=dataset,
            feature_columns=process.feature_columns,
            target_columns=process.target_columns,
        ))
        log.info(
            "Run %s: analyzed %d dataset rows, %d features, %d targets",
            run.id, result.dataset_rows, len(result.feature_columns), len(result.target_columns),
        )
        return self._with_step(
            run, StepType.ANALYZE_FEATURES,
            dataset_rows=result.dataset_rows,
            feature_columns=result.feature_columns,
            target_columns=result.target_columns,
            feature_distributions=result.feature_distributions,
            target_distributions=result.target_distributions,
            correlations=result.correlations,
        )

    def _handle_train_step(self, run: PipelineRunDto) -> PipelineRunDto:
        """TRAIN: fit the departure and arrival models on the dataset of PROCESS.

        Reads the dataset from the Parquet file of PROCESS (it is not kept in
        memory between steps). The models are validated on the last
        ``TRAIN_VALIDATION_WEEKS`` weeks against the calendar baseline and then
        refitted on the whole dataset. Each model goes to
        ``{data_root}/runs/<run>/steps/train/<target>.joblib``; only the keys
        and the evaluation summary are stored.
        """
        process = next(s for s in run.steps if isinstance(s, ProcessStepDto))
        dataset = pd.read_parquet(self._data_root / process.dataset_key)
        weeks = config.TRAIN_VALIDATION_WEEKS
        result = self._train_service.train(TrainInput(
            dataset=dataset,
            feature_columns=process.feature_columns,
            target_columns=process.target_columns,
            validation_start=_validation_start(dataset["timestamp"], weeks),
        ))

        folder = step_dir(run_dir(run.id, run.created_at), StepType.TRAIN)
        store = LocalDatasetStore(self._data_root / folder)
        model_keys = {}
        for target, model in result.model.items():
            name = _MODEL_FILE.format(target=target)
            with store.open_write(name) as f:
                f.write(model)
            model_keys[target] = f"{folder}/{name}"

        log.info(
            "Run %s: trained on %d rows, validated on %d rows from %s; MAE model vs baseline %s",
            run.id, result.split.train_rows, result.split.validation_rows, result.split.validation_start,
            {t: (round(m["model_mae"], 3), round(m["baseline_mae"], 3)) for t, m in result.metrics.items()},
        )
        return self._with_step(
            run, StepType.TRAIN,
            model_keys=model_keys,
            model_type=result.model_type,
            params=result.params,
            feature_columns=result.feature_columns,
            target_columns=result.target_columns,
            split=result.split,
            metrics=result.metrics,
            net_flow_mae=result.net_flow_mae,
            validation_weeks=weeks,
            baseline=_TRAIN_BASELINE,
        )
