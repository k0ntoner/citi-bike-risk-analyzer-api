"""DTOs of the service layer.

Everything outside ``bikeflow.storage`` (orchestrator, API) works with these
classes instead of the ORM entities. They are immutable: to change a value,
create a copy with ``dto.model_copy(update={...})``.

Step-specific fields of each ``*StepDto`` are what gets stored in the
``step_data`` JSON column of ``pipeline_step``.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bikeflow.contracts.analyze_features import ColumnDistribution, Correlation
from bikeflow.contracts.analyze_raw import DataQuality, Distributions, GeneralStatistics, TripAnomalies
from bikeflow.contracts.train import TrainSplit
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger


class _Dto(BaseModel):
    """Common settings: immutable, unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class StepDto(_Dto):
    """Fields shared by every pipeline step. Abstract: use one of the subclasses.

    Attributes:
        id: Step id; None until the step is saved.
        step_type: Discriminator that selects the concrete subclass.
        status: Step state.
        started_at: When the step began.
        completed_at: When the step finished, successfully or not.
        error_message: Why the step failed; None unless status is FAILED.
    """

    id: int | None = None
    step_type: StepType
    status: StepStatus = StepStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_message: str | None = None

    @property
    def order(self) -> int:
        """Position of the step in the pipeline (1 = first), taken from ``step_type``.

        Not a field: it is not serialized and never stored in ``step_data``.
        """
        return self.step_type.order


class IngestedFileDto(_Dto):
    """One trip file downloaded by the INGEST step of a run.

    Attributes:
        key: Path of the stored file relative to the data root, e.g.
            ``runs/2026-10-18_15-30-00Z_run-42/steps/ingest/JC-202609-citibike-tripdata.csv.zip``.
            Later steps read the file by this key.
        month: Month of the trips, as its first day.
        source_url: URL the file was downloaded from.
        etag: ETag of the source file at download time (content version).
        size: Size of the stored file in bytes.
        downloaded_at: When the download finished.
        scanned_trips: For a file extracted from the New York City file: how
            many trips that file had. None for a file stored as is.
        kept_trips: For an extracted file: how many trips end in our network
            and were stored. None for a file stored as is.
        cached: Taken from the INGEST cache, not downloaded in this run.
    """

    key: str
    month: date
    source_url: str
    etag: str
    size: int
    downloaded_at: datetime
    scanned_trips: int | None = None
    kept_trips: int | None = None
    cached: bool = False


class IngestStepDto(StepDto):
    """Download of the monthly trip datasets.

    Attributes:
        period_start: First day of the earliest downloaded month.
        period_end: Last day of the latest downloaded month.
        files: Downloaded files, oldest month first; empty until the step completes.
    """

    step_type: Literal[StepType.INGEST] = StepType.INGEST
    period_start: date | None = None
    period_end: date | None = None
    files: tuple[IngestedFileDto, ...] = ()


class AnalyzeRawStepDto(StepDto):
    """Statistics of the raw trip dataset for the UI: anomalies, stations, distributions.

    The groups are the ones of ``AnalyzeRawResult``; all are None until the
    step completes. The per-station table is large, so it is stored as a file
    and only its key is kept here.

    Attributes:
        general_statistics: Trips, period and stations of the dataset;
            ``period_start`` and ``period_end`` are timezone-aware UTC.
        data_quality: Missing values, duplicates, invalid records.
        trip_anomalies: Long rides, short round trips, wrong durations.
        distributions: Trips by bike type, rider type, hour, weekday, month.
        total_stations: Station ids found in the trips, ours and outside the network.
        stations_key: Path of the station table (CSV) relative to the data
            root; served by ``GET /runs/{id}/analyze-raw/stations``.
    """

    step_type: Literal[StepType.ANALYZE_RAW] = StepType.ANALYZE_RAW
    general_statistics: GeneralStatistics | None = None
    data_quality: DataQuality | None = None
    trip_anomalies: TripAnomalies | None = None
    distributions: Distributions | None = None
    total_stations: int | None = None
    stations_key: str | None = None


class StationActivityDto(_Dto):
    """One row of the station table of ANALYZE_RAW, as served to the UI.

    Attributes:
        station_id: Station id as in the trips.
        station_name: First name found for the id.
        departures: Trips that started at the station.
        arrivals: Trips that ended at the station.
        in_network: Whether the station is ours (Jersey City / Hoboken), not a
            New York station that only appears as a trip end or start.
    """

    station_id: str
    station_name: str | None
    departures: int
    arrivals: int
    in_network: bool


class ProcessStepDto(StepDto):
    """Cleaning and aggregation into the training dataset.

    The dataset itself (station × hour, ~1 million rows) is stored as a Parquet
    file; here are its key and a summary. All fields are None until the step
    completes.

    Attributes:
        dataset_key: Path of the dataset (Parquet) relative to the data root.
        rows: Station-hour rows in the dataset.
        stations: Stations in the dataset (ours only, no New York ids).
        period_start: First hour of the dataset, timezone-aware UTC.
        period_end: Last hour of the dataset, timezone-aware UTC.
        feature_columns: Model inputs, as ``ProcessResult.feature_columns``.
        target_columns: What the model predicts: departures and arrivals.
        dropped_rows: Removed trip rows by reason (duplicates, DST, ...).
        weather_excluded_station_hours: Rows removed for missing weather.
        loaded_months: Months of the INGEST files the dataset is built from.
        departure_buffer_hours: Hours cut off at the end of the window.
        weather_latitude: Latitude of the weather point used for all stations.
        weather_longitude: Longitude of the weather point.
        station_activity_assumption: How PROCESS decides when a station existed.
        coverage_policy: How PROCESS limits the hours it trusts.
        holiday_calendar: Which holidays ``is_holiday`` marks.
    """

    step_type: Literal[StepType.PROCESS] = StepType.PROCESS
    dataset_key: str | None = None
    rows: int | None = None
    stations: int | None = None
    period_start: datetime | None = None
    period_end: datetime | None = None
    feature_columns: tuple[str, ...] | None = None
    target_columns: tuple[str, ...] | None = None
    dropped_rows: dict[str, int] | None = None
    weather_excluded_station_hours: int | None = None
    loaded_months: tuple[date, ...] | None = None
    departure_buffer_hours: int | None = None
    weather_latitude: float | None = None
    weather_longitude: float | None = None
    station_activity_assumption: str | None = None
    coverage_policy: str | None = None
    holiday_calendar: str | None = None


class AnalyzeFeaturesStepDto(StepDto):
    """Statistics of the train-ready dataset for the UI: feature distributions, correlations.

    The groups are the ones of ``AnalyzeFeaturesResult``; all are None until
    the step completes. The result is small, so all of it is kept here.

    Attributes:
        dataset_rows: Station-hour rows of the PROCESS dataset that was analyzed.
        feature_columns: Model inputs, as ``ProcessStepDto.feature_columns``.
        target_columns: What the model predicts, as ``ProcessStepDto.target_columns``.
        feature_distributions: Distribution of every feature column; categorical
            ones also carry the mean targets per value.
        target_distributions: Distribution of every target column.
        correlations: Pearson correlations between numeric or binary columns.
    """

    step_type: Literal[StepType.ANALYZE_FEATURES] = StepType.ANALYZE_FEATURES

    dataset_rows: int | None = None
    feature_columns: tuple[str, ...] | None = None
    target_columns: tuple[str, ...] | None = None

    feature_distributions: tuple[ColumnDistribution, ...] | None = None
    target_distributions: tuple[ColumnDistribution, ...] | None = None
    correlations: tuple[Correlation, ...] | None = None


class TrainStepDto(StepDto):
    """Model training and evaluation.

    The two models (one per target) are stored as Joblib files; here are their
    keys and the evaluation summary. The models are fitted on the whole
    dataset; split, metrics and net_flow_mae describe the evaluation on the
    held-out latest weeks before that refit. All fields are None until the
    step completes.

    Attributes:
        model_keys: Path of each model (.joblib) relative to the data root, by
            target, e.g. ``{"departures": ".../steps/train/departures.joblib"}``.
        model_type: Model family, e.g. ``HistGradientBoostingRegressor``.
        params: Hyperparameters of each target's model, the scikit-learn
            version and the fraction of hours used for validation.
        feature_columns: Model inputs, as ``ProcessStepDto.feature_columns``.
        target_columns: What the models predict, as ``ProcessStepDto.target_columns``.
        split: UTC hour bounds and rows of the training and validation periods.
        metrics: ``TargetMetrics`` by target: validation MAE/RMSE of the model
            and the baseline, and the training MAE.
        net_flow_mae: Validation MAE of arrivals - departures, by ``model`` and ``baseline``.
        validation_weeks: Length of the validation period in weeks.
        baseline: How the calendar-profile baseline predicts.
    """

    step_type: Literal[StepType.TRAIN] = StepType.TRAIN
    model_keys: dict[str, str] | None = None
    model_type: str | None = None
    params: dict[str, Any] | None = None
    feature_columns: tuple[str, ...] | None = None
    target_columns: tuple[str, ...] | None = None
    split: TrainSplit | None = None
    # TargetMetrics as plain dicts: Pydantic rejects typing.TypedDict on Python < 3.12.
    metrics: dict[str, dict[str, float]] | None = None
    net_flow_mae: dict[str, float] | None = None
    validation_weeks: int | None = None
    baseline: str | None = None


AnyStepDto = Annotated[
    IngestStepDto | AnalyzeRawStepDto | ProcessStepDto | AnalyzeFeaturesStepDto | TrainStepDto,
    Field(discriminator="step_type"),
]
"""Any concrete step; Pydantic picks the subclass by ``step_type``."""


class PipelineRunDto(_Dto):
    """One execution of the pipeline with its steps.

    Attributes:
        id: Run id; None until the run is saved.
        status: Overall state of the run.
        trigger: Whether the run was started manually or by the scheduler.
        window_months: Requested length of the trip data window, in months.
        created_at: When the run was created.
        updated_at: Last change of the run or any of its steps.
        started_at: When the first step began.
        completed_at: When the run finished, successfully or not.
        steps: Steps in execution order.
    """

    id: int | None = None
    status: RunStatus = RunStatus.CREATED
    trigger: Trigger
    window_months: int = Field(gt=0)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    steps: list[AnyStepDto] = []


class StepSummaryDto(_Dto):
    """One step of a run in the run history: state and timing, without its result.

    Attributes:
        step_type: Which pipeline step this is.
        status: Step state.
        started_at: When the step began.
        completed_at: When the step finished, successfully or not.
        duration_seconds: ``completed_at - started_at``; None until the step finishes.
    """

    step_type: StepType
    status: StepStatus
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = None


class RunSummaryDto(_Dto):
    """One run in the run history: state and timing of the run and its steps.

    Carries no step results; get them with ``GET /runs/{id}``.

    Attributes:
        id: Run id.
        status: Overall state of the run.
        trigger: Whether the run was started manually or by the scheduler.
        window_months: Requested length of the trip data window, in months.
        created_at: When the run was created.
        started_at: When the first step began.
        completed_at: When the run finished, successfully or not.
        duration_seconds: ``completed_at - started_at``; None until the run finishes.
        failed_step: The step that failed; None unless the run failed in a step.
        error_message: Why that step failed.
        steps: Steps in execution order.
    """

    id: int
    status: RunStatus
    trigger: Trigger
    window_months: int
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = None
    failed_step: StepType | None = None
    error_message: str | None = None
    steps: tuple[StepSummaryDto, ...] = ()


class RunPageDto(_Dto):
    """One page of the run history, newest run first.

    Attributes:
        items: Runs of this page; empty past the last page.
        total: Runs matching the filters, on all pages.
        page: Page number, from 1.
        size: Maximum runs per page.
    """

    items: tuple[RunSummaryDto, ...]
    total: int
    page: int
    size: int


class RunFileDto(_Dto):
    """A file a run produced, downloadable with ``GET /runs/{id}/files/{name}``.

    Only files whose keys are recorded in the run's steps are listed.

    Attributes:
        name: File name, unique within the run; identifies the file in the URL.
        step_type: Step that produced the file.
        description: What the file holds.
        media_type: MIME type the file is served with.
        size: Size in bytes; None if the file is missing or is converted on download.
        available: The file (or the file it is converted from) exists on disk.
        converted_from: For a file converted on download, the name of the
            stored file it is made from (``dataset.parquet`` for ``dataset.csv``).
        url: Download path; filled in by the API.
    """

    name: str
    step_type: StepType
    description: str
    media_type: str
    size: int | None = None
    available: bool
    converted_from: str | None = None
    url: str | None = None


class ScheduleDto(_Dto):
    """Schedule of the automatic pipeline runs.

    Attributes:
        enabled: Whether the scheduler runs in this process.
        cron: Crontab expression of the runs.
        timezone: Time zone the expression is read in.
        next_run_time: When the next run starts; None if disabled.
    """

    enabled: bool
    cron: str
    timezone: str
    next_run_time: datetime | None = None


class StationStateDto(_Dto):
    """Live state of one of our stations, from the GBFS feeds.

    Attributes:
        station_id: GBFS ``short_name``, the station id of the trip data (``JC072``).
        name: Station name.
        lat: Latitude.
        lon: Longitude.
        capacity: Number of docks; 0 for a station that is not installed.
        bikes_available: Bikes that can be rented now (classic and e-bikes).
        docks_available: Free docks a bike can be returned to now.
        is_installed: The station is physically on the street.
        is_renting: Bikes can be rented.
        is_returning: Bikes can be returned.
        last_reported: When the station last reported its state, UTC.
    """

    station_id: str
    name: str
    lat: float
    lon: float
    capacity: int = Field(ge=0)
    bikes_available: int = Field(ge=0)
    docks_available: int = Field(ge=0)
    is_installed: bool
    is_renting: bool
    is_returning: bool
    last_reported: datetime


class HourWeatherDto(_Dto):
    """Weather of one hour the risk forecast covers, as given to the models.

    Attributes:
        hour_start: Start of the UTC hour.
        minutes: How many minutes of the forecast horizon fall into this hour.
        temperature_c: Temperature at 2 m at the hour start, °C.
        precipitation_mm: Precipitation during the hour, mm.
        wind_speed_ms: Wind speed at 10 m at the hour start, m/s.
    """

    hour_start: datetime
    minutes: float
    temperature_c: float
    precipitation_mm: float
    wind_speed_ms: float


RiskLevel = Literal["low", "medium", "high"]
RiskDirection = Literal["empty", "full"]


class StationRiskDto(_Dto):
    """Predicted state of one station at the end of the horizon and its risk.

    The prediction fields are None for an inactive station (not installed, or
    not renting or not returning bikes): nothing is predicted for it.

    Attributes:
        station_id: Station id of the trip data, the GBFS ``short_name``.
        name: Station name.
        lat: Latitude.
        lon: Longitude.
        capacity: Number of docks.
        bikes_available: Bikes available now.
        docks_available: Free docks now.
        last_reported: When the station last reported its state, UTC.
        status: ``active``, or ``inactive`` when the station cannot be used now.
        known_to_model: The station is in the training data; otherwise the
            models predict for it like for an average station.
        expected_departures: Expected bikes taken during the horizon.
        expected_arrivals: Expected bikes returned during the horizon.
        expected_bikes: Bikes now + arrivals − departures, within [0, bikes + docks].
        p_empty: Probability of no bikes at the end of the horizon.
        p_full: Probability of no free docks at the end of the horizon.
        risk_level: ``low``, ``medium`` or ``high``, from the larger probability.
        risk_direction: Which of the two is larger: ``empty`` or ``full``.
    """

    station_id: str
    name: str
    lat: float
    lon: float
    capacity: int
    bikes_available: int
    docks_available: int
    last_reported: datetime
    status: Literal["active", "inactive"]
    known_to_model: bool
    expected_departures: float | None = None
    expected_arrivals: float | None = None
    expected_bikes: float | None = None
    p_empty: float | None = None
    p_full: float | None = None
    risk_level: RiskLevel | None = None
    risk_direction: RiskDirection | None = None


class RiskDto(_Dto):
    """Empty/full risk of every station of our network for the next minutes.

    Attributes:
        generated_at: When the forecast was made (the start of the horizon), UTC.
        horizon_minutes: Length of the horizon.
        run_id: Pipeline run whose models made the forecast.
        weather_latitude: Latitude of the single weather point used for all stations.
        weather_longitude: Longitude of the weather point.
        weather: Weather of each hour the horizon overlaps, the current hour first.
        stations: Every station of our network in GBFS, sorted by id.
        what_if: The weather is a hypothetical one given by the user (the same
            values for every hour), not the forecast; station state is still live.
    """

    generated_at: datetime
    horizon_minutes: int
    run_id: int
    weather_latitude: float
    weather_longitude: float
    weather: tuple[HourWeatherDto, ...]
    stations: tuple[StationRiskDto, ...]
    what_if: bool = False
