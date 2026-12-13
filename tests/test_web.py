"""Web UI pages with the services replaced by fakes (like @MockBean in Spring).

The completed run is a real one: the whole pipeline runs on the small fake
trip files of the pipeline tests, so every step DTO has realistic content.
"""

import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bikeflow import config
from bikeflow.api.app import create_app
from bikeflow.api.runs import get_run_files_service, get_run_service
from bikeflow.api.schedule import get_scheduler
from bikeflow.contracts.train import BoostingParams
from bikeflow.service.dto import (
    AnalyzeRawStepDto,
    IngestStepDto,
    PipelineRunDto,
    RunPageDto,
    RunSummaryDto,
    ScheduleDto,
    StepSummaryDto,
)
from bikeflow.service.mapper import _STEP_DTO_BY_TYPE
from bikeflow.service.run_files_service import RunFilesService
from bikeflow.steps.analyze_features import AnalyzeFeaturesService
from bikeflow.steps.process import ProcessService
from bikeflow.steps.train import TrainService
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger
from bikeflow.web import view_models
from bikeflow.web.formatting import duration, file_size, local_datetime, number
from tests.test_pipeline_analyze_raw import run_pipeline
from tests.test_pipeline_process import FakeWeather

CREATED_AT = datetime(2026, 10, 18, 15, 30, tzinfo=timezone.utc)
STATIC_DIR = Path(__file__).parents[1] / "bikeflow" / "web" / "static"


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """A run that went through all five steps, and the data root holding its files."""
    data_root = tmp_path_factory.mktemp("data")
    original = config.TRAIN_VALIDATION_WEEKS
    config.TRAIN_VALIDATION_WEEKS = 1  # the fake dataset is only 4 weeks long
    try:
        _, run, _ = run_pipeline(
            data_root, ProcessService(), FakeWeather(), AnalyzeFeaturesService(),
            TrainService(BoostingParams(max_iter=5)),
        )
    finally:
        config.TRAIN_VALIDATION_WEEKS = original
    assert run.status == RunStatus.COMPLETED
    return run, data_root


def failed_run() -> PipelineRunDto:
    """Run 9: INGEST and ANALYZE_RAW completed, PROCESS failed, the rest skipped."""
    started = datetime(2026, 10, 18, 15, 31, tzinfo=timezone.utc)
    steps = [
        IngestStepDto(status=StepStatus.COMPLETED, started_at=started, completed_at=started),
        AnalyzeRawStepDto(status=StepStatus.COMPLETED, started_at=started, completed_at=started),  # no results: old run
        _STEP_DTO_BY_TYPE[StepType.PROCESS](
            status=StepStatus.FAILED, started_at=started, completed_at=started,
            error_message="weather source <timeout>",
        ),
        _STEP_DTO_BY_TYPE[StepType.ANALYZE_FEATURES](status=StepStatus.SKIPPED),
        _STEP_DTO_BY_TYPE[StepType.TRAIN](status=StepStatus.SKIPPED),
    ]
    return PipelineRunDto(
        id=9, status=RunStatus.FAILED, trigger=Trigger.SCHEDULER, window_months=12,
        created_at=CREATED_AT, started_at=started, completed_at=started, steps=steps,
    )


def running_run() -> PipelineRunDto:
    """Run 10: INGEST running, the rest pending."""
    steps = [_STEP_DTO_BY_TYPE[t]() for t in StepType]
    steps[0] = IngestStepDto(status=StepStatus.RUNNING, started_at=CREATED_AT)
    return PipelineRunDto(
        id=10, status=RunStatus.RUNNING, trigger=Trigger.MANUAL, window_months=12,
        created_at=CREATED_AT, started_at=CREATED_AT, steps=steps,
    )


def summary(run_id: int, run_status: RunStatus) -> RunSummaryDto:
    failed = run_status == RunStatus.FAILED
    return RunSummaryDto(
        id=run_id, status=run_status, trigger=Trigger.MANUAL, window_months=12, created_at=CREATED_AT,
        started_at=CREATED_AT, duration_seconds=94.2 if run_status == RunStatus.COMPLETED else None,
        failed_step=StepType.PROCESS if failed else None, error_message="boom " * 40 if failed else None,
        steps=tuple(
            StepSummaryDto(step_type=t, status=StepStatus.COMPLETED, duration_seconds=12.5) for t in StepType
        ),
    )


class FakeRunService:
    def __init__(self, completed: PipelineRunDto):
        self.runs = {completed.id: completed, 9: failed_run(), 10: running_run()}
        self.page_items = (summary(42, RunStatus.COMPLETED), summary(9, RunStatus.FAILED))
        self.total = 2
        self.page_calls = []

    def find_by_id(self, run_id):
        return self.runs.get(run_id)

    def find_page(self, page, size, status, trigger):
        self.page_calls.append((page, size, status, trigger))
        return RunPageDto(items=self.page_items, total=self.total, page=page, size=size)


class FakeScheduler:
    def info(self):
        return ScheduleDto(
            enabled=True, cron="0 3 5 * *", timezone="America/New_York",
            next_run_time=datetime(2027, 1, 5, 8, tzinfo=timezone.utc),
        )


@pytest.fixture
def run_service(finished_run):
    return FakeRunService(finished_run[0])


@pytest.fixture
def client(run_service, finished_run):
    app = create_app(migrate=False, scheduler_enabled=False)
    app.dependency_overrides[get_run_service] = lambda: run_service
    app.dependency_overrides[get_run_files_service] = lambda: RunFilesService(finished_run[1])
    app.dependency_overrides[get_scheduler] = lambda: FakeScheduler()
    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------- map


def test_map_page_has_map_controls_and_pinned_libraries(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert 'id="map"' in html and 'id="horizon"' in html and 'id="refresh"' in html
    assert all(f'<option value="{m}">' in html for m in (15, 30, 60, 120))
    assert "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" in html
    assert "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" in html
    assert 'integrity="sha384-' in html
    assert "/static/map.js" in html
    assert 'href="/docs"' in html and 'href="/ui/runs"' in html


def test_map_page_has_risk_filter_buttons(client):
    html = client.get("/").text

    assert 'role="group" aria-label="Show stations by risk"' in html
    assert '<button type="button" class="filter-btn" data-filter="all" aria-pressed="true">All</button>' in html
    for level in ("high", "medium", "low", "inactive"):
        assert f'data-filter="{level}" aria-pressed="false"' in html
        assert f'data-count="{level}"' in html
    assert 'id="filter-status"' in html


def test_map_page_has_no_what_if_when_disabled(run_service, finished_run):
    app = create_app(migrate=False, scheduler_enabled=False, what_if_enabled=False)
    with TestClient(app) as client:
        html = client.get("/").text

    assert 'data-what-if-enabled="false"' in html
    assert 'id="what-if' not in html and "What if" not in html


def test_map_page_has_what_if_panel_when_enabled(run_service, finished_run):
    app = create_app(migrate=False, scheduler_enabled=False, what_if_enabled=True)
    with TestClient(app) as client:
        html = client.get("/").text

    assert 'data-what-if-enabled="true"' in html
    assert 'id="what-if-toggle"' in html and 'aria-controls="what-if"' in html
    assert 'id="what-if-banner"' in html and "What-if weather — not the forecast" in html
    assert 'id="what-if-reset"' in html
    for param, bounds in (
        ("temperature_c", 'min="-15" max="35" step="1"'),
        ("precipitation_mm", 'min="0" max="10" step="0.5"'),
        ("wind_speed_ms", 'min="0" max="15" step="0.5"'),
    ):
        assert f'data-param="{param}"' in html and bounds in html


def test_ui_routes_are_not_in_the_api_schema(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert "/" not in paths and not any(p.startswith("/ui") for p in paths)
    assert "/runs" in paths and "/risk" in paths


# ---------------------------------------------------------------- run history


def test_runs_page_lists_runs_with_schedule(client, run_service):
    response = client.get("/ui/runs")

    assert response.status_code == 200
    html = response.text
    assert 'href="/ui/runs/42"' in html and 'href="/ui/runs/9"' in html
    assert 'class="run-row" data-href="/ui/runs/42"' in html  # the whole row opens the run
    assert "status-completed" in html and "status-failed" in html
    assert "1 min 34 s" in html  # duration of run 42
    assert 'title="boom boom' in html  # full error in the tooltip
    assert "0 3 5 * *" in html and "2027-01-05 03:00 EST" in html
    assert 'id="start-run"' in html and "/static/runs.js" in html
    assert "Page 1 of 1" in html
    assert 'http-equiv="refresh"' not in html  # nothing active
    assert run_service.page_calls == [(1, 20, None, None)]


def test_runs_page_passes_pagination_and_filters(client, run_service):
    run_service.total = 45

    html = client.get("/ui/runs", params={"page": 2, "size": 10, "status": "FAILED", "trigger": "SCHEDULER"}).text

    assert run_service.page_calls == [(2, 10, RunStatus.FAILED, Trigger.SCHEDULER)]
    assert "Page 2 of 5" in html
    assert 'href="/ui/runs?page=1&amp;size=10&amp;status=FAILED&amp;trigger=SCHEDULER"' in html
    assert 'href="/ui/runs?page=3&amp;size=10&amp;status=FAILED&amp;trigger=SCHEDULER"' in html
    assert '<option value="FAILED" selected>' in html
    assert '<option value="SCHEDULER" selected>' in html
    assert '<option value="10" selected>' in html


def test_runs_page_reads_bad_or_empty_params_as_defaults(client, run_service):
    response = client.get("/ui/runs?page=abc&size=&status=&trigger=NOPE")

    assert response.status_code == 200
    assert run_service.page_calls == [(1, 20, None, None)]


def test_runs_page_refreshes_while_a_run_is_active(client, run_service):
    run_service.page_items = (summary(10, RunStatus.RUNNING),)

    html = client.get("/ui/runs").text

    assert '<meta http-equiv="refresh" content="5">' in html
    assert "refreshes every 5 s" in html


def test_runs_page_without_runs(client, run_service):
    run_service.page_items, run_service.total = (), 0

    html = client.get("/ui/runs").text

    assert "No runs yet" in html


# ---------------------------------------------------------------- run details


def test_completed_run_shows_every_step_section(client, finished_run):
    run, _ = finished_run

    response = client.get(f"/ui/runs/{run.id}")

    assert response.status_code == 200
    html = response.text
    for section in ("step-ingest", "step-analyze_raw", "step-process", "step-analyze_features", "step-train"):
        assert f'id="{section}"' in html
    assert 'http-equiv="refresh"' not in html
    # Files with download links.
    assert f'href="/runs/{run.id}/files/departures.joblib"' in html
    assert f'href="/runs/{run.id}/files/dataset.csv"' in html
    # Station table is loaded by JS from the API.
    assert f'data-url="/runs/{run.id}/analyze-raw/stations"' in html
    # Charts: Chart.js pinned, data embedded.
    assert "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js" in html
    for key in ("raw_by_hour", "feat_hour", "feat_weekday", "feat_station", "feat_targets"):
        assert f'data-chart="{key}"' in html
    # TRAIN metrics and explanation.
    assert "did not see the validation period" in html
    assert "HistGradientBoostingRegressor" in html
    assert "Net flow" in html
    # Correlation note.
    assert "weak correlation does not mean no effect" in html.lower()


def test_completed_run_chart_data_is_valid_json(client, finished_run):
    import json

    html = client.get(f"/ui/runs/{finished_run[0].id}").text
    data = json.loads(re.search(r'<script type="application/json" id="chart-data">(.*?)</script>', html, re.S).group(1))

    assert data["feat_hour"]["labels"] == [str(h) for h in range(24)]
    assert data["feat_weekday"]["labels"] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert data["feat_weekend"]["labels"] == ["Weekday", "Weekend"]
    assert data["feat_targets"]["labels"][-1] == "10+"


def test_failed_run_shows_error_and_only_completed_steps(client):
    response = client.get("/ui/runs/9")

    assert response.status_code == 200
    html = response.text
    assert "weather source &lt;timeout&gt;" in html  # escaped
    assert 'id="step-ingest"' in html and 'id="step-analyze_raw"' in html
    assert 'id="step-process"' not in html and 'id="step-train"' not in html
    assert "status-skipped" in html
    assert "chart.js" not in html  # no charts to draw


def test_running_run_refreshes(client):
    html = client.get("/ui/runs/10").text

    assert '<meta http-equiv="refresh" content="5">' in html
    assert "Running for" in html
    assert "No files yet" in html


@pytest.mark.parametrize("run_id", ["999", "abc"])
def test_unknown_run_is_a_404_page(client, run_id):
    response = client.get(f"/ui/runs/{run_id}")

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "does not exist" in response.text


# ---------------------------------------------------------------- static files


@pytest.mark.parametrize("name, media", [
    ("app.css", "text/css"),
    ("map.js", "javascript"),
    ("runs.js", "javascript"),
    ("run_detail.js", "javascript"),
    ("format.js", "javascript"),
])
def test_static_files_are_served(client, name, media):
    response = client.get(f"/static/{name}")

    assert response.status_code == 200
    assert media in response.headers["content-type"]


def test_cdn_urls_are_pinned(client, finished_run):
    pages = client.get("/").text + client.get(f"/ui/runs/{finished_run[0].id}").text
    urls = re.findall(r'(?:src|href)="(https://(?:unpkg\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)/[^"]+)"', pages)

    assert urls
    assert all(re.search(r"@\d+\.\d+\.\d+/", url) for url in urls)


def test_map_script_uses_osm_tiles_with_attribution():
    script = (STATIC_DIR / "map.js").read_text()

    assert "tile.openstreetmap.org" in script
    assert "openstreetmap.org/copyright" in script


# ---------------------------------------------------------------- formatting and view models


def test_formatting():
    assert duration(94.2) == "1 min 34 s"
    assert duration(0.42) == "0.4 s"
    assert duration(3725) == "1 h 2 min"
    assert number(1234567) == "1,234,567"
    assert file_size(2_500_000) == "2.4 MB"
    assert local_datetime(datetime(2026, 7, 1, 16, 5, tzinfo=timezone.utc)) == "2026-07-01 12:05 EDT"
    assert local_datetime(None) == "—"


def test_feature_charts_sort_categories_by_value(finished_run):
    features = next(s for s in finished_run[0].steps if s.step_type == StepType.ANALYZE_FEATURES)
    # Categories arrive ordered by row count; shuffle them to make sure the order is not just kept.
    distributions = tuple(
        d if d.kind != "categorical" else type(d)(**{**d.__dict__, "category_target_means": tuple(reversed(d.category_target_means))})
        for d in features.feature_distributions
    )
    charts = view_models.feature_charts(features.model_copy(update={"feature_distributions": distributions}))

    assert charts["feat_hour"]["labels"] == [str(h) for h in range(24)]
    assert charts["feat_holiday"]["labels"] == ["Regular day", "Holiday"]
    station_departures = charts["feat_station"]["datasets"][0]["data"]
    assert station_departures == sorted(station_departures, reverse=True)
    assert re.fullmatch(r"-?\d+\.\d – -?\d+\.\d", charts["feat_hist_temperature_c"]["labels"][0])
