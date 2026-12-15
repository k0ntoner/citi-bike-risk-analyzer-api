"""Run endpoints with the services replaced by fakes (like @MockBean in Spring)."""

import io
from datetime import date, datetime, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bikeflow.api.app import create_app
from bikeflow.api.runs import get_pipeline, get_run_files_service, get_run_service
from bikeflow.service.bikeflow_pipeline_service import RunAlreadyActiveError
from bikeflow.service.dto import (
    AnalyzeRawStepDto,
    IngestedFileDto,
    IngestStepDto,
    PipelineRunDto,
    ProcessStepDto,
    RunPageDto,
    RunSummaryDto,
    StationActivityDto,
    StepSummaryDto,
    TrainStepDto,
)
from bikeflow.service.mapper import _STEP_DTO_BY_TYPE
from bikeflow.service.run_files_service import RunFilesService
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger

CREATED_AT = datetime(2026, 10, 18, 15, 30, tzinfo=timezone.utc)
FOLDER = "runs/2026-10-18_15-30-00Z_run-8/steps"


def make_run(run_id: int, trigger=Trigger.MANUAL) -> PipelineRunDto:
    return PipelineRunDto(
        id=run_id, trigger=trigger, window_months=12,
        created_at=datetime(2026, 10, 18, 15, 30, tzinfo=timezone.utc),
        steps=[_STEP_DTO_BY_TYPE[t]() for t in StepType],
    )


class FakePipeline:
    def __init__(self):
        self.executed = []
        self.active = False

    def start_run(self, trigger):
        if self.active:
            raise RunAlreadyActiveError(5)
        return make_run(7, trigger)

    def execute(self, run):
        self.executed.append(run.id)

    def station_activity(self, run):
        return self.stations


def completed_run() -> PipelineRunDto:
    """Run 8 with a file key recorded in every step that stores files."""
    def ingest_file(name, scanned=None):
        return IngestedFileDto(
            key=f"{FOLDER}/ingest/{name}", month=date(2026, 9, 1), source_url="https://example.test/" + name,
            etag="e", size=3, downloaded_at=CREATED_AT, scanned_trips=scanned, kept_trips=scanned,
        )

    steps = [
        IngestStepDto(status=StepStatus.COMPLETED, files=(
            ingest_file("JC-202609-citibike-tripdata.csv.zip"), ingest_file("202609-citibike-tripdata-inflow.csv", 10),
        )),
        AnalyzeRawStepDto(status=StepStatus.COMPLETED, stations_key=f"{FOLDER}/analyze_raw/stations.csv"),
        ProcessStepDto(status=StepStatus.COMPLETED, dataset_key=f"{FOLDER}/process/dataset.parquet"),
        _STEP_DTO_BY_TYPE[StepType.ANALYZE_FEATURES](status=StepStatus.COMPLETED),
        TrainStepDto(status=StepStatus.COMPLETED, model_keys={
            "departures": f"{FOLDER}/train/departures.joblib",
            "arrivals": f"{FOLDER}/train/arrivals.joblib",  # not written: missing on disk
        }),
    ]
    return PipelineRunDto(
        id=8, status=RunStatus.COMPLETED, trigger=Trigger.SCHEDULER, window_months=12,
        created_at=CREATED_AT, steps=steps,
    )


DATASET = pd.DataFrame({
    "station_id": ["JC072", "HB101"],
    "timestamp": pd.to_datetime(["2026-09-01 04:00", "2026-09-01 05:00"], utc=True),
    "departures": [3, 0],
})


def write_files(root):
    """Write every file of ``completed_run`` except the arrivals model."""
    def write(key, content):
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    write(f"{FOLDER}/ingest/JC-202609-citibike-tripdata.csv.zip", b"zip")
    write(f"{FOLDER}/ingest/202609-citibike-tripdata-inflow.csv", b"a,b\n")
    write(f"{FOLDER}/analyze_raw/stations.csv", b"station_id\nJC072\n")
    buffer = io.BytesIO()
    DATASET.to_parquet(buffer, index=False)
    write(f"{FOLDER}/process/dataset.parquet", buffer.getvalue())
    write(f"{FOLDER}/train/departures.joblib", b"model")


class FakeRunService:
    def __init__(self):
        self.latest = None
        self.page_calls = []

    def find_by_id(self, run_id):
        if run_id == 8:
            return completed_run()
        return make_run(run_id) if run_id == 7 else None

    def find_latest_completed(self):
        return self.latest

    def find_page(self, page, size, status, trigger):
        self.page_calls.append((page, size, status, trigger))
        item = RunSummaryDto(
            id=7, status=RunStatus.FAILED, trigger=Trigger.MANUAL, window_months=12, created_at=CREATED_AT,
            started_at=CREATED_AT, completed_at=datetime(2026, 10, 18, 15, 30, 35, tzinfo=timezone.utc),
            duration_seconds=35.0, failed_step=StepType.PROCESS, error_message="boom",
            steps=tuple(StepSummaryDto(step_type=t, status=StepStatus.COMPLETED) for t in StepType),
        )
        return RunPageDto(items=(item,), total=41, page=page, size=size)


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture
def run_service():
    return FakeRunService()


@pytest.fixture
def client(pipeline, run_service, tmp_path):
    write_files(tmp_path)
    app = create_app(migrate=False, scheduler_enabled=False)
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_run_service] = lambda: run_service
    app.dependency_overrides[get_run_files_service] = lambda: RunFilesService(tmp_path)
    with TestClient(app) as client:
        yield client


def test_start_run_returns_created_run_and_executes_it_in_background(client, pipeline):
    response = client.post("/runs")

    assert response.status_code == 202
    assert response.headers["Location"] == "/runs/7"
    body = response.json()
    assert (body["id"], body["trigger"], body["status"]) == (7, "MANUAL", RunStatus.CREATED)
    assert pipeline.executed == [7]  # TestClient runs background tasks before returning


def test_get_run_returns_full_run_with_steps_in_order(client):
    response = client.get("/runs/7")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 7
    assert [s["step_type"] for s in body["steps"]] == [t.value for t in StepType]
    assert body["steps"][0]["files"] == []  # step-specific fields are included


def test_get_missing_run_is_404(client):
    response = client.get("/runs/999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Pipeline run 999 not found"}


def test_get_station_activity(client, pipeline):
    pipeline.stations = [StationActivityDto(
        station_id="JC115", station_name="Hamilton Park", departures=40, arrivals=38, in_network=True,
    )]
    response = client.get("/runs/7/analyze-raw/stations")

    assert response.status_code == 200
    assert response.json() == [{
        "station_id": "JC115", "station_name": "Hamilton Park", "departures": 40, "arrivals": 38, "in_network": True,
    }]


def test_station_activity_before_analyze_raw_is_404(client, pipeline):
    pipeline.stations = None
    assert client.get("/runs/7/analyze-raw/stations").status_code == 404
    assert client.get("/runs/999/analyze-raw/stations").status_code == 404


def test_start_run_while_another_is_active_is_409(client, pipeline):
    pipeline.active = True

    response = client.post("/runs")

    assert response.status_code == 409
    assert response.json() == {"detail": "Pipeline run 5 is still active; wait until it finishes"}
    assert pipeline.executed == []


def test_list_runs_returns_a_page_of_summaries(client, run_service):
    response = client.get("/runs")

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["page"], body["size"]) == (41, 1, 20)
    assert run_service.page_calls == [(1, 20, None, None)]  # defaults
    item = body["items"][0]
    assert (item["failed_step"], item["error_message"], item["duration_seconds"]) == ("PROCESS", "boom", 35.0)
    assert set(item["steps"][0]) == {"step_type", "status", "started_at", "completed_at", "duration_seconds"}


def test_list_runs_passes_page_and_filters(client, run_service):
    response = client.get("/runs?page=3&size=100&status=FAILED&trigger=SCHEDULER")

    assert response.status_code == 200
    assert run_service.page_calls == [(3, 100, RunStatus.FAILED, Trigger.SCHEDULER)]


@pytest.mark.parametrize("query", ["page=0", "size=0", "size=101", "page=x", "status=DONE", "trigger=CRON"])
def test_list_runs_rejects_invalid_params(client, query):
    assert client.get(f"/runs?{query}").status_code == 422


def test_latest_run_is_404_without_completed_runs(client):
    assert client.get("/runs/latest").status_code == 404
    assert client.get("/runs/latest/files").status_code == 404


def test_latest_run_returns_full_run(client, run_service):
    run_service.latest = completed_run()

    response = client.get("/runs/latest")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 8 and body["status"] == "COMPLETED"
    assert body["steps"][2]["dataset_key"].endswith("dataset.parquet")  # results are included


def test_list_files_of_a_run(client):
    response = client.get("/runs/8/files")

    assert response.status_code == 200
    files = {f["name"]: f for f in response.json()}
    assert list(files) == [
        "JC-202609-citibike-tripdata.csv.zip", "202609-citibike-tripdata-inflow.csv", "stations.csv",
        "dataset.parquet", "dataset.csv", "departures.joblib", "arrivals.joblib",
    ]
    stations = files["stations.csv"]
    assert (stations["step_type"], stations["size"], stations["available"]) == ("ANALYZE_RAW", 17, True)
    assert stations["url"] == "/runs/8/files/stations.csv"
    assert files["dataset.csv"]["converted_from"] == "dataset.parquet" and files["dataset.csv"]["size"] is None
    assert "New York" in files["202609-citibike-tripdata-inflow.csv"]["description"]
    assert (files["arrivals.joblib"]["available"], files["arrivals.joblib"]["size"]) == (False, None)


def test_list_files_of_a_run_without_results(client):
    assert client.get("/runs/7/files").json() == []
    assert client.get("/runs/999/files").status_code == 404


@pytest.mark.parametrize("name, media_type, content", [
    ("JC-202609-citibike-tripdata.csv.zip", "application/zip", b"zip"),
    ("202609-citibike-tripdata-inflow.csv", "text/csv; charset=utf-8", b"a,b\n"),
    ("stations.csv", "text/csv; charset=utf-8", b"station_id\nJC072\n"),
    ("departures.joblib", "application/octet-stream", b"model"),
])
def test_download_stored_file(client, name, media_type, content):
    response = client.get(f"/runs/8/files/{name}")

    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    assert response.headers["content-disposition"] == f'attachment; filename="{name}"'
    assert response.content == content


def test_download_parquet_dataset(client):
    response = client.get("/runs/8/files/dataset.parquet")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.apache.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(response.content)), DATASET)


def test_download_dataset_as_csv(client):
    response = client.get("/runs/8/files/dataset.csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == 'attachment; filename="dataset.csv"'
    assert response.text.splitlines() == [
        "station_id,timestamp,departures",
        "JC072,2026-09-01 04:00:00+00:00,3",
        "HB101,2026-09-01 05:00:00+00:00,0",
    ]


def test_download_from_latest_run(client, run_service):
    run_service.latest = completed_run()

    files = client.get("/runs/latest/files").json()

    assert files[0]["url"] == "/runs/8/files/JC-202609-citibike-tripdata.csv.zip"  # URLs name the run itself
    assert client.get("/runs/latest/files/departures.joblib").content == b"model"
    assert client.get("/runs/latest/files/..%2Fsecret").status_code == 404


@pytest.mark.parametrize("path", [
    "/runs/8/files/arrivals.joblib",  # recorded but missing on disk
    "/runs/8/files/unknown.csv",  # not recorded in the run
    "/runs/8/files/..%2F..%2Fprocess%2Fdataset.parquet",
    "/runs/8/files/..%2F..%2F..%2F..%2F..%2Fetc%2Fpasswd",
    "/runs/8/files/%2Fetc%2Fpasswd",
    "/runs/8/files/steps%2Ftrain%2Fdepartures.joblib",
    "/runs/7/files/dataset.parquet",  # a file of another run
    "/runs/999/files/stations.csv",
])
def test_download_of_files_not_listed_is_404(client, path):
    assert client.get(path).status_code == 404
