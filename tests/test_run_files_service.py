"""RunFilesService serves only the files recorded in a run, from inside the data root."""

import pandas as pd
import pytest

from bikeflow.service.dto import ProcessStepDto
from bikeflow.service.run_files_service import RunFileNotFoundError, RunFilesService
from tests.test_api_runs import completed_run, write_files


@pytest.fixture
def service(tmp_path):
    write_files(tmp_path / "data")
    (tmp_path / "secret.txt").write_text("secret")
    return RunFilesService(tmp_path / "data")


@pytest.mark.parametrize("name", [
    "../secret.txt",
    "../../../../secret.txt",
    "/etc/passwd",
    "runs/2026-10-18_15-30-00Z_run-8/steps/train/departures.joblib",  # a key, not a name
    "train/departures.joblib",
    "",
    "arrivals.joblib",  # recorded, missing on disk
])
def test_names_not_listed_or_missing_are_not_found(service, name):
    with pytest.raises(RunFileNotFoundError):
        service.open(completed_run(), name)


def test_recorded_key_outside_the_data_root_is_not_served(service):
    run = completed_run()
    steps = [
        s.model_copy(update={"dataset_key": "../secret.txt"}) if isinstance(s, ProcessStepDto) else s
        for s in run.steps
    ]
    run = run.model_copy(update={"steps": steps})

    listed = {f.name: f for f in service.list_files(run)}

    assert listed["secret.txt"].available is False
    with pytest.raises(RunFileNotFoundError):
        service.open(run, "secret.txt")


def test_csv_is_converted_in_batches(service, monkeypatch, tmp_path):
    monkeypatch.setattr("bikeflow.service.run_files_service._CSV_BATCH_ROWS", 1)

    content = service.open(completed_run(), "dataset.csv")

    chunks = list(content.chunks)
    assert content.path is None and len(chunks) == 2  # one row each, header only in the first
    assert b"".join(chunks).decode().splitlines()[0] == "station_id,timestamp,departures"


def test_empty_dataset_still_has_a_header(tmp_path):
    key = "runs/x/steps/process/dataset.parquet"
    (tmp_path / key).parent.mkdir(parents=True)
    pd.DataFrame({"station_id": pd.Series([], dtype=str), "departures": pd.Series([], dtype=int)}).to_parquet(
        tmp_path / key, index=False,
    )
    run = completed_run()
    steps = [s.model_copy(update={"dataset_key": key}) if isinstance(s, ProcessStepDto) else s for s in run.steps]

    content = RunFilesService(tmp_path).open(run.model_copy(update={"steps": steps}), "dataset.csv")

    assert b"".join(content.chunks).decode().strip() == "station_id,departures"
