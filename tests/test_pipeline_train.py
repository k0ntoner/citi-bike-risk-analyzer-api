"""TRAIN handler of the orchestrator: reads the PROCESS dataset, stores the models and metrics."""

from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd
import pytest

from bikeflow import config
from bikeflow.contracts.train import BoostingParams
from bikeflow.service.dto import TrainStepDto
from bikeflow.steps.analyze_features import AnalyzeFeaturesService
from bikeflow.steps.process import ProcessService
from bikeflow.steps.train import TrainService
from bikeflow.storage.models import RunStatus, StepStatus, StepType
from tests.test_pipeline_analyze_raw import run_pipeline
from tests.test_pipeline_ingest import RUN_FOLDER
from tests.test_pipeline_process import FakeWeather

# The fake dataset is exactly 4 weeks (2026-09-01 04:00 .. 2026-09-29 03:00 UTC),
# so the default 4 validation weeks would leave no training hour.
VALIDATION_WEEKS = 1


@pytest.fixture
def finished(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAIN_VALIDATION_WEEKS", VALIDATION_WEEKS)
    _, run, runs = run_pipeline(
        tmp_path, ProcessService(), FakeWeather(), AnalyzeFeaturesService(),
        TrainService(BoostingParams(max_iter=5)),
    )
    return tmp_path, run, runs


def step_of(run, step_type):
    return next(s for s in run.steps if s.step_type == step_type)


def test_run_completes_with_every_step(finished):
    _, run, _ = finished

    assert run.status == RunStatus.COMPLETED
    assert all(s.status == StepStatus.COMPLETED for s in run.steps)


def test_models_are_stored_and_predict_dataset_rows(finished):
    data_root, run, _ = finished
    process = step_of(run, StepType.PROCESS)
    step = step_of(run, StepType.TRAIN)
    dataset = pd.read_parquet(data_root / process.dataset_key)

    assert step.model_keys == {
        "departures": f"{RUN_FOLDER}/steps/train/departures.joblib",
        "arrivals": f"{RUN_FOLDER}/steps/train/arrivals.joblib",
    }
    for key in step.model_keys.values():
        predictions = joblib.load(data_root / key).predict(dataset[list(step.feature_columns)].head(20))
        assert len(predictions) == 20
        assert (predictions >= 0).all()


def test_validation_is_the_last_weeks_of_the_dataset(finished):
    _, run, _ = finished
    process = step_of(run, StepType.PROCESS)
    step = step_of(run, StepType.TRAIN)

    # The last hour 09-29 03:00 ends at 04:00; one week earlier is 09-22 04:00.
    assert step.split.validation_start == datetime(2026, 9, 22, 4, tzinfo=timezone.utc)
    assert step.split.validation_start == process.period_end + timedelta(hours=1) - timedelta(weeks=VALIDATION_WEEKS)
    assert step.split.validation_end == process.period_end
    assert step.split.train_end == step.split.validation_start - timedelta(hours=1)
    assert step.split.train_rows + step.split.validation_rows == process.rows
    assert step.validation_weeks == VALIDATION_WEEKS


def test_summary_describes_the_evaluation(finished):
    _, run, _ = finished
    process = step_of(run, StepType.PROCESS)
    step = step_of(run, StepType.TRAIN)

    assert set(step.metrics) == {"departures", "arrivals"}
    assert set(step.metrics["departures"]) == {"model_mae", "model_rmse", "baseline_mae", "baseline_rmse", "train_mae"}
    assert set(step.net_flow_mae) == {"model", "baseline"}
    assert (step.feature_columns, step.target_columns) == (process.feature_columns, process.target_columns)
    assert set(step.params["estimators"]) == {"departures", "arrivals"}
    assert step.model_type and step.baseline


def test_summary_survives_the_json_round_trip_of_step_data(finished):
    _, _, runs = finished
    saved = step_of(runs.saved, StepType.TRAIN)

    restored = TrainStepDto.model_validate_json(saved.model_dump_json())
    assert restored == saved
    assert restored.split.validation_start.tzinfo is not None  # times come back as aware UTC


def test_train_fails_when_validation_leaves_no_training_hour(tmp_path, monkeypatch):
    # The fake dataset is 4 weeks long: the default validation period covers all of it.
    monkeypatch.setattr(config, "TRAIN_VALIDATION_WEEKS", 4)
    _, run, _ = run_pipeline(
        tmp_path, ProcessService(), FakeWeather(), AnalyzeFeaturesService(),
        TrainService(BoostingParams(max_iter=5)),
    )

    assert run.status == RunStatus.FAILED
    assert "validation_start" in step_of(run, StepType.TRAIN).error_message
