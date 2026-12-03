"""ANALYZE_FEATURES handler of the orchestrator: reads the PROCESS dataset, stores the result."""

import pytest

from bikeflow.service.dto import AnalyzeFeaturesStepDto
from bikeflow.steps.analyze_features import AnalyzeFeaturesService
from bikeflow.steps.process import ProcessService
from bikeflow.storage.models import RunStatus, StepStatus, StepType
from tests.test_pipeline_analyze_raw import run_pipeline
from tests.test_pipeline_process import FakeWeather


@pytest.fixture
def finished(tmp_path):
    _, run, runs = run_pipeline(tmp_path, ProcessService(), FakeWeather(), AnalyzeFeaturesService())
    return run, runs


def step_of(run, step_type):
    return next(s for s in run.steps if s.step_type == step_type)


def test_analyzes_the_dataset_of_process(finished):
    run, _ = finished
    process = step_of(run, StepType.PROCESS)
    step = step_of(run, StepType.ANALYZE_FEATURES)

    assert process.status == StepStatus.COMPLETED
    assert step.status == StepStatus.COMPLETED
    assert step.dataset_rows == process.rows
    assert step.feature_columns == process.feature_columns
    assert step.target_columns == process.target_columns


def test_every_feature_and_target_has_a_distribution(finished):
    step = step_of(finished[0], StepType.ANALYZE_FEATURES)

    assert tuple(d.column for d in step.feature_distributions) == step.feature_columns
    assert tuple(d.column for d in step.target_distributions) == step.target_columns
    assert all(d.count == step.dataset_rows for d in (*step.feature_distributions, *step.target_distributions))
    assert step.correlations


def test_summary_survives_the_json_round_trip_of_step_data(finished):
    _, runs = finished
    saved = step_of(runs.saved, StepType.ANALYZE_FEATURES)

    assert AnalyzeFeaturesStepDto.model_validate_json(saved.model_dump_json()) == saved


def test_run_then_fails_on_train_which_is_not_wired(finished):
    run, _ = finished
    train = step_of(run, StepType.TRAIN)

    assert run.status == RunStatus.FAILED
    assert train.status == StepStatus.FAILED
    assert "not wired" in train.error_message
