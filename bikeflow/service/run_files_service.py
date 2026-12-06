"""Files a pipeline run produced: listing and download."""

import dataclasses
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq

from bikeflow.service.dto import (
    AnalyzeRawStepDto,
    IngestStepDto,
    PipelineRunDto,
    ProcessStepDto,
    RunFileDto,
    TrainStepDto,
)
from bikeflow.storage.models import StepType

_MEDIA_TYPES = {
    ".zip": "application/zip",
    ".csv": "text/csv",
    ".parquet": "application/vnd.apache.parquet",
}
_DEFAULT_MEDIA_TYPE = "application/octet-stream"
# Rows converted at a time when the dataset is served as CSV.
_CSV_BATCH_ROWS = 100_000


class RunFileNotFoundError(LookupError):
    """Raised when a run has no file with the given name, or the file is missing on disk."""

    def __init__(self, run_id: int, name: str) -> None:
        super().__init__(f"Pipeline run {run_id} has no file {name!r}")
        self.run_id = run_id
        self.name = name


@dataclasses.dataclass(frozen=True)
class RunFileContent:
    """What to send for one file download: a stored file or a stream.

    Attributes:
        file: The listed file.
        path: The file on disk, for a file served as stored; None for a converted one.
        chunks: The converted content, for a file converted on download; None otherwise.
    """

    file: RunFileDto
    path: Path | None = None
    chunks: Iterator[bytes] | None = None


@dataclasses.dataclass(frozen=True)
class _Artifact:
    """A listed file together with the key of the stored file behind it."""

    file: RunFileDto
    key: str


class RunFilesService:
    """Lists and opens the files of a run: trip files, station table, dataset, models.

    Files are found only through the keys recorded in the run's steps, never
    through a path taken from a request, so a download cannot reach any other
    file (``../`` and absolute paths are just unknown names). Files whose key is
    recorded but that are missing on disk are listed with ``available=False``.

    The Parquet dataset is also offered as CSV (``dataset.csv``), converted on
    download in batches, so the whole CSV (~70 MB) is never held in memory.

    Args:
        data_root: Folder the step keys are relative to.
    """

    def __init__(self, data_root: str | Path) -> None:
        self._data_root = Path(data_root)

    def list_files(self, run: PipelineRunDto) -> list[RunFileDto]:
        """Files of the run in pipeline order; empty for steps that have not completed."""
        return [artifact.file for artifact in self._artifacts(run)]

    def open(self, run: PipelineRunDto, name: str) -> RunFileContent:
        """The content of the file ``name`` of the run, for download.

        Raises:
            RunFileNotFoundError: The run has no such file, or it is missing on disk.
        """
        artifact = next((a for a in self._artifacts(run) if a.file.name == name), None)
        if artifact is None or not artifact.file.available:
            raise RunFileNotFoundError(run.id, name)
        path = self._path(artifact.key)
        if artifact.file.converted_from is not None:
            return RunFileContent(artifact.file, chunks=self._parquet_to_csv(path))
        return RunFileContent(artifact.file, path=path)

    def _artifacts(self, run: PipelineRunDto) -> list[_Artifact]:
        """Every file recorded in the run's steps; the first one wins if two names collide."""
        artifacts: list[_Artifact] = []
        for step in sorted(run.steps, key=lambda s: s.order):
            if isinstance(step, IngestStepDto):
                for file in step.files:
                    origin = "trips from New York into our network" if file.scanned_trips is not None else "trips"
                    artifacts.append(self._artifact(
                        file.key, StepType.INGEST, f"Raw {origin} of {file.month:%Y-%m}",
                    ))
            elif isinstance(step, AnalyzeRawStepDto) and step.stations_key:
                artifacts.append(self._artifact(
                    step.stations_key, StepType.ANALYZE_RAW, "Departures and arrivals of every station in the raw trips",
                ))
            elif isinstance(step, ProcessStepDto) and step.dataset_key:
                dataset = self._artifact(
                    step.dataset_key, StepType.PROCESS, "Training dataset: station × hour with features and targets",
                )
                artifacts.append(dataset)
                csv_name = PurePosixPath(dataset.file.name).with_suffix(".csv").name
                artifacts.append(_Artifact(RunFileDto(
                    name=csv_name,
                    step_type=StepType.PROCESS,
                    description="Training dataset converted to CSV on download",
                    media_type=_MEDIA_TYPES[".csv"],
                    available=dataset.file.available,
                    converted_from=dataset.file.name,
                ), dataset.key))
            elif isinstance(step, TrainStepDto) and step.model_keys:
                for target, key in step.model_keys.items():
                    artifacts.append(self._artifact(key, StepType.TRAIN, f"Model predicting {target} (joblib)"))

        unique: dict[str, _Artifact] = {}
        for artifact in artifacts:
            unique.setdefault(artifact.file.name, artifact)
        return list(unique.values())

    def _artifact(self, key: str, step_type: StepType, description: str) -> _Artifact:
        """A stored file of a step, with its size if it exists on disk."""
        name = PurePosixPath(key).name
        path = self._path(key)
        available = path is not None and path.is_file()
        return _Artifact(RunFileDto(
            name=name,
            step_type=step_type,
            description=description,
            media_type=_MEDIA_TYPES.get(PurePosixPath(name).suffix.lower(), _DEFAULT_MEDIA_TYPE),
            size=path.stat().st_size if available else None,
            available=available,
        ), key)

    def _path(self, key: str) -> Path | None:
        """The file of a recorded key; None if the key points outside the data root.

        Keys are written by the orchestrator, so this never happens in practice;
        it is a second guard against serving files outside the data root.
        """
        root = self._data_root.resolve()
        path = (root / key).resolve()
        return path if path.is_relative_to(root) else None

    @staticmethod
    def _parquet_to_csv(path: Path) -> Iterator[bytes]:
        """The Parquet file as UTF-8 CSV, one batch of rows at a time, header first."""
        header = True
        for batch in pq.ParquetFile(path).iter_batches(batch_size=_CSV_BATCH_ROWS):
            yield batch.to_pandas().to_csv(index=False, header=header).encode()
            header = False
        if header:  # no rows: still send the header
            yield pq.read_schema(path).empty_table().to_pandas().to_csv(index=False).encode()
