"""Repositories over the ORM entities.

Repositories never commit: the caller owns the transaction, e.g.::

    with SessionLocal.begin() as session:
        runs = PipelineRunRepository(session)
        run = runs.find_by_id(run_id)
        ...
        runs.save(run)
"""

from collections.abc import Collection

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, defer, selectinload

from bikeflow.storage.models import PipelineRun, PipelineStep, RunStatus, Trigger

ACTIVE_RUN_STATUSES = (RunStatus.CREATED, RunStatus.RUNNING)
"""Statuses of a run that has not finished: only one such run may exist at a time."""


class PipelineRunRepository:
    """Persistence for ``PipelineRun`` together with its steps.

    The run is the aggregate root: steps are never saved or deleted on their own.
    Add a step to ``run.steps`` or change a loaded step, then save the run;
    the cascade writes the steps in the same flush.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def find_by_id(self, run_id: int) -> PipelineRun | None:
        """Return the run with its steps loaded, or None if it does not exist."""
        return self._session.get(PipelineRun, run_id, options=[selectinload(PipelineRun.steps)])

    def find_latest_completed(self) -> PipelineRun | None:
        """Return the most recently completed run with its steps, or None if there is none.

        Runs are ordered by ``completed_at``, then by id for equal or missing times.
        """
        statement = (
            select(PipelineRun)
            .where(PipelineRun.status == RunStatus.COMPLETED)
            .order_by(PipelineRun.completed_at.desc().nulls_last(), PipelineRun.id.desc())
            .limit(1)
            .options(selectinload(PipelineRun.steps))
        )
        return self._session.scalars(statement).first()

    def find_summaries(
        self,
        statuses: Collection[RunStatus] | None = None,
        trigger: Trigger | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[PipelineRun]:
        """Return runs newest first, with their steps but without the step results.

        ``pipeline_step.step_data`` (tens of KB per run) is not selected:
        reading it on the returned steps raises instead of querying. Use these
        entities for history lists only, never to save a run.

        Args:
            statuses: Only runs with one of these statuses; all if None.
            trigger: Only runs started this way; all if None.
            offset: Runs to skip from the newest.
            limit: Maximum number of runs; all if None.
        """
        statement = (
            self._filtered(select(PipelineRun), statuses, trigger)
            .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
            .offset(offset)
            .limit(limit)
            .options(selectinload(PipelineRun.steps).options(defer(PipelineStep.step_data, raiseload=True)))
        )
        return list(self._session.scalars(statement))

    def count(self, statuses: Collection[RunStatus] | None = None, trigger: Trigger | None = None) -> int:
        """Number of runs matching the same filters as ``find_summaries``."""
        statement = self._filtered(select(func.count()).select_from(PipelineRun), statuses, trigger)
        return self._session.scalar(statement)

    def find_active(self) -> list[PipelineRun]:
        """Return the runs that have not finished (CREATED or RUNNING), oldest first, with all steps."""
        statement = (
            select(PipelineRun)
            .where(PipelineRun.status.in_(ACTIVE_RUN_STATUSES))
            .order_by(PipelineRun.id)
            .options(selectinload(PipelineRun.steps))
        )
        return list(self._session.scalars(statement))

    @staticmethod
    def _filtered(statement: Select, statuses: Collection[RunStatus] | None, trigger: Trigger | None) -> Select:
        """Add the run filters of the history list to a query over ``pipeline_run``."""
        if statuses is not None:
            statement = statement.where(PipelineRun.status.in_(statuses))
        if trigger is not None:
            statement = statement.where(PipelineRun.trigger == trigger)
        return statement

    def save(self, run: PipelineRun) -> PipelineRun:
        """Insert a new run or update an existing one, with all its steps.

        Flushes immediately, so database-generated values (``id``, ``created_at``,
        default statuses) are available on the returned object.
        """
        if run.id is not None:
            # Force an UPDATE of the run row even if only its steps changed,
            # so ``updated_at`` reflects any change in the aggregate.
            run.updated_at = func.now()
        self._session.add(run)
        self._session.flush()
        return run

    def delete(self, run: PipelineRun) -> None:
        """Delete the run; its steps are removed by ``ON DELETE CASCADE``."""
        self._session.delete(run)
        self._session.flush()
