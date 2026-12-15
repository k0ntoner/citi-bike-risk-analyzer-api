"""View models of the run details page: step results turned into chart data and table rows.

The step DTOs keep their results in the shape the steps produce; this module
orders and labels them for display. Chart data is plain JSON-ready dicts
(``ChartSpec``) rendered by ``static/charts.js`` with Chart.js.

Every function accepts a step with missing fields (older runs, failed steps)
and then returns fewer or no charts instead of failing.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from bikeflow.contracts.analyze_features import ColumnDistribution, Correlation
from bikeflow.service.dto import AnalyzeFeaturesStepDto, AnalyzeRawStepDto, TrainStepDto
from bikeflow.web.formatting import improvement

WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
"""Weekday labels; weekday 0 is Monday, as in the trip data and the features."""

MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
"""Month labels; month 1 is January."""

TOP_STATIONS = 15
"""Stations shown in the chart of mean departures by station."""

_MAIN_HYPERPARAMETERS = (
    "loss", "learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization",
    "strategy", "constant",
)

ChartSpec = dict[str, Any]
"""One chart for ``charts.js``: ``type``, ``labels``, ``datasets`` and axis titles."""


def _chart(
    kind: str,
    labels: Iterable[str],
    datasets: Iterable[tuple[str, Iterable[float | int]]],
    x_title: str = "",
    y_title: str = "",
    horizontal: bool = False,
) -> ChartSpec:
    """A chart spec; each dataset is ``(label, values)`` and gets a colour by its position."""
    return {
        "type": kind,
        "labels": list(labels),
        "datasets": [{"label": label, "data": [_clean(v) for v in values]} for label, values in datasets],
        "x_title": x_title,
        "y_title": y_title,
        "horizontal": horizontal,
    }


def _clean(value: float | int | None) -> float | int | None:
    """A JSON-safe number: NaN and infinity become None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _int_keyed(counts: Mapping[Any, int] | None) -> dict[int, int]:
    """A count dict with integer keys; keys may arrive as strings after a JSON round trip."""
    result: dict[int, int] = {}
    for key, value in (counts or {}).items():
        try:
            result[int(key)] = value
        except (TypeError, ValueError):
            continue
    return result


# ---------------------------------------------------------------------------- ANALYZE_RAW


def raw_charts(step: AnalyzeRawStepDto) -> dict[str, ChartSpec]:
    """Trip count charts of ANALYZE_RAW: by hour, weekday, month, bike type and rider type."""
    distributions = step.distributions
    if distributions is None:
        return {}
    charts: dict[str, ChartSpec] = {}

    by_hour = _int_keyed(distributions.by_hour)
    if by_hour:
        charts["raw_by_hour"] = _chart(
            "bar", [str(h) for h in range(24)], [("Trips", [by_hour.get(h, 0) for h in range(24)])],
            x_title="Hour of the trip start (New York time)", y_title="Trips",
        )
    by_weekday = _int_keyed(distributions.by_weekday)
    if by_weekday:
        charts["raw_by_weekday"] = _chart(
            "bar", WEEKDAY_NAMES, [("Trips", [by_weekday.get(d, 0) for d in range(7)])], y_title="Trips",
        )
    by_month = _int_keyed(distributions.by_month)
    if by_month:
        months = sorted(m for m in by_month if 1 <= m <= 12)
        charts["raw_by_month"] = _chart(
            "bar", [MONTH_NAMES[m - 1] for m in months], [("Trips", [by_month[m] for m in months])], y_title="Trips",
        )
    for key, counts, title in (
        ("raw_by_bike_type", distributions.by_bike_type, "Bike type"),
        ("raw_by_user_type", distributions.by_user_type, "Rider type"),
    ):
        if counts:
            ordered = sorted(counts.items(), key=lambda item: -item[1])
            charts[key] = _chart(
                "bar", [_label(name) for name, _ in ordered], [("Trips", [count for _, count in ordered])],
                x_title=title, y_title="Trips",
            )
    return charts


def _label(value: str) -> str:
    """A category value as a label: ``electric_bike`` -> ``Electric bike``."""
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


# ---------------------------------------------------------------------------- ANALYZE_FEATURES


@dataclass(frozen=True)
class CorrelationRow:
    """One correlation for the sorted correlation list.

    Attributes:
        left: First column.
        right: Second column.
        coefficient: Pearson coefficient; None if a column is constant.
        involves_target: One of the columns is a target (departures, arrivals).
    """

    left: str
    right: str
    coefficient: float | None
    involves_target: bool


@dataclass(frozen=True)
class TargetZeroShare:
    """Share of station-hours with no trips, for one target.

    Attributes:
        target: Target column.
        zero_fraction: Fraction of rows where the target is 0.
        mean: Mean of the target per station-hour.
    """

    target: str
    zero_fraction: float | None
    mean: float | None


def _distribution(distributions: Iterable[ColumnDistribution] | None, column: str) -> ColumnDistribution | None:
    """The distribution of ``column``; None if it was not analyzed."""
    return next((d for d in distributions or () if d.column == column), None)


def _target_means(distribution: ColumnDistribution) -> list[tuple[str, dict[str, float]]]:
    """``(value, {target: mean})`` of every category of a categorical feature, in the order given."""
    return [(c.value, dict(c.target_means)) for c in distribution.category_target_means if c.target_means]


def _numeric_value(value: str) -> float:
    """A category value as a number for sorting; values that are not numbers sort last."""
    try:
        return float(value)
    except ValueError:
        return math.inf


def _bool_value(value: str) -> int:
    """A boolean category value for sorting: False first."""
    return 1 if str(value).strip().lower() in ("true", "1") else 0


def _profile_chart(
    rows: list[tuple[str, dict[str, float]]],
    targets: tuple[str, ...],
    labels: list[str],
    kind: str = "bar",
    x_title: str = "",
    horizontal: bool = False,
) -> ChartSpec:
    """Chart of the mean of every target per category, in the order of ``rows``."""
    return _chart(
        kind, labels,
        [(f"Mean {target} per station-hour", [means.get(target) for _, means in rows]) for target in targets],
        x_title=x_title, y_title="" if horizontal else "Mean per station-hour", horizontal=horizontal,
    )


def feature_charts(step: AnalyzeFeaturesStepDto) -> dict[str, ChartSpec]:
    """Charts of ANALYZE_FEATURES: target means by hour, weekday, month, station and day type; histograms.

    The categories of the step are ordered by row count; here hour, weekday and
    month are sorted by value, booleans False before True and stations by mean
    departures, highest first. Row counts of categorical features are not
    charted: they are flat by construction (every station has every hour).
    """
    distributions = step.feature_distributions
    targets = tuple(step.target_columns or ("departures", "arrivals"))
    charts: dict[str, ChartSpec] = {}

    hour = _distribution(distributions, "hour")
    if hour is not None and hour.category_target_means:
        rows = sorted(_target_means(hour), key=lambda row: _numeric_value(row[0]))
        charts["feat_hour"] = _profile_chart(
            rows, targets, [row[0] for row in rows], kind="line", x_title="Hour (New York time)",
        )

    weekday = _distribution(distributions, "weekday")
    if weekday is not None and weekday.category_target_means:
        rows = sorted(_target_means(weekday), key=lambda row: _numeric_value(row[0]))
        charts["feat_weekday"] = _profile_chart(rows, targets, [_name(WEEKDAY_NAMES, row[0], 0) for row in rows])

    month = _distribution(distributions, "month")
    if month is not None and month.category_target_means:
        rows = sorted(_target_means(month), key=lambda row: _numeric_value(row[0]))
        charts["feat_month"] = _profile_chart(rows, targets, [_name(MONTH_NAMES, row[0], 1) for row in rows])

    station = _distribution(distributions, "station_id")
    if station is not None and station.category_target_means:
        lead = targets[0]
        rows = sorted(
            _target_means(station), key=lambda row: -(row[1].get(lead) or 0.0),
        )[:TOP_STATIONS]
        charts["feat_station"] = _profile_chart(
            rows, targets, [row[0] for row in rows], horizontal=True,
        )

    for key, column, names in (
        ("feat_weekend", "is_weekend", ("Weekday", "Weekend")),
        ("feat_holiday", "is_holiday", ("Regular day", "Holiday")),
    ):
        distribution = _distribution(distributions, column)
        if distribution is not None and distribution.category_target_means:
            rows = sorted(_target_means(distribution), key=lambda row: _bool_value(row[0]))
            charts[key] = _profile_chart(rows, targets, [names[_bool_value(row[0])] for row in rows])

    target_histograms = [d for d in step.target_distributions or () if d.bins]
    if target_histograms:
        labels = [b.label for b in target_histograms[0].bins]
        charts["feat_targets"] = _chart(
            "bar", labels,
            [(d.column.capitalize(), [b.count for b in d.bins]) for d in target_histograms],
            x_title="Trips in one station-hour", y_title="Station-hours",
        )

    for distribution in distributions or ():
        if distribution.kind == "numeric" and distribution.bins:
            charts[f"feat_hist_{distribution.column}"] = _chart(
                "bar", [_bin_label(b.lower_bound, b.upper_bound) for b in distribution.bins],
                [("Station-hours", [b.count for b in distribution.bins])],
                x_title=_label(distribution.column), y_title="Station-hours",
            )
    return charts


def _name(names: tuple[str, ...], value: str, first: int) -> str:
    """The name of a weekday or month number given as a string; the value itself if out of range."""
    try:
        return names[int(float(value)) - first]
    except (ValueError, IndexError):
        return value


def _bin_label(lower: float | None, upper: float | None) -> str:
    """Histogram bin label with both bounds rounded to 1 decimal (the stored labels carry float noise)."""
    if lower is None:
        return "?"
    if upper is None:
        return f"≥ {lower:.1f}"
    return f"{lower:.1f} – {upper:.1f}"


def numeric_feature_columns(step: AnalyzeFeaturesStepDto) -> list[str]:
    """Numeric features with a histogram (the weather columns), in feature order."""
    return [d.column for d in step.feature_distributions or () if d.kind == "numeric" and d.bins]


def target_zero_shares(step: AnalyzeFeaturesStepDto) -> list[TargetZeroShare]:
    """Share of zero station-hours and mean of every target."""
    return [
        TargetZeroShare(
            d.column,
            d.summary.zero_fraction if d.summary else None,
            d.summary.mean if d.summary else None,
        )
        for d in step.target_distributions or ()
    ]


def correlation_rows(step: AnalyzeFeaturesStepDto) -> list[CorrelationRow]:
    """Correlations sorted by strength, strongest first; undefined ones (constant column) last."""
    targets = set(step.target_columns or ())
    correlations: Iterable[Correlation] = step.correlations or ()
    rows = [
        CorrelationRow(c.left_column, c.right_column, _clean(c.coefficient), bool({c.left_column, c.right_column} & targets))
        for c in correlations
    ]
    return sorted(rows, key=lambda r: (r.coefficient is None, -abs(r.coefficient or 0.0)))


# ---------------------------------------------------------------------------- TRAIN


@dataclass(frozen=True)
class MetricRow:
    """Validation errors of one target: the model against the calendar baseline.

    Attributes:
        target: Target column.
        model_mae: Mean absolute error of the model.
        baseline_mae: Mean absolute error of the baseline.
        mae_improvement: How much lower the model MAE is, as a fraction.
        model_rmse: Root mean squared error of the model.
        baseline_rmse: Root mean squared error of the baseline.
        rmse_improvement: How much lower the model RMSE is, as a fraction.
        train_mae: MAE of the model on its training period.
    """

    target: str
    model_mae: float | None
    baseline_mae: float | None
    mae_improvement: float | None
    model_rmse: float | None
    baseline_rmse: float | None
    rmse_improvement: float | None
    train_mae: float | None


@dataclass(frozen=True)
class EstimatorParams:
    """Main hyperparameters of the model of one target.

    Attributes:
        target: Target column.
        estimator: Estimator class.
        params: ``(name, value)`` of the main hyperparameters.
    """

    target: str
    estimator: str | None
    params: tuple[tuple[str, Any], ...]


def metric_rows(step: TrainStepDto) -> list[MetricRow]:
    """Validation metrics of every target, in target order."""
    metrics = step.metrics or {}
    order = list(step.target_columns or ()) + [t for t in metrics if t not in (step.target_columns or ())]
    rows = []
    for target in order:
        values = metrics.get(target)
        if values is None:
            continue
        rows.append(MetricRow(
            target=target,
            model_mae=values.get("model_mae"),
            baseline_mae=values.get("baseline_mae"),
            mae_improvement=improvement(values.get("model_mae"), values.get("baseline_mae")),
            model_rmse=values.get("model_rmse"),
            baseline_rmse=values.get("baseline_rmse"),
            rmse_improvement=improvement(values.get("model_rmse"), values.get("baseline_rmse")),
            train_mae=values.get("train_mae"),
        ))
    return rows


def net_flow_improvement(step: TrainStepDto) -> float | None:
    """How much lower the model's net-flow MAE is than the baseline's, as a fraction."""
    net = step.net_flow_mae or {}
    return improvement(net.get("model"), net.get("baseline"))


def estimator_params(step: TrainStepDto) -> list[EstimatorParams]:
    """Main hyperparameters of each target's model, from ``params["estimators"]``."""
    estimators = (step.params or {}).get("estimators")
    if not isinstance(estimators, Mapping):
        return []
    order = {target: i for i, target in enumerate(step.target_columns or ())}
    result = []
    for target, params in sorted(estimators.items(), key=lambda item: order.get(item[0], len(order))):
        if not isinstance(params, Mapping):
            continue
        result.append(EstimatorParams(
            target=target,
            estimator=params.get("class"),
            params=tuple((name, params[name]) for name in _MAIN_HYPERPARAMETERS if name in params),
        ))
    return result
