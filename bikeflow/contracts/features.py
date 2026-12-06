"""Calendar features of the flow models, shared by training and prediction.

PROCESS adds them to the training dataset and the risk forecast adds them to
the rows it predicts, so both must compute them in exactly the same way. They
live in ``contracts`` because they define what the model input means: steps
and the service layer may both import this module, and it imports nothing of
the project's storage, service or configuration.
"""

import pandas as pd
from holidays import country_holidays

# Trip times and the calendar features follow New York local time.
CALENDAR_TIMEZONE = "America/New_York"

# Calendar feature columns, in model input order.
CALENDAR_FEATURE_COLUMNS = ("hour", "weekday", "month", "is_weekend", "is_holiday")


def add_calendar_features(
    hourly: pd.DataFrame,
    timezone: str = CALENDAR_TIMEZONE,
) -> pd.DataFrame:
    """Add every calendar feature of the model to a table keyed by UTC hour.

    The input needs a ``timestamp`` column of non-missing UTC hour starts.
    Returns a new frame with ``CALENDAR_FEATURE_COLUMNS`` appended; the input
    is not modified. Used by PROCESS for training and by the risk forecast.
    """
    return add_holiday_feature(add_time_features(hourly, timezone), timezone)


def add_time_features(
    hourly: pd.DataFrame,
    timezone: str = CALENDAR_TIMEZONE,
) -> pd.DataFrame:
    """Add recurring local-calendar features while preserving UTC row keys.

    weekday is Monday=0 through Sunday=6. No year or exact-date features are
    added. The input must have non-missing UTC hour starts in timestamp.
    All original columns, row order and index are preserved in a new frame.
    """
    times = _utc_hour_starts(hourly)

    feature_columns = {"hour", "weekday", "month", "is_weekend"}
    if feature_columns & set(hourly.columns):
        raise ValueError("hourly: time feature columns already present")

    local_time = times.dt.tz_convert(timezone)

    result = hourly.copy()
    result["hour"] = local_time.dt.hour.astype("int8")
    result["weekday"] = local_time.dt.day_of_week.astype("int8")
    result["month"] = local_time.dt.month.astype("int8")
    result["is_weekend"] = result["weekday"].ge(5)

    return result


def add_holiday_feature(
    hourly: pd.DataFrame,
    timezone: str = CALENDAR_TIMEZONE,
) -> pd.DataFrame:
    """Mark US federal holiday dates and their observed substitute dates.

    Dates are evaluated in the local timezone; UTC row keys are preserved.
    No state-specific calendar is selected. The input is not modified.
    """
    times = _utc_hour_starts(hourly)

    if "is_holiday" in hourly.columns:
        raise ValueError("hourly: is_holiday column already present")

    # Local calendar dates, compared with the holiday dates.
    local_dates = (
        times.dt.tz_convert(timezone)
        .dt.tz_localize(None)
        .dt.normalize()
    )

    result = hourly.copy()
    result["is_holiday"] = False

    if result.empty:
        return result

    # The observed day off for New Year's Day can fall in the previous year.
    years = {
        int(year) + offset
        for year in local_dates.dt.year.unique()
        for offset in (-1, 0, 1)
    }

    calendar = country_holidays(
        "US",
        years=sorted(years),
        observed=True,
        expand=False,
    )

    holiday_dates = pd.to_datetime(list(calendar))
    result["is_holiday"] = local_dates.isin(holiday_dates)

    return result


def _utc_hour_starts(hourly: pd.DataFrame) -> pd.Series:
    """Return the timestamp column, requiring non-missing UTC hour starts."""
    if "timestamp" not in hourly.columns:
        raise ValueError("hourly: missing timestamp column")

    times = hourly["timestamp"]
    if (
        not isinstance(times.dtype, pd.DatetimeTZDtype)
        or str(times.dt.tz) != "UTC"
        or times.isna().any()
    ):
        raise ValueError("hourly: non-missing UTC timestamps required")

    if not times.eq(times.dt.floor("h")).all():
        raise ValueError("hourly: timestamps must be hour starts")

    return times
