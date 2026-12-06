"""Shared calendar features of training (PROCESS) and prediction (risk forecast)."""

import pandas as pd
import pytest

from bikeflow.contracts.features import CALENDAR_FEATURE_COLUMNS, add_calendar_features
from bikeflow.steps import process


def frame(*utc_hours: str) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": pd.to_datetime(list(utc_hours), utc=True)})


def test_adds_every_calendar_feature_with_the_training_dtypes():
    hourly = frame("2026-12-07 13:00").assign(station_id="JC001")
    original = hourly.copy(deep=True)

    result = add_calendar_features(hourly)

    assert result.columns.tolist() == ["timestamp", "station_id", *CALENDAR_FEATURE_COLUMNS]
    # Monday 08:00 in New York, December, a working day.
    assert result.loc[0, list(CALENDAR_FEATURE_COLUMNS)].tolist() == [8, 0, 12, False, False]
    assert result[["hour", "weekday", "month"]].dtypes.eq("int8").all()
    assert result[["is_weekend", "is_holiday"]].dtypes.eq("bool").all()
    pd.testing.assert_frame_equal(hourly, original)


def test_dst_days_use_local_hours():
    # Spring: 01:00 is followed by 03:00. Autumn: 01:00 twice.
    result = add_calendar_features(frame(
        "2026-03-08 06:00", "2026-03-08 07:00", "2026-11-01 05:00", "2026-11-01 06:00",
    ))

    assert result["hour"].tolist() == [1, 3, 1, 1]
    assert result["weekday"].tolist() == [6] * 4
    assert result["is_weekend"].all()


def test_holiday_and_its_observed_date_by_local_date():
    # 2026-07-04 is a Saturday, observed on Friday 07-03. 03:00 UTC on 07-04 is
    # still 07-03 in New York; 07-06 is an ordinary Monday.
    result = add_calendar_features(frame(
        "2026-07-03 16:00", "2026-07-04 03:00", "2026-07-04 16:00", "2026-07-06 16:00",
    ))

    assert result["is_holiday"].tolist() == [True, True, True, False]
    assert result["is_weekend"].tolist() == [False, False, True, False]


def test_rejects_timestamps_that_are_not_utc_hour_starts():
    with pytest.raises(ValueError, match="hour starts"):
        add_calendar_features(frame("2026-07-03 16:30"))


def test_process_uses_the_shared_features():
    hourly = frame("2026-12-25 15:00", "2026-12-26 15:00")

    expected = add_calendar_features(hourly)

    pd.testing.assert_frame_equal(
        process._add_holiday_feature(process._add_time_features(hourly)), expected,
    )
    assert expected["is_holiday"].tolist() == [True, False]
