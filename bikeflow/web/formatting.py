"""Value formatting for the web UI, registered as Jinja2 filters.

Every filter accepts None and returns ``MISSING`` for it, so templates can show
fields that older runs do not have without extra checks.
"""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

DISPLAY_TIMEZONE = ZoneInfo("America/New_York")
"""Times are stored in UTC and shown in the local time of the bike network."""

MISSING = "—"
"""Shown for a value that is not known."""

_SIZE_UNITS = ("B", "KB", "MB", "GB", "TB")


def local_datetime(value: datetime | None, seconds: bool = False) -> str:
    """A UTC timestamp as New York local time with the zone label, e.g. ``2026-12-06 07:30 EST``.

    A naive datetime is taken as UTC, as all timestamps of the service are UTC.
    """
    if value is None:
        return MISSING
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    pattern = "%Y-%m-%d %H:%M:%S %Z" if seconds else "%Y-%m-%d %H:%M %Z"
    return value.astimezone(DISPLAY_TIMEZONE).strftime(pattern)


def iso_datetime(value: datetime | None) -> str:
    """A timestamp as ISO 8601 for ``<time datetime=...>``; empty for None."""
    if value is None:
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def local_date(value: date | datetime | None) -> str:
    """A date as ``2026-09-01``; a datetime is converted to New York local time first."""
    if value is None:
        return MISSING
    if isinstance(value, datetime):
        return local_datetime(value)[:10]
    return value.isoformat()


def month_label(value: date | None) -> str:
    """A month as ``Sep 2026``."""
    return MISSING if value is None else value.strftime("%b %Y")


def duration(seconds: float | None) -> str:
    """A duration in words: ``0.4 s``, ``34 s``, ``1 min 34 s``, ``2 h 5 min``."""
    if seconds is None:
        return MISSING
    if seconds < 0:
        seconds = 0.0
    if seconds < 10:
        return f"{seconds:.1f} s"
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {secs} s" if secs else f"{minutes} min"


def seconds_between(start: datetime | None, end: datetime | None) -> float | None:
    """Seconds from ``start`` to ``end``; None if either is unknown."""
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def number(value: float | int | None, decimals: int = 0) -> str:
    """A number with thousands separators: ``1,234,567`` or ``0.43`` with ``decimals=2``."""
    if value is None:
        return MISSING
    return f"{value:,.{decimals}f}"


def percent(value: float | None, decimals: int = 0) -> str:
    """A fraction as a percentage: 0.237 -> ``24%``."""
    if value is None:
        return MISSING
    return f"{value * 100:.{decimals}f}%"


def file_size(value: int | None) -> str:
    """A size in bytes in the largest fitting unit: ``2.4 MB``."""
    if value is None:
        return MISSING
    size = float(value)
    for unit in _SIZE_UNITS:
        if size < 1024 or unit == _SIZE_UNITS[-1]:
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return MISSING  # unreachable


def improvement(model: float | None, baseline: float | None) -> float | None:
    """How much lower the model error is than the baseline error, as a fraction; None if unknown."""
    if model is None or baseline is None or baseline == 0:
        return None
    return (baseline - model) / baseline


def humanize(value: str | None) -> str:
    """An identifier as words: ``departure_buffer_approximation`` -> ``Departure buffer approximation``."""
    if not value:
        return MISSING
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


FILTERS = {
    "local_datetime": local_datetime,
    "iso_datetime": iso_datetime,
    "local_date": local_date,
    "month_label": month_label,
    "duration": duration,
    "number": number,
    "percent": percent,
    "file_size": file_size,
    "humanize": humanize,
}
"""Filters registered in the Jinja2 environment of the UI."""
