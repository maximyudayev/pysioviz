import math as _math
import time as _time
import sys as _sys
from datetime import datetime, timezone
from typing import Callable
from dateutil import tz


def _select_system_time_ns() -> Callable[[], int]:
    if _sys.platform != "win32" or _sys.version_info >= (3, 13):
        return _time.time_ns

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    precise_time = kernel32.GetSystemTimePreciseAsFileTime
    precise_time.argtypes = [ctypes.POINTER(wintypes.FILETIME)]
    precise_time.restype = None
    windows_to_unix_epoch_100ns = 116444736000000000

    def windows_time_ns() -> int:
        filetime = wintypes.FILETIME()
        precise_time(ctypes.byref(filetime))
        ticks = (filetime.dwHighDateTime << 32) | filetime.dwLowDateTime
        return (ticks - windows_to_unix_epoch_100ns) * 100

    return windows_time_ns


_system_time_ns = _select_system_time_ns()


def get_time() -> float:
    """Return current disciplined system time in Unix seconds.

    May jump forward or backward if the OS steps its clock. Use a monotonic
    clock separately for local duration measurements and scheduling.
    """
    return _system_time_ns() / 1_000_000_000


def get_time_str(time_s: float | None = None, format: str = "%Y-%m-%d_%H-%M-%S") -> str:
    """Gets a date string from seconds since epoch.

    Args:
        time_s (float, optional): Time since epoch to convert to the human-readable string. Defaults to the current system time.
        format (str, optional): Format to construct the date string. Default to `%Y-%m-%d_%H-%M-%S`.

    Returns:
        str: Formatted date string corresponding to the provided time since epoch.
    """
    if time_s is None:
        time_s = get_time()
    time_datetime = datetime.fromtimestamp(time_s)
    time_str = time_datetime.strftime(format)
    return time_str


def get_time_s_from_utc_time_no_date_str(
    time_utc_str: str,
    input_time_format: str = "%H:%M:%S.%f",
    date_utc_str: str | None = None,
    input_date_format: str = "%Y-%m-%d",
) -> float:
    """Gets local time in seconds since epoch from provided UTC time strings.

    Args:
        time_utc_str (str): UTC time string to convert to seconds.
        input_time_format (str, optional): Time string format of the provided time. Defaults to `%H:%M:%S.%f`.
        date_utc_str (str, optional): UTC date to convert to seconds. Defaults to `None`.
        input_date_format (str, optional): Date string format of the provided date. Defaults to `%Y-%m-%d`.

    Returns:
        float: Seconds count since epoch, corresponding to the provided UTC time strings.
    """
    from_zone = tz.tzutc()
    to_zone = tz.tzlocal()

    # Get the current UTC date if no date was provided.
    if date_utc_str is None:
        now_utc_datetime = datetime.now(timezone.utc)
        date_utc_str = now_utc_datetime.strftime(input_date_format)

    # Combine the date and time.
    utc_str = "%s %s" % (date_utc_str, time_utc_str)
    utc_datetime = datetime.strptime(
        utc_str, input_date_format + " " + input_time_format
    )

    # Convert to local time, then to seconds since epoch.
    utc_datetime = utc_datetime.replace(tzinfo=from_zone)
    local_datetime = utc_datetime.astimezone(to_zone)
    return local_datetime.timestamp()


def get_time_s_from_local_str(
    time_local_str: str,
    input_time_format: str = "%H:%M:%S.%f",
    date_local_str: str | None = None,
    input_date_format: str = "%Y-%m-%d",
) -> float:
    """Gets seconds since epoch from provided local time string.

    Args:
        time_local_str (str): local time string to convert to seconds.
        input_time_format (str, optional): Time string format of the provided time. Defaults to `%H:%M:%S.%f`.
        date_local_str (str, optional): local date string to convert to seconds. Defaults to `None`.
        input_date_format (str, optional): Date string format of the provided date. Defaults to `%Y-%m-%d`.

    Returns:
        float: Seconds count since epoch, corresponding to the provided local time strings.
    """
    # Get the current local date if no date was provided.
    if date_local_str is None:
        now_local_datetime = datetime.now()
        date_local_str = now_local_datetime.strftime(input_date_format)

    # Combine the date and time.
    local_str = "%s %s" % (date_local_str, time_local_str)
    local_datetime = datetime.strptime(
        local_str, input_date_format + " " + input_time_format
    )

    return local_datetime.timestamp()


def format_relative_time(delta_s: float) -> str:
    """Format elapsed seconds into hours:minutes:seconds.milliseconds (HH:MM:SS.mmm).

    Args:
        delta_s (float): Elapsed seconds relative to experiment start.

    Returns:
        str: Formatted string in HH:MM:SS.mmm format (or '-inf'/'inf'/'NaN' for non-finite values).
    """
    if _math.isnan(delta_s):
        return 'NaN'
    if _math.isinf(delta_s):
        return '-inf' if delta_s < 0 else 'inf'

    if delta_s < 0:
        sign = '-'
        delta_s = abs(delta_s)
    else:
        sign = ''

    total_sec = int(delta_s)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    seconds = total_sec % 60
    millis = int(round((delta_s - total_sec) * 1000))
    if millis >= 1000:
        seconds += 1
        millis = 0
        if seconds >= 60:
            seconds = 0
            minutes += 1
            if minutes >= 60:
                minutes = 0
                hours += 1

    return f'{sign}{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}'
