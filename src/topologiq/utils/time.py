"""Utilities to assist time-related operations in Topologiq.

Usage:
    Call any function/class from a separate script.

"""

import time


######################################
# TIMESTAMP & DURATION JOINT MANAGER #
######################################
def datetime_manager(t_1: float | None = None, t_2: float | None = None) -> tuple[float, float]:
    """Start a timer or calculate times and durations.

    Args:
        t_1 (optional): A pre-existing start time, if available.
        t_2 (optional): A pre-existing end time, if available.

    Returns:
        t_1: A datestamp to be used as start time.
        duration: The duration between an incoming start and end times, or a calculated duration if no end time is provided.

    """
    t_1 = time.perf_counter() if not t_1 else t_1
    t_2 = time.perf_counter() if not t_2 else t_2
    duration = t_2 - t_1

    return t_1, round(duration, 2)
