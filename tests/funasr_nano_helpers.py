import math


def validate_timestamps(timestamps, duration_seconds, frame_tolerance=0.06):
    previous_start = 0.0
    for index, item in enumerate(timestamps):
        token = item.get("token")
        start = float(item.get("start_time"))
        end = float(item.get("end_time"))
        if not isinstance(token, str) or not token:
            raise ValueError(f"timestamp[{index}] has no token")
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError(f"timestamp[{index}] is not finite")
        if start < 0 or end < start or end > duration_seconds + frame_tolerance:
            raise ValueError(f"timestamp[{index}] is outside audio bounds")
        if index and start < previous_start:
            raise ValueError(f"timestamp[{index}] is not monotonic")
        previous_start = start
    return timestamps
