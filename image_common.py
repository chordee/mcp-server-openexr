"""Helpers shared by the EXR, TX, DPX, and video modules."""

import fnmatch
import math
import os
import re
from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np

_FRAME_RE = re.compile(r"(?:(?<=[._])-)?\d+")


def _frame_match(filename: str) -> re.Match[str] | None:
    runs = list(_FRAME_RE.finditer(filename.rsplit(".", 1)[0]))
    return runs[-1] if runs else None


def frame_number(filename: str) -> int | None:
    """Return the last digit run of the filename stem, e.g. shot.-0005.exr -> -5, shot.10.beauty.exr -> 10."""
    match = _frame_match(filename)
    return int(match[0]) if match is not None else None


def sort_by_frame_number(filenames: list[str]) -> list[str]:
    def _key(f: str):
        n = frame_number(f)
        return (0, n, f) if n is not None else (1, 0, f)

    return sorted(filenames, key=_key)


def missing_frames(frame_numbers: list[int], limit: int = 20) -> tuple[list[int], int]:
    """Return (first `limit` missing frames, total missing count) without materializing the full range."""
    unique = sorted(set(frame_numbers))
    if len(unique) < 2:
        return [], 0
    total = (unique[-1] - unique[0] + 1) - len(unique)
    sample: list[int] = []
    for prev, cur in pairwise(unique):
        for f in range(prev + 1, cur):
            if len(sample) >= limit:
                return sample, total
            sample.append(f)
    return sample, total


def find_sequence_files(directory: str, pattern: str) -> list[str]:
    pattern = pattern.lower()
    with os.scandir(directory) as entries:
        return sort_by_frame_number([
            entry.name for entry in entries
            if fnmatch.fnmatchcase(entry.name.lower(), pattern) and entry.is_file()
        ])


def sequence_preflight(filenames: list[str], fps: float | None = None) -> dict:
    groups: dict[tuple[str, str] | str, list[int]] = {}
    for name in filenames:
        match = _frame_match(name)
        if match is None:
            groups[name] = []
        else:
            frame_pattern = (name[:match.start()], name[match.end():])
            groups.setdefault(frame_pattern, []).append(int(match[0]))

    summaries: list[dict[str, Any]] = []
    duplicate_count = 0
    for key, numbers in groups.items():
        duplicates = sorted(n for n, count in Counter(numbers).items() if count > 1)
        duplicate_count += len(duplicates)
        if len(summaries) == 20:
            continue
        missing, missing_count = missing_frames(numbers)
        file_count = len(numbers) if numbers else 1
        first_frame, last_frame = (min(numbers), max(numbers)) if numbers else (None, None)
        group: dict[str, Any] = {
            "name": "{frame}".join(key) if isinstance(key, tuple) else key,
            "file_count": file_count,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "missing_frames": missing,
            "missing_count": missing_count,
            "duplicate_frames": duplicates[:20],
            "duplicate_count": len(duplicates),
        }
        if fps is not None:
            group["estimated_duration_seconds"] = file_count / fps
            if first_frame is not None and last_frame is not None:
                group["timeline_duration_seconds"] = (last_frame - first_frame + 1) / fps
        summaries.append(group)

    return {"group_count": len(groups), "groups": summaries, "duplicate_count": duplicate_count}


def _json_float(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def channel_stats(values: np.ndarray, ignore_nan: bool) -> dict:
    """min/max/mean/percentiles and NaN/Inf counts. Non-finite results are reported as null."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    finite_mask = np.isfinite(flat)
    nan_count = int(np.count_nonzero(np.isnan(flat)))
    inf_count = int(flat.size - nan_count - np.count_nonzero(finite_mask))

    if ignore_nan and nan_count + inf_count:
        valid = flat[finite_mask]
    else:
        valid = flat

    result: dict[str, Any] = {"pixel_count": int(flat.size), "nan_count": nan_count, "inf_count": inf_count}
    if valid.size == 0:
        result.update({
            "min": None,
            "max": None,
            "mean": None,
            "percentiles": {"p25": None, "p50": None, "p75": None, "p95": None},
            "warning": "No pixels" if flat.size == 0 else "All pixels are NaN or Inf",
        })
        return result

    p25, p50, p75, p95 = np.percentile(valid, [25, 50, 75, 95])
    result.update({
        "min": _json_float(np.min(valid)),
        "max": _json_float(np.max(valid)),
        "mean": _json_float(np.mean(valid)),
        "percentiles": {
            "p25": _json_float(p25),
            "p50": _json_float(p50),
            "p75": _json_float(p75),
            "p95": _json_float(p95),
        },
    })
    if not ignore_nan and nan_count + inf_count:
        result["note"] = "Statistics include NaN/Inf; non-finite results are reported as null"
    return result
