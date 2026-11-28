"""Business logic layer for reading and writing OpenEXR files."""

import math
import os
import shutil
import tempfile
from typing import Any

import numpy as np
import OpenEXR

from exr_types import compression_to_str, pixel_type_to_str, storage_type_to_str
from image_common import (
    channel_stats,
    find_sequence_files,
    frame_number,
    missing_frames,
    sequence_preflight,
)

_DEEP_STORAGE = (OpenEXR.Storage.deepscanline, OpenEXR.Storage.deeptile)


def _serialize_header_value(v):
    """Recursively serialize a header value to a JSON-compatible type."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_serialize_header_value(item) for item in v]
    type_name = type(v).__name__
    if "Compression" in type_name:
        return compression_to_str(v)
    if "PixelType" in type_name:
        return pixel_type_to_str(v)
    if "Storage" in type_name:
        return storage_type_to_str(v)
    if "LineOrder" in type_name:
        return str(v).split(".")[-1].rstrip(": 0123456789>")
    # Channel object
    if "Channel" in type_name and hasattr(v, "name"):
        info: dict = {"name": v.name}
        try:
            info["pixel_type"] = pixel_type_to_str(v.type())
        except Exception:
            pass
        try:
            info["x_sampling"] = v.xSampling
            info["y_sampling"] = v.ySampling
        except Exception:
            pass
        return info
    # Primitive types pass through unchanged
    if isinstance(v, (int, float, str, bool)):
        return v
    try:
        return str(v)
    except Exception:
        return repr(v)


def _open(file_path: str, header_only: bool = False) -> OpenEXR.File:
    return OpenEXR.File(file_path, separate_channels=True, header_only=header_only)


def _window(header: dict, key: str = "dataWindow") -> tuple[int, int, int, int]:
    (xmin, ymin), (xmax, ymax) = header[key]
    return int(xmin), int(ymin), int(xmax), int(ymax)


def _window_size(header: dict, key: str = "dataWindow") -> tuple[int, int]:
    xmin, ymin, xmax, ymax = _window(header, key)
    return xmax - xmin + 1, ymax - ymin + 1


def _channel_names(header: dict) -> list[str]:
    return [c.name for c in header.get("channels", [])]


def _is_deep(part) -> bool:
    return part.type() in _DEEP_STORAGE


def _samples(part, ch_name: str) -> np.ndarray:
    """Flat float64 samples of a channel; deep channels are concatenated across pixels."""
    px = part.channels[ch_name].pixels
    if not _is_deep(part):
        return np.asarray(px, dtype=np.float64).ravel()
    per_pixel = [a for a in px.ravel() if a is not None and len(a)]
    if not per_pixel:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(per_pixel).astype(np.float64)


def _deep_sample_counts(part, ch_name: str) -> np.ndarray:
    px = part.channels[ch_name].pixels
    return np.array([0 if a is None else len(a) for a in px.ravel()])


class ExrReader:
    def validate_file(self, file_path: str) -> tuple[bool, str | None]:
        """Check that the file exists and its header can be read as an EXR."""
        if not os.path.exists(file_path):
            return False, f"File not found: {file_path}"
        if not os.path.isfile(file_path):
            return False, f"Path is not a file: {file_path}"
        try:
            _ = _open(file_path, header_only=True).parts
            return True, None
        except Exception as e:
            return False, f"Failed to open EXR file: {e}"

    def get_file_info(self, file_path: str) -> dict:
        """Return basic file info: resolution, part count, channel list, compression."""
        ok, err = self.validate_file(file_path)
        if not ok:
            return {"error": err}

        parts = _open(file_path, header_only=True).parts
        file_size = os.path.getsize(file_path)

        parts_info = []
        for i, p in enumerate(parts):
            channels = _channel_names(p.header)
            width, height = _window_size(p.header)
            parts_info.append({
                "index": i,
                "name": p.name(),
                "width": width,
                "height": height,
                "type": storage_type_to_str(p.type()),
                "compression": compression_to_str(p.compression()),
                "channels": channels,
                "channel_count": len(channels),
            })

        return {
            "file_path": file_path,
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / 1024 / 1024, 3),
            "part_count": len(parts),
            "parts": parts_info,
        }

    def get_header(self, file_path: str, part_index: int = 0) -> dict:
        """Return all header attributes for the given part."""
        ok, err = self.validate_file(file_path)
        if not ok:
            return {"error": err}

        parts = _open(file_path, header_only=True).parts
        if part_index >= len(parts):
            return {"error": f"part_index {part_index} out of range (file has {len(parts)} parts)"}

        p = parts[part_index]
        serialized = {}
        for k, v in p.header.items():
            try:
                serialized[k] = _serialize_header_value(v)
            except Exception as e:
                serialized[k] = f"<serialization failed: {e}>"

        return {
            "file_path": file_path,
            "part_index": part_index,
            "part_name": p.name(),
            "header": serialized,
        }

    def get_channels(self, file_path: str, part_index: int = 0) -> dict:
        """Return channel details (pixel type, sampling) for the given part."""
        ok, err = self.validate_file(file_path)
        if not ok:
            return {"error": err}

        parts = _open(file_path).parts
        if part_index >= len(parts):
            return {"error": f"part_index {part_index} out of range (file has {len(parts)} parts)"}

        p = parts[part_index]
        channels_info = {}
        for ch_name, ch in p.channels.items():
            channels_info[ch_name] = {
                "pixel_type": pixel_type_to_str(ch.type()),
                "x_sampling": ch.xSampling,
                "y_sampling": ch.ySampling,
                "p_linear": ch.pLinear,
            }

        width, height = _window_size(p.header)
        return {
            "file_path": file_path,
            "part_index": part_index,
            "part_name": p.name(),
            "width": width,
            "height": height,
            "channels": channels_info,
        }

    def get_pixel_stats(
        self,
        file_path: str,
        channels: list[str] | None = None,
        part_index: int = 0,
        ignore_nan: bool = True,
    ) -> dict:
        """Compute pixel statistics (min/max/mean/percentiles, NaN/Inf counts) per channel."""
        ok, err = self.validate_file(file_path)
        if not ok:
            return {"error": err}

        parts = _open(file_path).parts
        if part_index >= len(parts):
            return {"error": f"part_index {part_index} out of range (file has {len(parts)} parts)"}

        p = parts[part_index]
        available_channels = list(p.channels.keys())

        if channels:
            missing = [c for c in channels if c not in available_channels]
            if missing:
                return {"error": f"Channels not found: {missing}. Available: {available_channels}"}
            target_channels = channels
        else:
            target_channels = available_channels

        stats = {}
        for ch_name in target_channels:
            if p.channels[ch_name].pixels is None:
                stats[ch_name] = {"error": "Failed to read pixel data"}
                continue
            stats[ch_name] = channel_stats(_samples(p, ch_name), ignore_nan)

        result: dict[str, Any] = {
            "file_path": file_path,
            "part_index": part_index,
            "part_name": p.name(),
            "ignore_nan": ignore_nan,
            "stats": stats,
        }
        if _is_deep(p):
            result["note"] = "Deep part: statistics cover all samples of all pixels"
        return result

    def get_sequence_info(
        self,
        directory: str,
        pattern: str = "*.exr",
        max_files: int = 50,
        fps: float = 24.0,
    ) -> dict:
        """Scan a directory for an EXR sequence and check consistency across frames."""
        if not os.path.isdir(directory):
            return {"error": f"Directory not found: {directory}"}
        if not math.isfinite(fps) or fps <= 0:
            return {"error": "fps must be finite and greater than 0"}

        all_files = find_sequence_files(directory, pattern)
        preflight = sequence_preflight(all_files, fps)

        if not all_files:
            return {
                "directory": directory,
                "pattern": pattern,
                "file_count": 0,
                "preflight": preflight,
                "files": [],
                "message": "No matching EXR files found",
            }

        scanned_files = all_files[:max_files]
        truncated = len(all_files) > max_files

        frame_numbers = [n for n in map(frame_number, scanned_files) if n is not None]

        # Use the first file as reference for consistency checks
        reference_info = None
        inconsistencies = []
        files_info: list[dict[str, Any]] = []
        unreadable = []

        for fname in scanned_files:
            fpath = os.path.join(directory, fname)
            try:
                parts = _open(fpath, header_only=True).parts
                if not parts:
                    files_info.append({"filename": fname, "error": "No parts found"})
                    unreadable.append(fname)
                    continue
                p = parts[0]
                width, height = _window_size(p.header)
                info: dict[str, Any] = {
                    "filename": fname,
                    "width": width,
                    "height": height,
                    "channels": sorted(_channel_names(p.header)),
                    "compression": compression_to_str(p.compression()),
                    "file_size_bytes": os.path.getsize(fpath),
                }
                if reference_info is None:
                    reference_info = info.copy()
                else:
                    diffs = []
                    if info["width"] != reference_info["width"] or info["height"] != reference_info["height"]:
                        diffs.append(
                            f"Resolution mismatch: {info['width']}x{info['height']}"
                            f" vs {reference_info['width']}x{reference_info['height']}"
                        )
                    if info["channels"] != reference_info["channels"]:
                        diffs.append("Channel list mismatch")
                    if diffs:
                        inconsistencies.append({"filename": fname, "issues": diffs})
                files_info.append(info)
            except Exception as e:
                files_info.append({"filename": fname, "error": str(e)})
                unreadable.append(fname)

        missing, missing_count = missing_frames(frame_numbers)

        return {
            "directory": directory,
            "pattern": pattern,
            "total_files_found": len(all_files),
            "scanned_files": len(scanned_files),
            "truncated": truncated,
            "frame_range": {
                "start": min(frame_numbers) if frame_numbers else None,
                "end": max(frame_numbers) if frame_numbers else None,
                "count": len(frame_numbers),
                "missing": missing,
                "missing_count": missing_count,
            },
            "reference_info": reference_info,
            "is_consistent": (
                not inconsistencies and not unreadable
                and preflight["group_count"] == 1 and preflight["duplicate_count"] == 0
            ),
            "preflight": preflight,
            "inconsistencies": inconsistencies,
            "unreadable_files": unreadable,
            "files": files_info,
        }

    def compare_channels(
        self,
        file_path_a: str,
        file_path_b: str,
        channels: list[str] | None = None,
        part_index: int = 0,
    ) -> dict:
        """Compare pixel differences between two EXR files, channel by channel."""
        for path in [file_path_a, file_path_b]:
            ok, err = self.validate_file(path)
            if not ok:
                return {"error": err}

        parts_a = _open(file_path_a).parts
        parts_b = _open(file_path_b).parts

        if part_index >= len(parts_a):
            return {"error": f"file_a: part_index {part_index} out of range"}
        if part_index >= len(parts_b):
            return {"error": f"file_b: part_index {part_index} out of range"}

        pa = parts_a[part_index]
        pb = parts_b[part_index]

        channels_a = set(pa.channels.keys())
        channels_b = set(pb.channels.keys())

        only_in_a = sorted(channels_a - channels_b)
        only_in_b = sorted(channels_b - channels_a)
        common = sorted(channels_a & channels_b)

        if channels:
            missing = [c for c in channels if c not in common]
            if missing:
                return {
                    "error": f"Channels not present in both files: {missing}",
                    "channels_only_in_a": only_in_a,
                    "channels_only_in_b": only_in_b,
                }
            compare_list = list(channels)
        else:
            compare_list = common

        size_a = _window_size(pa.header)
        size_b = _window_size(pb.header)
        window_a = _window(pa.header)
        window_b = _window(pb.header)
        size_match = size_a == size_b

        channel_diffs: dict[str, Any] = {}
        if window_a != window_b:
            channel_diffs = {
                "error": (
                    f"dataWindow mismatch, cannot compare pixels: {window_a} vs {window_b}"
                )
            }
        elif _is_deep(pa) != _is_deep(pb):
            channel_diffs = {"error": "Cannot compare a deep part with a flat part"}
        else:
            for ch_name in compare_list:
                ca, cb = pa.channels[ch_name], pb.channels[ch_name]
                if (ca.xSampling, ca.ySampling) != (cb.xSampling, cb.ySampling):
                    channel_diffs[ch_name] = {
                        "error": (
                            f"Sampling differs: ({ca.xSampling}, {ca.ySampling})"
                            f" vs ({cb.xSampling}, {cb.ySampling})"
                        ),
                        "identical": False,
                    }
                    continue
                if _is_deep(pa) and not np.array_equal(
                    _deep_sample_counts(pa, ch_name), _deep_sample_counts(pb, ch_name)
                ):
                    channel_diffs[ch_name] = {"error": "Deep sample counts differ", "identical": False}
                    continue

                arr_a = _samples(pa, ch_name)
                arr_b = _samples(pb, ch_name)

                finite_a = np.isfinite(arr_a)
                finite_b = np.isfinite(arr_b)
                valid_mask = finite_a & finite_b
                same_nonfinite = (np.isnan(arr_a) & np.isnan(arr_b)) | (
                    np.isinf(arr_a) & np.isinf(arr_b) & (arr_a == arr_b)
                )
                nonfinite_mismatch = int(np.count_nonzero(~valid_mask & ~same_nonfinite))
                valid_diff = np.abs(arr_a[valid_mask] - arr_b[valid_mask])

                channel_diffs[ch_name] = {
                    "max_abs_diff": float(np.max(valid_diff)) if valid_diff.size > 0 else None,
                    "mean_abs_diff": float(np.mean(valid_diff)) if valid_diff.size > 0 else None,
                    "rms_diff": float(np.sqrt(np.mean(valid_diff ** 2))) if valid_diff.size > 0 else None,
                    "identical": bool(nonfinite_mismatch == 0 and np.all(valid_diff == 0)),
                    "pixels_compared": int(valid_mask.sum()),
                    "nonfinite_mismatch_count": nonfinite_mismatch,
                }

        return {
            "file_path_a": file_path_a,
            "file_path_b": file_path_b,
            "part_index": part_index,
            "size_a": {"width": size_a[0], "height": size_a[1]},
            "size_b": {"width": size_b[0], "height": size_b[1]},
            "size_match": size_match,
            "data_window_a": list(window_a),
            "data_window_b": list(window_b),
            "channels_only_in_a": only_in_a,
            "channels_only_in_b": only_in_b,
            "common_channels": common,
            "compared_channels": compare_list,
            "channel_diffs": channel_diffs,
        }

    def check_validity(
        self,
        file_path: str,
        check_pixels: bool = True,
        channels: list[str] | None = None,
    ) -> dict:
        """Validate that an EXR can be opened and optionally scan for NaN/Inf pixels."""
        if not os.path.isfile(file_path):
            return {
                "file_path": file_path,
                "valid": False,
                "error": "File not found" if not os.path.exists(file_path) else "Path is not a file",
            }

        try:
            parts = _open(file_path, header_only=not check_pixels).parts
        except Exception as e:
            return {
                "file_path": file_path,
                "valid": False,
                "error": f"Failed to open file: {e}",
            }

        if not parts:
            return {
                "file_path": file_path,
                "valid": False,
                "error": "EXR file contains no parts",
            }

        if channels:
            all_names = {n for p in parts for n in _channel_names(p.header)}
            missing = [c for c in channels if c not in all_names]
            if missing:
                return {
                    "file_path": file_path,
                    "error": f"Channels not found in any part: {missing}. Available: {sorted(all_names)}",
                }

        result: dict[str, Any] = {
            "file_path": file_path,
            "valid": True,
            "part_count": len(parts),
            "file_size_bytes": os.path.getsize(file_path),
        }

        if check_pixels:
            pixel_issues = []
            for i, p in enumerate(parts):
                available = p.channels.keys()
                target = [c for c in channels if c in available] if channels else list(available)
                for ch_name in target:
                    try:
                        arr = _samples(p, ch_name)
                        nan_count = int(np.count_nonzero(np.isnan(arr)))
                        inf_count = int(np.count_nonzero(np.isinf(arr)))
                        if nan_count > 0 or inf_count > 0:
                            pixel_issues.append({
                                "part_index": i,
                                "channel": ch_name,
                                "nan_count": nan_count,
                                "inf_count": inf_count,
                                "total_pixels": arr.size,
                            })
                    except Exception as e:
                        pixel_issues.append({
                            "part_index": i,
                            "channel": ch_name,
                            "error": str(e),
                        })

            result["has_pixel_issues"] = len(pixel_issues) > 0
            result["pixel_issues"] = pixel_issues
        else:
            result["has_pixel_issues"] = None
            result["pixel_issues"] = []

        return result

    # Header keys to carry over when extracting a part.
    # Renderer-specific metadata (husk:*, render times, camera matrices, etc.)
    # is intentionally omitted — the source file retains the full record.
    _EXTRACT_HEADER_KEYS = frozenset({
        "dataWindow", "displayWindow", "pixelAspectRatio",
        "screenWindowCenter", "screenWindowWidth", "lineOrder",
        "compression", "type", "name", "tiles", "chromaticities",
        "colorInteropID", "whiteLuminance", "adoptedNeutral", "multiView", "view",
        "oiio:ColorSpace", "output_colorspace", "typeSemantics",
        "frame", "framesPerSecond", "FramesPerSecond",
    })

    def _essential_header(self, header: dict) -> tuple[dict, bool]:
        out = {k: v for k, v in header.items() if k in self._EXTRACT_HEADER_KEYS}
        tiles = out.get("tiles")
        if tiles is not None and tiles.mode != OpenEXR.LevelMode.ONE_LEVEL:
            # Only level 0 pixels are read, so the output cannot carry MIP/RIP levels.
            one_level = OpenEXR.TileDescription()
            one_level.xSize = tiles.xSize
            one_level.ySize = tiles.ySize
            one_level.mode = OpenEXR.LevelMode.ONE_LEVEL
            out["tiles"] = one_level
            return out, True
        return out, False

    def extract_part(
        self,
        file_path: str,
        part_index: int | None = None,
        part_name: str | None = None,
    ) -> dict:
        """Extract one part from a multi-part EXR and write it as a new single-part EXR.

        Specify the part by part_name or part_index (part_name takes precedence).
        Output path: <source_dir>/<part_name>/<source_filename>
        The output directory must not already exist (non-destructive).
        """
        ok, err = self.validate_file(file_path)
        if not ok:
            return {"error": err}

        parts = _open(file_path).parts

        if part_name is not None:
            matches = [i for i, p in enumerate(parts) if p.name() == part_name]
            if not matches:
                available = [p.name() for p in parts]
                return {"error": f"Part '{part_name}' not found. Available: {available}"}
            resolved_index = matches[0]
        else:
            resolved_index = part_index if part_index is not None else 0
            if resolved_index >= len(parts):
                return {"error": f"part_index {resolved_index} out of range (file has {len(parts)} parts)"}

        src_part = parts[resolved_index]
        part_name = src_part.name()

        if not part_name:
            return {"error": f"Part {resolved_index} has no name; cannot derive an output directory"}
        if part_name in (".", "..") or any(c in part_name for c in '/\\:'):
            return {"error": f"Part name '{part_name}' is not usable as a directory name"}

        src_dir = os.path.dirname(os.path.abspath(file_path))
        src_filename = os.path.basename(file_path)
        output_dir = os.path.join(src_dir, part_name)
        output_path = os.path.join(output_dir, src_filename)

        if os.path.exists(output_dir):
            return {"error": f"Output directory already exists: {output_dir}"}

        header, discarded_tile_levels = self._essential_header(src_part.header)

        os.makedirs(output_dir)
        try:
            new_part = OpenEXR.Part(header, dict(src_part.channels), part_name)
            OpenEXR.File([new_part]).write(output_path)
        except Exception as e:
            # The directory was created by this call, so it is safe to remove with its contents.
            shutil.rmtree(output_dir, ignore_errors=True)
            return {"error": f"Failed to write EXR: {e}"}

        width, height = _window_size(src_part.header)
        return {
            "source_file": file_path,
            "part_index": resolved_index,
            "part_name": part_name,
            "output_path": output_path,
            "channels": list(src_part.channels.keys()),
            "width": width,
            "height": height,
            "discarded_tile_levels": discarded_tile_levels,
            "file_size_bytes": os.path.getsize(output_path),
        }

    def reframe(
        self,
        input_path: str,
        output_path: str,
        target_ratio: float,
        mode: str = "expand",
        anchor: str = "center",
    ) -> dict:
        """Adjust an EXR's aspect ratio by expanding (black borders) or cropping.

        Expand mode adds black (zero) padding to reach target_ratio.
        Crop mode removes pixels from edges to reach target_ratio.
        anchor controls which edge or side is kept as the reference point.
        Every part gets the same transform: a multi-part EXR requires all parts
        to share one displayWindow.
        """
        ok, err = self.validate_file(input_path)
        if not ok:
            return {"error": err}

        same_path = os.path.normcase(os.path.abspath(input_path)) == os.path.normcase(os.path.abspath(output_path))
        if same_path or (os.path.exists(output_path) and os.path.samefile(input_path, output_path)):
            return {"error": "input_path and output_path must refer to different files"}

        if mode not in ("expand", "crop"):
            return {"error": f"mode must be 'expand' or 'crop', got '{mode}'"}

        if anchor not in ("center", "left", "right", "top", "bottom"):
            return {"error": f"anchor must be one of center/left/right/top/bottom, got '{anchor}'"}

        if target_ratio <= 0:
            return {"error": "target_ratio must be positive"}

        parts = _open(input_path).parts

        for i, p in enumerate(parts):
            if _is_deep(p):
                return {"error": f"Part {i}: deep EXR (deepscanline/deeptile) is not supported"}
            if _window(p.header) != _window(p.header, "displayWindow"):
                return {
                    "error": (
                        f"Part {i}: dataWindow {_window(p.header)} differs from displayWindow "
                        f"{_window(p.header, 'displayWindow')} (overscan or cropped data window); "
                        "reframing such parts is not supported"
                    )
                }
            subsampled = [n for n, ch in p.channels.items() if ch.xSampling != 1 or ch.ySampling != 1]
            if subsampled:
                return {"error": f"Part {i}: subsampled channels are not supported: {subsampled}"}

        W, H = _window_size(parts[0].header, "displayWindow")
        current_ratio = W / H

        if abs(current_ratio - target_ratio) < 1e-4:
            return {
                "info": "Image already matches target ratio, no reframing needed",
                "width": W,
                "height": H,
                "ratio": round(current_ratio, 6),
            }

        if mode == "expand":
            change_axis = "x" if current_ratio < target_ratio else "y"
        else:  # crop
            change_axis = "x" if current_ratio > target_ratio else "y"

        if change_axis == "x" and anchor not in ("center", "left", "right"):
            return {"error": f"anchor '{anchor}' is not valid when width changes; use center, left, or right"}
        if change_axis == "y" and anchor not in ("center", "top", "bottom"):
            return {"error": f"anchor '{anchor}' is not valid when height changes; use center, top, or bottom"}

        if change_axis == "x":
            new_W, new_H = round(H * target_ratio), H
        else:
            new_W, new_H = W, round(W / target_ratio)

        if new_W < 1 or new_H < 1:
            return {"error": f"target_ratio {target_ratio} would produce an empty image ({new_W}x{new_H})"}

        def offset(extra: int, low: str, high: str) -> int:
            return 0 if anchor == low else extra if anchor == high else extra // 2

        dx = offset(abs(new_W - W), "left", "right") if change_axis == "x" else 0
        dy = offset(abs(new_H - H), "top", "bottom") if change_axis == "y" else 0

        def transform(arr: np.ndarray) -> np.ndarray:
            if mode == "expand":
                canvas = np.zeros((new_H, new_W) + arr.shape[2:], dtype=arr.dtype)
                canvas[dy:dy + H, dx:dx + W] = arr
                return canvas
            return np.ascontiguousarray(arr[dy:dy + new_H, dx:dx + new_W])

        # dataWindow/displayWindow format: (np.array([xmin, ymin]), np.array([xmax, ymax]))
        new_window = (
            np.array([0, 0], dtype=np.int32),
            np.array([new_W - 1, new_H - 1], dtype=np.int32),
        )
        out_parts = []
        parts_with_discarded_tile_levels = []
        for i, p in enumerate(parts):
            header, discarded_tile_levels = self._essential_header(p.header)
            if discarded_tile_levels:
                parts_with_discarded_tile_levels.append(i)
            header["dataWindow"] = new_window
            header["displayWindow"] = new_window
            channels = {
                name: OpenEXR.Channel(name, transform(ch.pixels), 1, 1, ch.pLinear)
                for name, ch in p.channels.items()
            }
            out_parts.append(OpenEXR.Part(header, channels, p.name()))

        output_dir = os.path.dirname(os.path.abspath(output_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        try:
            with tempfile.TemporaryDirectory(prefix=".reframe-", dir=output_dir) as staging_dir:
                staged = os.path.join(staging_dir, "out.exr")
                OpenEXR.File(out_parts).write(staged)
                file_size_bytes = os.path.getsize(staged)
                os.replace(staged, output_path)
        except Exception as e:
            return {"error": f"Failed to write EXR: {e}"}

        return {
            "input_path": input_path,
            "output_path": output_path,
            "mode": mode,
            "anchor": anchor,
            "original_width": W,
            "original_height": H,
            "original_ratio": round(current_ratio, 6),
            "new_width": new_W,
            "new_height": new_H,
            "new_ratio": round(new_W / new_H, 6),
            "target_ratio": target_ratio,
            "part_count": len(out_parts),
            "parts_with_discarded_tile_levels": parts_with_discarded_tile_levels,
            "channels": {p.name() or str(i): list(p.channels.keys()) for i, p in enumerate(parts)},
            "file_size_bytes": file_size_bytes,
        }
