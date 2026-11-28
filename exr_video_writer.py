"""Convert EXR sequences to video using the bundled ffmpeg binary from imageio-ffmpeg."""

import math
import os
import shutil
import subprocess
import tempfile
from contextlib import suppress
from threading import Event, Lock
from typing import Any

import imageio_ffmpeg
import numpy as np
import OpenEXR

from image_common import find_sequence_files, sequence_preflight

_CODEC_BASE = {
    "h264":        ["-c:v", "libx264",   "-pix_fmt", "yuv420p"],
    "h265":        ["-c:v", "libx265",   "-pix_fmt", "yuv420p"],
    "prores_hq":   ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
    "prores_4444": ["-c:v", "prores_ks", "-profile:v", "4"],
}

_DEFAULT_CRF = {"h264": 18, "h265": 20}
_CRF_CODECS = {"h264", "h265"}

_EVEN_DIM_CODECS = {"h264", "h265"}

# ACEScg (AP1) -> linear Rec.709 (ACES / OCIO reference values)
_AP1_TO_REC709 = np.array([
    [ 1.7050509926, -0.6217921206, -0.0832588720],
    [-0.1302564175,  1.1408047366, -0.0105483191],
    [-0.0240033568, -0.1289689761,  1.1529723329],
], dtype=np.float32)

_REC709_TO_AP1 = np.linalg.inv(_AP1_TO_REC709).astype(np.float32)

_VALID_COLORSPACES = ("linear", "acescg", "srgb")


def _resolve_channels(
    available: set[str],
    requested: list[str] | None,
) -> tuple[tuple[list[str], str | None] | None, str | None]:
    """Return ((rgb_names, alpha_name), None) or (None, error_str).

    requested: None (auto-detect), 3 names, or 1 packed name such as 'RGBA', 'beauty.RGB',
    or a bare layer name such as 'beauty' (beauty.R/G/B, plus beauty.A when present).
    """
    if requested is None:
        for r, g, b, a in (("R", "G", "B", "A"), ("r", "g", "b", "a")):
            if {r, g, b} <= available:
                return ([r, g, b], a if a in available else None), None
        return None, f"Could not auto-detect RGB channels. Available: {sorted(available)}"

    if len(requested) == 3:
        names, alpha = list(requested), None
    elif len(requested) == 1:
        packed = requested[0]
        candidates = []
        suffix = next((s for s in ("RGBA", "rgba", "RGB", "rgb") if packed.endswith(s)), None)
        if suffix:
            candidates.append((packed[: -len(suffix)], suffix))
        # A layer named e.g. 'lookRGB' also ends in RGB, so the bare-layer reading is always a fallback.
        layer = packed + "."
        candidates.append((layer, "RGBA" if layer + "A" in available else "RGB"))

        def expand(prefix: str, letters: str) -> tuple[list[str], str | None]:
            return [prefix + c for c in letters[:3]], (prefix + letters[3] if len(letters) == 4 else None)

        expanded = [expand(p, letters) for p, letters in candidates]
        names, alpha = next(
            (e for e in expanded if all(n in available for n in e[0] + ([e[1]] if e[1] else []))),
            expanded[0],
        )
    else:
        return None, f"channels must be 3 names or 1 packed RGB/RGBA or layer name, got {len(requested)}"

    missing = [n for n in names + ([alpha] if alpha else []) if n not in available]
    if missing:
        return None, f"Channels not found: {missing}. Available: {sorted(available)}"
    return (names, alpha), None


def _display_canvas(part: OpenEXR.Part, name: str) -> np.ndarray:
    """Place a channel's dataWindow pixels on a zero canvas the size of the displayWindow."""
    ch = part.channels[name]
    if ch.xSampling != 1 or ch.ySampling != 1:
        raise ValueError(f"channel '{name}' is subsampled ({ch.xSampling}, {ch.ySampling}); not supported")
    (dx0, dy0), (dx1, dy1) = part.header["dataWindow"]
    (wx0, wy0), (wx1, wy1) = part.header["displayWindow"]
    px = np.asarray(ch.pixels, dtype=np.float32)
    canvas = np.zeros((int(wy1 - wy0 + 1), int(wx1 - wx0 + 1)), dtype=np.float32)

    x0, y0 = max(dx0, wx0), max(dy0, wy0)
    x1, y1 = min(dx1, wx1), min(dy1, wy1)
    if x0 <= x1 and y0 <= y1:
        canvas[y0 - wy0:y1 - wy0 + 1, x0 - wx0:x1 - wx0 + 1] = px[y0 - dy0:y1 - dy0 + 1, x0 - dx0:x1 - dx0 + 1]
    return canvas


def _apply_matrix(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    return (rgb.reshape(-1, 3) @ matrix.T).reshape(h, w, 3).astype(np.float32)


def _srgb_decode(rgb: np.ndarray) -> np.ndarray:
    """sRGB gamma → linear light."""
    rgb = rgb.astype(np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((np.maximum(rgb, 0.04045) + 0.055) / 1.055) ** 2.4)


def _srgb_encode(rgb: np.ndarray) -> np.ndarray:
    """Linear light → sRGB gamma."""
    rgb = rgb.astype(np.float32)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * (rgb ** (1.0 / 2.4)) - 0.055)


def _color_pipeline(
    rgb: np.ndarray,
    input_colorspace: str,
    output_colorspace: str,
    tonemap: str,
    exposure: float,
) -> np.ndarray:
    """Convert (H, W, 3) float32 from input_colorspace to output_colorspace → uint8.

    Pipeline:
    1. Decode input gamma / primaries → linear Rec.709 working space
    2. Apply exposure
    3. Apply tone mapping
    4. Convert primaries to output space
    5. Encode output gamma
    6. Clamp [0, 1] → uint8
    """
    if input_colorspace == "srgb":
        rgb = _srgb_decode(rgb)
    elif input_colorspace == "acescg":
        rgb = _apply_matrix(rgb, _AP1_TO_REC709)

    rgb = rgb * float(exposure)

    if tonemap == "reinhard":
        # x/(1+x) has a pole at -1, so negative values are clamped first.
        rgb = np.maximum(rgb, 0.0)
        rgb = rgb / (1.0 + rgb)

    if output_colorspace == "acescg":
        rgb = _apply_matrix(rgb, _REC709_TO_AP1)

    rgb = np.clip(np.nan_to_num(rgb, nan=0.0), 0.0, 1.0)
    if output_colorspace == "srgb":
        rgb = _srgb_encode(rgb)

    return (rgb * 255.0).round().astype(np.uint8)


class VideoCancellation:
    """Stop the encoder on request cancellation and guard the final replacement."""

    def __init__(self) -> None:
        self.cancelled = Event()
        self._lock = Lock()
        self._process: subprocess.Popen[bytes] | None = None

    def cancel(self) -> None:
        with self._lock:
            self.cancelled.set()
            if self._process is not None and self._process.poll() is None:
                with suppress(ProcessLookupError):
                    self._process.kill()

    def start(self, cmd: list[str], stderr: int) -> subprocess.Popen[bytes] | None:
        with self._lock:
            if self.cancelled.is_set():
                return None
            self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr)
            return self._process

    def publish(self, staged: str, destination: str) -> bool:
        with self._lock:
            if self.cancelled.is_set():
                return False
            os.replace(staged, destination)
            return True


class ExrVideoWriter:
    def exr_sequence_to_video(
        self,
        directory: str,
        output_path: str,
        pattern: str = "*.exr",
        fps: float = 24.0,
        codec: str = "h264",
        crf: int | None = None,
        input_colorspace: str = "linear",
        output_colorspace: str = "srgb",
        tonemap: str = "none",
        exposure: float = 1.0,
        scale: float = 1.0,
        channels: list[str] | None = None,
        part_index: int = 0,
        *,
        cancellation: VideoCancellation | None = None,
    ) -> dict:
        cancellation = cancellation if cancellation is not None else VideoCancellation()
        if cancellation.cancelled.is_set():
            return {"error": "Video conversion cancelled"}

        if not os.path.isdir(directory):
            return {"error": f"Directory not found: {directory}"}

        if codec not in _CODEC_BASE:
            return {"error": f"codec must be one of {list(_CODEC_BASE.keys())}, got '{codec}'"}

        notes = []
        if crf is not None:
            if not (0 <= crf <= 51):
                return {"error": f"crf must be between 0 and 51, got {crf}"}
            if codec not in _CRF_CODECS:
                notes.append(f"crf ignored for {codec}")
                crf = None
        effective_crf = crf if crf is not None else _DEFAULT_CRF.get(codec)

        if input_colorspace not in _VALID_COLORSPACES:
            return {"error": f"input_colorspace must be one of {_VALID_COLORSPACES}, got '{input_colorspace}'"}
        if output_colorspace not in _VALID_COLORSPACES:
            return {"error": f"output_colorspace must be one of {_VALID_COLORSPACES}, got '{output_colorspace}'"}

        if tonemap not in ("none", "reinhard"):
            return {"error": f"tonemap must be 'none' or 'reinhard', got '{tonemap}'"}

        if scale <= 0:
            return {"error": "scale must be greater than 0"}
        if not math.isfinite(fps) or fps <= 0:
            return {"error": "fps must be finite and greater than 0"}

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if not os.path.isdir(out_dir):
            return {"error": f"Output directory does not exist: {out_dir}"}

        sorted_files = find_sequence_files(directory, pattern)
        if not sorted_files:
            return {"error": f"No files found matching '{pattern}' in {directory}"}

        preflight = sequence_preflight(sorted_files, fps)
        if preflight["group_count"] != 1:
            return {"error": "Pattern matches multiple sequences; select one with a narrower pattern", "preflight": preflight}
        if preflight["duplicate_count"]:
            return {"error": "Sequence contains duplicate frame numbers", "preflight": preflight}
        if preflight["groups"][0]["missing_count"]:
            notes.append("Missing frame numbers are skipped; the output timeline is shortened")

        try:
            f0 = OpenEXR.File(os.path.join(directory, sorted_files[0]), separate_channels=True, header_only=True)
            if part_index >= len(f0.parts):
                return {"error": f"part_index {part_index} out of range (file has {len(f0.parts)} parts)"}
            h0 = f0.parts[part_index].header
            resolved, err = _resolve_channels({c.name for c in h0["channels"]}, channels)
            if resolved is None:
                return {"error": err}
            rgb_names, alpha_name = resolved
            if codec != "prores_4444":
                alpha_name = None
            subsampled = [
                c.name for c in h0["channels"]
                if c.name in rgb_names + [alpha_name] and (c.xSampling != 1 or c.ySampling != 1)
            ]
            if subsampled:
                return {"error": f"Subsampled channels are not supported: {subsampled}"}
            (wx0, wy0), (wx1, wy1) = h0["displayWindow"]
            W, H = int(wx1 - wx0 + 1), int(wy1 - wy0 + 1)
        except Exception as e:
            return {"error": f"Failed to read first frame '{sorted_files[0]}': {e}"}

        use_alpha = alpha_name is not None
        if codec == "prores_4444" and alpha_name is None and channels is None:
            notes.append("no alpha channel found; encoding without alpha")

        if codec in _EVEN_DIM_CODECS:
            # Crop odd sizes to even, except 1 px: the scale filter below then produces a valid size.
            enc_W = W - (W % 2) if W > 1 else W
            enc_H = H - (H % 2) if H > 1 else H
        else:
            enc_W, enc_H = W, H

        out_W = max(2, round(enc_W * scale))
        out_H = max(2, round(enc_H * scale))
        if codec in _EVEN_DIM_CODECS:
            out_W -= out_W % 2
            out_H -= out_H % 2

        vf_args = []
        if (out_W, out_H) != (enc_W, enc_H):
            vf_args = ["-vf", f"scale={out_W}:{out_H}"]

        if enc_W != W or enc_H != H:
            notes.append(f"input cropped to {enc_W}x{enc_H} (even dimensions required)")
        if (out_W, out_H) != (round(enc_W * scale), round(enc_H * scale)) and min(enc_W, enc_H) == 1:
            notes.append(f"output scaled to {out_W}x{out_H} (encoder minimum is 2 px)")
        if out_W != round(enc_W * scale) or out_H != round(enc_H * scale):
            notes.append(f"output adjusted to {out_W}x{out_H} (even dimensions required)")

        codec_args = list(_CODEC_BASE[codec])
        if codec == "prores_4444":
            codec_args += ["-pix_fmt", "yuva444p10le" if use_alpha else "yuv444p10le"]
        if effective_crf is not None:
            codec_args += ["-crf", str(effective_crf)]

        # A private staging directory per call, beside the output so os.replace stays on one
        # filesystem. ffmpeg creates the file itself, so it gets normal permissions, and the short
        # name keeps the output extension because ffmpeg picks the container from it.
        staging_dir = tempfile.mkdtemp(prefix=".exr2video-", dir=out_dir)
        partial_path = os.path.join(staging_dir, "out" + os.path.splitext(output_path)[1])
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{enc_W}x{enc_H}",
                "-r", str(fps),
                "-pix_fmt", "rgba" if use_alpha else "rgb24",
                "-i", "pipe:0",
                *vf_args,
                *codec_args,
                partial_path,
            ]

            frames_written = 0
            frame_errors = []
            pipe_broken = False

            # stderr goes to a file: a pipe left unread until the end can fill and deadlock ffmpeg.
            with tempfile.TemporaryFile() as stderr_file:
                proc = cancellation.start(cmd, stderr_file.fileno())
                if proc is None:
                    return {"error": "Video conversion cancelled"}
                stdin = proc.stdin
                assert stdin is not None
                try:
                    for fname in sorted_files:
                        if cancellation.cancelled.is_set():
                            break
                        fpath = os.path.join(directory, fname)
                        try:
                            part = OpenEXR.File(fpath, separate_channels=True).parts[part_index]
                            (x0, y0), (x1, y1) = part.header["displayWindow"]
                            if (int(x1 - x0 + 1), int(y1 - y0 + 1)) != (W, H):
                                frame_errors.append(
                                    f"{fname}: displayWindow {x1 - x0 + 1}x{y1 - y0 + 1} differs from first frame {W}x{H}; skipped"
                                )
                                continue
                            rgb = np.stack([_display_canvas(part, n) for n in rgb_names], axis=-1)
                            frame = _color_pipeline(rgb, input_colorspace, output_colorspace, tonemap, exposure)
                            if alpha_name is not None:
                                alpha = np.clip(np.nan_to_num(_display_canvas(part, alpha_name)), 0.0, 1.0)
                                frame = np.concatenate(
                                    [frame, (alpha * 255.0).round().astype(np.uint8)[..., None]], axis=-1
                                )
                        except Exception as e:
                            frame_errors.append(f"{fname}: {e}")
                            continue

                        try:
                            stdin.write(np.ascontiguousarray(frame[:enc_H, :enc_W]).tobytes())
                        except OSError:
                            pipe_broken = True
                            break
                        frames_written += 1

                    try:
                        stdin.close()
                    except OSError:
                        pipe_broken = True
                    proc.wait()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()

                if cancellation.cancelled.is_set():
                    return {"error": "Video conversion cancelled"}
                stderr_file.seek(0)
                stderr_text = stderr_file.read().decode(errors="replace")

            if proc.returncode != 0 or pipe_broken or frames_written == 0:
                result: dict[str, Any] = {
                    "error": "ffmpeg encoding failed" if proc.returncode != 0 or pipe_broken else "No frames could be encoded",
                    "stderr": stderr_text[-2000:],
                }
                if frame_errors:
                    result["frame_errors"] = frame_errors[:10]
                    result["frame_error_count"] = len(frame_errors)
                return result

            if not cancellation.publish(partial_path, output_path):
                return {"error": "Video conversion cancelled"}

            result = {
                "output_path": output_path,
                "frames": frames_written,
                "input_resolution": f"{enc_W}x{enc_H}",
                "output_resolution": f"{out_W}x{out_H}",
                "fps": fps,
                "duration_seconds": frames_written / fps,
                "preflight": preflight,
                "codec": codec,
                "crf": effective_crf,
                "input_colorspace": input_colorspace,
                "output_colorspace": output_colorspace,
                "tonemap": tonemap,
                "exposure": exposure,
                "scale": scale,
                "channels": rgb_names + ([alpha_name] if use_alpha else []),
            }
            if notes:
                result["notes"] = notes
            if frame_errors:
                result["frame_errors"] = frame_errors[:10]
                result["frame_error_count"] = len(frame_errors)
            return result
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
