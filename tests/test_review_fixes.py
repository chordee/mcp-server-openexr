import asyncio
import json
import os
import re
import subprocess
import sys
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from threading import Event, Lock

import imageio_ffmpeg
import numpy as np
import OpenEXR
import OpenImageIO as oiio
import pytest
from mcp import Client, StdioServerParameters, stdio_client

import exr_video_writer
import main
from dpx_reader import DpxReader
from dpx_types import orientation_to_str
from exr_reader import ExrReader
from exr_video_writer import ExrVideoWriter, _color_pipeline
from image_common import frame_number, missing_frames, sort_by_frame_number
from tx_reader import TxReader

EXR = ExrReader()
VIDEO = ExrVideoWriter()
TX = TxReader()
DPX = DpxReader()

def scanline():
    return {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}


def write_rgb(path, h=4, w=8, value=0.5, header=None, alpha=None):
    channels = {c: np.full((h, w), value, np.float32) for c in "RGB"}
    if alpha is not None:
        channels["A"] = np.full((h, w), alpha, np.float32)
    OpenEXR.File({**scanline(), **(header or {})}, channels).write(str(path))
    return str(path)


def window(xmin, ymin, xmax, ymax):
    return (np.array([xmin, ymin], np.int32), np.array([xmax, ymax], np.int32))


def write_multipart(path):
    beauty = OpenEXR.Part(scanline(), {"R": np.ones((4, 4), np.float32)}, "beauty")
    depth = OpenEXR.Part(scanline(), {"Z": np.full((4, 4), 7, np.float32)}, "depth")
    OpenEXR.File([beauty, depth]).write(str(path))
    return str(path)


def write_tiled(path):
    buf = oiio.ImageBuf(oiio.ImageSpec(40, 20, 3, "half"))
    buf.set_write_tiles(16, 16)
    assert buf.write(str(path))
    return str(path)


def tiles(mode=OpenEXR.LevelMode.ONE_LEVEL):
    t = OpenEXR.TileDescription()
    t.xSize, t.ySize, t.mode = 16, 16, mode
    return t


def write_tiled_multipart(path):
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.tiledimage, "tiles": tiles()}
    parts = [
        OpenEXR.Part(dict(hdr), {"R": np.ones((20, 40), np.float16)}, "beauty"),
        OpenEXR.Part(dict(hdr), {"Z": np.full((20, 40), 3, np.float32)}, "depth"),
    ]
    OpenEXR.File(parts).write(str(path))
    return str(path)


def write_mipmapped(path):
    src = path.with_suffix(".src.exr")
    write_rgb(src, h=32, w=64)
    cfg = oiio.ImageSpec()
    cfg.attribute("maketx:fileformatname", "exr")
    assert oiio.ImageBufAlgo.make_texture(oiio.MakeTxTexture, str(src), str(path), cfg)
    assert OpenEXR.File(str(path)).parts[0].header["tiles"].mode != OpenEXR.LevelMode.ONE_LEVEL
    return str(path)


def write_subsampled(path, name="p", sampling=2):
    win = window(0, 0, 7, 7)
    hdr = {**scanline(), "dataWindow": win, "displayWindow": win}
    ch = OpenEXR.Channel("Y", np.ones((8 // sampling, 8 // sampling), np.float32), sampling, sampling, True)
    OpenEXR.File([OpenEXR.Part(hdr, {"Y": ch}, name)]).write(str(path))
    return str(path)


def write_deep(path, value=1.0):
    z = np.empty((2, 3), dtype=object)
    for idx in np.ndindex(z.shape):
        z[idx] = np.array([value, value + 1], np.float32)
    OpenEXR.File({"type": OpenEXR.deepscanline, "compression": OpenEXR.ZIPS_COMPRESSION}, {"Z": z}).write(str(path))
    return str(path)


def video_info(path):
    # ffmpeg exits non-zero when given no output file; only its stream report is wanted.
    proc = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True, check=False)
    return proc.stderr


def decode_rgb(path):
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(reader)
    w, h = meta["size"]
    return [np.frombuffer(f, np.uint8).reshape(h, w, 3) for f in reader]


# ---------- reframe ----------

def test_reframe_refuses_hardlinked_output(tmp_path):
    src = write_rgb(tmp_path / "a.exr")
    link = tmp_path / "b.exr"
    os.link(src, link)
    result = EXR.reframe(src, str(link), 2.0)
    assert "error" in result
    assert OpenEXR.File(src).parts[0].width() == 8


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive filesystem")
def test_reframe_refuses_case_variant_of_input(tmp_path):
    src = write_rgb(tmp_path / "Alias.exr")
    result = EXR.reframe(src, str(tmp_path / "alias.exr"), 4.0)
    assert "error" in result
    assert OpenEXR.File(src).parts[0].width() == 8


def test_reframe_keeps_all_parts(tmp_path):
    src = write_multipart(tmp_path / "mp.exr")
    out = tmp_path / "out.exr"
    result = EXR.reframe(src, str(out), 2.0)
    assert "error" not in result, result
    parts = OpenEXR.File(str(out), separate_channels=True).parts
    assert [p.name() for p in parts] == ["beauty", "depth"]
    assert [p.width() for p in parts] == [8, 8]
    z = parts[1].channels["Z"].pixels
    assert np.all(z[:, 2:6] == 7) and np.all(z[:, :2] == 0)


def test_reframe_tiled(tmp_path):
    out = tmp_path / "out.exr"
    result = EXR.reframe(write_tiled(tmp_path / "t.exr"), str(out), 1.0, "crop")
    assert "error" not in result
    p = OpenEXR.File(str(out)).parts[0]
    assert p.type() == OpenEXR.Storage.tiledimage
    assert (p.width(), p.height()) == (20, 20)


def test_reframe_rejects_overscan(tmp_path):
    src = tmp_path / "os.exr"
    OpenEXR.File(
        {**scanline(), "dataWindow": window(-10, -10, 109, 59), "displayWindow": window(0, 0, 99, 49)},
        {"R": np.ones((70, 120), np.float32)},
    ).write(str(src))
    result = EXR.reframe(str(src), str(tmp_path / "out.exr"), 1.0, "crop")
    assert "displayWindow" in result["error"]


def test_reframe_rejects_empty_result(tmp_path):
    result = EXR.reframe(write_rgb(tmp_path / "a.exr"), str(tmp_path / "o.exr"), 0.01, "crop")
    assert "empty image" in result["error"]


# ---------- extract ----------

def test_extract_tiled_part(tmp_path):
    result = EXR.extract_part(write_tiled_multipart(tmp_path / "t.exr"), part_name="depth")
    assert "error" not in result, result
    out = OpenEXR.File(result["output_path"], separate_channels=True).parts[0]
    assert out.type() == OpenEXR.Storage.tiledimage
    assert np.all(out.channels["Z"].pixels == 3)


def test_reframe_mipmapped_input(tmp_path):
    src = write_mipmapped(tmp_path / "mip.exr")
    reframed = EXR.reframe(src, str(tmp_path / "r.exr"), 1.0, "crop")
    assert "error" not in reframed, reframed
    assert reframed["parts_with_discarded_tile_levels"] == [0]
    out = OpenEXR.File(str(tmp_path / "r.exr")).parts[0]
    assert out.type() == OpenEXR.Storage.tiledimage
    assert out.header["tiles"].mode == OpenEXR.LevelMode.ONE_LEVEL


def test_reframe_keeps_existing_output_if_write_fails(tmp_path, monkeypatch):
    src = write_rgb(tmp_path / "src.exr")
    dst = tmp_path / "dst.exr"
    write_rgb(dst, value=0.75)
    original = dst.read_bytes()

    def broken_write(self, path):
        Path(path).write_bytes(b"partial EXR")
        raise OSError("disk full")

    monkeypatch.setattr(OpenEXR.File, "write", broken_write)
    result = EXR.reframe(src, str(dst), target_ratio=1.0)
    assert "disk full" in result["error"]
    assert dst.read_bytes() == original
    assert not list(tmp_path.glob(".reframe-*"))


def test_rewrites_preserve_interop_metadata(tmp_path):
    src = tmp_path / "src.exr"
    metadata = {
        "colorInteropID": "lin_ap1_scene",
        "multiView": ["left", "right"],
        "framesPerSecond": Fraction(24000, 1001),
        "whiteLuminance": 120.0,
    }
    channels = {name: np.ones((4, 4, 3), np.float32) for name in ("RGB", "right.RGB")}
    OpenEXR.File([OpenEXR.Part({**scanline(), **metadata}, channels, "stereo")]).write(str(src))

    extraction = EXR.extract_part(str(src), part_name="stereo")
    reframe = EXR.reframe(str(src), str(tmp_path / "reframed.exr"), target_ratio=2.0)

    for result in (extraction, reframe):
        assert "error" not in result, result
        header = OpenEXR.File(result["output_path"], header_only=True).header()
        assert {name: header[name] for name in metadata} == metadata


def test_stdio_reframe_rejects_legacy_part_index(tmp_path):
    src = write_multipart(tmp_path / "source.exr")
    dst = tmp_path / "output.exr"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(main.__file__).resolve())],
    )
    arguments = {"input_path": src, "output_path": str(dst), "target_ratio": 2.0}

    async def call_tool():
        async with Client(stdio_client(params), mode="legacy", read_timeout_seconds=10) as client:
            legacy = await client.call_tool("reframe_exr", {**arguments, "part_index": 1})
            assert legacy.is_error
            assert "omit it to reframe every part" in legacy.content[0].text
            assert not dst.exists()
            current = await client.call_tool("reframe_exr", arguments)
            assert not current.is_error, current
            assert len(OpenEXR.File(str(dst), header_only=True).parts) == 2

    asyncio.run(call_tool())


def test_extract_unnamed_part_is_rejected(tmp_path):
    src = write_tiled(tmp_path / "t.exr")
    assert OpenEXR.File(src).parts[0].name() == ""
    result = EXR.extract_part(src, part_index=0)
    assert "no name" in result["error"]
    assert not any(p.is_dir() for p in tmp_path.iterdir())


def test_extract_keeps_subsampling(tmp_path):
    result = EXR.extract_part(write_subsampled(tmp_path / "s.exr", name="luma"), part_name="luma")
    assert "error" not in result, result
    y = OpenEXR.File(result["output_path"], separate_channels=True).parts[0].channels["Y"]
    assert (y.xSampling, y.ySampling, bool(y.pLinear)) == (2, 2, True)


def test_extract_preserves_attributes(tmp_path):
    src = tmp_path / "s.exr"
    chroma = (0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329)
    part = OpenEXR.Part(
        {**scanline(), "chromaticities": chroma},
        {"Y": OpenEXR.Channel("Y", np.ones((4, 8), np.float32), 1, 1, True)},
        "luma",
    )
    OpenEXR.File([part, OpenEXR.Part(scanline(), {"Z": np.ones((4, 8), np.float32)}, "z")]).write(str(src))
    result = EXR.extract_part(str(src), part_name="luma")
    assert "error" not in result, result
    out = OpenEXR.File(result["output_path"], separate_channels=True).parts[0]
    assert "chromaticities" in out.header
    assert bool(out.channels["Y"].pLinear) is True


@pytest.mark.parametrize("name", ["../evil", "a/b", ".."])
def test_extract_rejects_unsafe_part_names(tmp_path, name):
    src = tmp_path / "s.exr"
    parts = [OpenEXR.Part(scanline(), {"R": np.ones((2, 2), np.float32)}, n) for n in (name, "other")]
    OpenEXR.File(parts).write(str(src))
    result = EXR.extract_part(str(src), part_index=0)
    assert "error" in result
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.exr"]


def test_extract_cleans_up_on_failure(tmp_path, monkeypatch):
    src = write_multipart(tmp_path / "mp.exr")

    def boom(self, path):
        with open(path, "wb") as fh:
            fh.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(OpenEXR.File, "write", boom)
    assert "error" in EXR.extract_part(src, part_name="depth")
    monkeypatch.undo()
    assert "error" not in EXR.extract_part(src, part_name="depth")


# ---------- channels, stats, compare, validity ----------

def test_rgb_channels_are_separate(tmp_path):
    src = write_rgb(tmp_path / "a.exr", h=8, w=8)
    assert EXR.get_file_info(src)["parts"][0]["channels"] == ["B", "G", "R"]
    stats = EXR.get_pixel_stats(src, channels=["R"])
    assert stats["stats"]["R"]["pixel_count"] == 64
    assert set(EXR.get_channels(src)["channels"]) == {"R", "G", "B"}


def test_stats_json_is_strict_with_nan(tmp_path):
    src = tmp_path / "n.exr"
    px = np.ones((2, 2), np.float32)
    px[0, 0] = np.nan
    OpenEXR.File(scanline(), {"Z": px}).write(str(src))
    result = EXR.get_pixel_stats(str(src), ignore_nan=False)
    json.dumps(result, allow_nan=False)
    assert result["stats"]["Z"]["nan_count"] == 1


def test_compare_detects_nan_change(tmp_path):
    a = write_rgb(tmp_path / "a.exr")
    b = tmp_path / "b.exr"
    r = np.full((4, 8), 0.5, np.float32)
    r[0, 0] = np.nan
    OpenEXR.File(scanline(), {"R": r, "G": np.full((4, 8), 0.5, np.float32), "B": np.full((4, 8), 0.5, np.float32)}).write(str(b))
    diffs = EXR.compare_channels(a, str(b))["channel_diffs"]
    assert diffs["R"]["identical"] is False
    assert diffs["R"]["nonfinite_mismatch_count"] == 1
    assert diffs["G"]["identical"] is True


def test_compare_nan_on_both_sides_is_identical(tmp_path):
    px = np.array([[np.nan, 1.0]], np.float32)
    for name in "ab":
        OpenEXR.File(scanline(), {"Z": px}).write(str(tmp_path / f"{name}.exr"))
    diffs = EXR.compare_channels(str(tmp_path / "a.exr"), str(tmp_path / "b.exr"))["channel_diffs"]
    assert diffs["Z"]["identical"] is True


def test_compare_rejects_disjoint_data_windows(tmp_path):
    a = write_rgb(tmp_path / "a.exr", header={"dataWindow": window(0, 0, 7, 3), "displayWindow": window(0, 0, 7, 3)})
    b = write_rgb(tmp_path / "b.exr", header={"dataWindow": window(100, 100, 107, 103), "displayWindow": window(0, 0, 7, 3)})
    assert "dataWindow mismatch" in EXR.compare_channels(a, b)["channel_diffs"]["error"]


def test_compare_rejects_different_sampling(tmp_path):
    a = write_subsampled(tmp_path / "a.exr", sampling=2)
    b = write_subsampled(tmp_path / "b.exr", sampling=1)
    diff = EXR.compare_channels(a, b)["channel_diffs"]["Y"]
    assert diff["identical"] is False and "Sampling differs" in diff["error"]


def test_compare_rejects_channel_in_one_file_only(tmp_path):
    a = write_rgb(tmp_path / "a.exr", alpha=1.0)
    b = write_rgb(tmp_path / "b.exr")
    assert "error" in EXR.compare_channels(a, b, channels=["A"])


def test_validity_reports_missing_channel(tmp_path):
    src = tmp_path / "n.exr"
    OpenEXR.File(scanline(), {"Z": np.full((2, 2), np.nan, np.float32)}).write(str(src))
    assert "error" in EXR.check_validity(str(src), channels=["nope"])
    assert EXR.check_validity(str(src), channels=["Z"])["has_pixel_issues"] is True


def test_deep_pixels(tmp_path):
    a = write_deep(tmp_path / "a.exr")
    b = write_deep(tmp_path / "b.exr", value=2.0)
    stats = EXR.get_pixel_stats(a)["stats"]["Z"]
    assert stats["pixel_count"] == 12 and stats["min"] == 1.0 and stats["max"] == 2.0
    assert EXR.check_validity(a)["has_pixel_issues"] is False
    diff = EXR.compare_channels(a, b)["channel_diffs"]["Z"]
    assert diff["identical"] is False and diff["max_abs_diff"] == 1.0


def test_header_tools_do_not_decode_pixels(tmp_path):
    src = write_rgb(tmp_path / "big.exr", h=1024, w=1024)  # 12 MiB of float32 pixels
    for call in (
        lambda: EXR.get_header(src),
        lambda: EXR.get_file_info(src),
        lambda: EXR.check_validity(src, check_pixels=False),
    ):
        tracemalloc.start()
        result = call()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert "error" not in result
        assert peak < 2 * 1024 * 1024


# ---------- sequences ----------

def test_frame_number_parsing():
    assert frame_number("shot.-0005.exr") == -5
    assert frame_number("shot-0005.exr") == 5
    assert frame_number("shot.10.beauty.exr") == 10
    assert sort_by_frame_number(["shot.10.beauty.exr", "shot.2.beauty.exr"]) == ["shot.2.beauty.exr", "shot.10.beauty.exr"]


def test_missing_frames_does_not_scale_with_span():
    tracemalloc.start()
    sample, total = missing_frames([0, 2_000_000])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert sample == list(range(1, 21)) and total == 1_999_999
    assert peak < 1024 * 1024


def test_exr_sequence_scans_in_frame_order(tmp_path):
    for n in (1, 2, 10):
        write_rgb(tmp_path / f"f.{n}.exr")
    result = EXR.get_sequence_info(str(tmp_path), max_files=2)
    assert [f["filename"] for f in result["files"]] == ["f.1.exr", "f.2.exr"]
    assert result["frame_range"]["missing"] == []


def test_negative_frames(tmp_path):
    for n in (-1, 0, 1):
        write_rgb(tmp_path / f"f.{n}.exr")
    result = EXR.get_sequence_info(str(tmp_path))
    assert result["frame_range"]["start"] == -1
    assert result["frame_range"]["missing"] == []


def test_unreadable_files_break_consistency(tmp_path):
    (tmp_path / "f.1.exr").write_bytes(b"not an exr")
    (tmp_path / "f.2.exr").write_bytes(b"not an exr")
    assert EXR.get_sequence_info(str(tmp_path))["is_consistent"] is False
    (tmp_path / "f.1.tx").write_bytes(b"not a tx")
    assert TX.get_sequence_info(str(tmp_path))["is_consistent"] is False


def test_scan_preflight_covers_files_beyond_header_limit(tmp_path):
    for name in ("shot.beauty.1001.exr", "shot.beauty.1003.exr", "shot.mask.1001.exr"):
        write_rgb(tmp_path / name)
    scan = EXR.get_sequence_info(str(tmp_path), max_files=1, fps=25)
    assert scan["scanned_files"] == 1
    assert not scan["is_consistent"]
    preflight = scan["preflight"]
    assert preflight["group_count"] == 2
    assert [g["name"] for g in preflight["groups"]] == ["shot.beauty.{frame}.exr", "shot.mask.{frame}.exr"]
    assert preflight["groups"][0]["missing_frames"] == [1002]
    assert preflight["groups"][0]["estimated_duration_seconds"] == 2 / 25
    assert preflight["groups"][0]["timeline_duration_seconds"] == 3 / 25


def test_tx_scan_reports_duplicate_numbers(tmp_path):
    texture = tmp_path / "coat.1001.tx"
    write_mipmapped(texture)
    (tmp_path / "coat.01001.tx").write_bytes(texture.read_bytes())
    scan = TX.get_sequence_info(str(tmp_path), max_files=1)
    assert not scan["is_consistent"]
    assert scan["preflight"]["group_count"] == 1
    assert scan["preflight"]["groups"][0]["duplicate_frames"] == [1001]


# ---------- video ----------

@pytest.mark.parametrize(("filenames", "message", "group_count", "duplicates"), [
    (("beauty.1001.exr", "mask.1001.exr"), "multiple sequences", 2, []),
    (("beauty.001.exr", "beauty.1.exr"), "duplicate frame numbers", 1, [1]),
])
def test_video_rejects_ambiguous_sequences(tmp_path, filenames, message, group_count, duplicates):
    for name in filenames:
        write_rgb(tmp_path / name)
    dst = tmp_path / "preview.mp4"
    dst.write_bytes(b"previous output")

    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(dst))
    assert message in result["error"]
    assert result["preflight"]["group_count"] == group_count
    assert result["preflight"]["groups"][0]["duplicate_frames"] == duplicates
    assert dst.read_bytes() == b"previous output"


def test_video_reports_gap_and_actual_duration(tmp_path):
    for number in (1001, 1003):
        write_rgb(tmp_path / f"shot.{number}.exr", h=16, w=16)
    dst = tmp_path / "preview.mp4"
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(dst), fps=25)
    assert len(decode_rgb(dst)) == result["frames"] == 2
    assert result["duration_seconds"] == 2 / 25
    assert result["preflight"]["groups"][0]["missing_frames"] == [1002]
    assert result["preflight"]["groups"][0]["timeline_duration_seconds"] == 3 / 25
    assert any("timeline is shortened" in note for note in result["notes"])


def test_cancelled_video_stops_encoder_and_keeps_existing_output(tmp_path, monkeypatch):
    write_rgb(tmp_path / "shot.1001.exr", h=16, w=16)
    dst = tmp_path / "preview.mp4"
    dst.write_bytes(b"previous output")
    encoding = Event()
    resume = Event()
    processes = []
    start = exr_video_writer.VideoCancellation.start

    def record_start(self, cmd, stderr):
        proc = start(self, cmd, stderr)
        processes.append(proc)
        return proc

    def wait_in_frame(*args):
        encoding.set()
        assert resume.wait(10)
        return _color_pipeline(*args)

    monkeypatch.setattr(exr_video_writer.VideoCancellation, "start", record_start)
    monkeypatch.setattr(exr_video_writer, "_color_pipeline", wait_in_frame)

    async def cancel_conversion():
        request = asyncio.create_task(main.exr_sequence_to_video(str(tmp_path), str(dst)))
        try:
            assert await asyncio.to_thread(encoding.wait, 5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            assert await asyncio.to_thread(processes[0].wait, 5) != 0
        finally:
            resume.set()
        async with asyncio.timeout(5):
            while list(tmp_path.glob(".exr2video-*")):
                await asyncio.sleep(0.01)

    asyncio.run(cancel_conversion())
    assert dst.read_bytes() == b"previous output"


def test_video_cancellation_waits_for_publication_lock(tmp_path, monkeypatch):
    cancellation = exr_video_writer.VideoCancellation()
    waiting = Event()
    lock = Lock()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        def __exit__(self, *_):
            lock.release()

    monkeypatch.setattr(cancellation, "_lock", ObservedLock())
    with ThreadPoolExecutor(max_workers=1) as worker:
        with lock:
            result = worker.submit(cancellation.cancel)
            assert waiting.wait(5)
            assert not cancellation.cancelled.is_set()
        result.result(timeout=5)

    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"new output")
    dst = tmp_path / "preview.mp4"
    dst.write_bytes(b"previous output")
    assert not cancellation.publish(str(staged), str(dst))
    assert dst.read_bytes() == b"previous output"


def test_video_skips_mismatched_frame(tmp_path):
    for n, size in ((1, 16), (2, 8), (3, 16)):
        write_rgb(tmp_path / f"f.{n}.exr", h=size, w=size)
    out = tmp_path / "out.mp4"
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(out))
    assert result["frames"] == 2
    assert result["frame_error_count"] == 1
    assert any("f.2.exr" in e for e in result["frame_errors"])
    assert len(decode_rgb(out)) == 2


def test_video_sorts_by_last_number(tmp_path):
    write_rgb(tmp_path / "shot.2.beauty.exr", h=16, w=16, value=0.0)
    write_rgb(tmp_path / "shot.10.beauty.exr", h=16, w=16, value=1.0)
    out = tmp_path / "out.mp4"
    VIDEO.exr_sequence_to_video(str(tmp_path), str(out))
    frames = decode_rgb(out)
    assert frames[0].mean() < 20 and frames[1].mean() > 230


def test_video_failure_keeps_existing_output(tmp_path, monkeypatch):
    # The baseline profile rejects lossless crf=0 at encoder init, after ffmpeg has opened its output.
    monkeypatch.setitem(
        exr_video_writer._CODEC_BASE, "h264",
        ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "baseline"],
    )
    write_rgb(tmp_path / "f.1.exr", h=16, w=16)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"previous")
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(out), crf=0)
    assert "error" in result
    assert out.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.1.exr", "out.mp4"]


def test_video_survives_verbose_ffmpeg(tmp_path, monkeypatch):
    # Debug logging writes far more than a pipe buffer to stderr before encoding ends.
    monkeypatch.setitem(
        exr_video_writer._CODEC_BASE, "h264",
        ["-loglevel", "debug", "-c:v", "libx264", "-pix_fmt", "yuv420p"],
    )
    for n in range(1, 201):
        write_rgb(tmp_path / f"f.{n}.exr", h=16, w=16)
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"))
    assert result["frames"] == 200


def test_video_staging_file_removed_when_publish_fails(tmp_path, monkeypatch):
    write_rgb(tmp_path / "f.1.exr", h=16, w=16)

    def fail_replace(src, dst):
        raise PermissionError("output locked")

    monkeypatch.setattr(exr_video_writer.os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.1.exr"]


def test_video_accepts_layer_name(tmp_path):
    channels = {f"beauty.{c}": np.full((16, 16), 0.5, np.float32) for c in "RGBA"}
    OpenEXR.File(scanline(), channels).write(str(tmp_path / "f.1.exr"))
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mov"), codec="prores_4444", channels=["beauty"])
    assert result["channels"] == ["beauty.R", "beauty.G", "beauty.B", "beauty.A"]
    assert "error" in VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o2.mp4"), channels=["nolayer"])


def test_video_accepts_layer_name_ending_in_rgb(tmp_path):
    channels = {f"lookRGB.{c}": np.full((16, 16), 0.5, np.float32) for c in "RGB"}
    OpenEXR.File(scanline(), channels).write(str(tmp_path / "f.1.exr"))
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"), channels=["lookRGB"])
    assert result["channels"] == ["lookRGB.R", "lookRGB.G", "lookRGB.B"]


def test_video_one_pixel_display_window(tmp_path):
    write_rgb(
        tmp_path / "f.1.exr", h=8, w=2,
        header={"dataWindow": window(0, 0, 1, 7), "displayWindow": window(0, 0, 0, 7)},
    )
    out = tmp_path / "o.mp4"
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(out))
    assert "error" not in result, result
    assert result["output_resolution"] == "2x8"
    assert len(decode_rgb(out)) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_video_output_has_normal_permissions(tmp_path):
    write_rgb(tmp_path / "f.1.exr", h=16, w=16)
    old = os.umask(0o022)
    try:
        VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"))
    finally:
        os.umask(old)
    assert (tmp_path / "o.mp4").stat().st_mode & 0o777 == 0o644


@pytest.mark.skipif(os.name == "nt", reason="Windows MAX_PATH limits the full path, not the name")
def test_video_long_output_name(tmp_path):
    write_rgb(tmp_path / "f.1.exr", h=16, w=16)
    name = "x" * (255 - len(".mp4")) + ".mp4"  # the longest name ext4 allows
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / name))
    assert "error" not in result, result
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.1.exr", name]


def test_video_rejects_subsampled_channel(tmp_path):
    win = window(0, 0, 15, 15)
    chans = {c: OpenEXR.Channel(c, np.ones((8, 8), np.float32), 2, 2) for c in "RGB"}
    OpenEXR.File([OpenEXR.Part({**scanline(), "dataWindow": win, "displayWindow": win}, chans, "p")]).write(
        str(tmp_path / "f.1.exr")
    )
    assert "Subsampled" in VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"))["error"]


def test_video_rejects_wrong_channel_count(tmp_path):
    write_rgb(tmp_path / "f.1.exr", alpha=1.0)
    for chans in (["R", "G"], ["R", "G", "B", "A"]):
        assert "error" in VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"), channels=chans)


def test_prores_4444_keeps_alpha_and_odd_size(tmp_path):
    write_rgb(tmp_path / "f.1.exr", h=15, w=17, alpha=0.5)
    out = tmp_path / "out.mov"
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(out), codec="prores_4444", crf=10)
    assert "error" not in result, result
    assert result["output_resolution"] == "17x15"
    assert "crf ignored for prores_4444" in result["notes"]
    info = video_info(out)
    assert "yuva444p" in info and "17x15" in info


def test_video_uses_display_window(tmp_path):
    write_rgb(
        tmp_path / "f.1.exr", h=24, w=24,
        header={"dataWindow": window(-4, -4, 19, 19), "displayWindow": window(0, 0, 15, 15)},
    )
    result = VIDEO.exr_sequence_to_video(str(tmp_path), str(tmp_path / "o.mp4"))
    assert result["output_resolution"] == "16x16"


def test_acescg_gray_stays_neutral():
    gray = np.full((1, 1, 3), 0.18, np.float32)
    out = _color_pipeline(gray, "acescg", "srgb", "none", 1.0)
    assert out.max() - out.min() <= 1


def test_reinhard_negative_is_black():
    px = np.full((1, 1, 3), -2.0, np.float32)
    assert _color_pipeline(px, "linear", "srgb", "reinhard", 1.0).max() == 0


# ---------- TX / DPX ----------

def test_tx_reports_real_container_format(tmp_path):
    src = tmp_path / "src.exr"
    write_rgb(src, h=16, w=16)
    tx = tmp_path / "t.tx"
    cfg = oiio.ImageSpec()
    cfg.attribute("maketx:fileformatname", "exr")
    assert oiio.ImageBufAlgo.make_texture(oiio.MakeTxTexture, str(src), str(tx), cfg)
    assert TX.get_file_info(str(tx))["format_name"] == "openexr"


def test_tx_stats_json_is_strict(tmp_path):
    src = tmp_path / "n.exr"
    px = np.ones((4, 4), np.float32)
    px[0, 0] = np.inf
    OpenEXR.File(scanline(), {"Z": px}).write(str(src))
    tx = tmp_path / "n.tx"
    assert oiio.ImageBufAlgo.make_texture(oiio.MakeTxTexture, str(src), str(tx), oiio.ImageSpec())
    result = TX.get_pixel_stats(str(tx), ignore_nan=False)
    [z] = result["stats"].values()  # maketx renames a lone channel, so take the only one
    assert "error" not in z and z["inf_count"] == 1
    json.dumps(result, allow_nan=False)


def test_dpx_orientation_names():
    assert orientation_to_str(3) == "right to left, bottom to top"
    assert orientation_to_str(4) == "left to right, bottom to top"
    assert orientation_to_str(7) == "bottom to top, right to left"
    assert orientation_to_str(8) == "bottom to top, left to right"


def write_dpx(path, fmt="uint16", values=None, attrs=None):
    spec = oiio.ImageSpec(4, 4, 3, fmt)
    for k, v in (attrs or {}).items():
        spec.attribute(k, v)
    buf = oiio.ImageBuf(spec)
    if values is not None:
        buf.set_pixels(oiio.ROI(), values)
    assert buf.write(str(path)), oiio.geterror()
    return str(path)


def test_float_dpx_is_not_called_normalized(tmp_path):
    values = np.linspace(-0.5, 1.5, 48, dtype=np.float32).reshape(4, 4, 3)
    src = write_dpx(tmp_path / "f.dpx", "float", values)
    result = DPX.get_pixel_stats(src)
    assert result["stats"]["R"]["min"] < 0
    assert "not normalized" in result["stats_note"]


def test_dpx_temporal_frame_rate(tmp_path):
    src = write_dpx(tmp_path / "t.dpx", attrs={"dpx:TemporalFrameRate": 30.0})
    if DPX.get_header(src)["metadata"].get("dpx:FrameRate"):
        pytest.skip("writer also set dpx:FrameRate")
    assert DPX.get_file_info(src)["frame_rate"] == 30.0


def test_dpx_subimage_out_of_range(tmp_path):
    src = write_dpx(tmp_path / "s.dpx")
    assert DPX.get_file_info(src)["image_element_count"] == 1
    assert re.search(r"out of range", DPX.get_pixel_stats(src, subimage=1)["error"])
