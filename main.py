"""MCP tool definitions for the OpenEXR server."""

import asyncio
from importlib.metadata import version
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from dpx_reader import DpxReader
from exr_reader import ExrReader
from exr_video_writer import ExrVideoWriter, VideoCancellation
from tx_reader import TxReader

mcp = MCPServer("mcp-server-openexr", version=version("mcp-server-openexr"))
EXR = ExrReader()
VIDEO = ExrVideoWriter()
TX = TxReader()
DPX = DpxReader()


async def _handle_errors(coro):
    """Wrap a coroutine and convert exceptions into error dicts."""
    try:
        return await coro
    except FileNotFoundError as e:
        return {"error": "FileNotFoundError", "message": str(e)}
    except Exception as e:
        return {"error": type(e).__name__, "message": str(e)}


@mcp.tool()
async def get_exr_info(
    file_path: Annotated[str, Field(description="Absolute path to the EXR file")],
) -> dict:
    """
    Return basic EXR file info: resolution, part count, channel list, and compression.
    Good starting point for exploring an unfamiliar EXR file.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.get_file_info, file_path)
    )


@mcp.tool()
async def get_exr_header(
    file_path: Annotated[str, Field(description="Absolute path to the EXR file")],
    part_index: Annotated[int, Field(description="Part index (0-based)", ge=0)] = 0,
) -> dict:
    """
    Return all header attributes for the given part, including custom metadata
    such as Houdini render settings and color space information.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.get_header, file_path, part_index)
    )


@mcp.tool()
async def get_exr_channels(
    file_path: Annotated[str, Field(description="Absolute path to the EXR file")],
    part_index: Annotated[int, Field(description="Part index (0-based)", ge=0)] = 0,
) -> dict:
    """
    Return channel details for the given part: pixel type (HALF/FLOAT/UINT) and sampling.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.get_channels, file_path, part_index)
    )


@mcp.tool()
async def get_exr_pixel_stats(
    file_path: Annotated[str, Field(description="Absolute path to the EXR file")],
    channels: Annotated[
        list[str] | None,
        Field(description="Channel names to compute stats for; null means all channels")
    ] = None,
    part_index: Annotated[int, Field(description="Part index (0-based)", ge=0)] = 0,
    ignore_nan: Annotated[bool, Field(description="Exclude NaN/Inf values from statistics")] = True,
) -> dict:
    """
    Compute pixel statistics per channel: min, max, mean, percentiles (p25/p50/p75/p95),
    and NaN/Inf pixel counts. Useful for QC and brightness analysis.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.get_pixel_stats, file_path, channels, part_index, ignore_nan)
    )


@mcp.tool()
async def get_exr_sequence_info(
    directory: Annotated[str, Field(description="Directory containing the EXR sequence")],
    pattern: Annotated[str, Field(description="Filename glob pattern, e.g. '*.exr' or 'beauty.*.exr'")] = "*.exr",
    max_files: Annotated[int, Field(description="Maximum number of files to scan", ge=1, le=500)] = 50,
    fps: Annotated[float, Field(description="Frames per second for duration estimates", gt=0, allow_inf_nan=False)] = 24.0,
) -> dict:
    """
    Scan a directory for an EXR sequence. Reports frame range, missing frames,
    and any inconsistencies in resolution or channels across frames. Preflight groups
    all matching filenames and reports duplicate frame numbers and estimated durations.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.get_sequence_info, directory, pattern, max_files, fps)
    )


@mcp.tool()
async def compare_exr_channels(
    file_path_a: Annotated[str, Field(description="Absolute path to the first EXR file")],
    file_path_b: Annotated[str, Field(description="Absolute path to the second EXR file")],
    channels: Annotated[
        list[str] | None,
        Field(description="Channel names to compare; null means all common channels")
    ] = None,
    part_index: Annotated[int, Field(description="Part index (0-based)", ge=0)] = 0,
) -> dict:
    """
    Compare channels between two EXR files. Reports max, mean, and RMS differences.
    Useful for QC between different render versions.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.compare_channels, file_path_a, file_path_b, channels, part_index)
    )


@mcp.tool()
async def check_exr_validity(
    file_path: Annotated[str, Field(description="Absolute path to the EXR file")],
    check_pixels: Annotated[bool, Field(description="Scan pixel data to detect NaN/Inf")] = True,
    channels: Annotated[
        list[str] | None,
        Field(description="Channels to scan; null means all channels. Use this to limit I/O.")
    ] = None,
) -> dict:
    """
    Validate that an EXR file can be opened and optionally scan for NaN/Inf pixels.
    By default scans all channels; specify channels to reduce I/O on large files.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.check_validity, file_path, check_pixels, channels)
    )


@mcp.tool()
async def extract_exr_part(
    file_path: Annotated[str, Field(description="Absolute path to the source EXR file")],
    part_name: Annotated[
        str | None,
        Field(description="Name of the part to extract (e.g. 'C', 'AO'). Takes precedence over part_index.")
    ] = None,
    part_index: Annotated[
        int | None,
        Field(description="Index of the part to extract (0-based). Used when part_name is not specified.", ge=0)
    ] = None,
) -> dict:
    """
    Extract a single part from a multi-part EXR and save it as a new single-part EXR file.

    Specify the target part by name (e.g. 'C', 'AO') or by index. Name takes precedence.
    Output is written to <source_dir>/<part_name>/<source_filename>.
    The output directory must not already exist (non-destructive).
    Only essential header attributes are carried over; renderer-specific metadata
    (render times, camera matrices, etc.) is omitted since the source file retains
    the full record.
    For tiled images, the result reports whether lower-resolution tile levels were discarded.
    """
    return await _handle_errors(
        asyncio.to_thread(EXR.extract_part, file_path, part_index, part_name)
    )


@mcp.tool()
async def exr_sequence_to_video(
    directory: Annotated[str, Field(description="Directory containing the EXR sequence")],
    output_path: Annotated[str, Field(description="Absolute path for the output video file (.mp4 or .mov)")],
    pattern: Annotated[str, Field(description="Filename glob pattern, e.g. '*.exr' or 'beauty.*.exr'")] = "*.exr",
    fps: Annotated[float, Field(description="Frames per second", gt=0, allow_inf_nan=False)] = 24.0,
    codec: Annotated[
        str,
        Field(description="Video codec: 'h264' (mp4), 'h265' (mp4), 'prores_hq' (mov), 'prores_4444' (mov)")
    ] = "h264",
    crf: Annotated[
        int | None,
        Field(description="CRF quality for h264/h265 (0–51, lower = better quality / larger file). null uses defaults: h264=18, h265=20. Ignored for prores codecs.", ge=0, le=51)
    ] = None,
    input_colorspace: Annotated[
        str,
        Field(description="Color space of the source EXR: 'linear' (Rec.709 linear), 'acescg' (AP1 linear), 'srgb' (gamma-encoded)")
    ] = "linear",
    output_colorspace: Annotated[
        str,
        Field(description="Output RGB encoding for a review proxy: 'srgb' (default), 'linear' (Rec.709 linear), or 'acescg' (AP1 linear)")
    ] = "srgb",
    tonemap: Annotated[
        str,
        Field(description="HDR tone compression operator applied before output: 'none' (clamp only, default), 'reinhard' (soft roll-off x/(1+x))")
    ] = "none",
    exposure: Annotated[float, Field(description="Exposure multiplier applied before tone mapping", gt=0)] = 1.0,
    scale: Annotated[float, Field(description="Output resolution scale relative to input (e.g. 0.5 = 50%, 2.0 = 200%)", gt=0)] = 1.0,
    channels: Annotated[
        list[str] | None,
        Field(description=(
            "Channel names for RGB output. null = auto-detect. "
            "Use 3 separate names (e.g. ['R','G','B'] or ['beauty.R','beauty.G','beauty.B']) "
            "or 1 packed name ending in RGB/RGBA (e.g. ['RGBA'] or ['beauty.RGBA']), "
            "or 1 layer name (e.g. ['beauty'] for beauty.R/G/B, plus beauty.A when present). "
            "The A of a packed or layer name is used as alpha for prores_4444."
        ))
    ] = None,
    part_index: Annotated[int, Field(description="Part index to read (0-based)", ge=0)] = 0,
) -> dict:
    """
    Convert an EXR image sequence to video (mp4 or mov).

    Reads RGB channels from each EXR frame, applies color space conversion, and encodes
    with the bundled ffmpeg binary — no external ffmpeg installation needed.

    Color pipeline: decode input gamma/primaries → Rec.709 linear working space
    → exposure → tonemap → convert to output primaries → encode output gamma → uint8.
    RGB is clamped to 0–1 and quantized before encoding, including for ProRes.
    The selected output color space is reported in the result; color tags are not set explicitly.

    Codec options:
    - h264: H.264, .mp4 — widely compatible, good for dailies and review
    - h265: H.265, .mp4 — better compression, requires modern player support
    - prores_hq: Apple ProRes HQ, .mov — review proxy
    - prores_4444: Apple ProRes 4444, .mov — review proxy with optional alpha. Alpha is encoded when auto-detection
      finds an A channel or channels names a packed RGBA or layer with .A; three explicit
      channel names (R, G, B) produce video without alpha.

    Typical usage:
    - ACEScg EXR → sRGB review video: input_colorspace='acescg', output_colorspace='srgb'
    - Linear EXR → sRGB review video: input_colorspace='linear', output_colorspace='srgb'
    - sRGB EXR → sRGB review video: input_colorspace='srgb', output_colorspace='srgb'

    Use tonemap='reinhard' when the source has HDR values well above 1.0.
    Frames are sorted by the last numeric run in the filename (e.g. frame.0001.exr, shot.10.beauty.exr).
    The pattern must select one sequence with unique frame numbers. Missing frames are skipped;
    preflight reports the duration estimate with and without the gaps.
    Each frame is rendered at its displayWindow size; frames whose displayWindow differs from
    the first frame are skipped. frame_errors lists at most 10 skipped frames and
    frame_error_count gives the total. The output file is only replaced
    after ffmpeg succeeds. Cancellation before replacement leaves the existing output in place.
    """
    cancellation = VideoCancellation()
    try:
        return await _handle_errors(
            asyncio.to_thread(
                VIDEO.exr_sequence_to_video,
                directory, output_path, pattern, fps, codec, crf,
                input_colorspace, output_colorspace, tonemap, exposure, scale, channels, part_index,
                cancellation=cancellation,
            )
        )
    except asyncio.CancelledError:
        cancellation.cancel()
        raise


@mcp.tool()
async def get_dpx_info(
    file_path: Annotated[str, Field(description="Absolute path to the DPX file")],
) -> dict:
    """
    Return basic DPX file info: resolution, image element count, channel list, pixel format,
    bit depth, transfer characteristic, colorimetric, packing, timecode, and input device.
    Good starting point for inspecting a DPX frame from a film scan or digital camera.
    """
    return await _handle_errors(
        asyncio.to_thread(DPX.get_file_info, file_path)
    )


@mcp.tool()
async def get_dpx_header(
    file_path: Annotated[str, Field(description="Absolute path to the DPX file")],
    subimage: Annotated[int, Field(description="Image element index (0-based) for multi-element DPX", ge=0)] = 0,
) -> dict:
    """
    Return all header metadata for the DPX file, including DPX-specific fields
    such as transfer characteristic, colorimetric, input device, frame position,
    timecode, and signal standard.
    """
    return await _handle_errors(
        asyncio.to_thread(DPX.get_header, file_path, subimage)
    )


@mcp.tool()
async def get_dpx_pixel_stats(
    file_path: Annotated[str, Field(description="Absolute path to the DPX file")],
    channels: Annotated[
        list[str] | None,
        Field(description="Channel names to compute stats for; null means all channels")
    ] = None,
    ignore_nan: Annotated[bool, Field(description="Exclude NaN/Inf values from statistics")] = True,
    subimage: Annotated[int, Field(description="Image element index (0-based) for multi-element DPX", ge=0)] = 0,
) -> dict:
    """
    Compute pixel statistics per channel: min, max, mean, percentiles (p25/p50/p75/p95),
    and NaN/Inf pixel counts. Integer DPX (e.g. 10-bit Cineon log) is normalized to 0-1;
    floating-point DPX is reported as-is. See the stats_note field for details.
    """
    return await _handle_errors(
        asyncio.to_thread(DPX.get_pixel_stats, file_path, channels, ignore_nan, subimage)
    )


@mcp.tool()
async def get_tx_info(
    file_path: Annotated[str, Field(description="Absolute path to the TX file")],
) -> dict:
    """
    Return basic TX file info: resolution, MIP pyramid, channel list, tile size,
    color space, and compression. Good starting point for inspecting a maketx texture.
    """
    return await _handle_errors(
        asyncio.to_thread(TX.get_file_info, file_path)
    )


@mcp.tool()
async def get_tx_header(
    file_path: Annotated[str, Field(description="Absolute path to the TX file")],
    mip_level: Annotated[int, Field(description="MIP level to read (0 = full resolution)", ge=0)] = 0,
) -> dict:
    """
    Return all metadata attributes for the given MIP level, including color space,
    texture format, software tag, and any custom maketx/Arnold metadata.
    """
    return await _handle_errors(
        asyncio.to_thread(TX.get_header, file_path, mip_level)
    )


@mcp.tool()
async def get_tx_channels(
    file_path: Annotated[str, Field(description="Absolute path to the TX file")],
    mip_level: Annotated[int, Field(description="MIP level to read (0 = full resolution)", ge=0)] = 0,
) -> dict:
    """
    Return channel details for the TX file: channel names, pixel types (HALF/FLOAT/UINT8),
    and tiling information. Channels are identical across all MIP levels.
    """
    return await _handle_errors(
        asyncio.to_thread(TX.get_channels, file_path, mip_level)
    )


@mcp.tool()
async def get_tx_pixel_stats(
    file_path: Annotated[str, Field(description="Absolute path to the TX file")],
    channels: Annotated[
        list[str] | None,
        Field(description="Channel names to compute stats for; null means all channels")
    ] = None,
    mip_level: Annotated[
        int,
        Field(description="MIP level to sample (0 = full resolution, higher = smaller/faster)", ge=0)
    ] = 0,
    ignore_nan: Annotated[bool, Field(description="Exclude NaN/Inf values from statistics")] = True,
) -> dict:
    """
    Compute pixel statistics per channel at the specified MIP level: min, max, mean,
    percentiles (p25/p50/p75/p95), and NaN/Inf counts. Use a higher MIP level
    (e.g. mip_level=4) for fast approximate statistics on large textures.
    """
    return await _handle_errors(
        asyncio.to_thread(TX.get_pixel_stats, file_path, channels, mip_level, ignore_nan)
    )


@mcp.tool()
async def get_tx_sequence_info(
    directory: Annotated[str, Field(description="Directory containing the TX sequence")],
    pattern: Annotated[str, Field(description="Filename glob pattern, e.g. '*.tx' or 'diffuse.*.tx'")] = "*.tx",
    max_files: Annotated[int, Field(description="Maximum number of files to scan", ge=1, le=500)] = 50,
) -> dict:
    """
    Scan a directory for a TX texture sequence. Reports frame range, missing frames,
    and inconsistencies in resolution, channels, MIP level count, or tile size across frames.
    Preflight groups all matching filenames and reports duplicate frame numbers.
    """
    return await _handle_errors(
        asyncio.to_thread(TX.get_sequence_info, directory, pattern, max_files)
    )


@mcp.tool()
async def reframe_exr(
    input_path: Annotated[str, Field(description="Absolute path to the source EXR file")],
    output_path: Annotated[str, Field(description="Absolute path for the output EXR file (must differ from input)")],
    target_ratio: Annotated[float, Field(description="Target aspect ratio as width/height (e.g. 1.7778 for 16:9, 2.35, 1.85)", gt=0)],
    mode: Annotated[
        str,
        Field(description="'expand' adds black borders to reach target ratio; 'crop' removes pixels from edges")
    ] = "expand",
    anchor: Annotated[
        str,
        Field(description=(
            "Reference point for the operation. Default 'center'. "
            "When width changes: 'left', 'center', 'right'. "
            "When height changes: 'top', 'center', 'bottom'."
        ))
    ] = "center",
    part_index: Annotated[
        int | None,
        Field(description="Removed parameter. Omit it to reframe every part.", deprecated=True),
    ] = None,
) -> dict:
    """
    Adjust an EXR's aspect ratio by expanding (adding black borders) or cropping.

    Expand mode: adds zero-value padding on one axis so the image reaches target_ratio.
    Crop mode: removes pixels from one axis so the image reaches target_ratio.

    The anchor controls which side stays fixed:
    - When width changes (horizontal adjustment): left / center / right
    - When height changes (vertical adjustment): top / center / bottom

    Every part of a multi-part EXR is reframed the same way, since all parts must share
    one displayWindow. Deep parts, subsampled channels, and parts whose dataWindow differs
    from the displayWindow (overscan) are not supported. Output file must not be the same file as input.
    For tiled images, the result lists parts whose lower-resolution tile levels were discarded.
    """
    if part_index is not None:
        raise ToolError("part_index was removed from reframe_exr; omit it to reframe every part")
    return await _handle_errors(
        asyncio.to_thread(EXR.reframe, input_path, output_path, target_ratio, mode, anchor)
    )


if __name__ == "__main__":
    mcp.run()
