# mcp-server-openexr

MCP Server that gives Claude direct access to local OpenEXR, TX texture, and DPX files,
including metadata, channel info, pixel statistics, part extraction, aspect ratio reframing,
and EXR sequence to video conversion.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
git clone https://github.com/chordee/mcp-server-openexr.git
cd mcp-server-openexr
uv sync
```

## Running

```bash
uv run main.py
```

## Tools

### EXR

| Tool | Description |
| ---- | ----------- |
| `get_exr_info` | Resolution, part count, channel list, compression |
| `get_exr_header` | Full header attributes including custom metadata |
| `get_exr_channels` | Channel pixel type (HALF/FLOAT/UINT) and sampling |
| `get_exr_pixel_stats` | Pixel stats: min/max/mean, percentiles, NaN/Inf |
| `get_exr_sequence_info` | Inspect EXR sequences, missing and duplicate frames, and estimated video duration |
| `compare_exr_channels` | Compare channel differences between two EXR files |
| `check_exr_validity` | Validate EXR integrity and detect NaN/Inf pixels |
| `extract_exr_part` | Extract one part into a new single-part EXR file |
| `reframe_exr` | Adjust aspect ratio by expanding (black borders) or cropping |
| `exr_sequence_to_video` | Convert EXR sequence to mp4 or mov with color space conversion |

#### `reframe_exr` details

Adjusts an EXR to a target aspect ratio (width/height).

- **`mode`**: `expand` adds zero-value padding on one axis; `crop` removes pixels from one axis
- **`target_ratio`**: e.g. `2.35`, `1.85`, `1.7778` (16:9), `1.0`
- **`anchor`**: controls which side stays fixed (default `center`)
  - Width changes (horizontal): `left` · `center` · `right`
  - Height changes (vertical): `top` · `center` · `bottom`
- Every part of a multi-part EXR gets the same transform (all parts must share one display window)
- Calls using the old `part_index` parameter must remove it before retrying
- The destination is replaced after the new EXR is written successfully
- Reframe and part extraction preserve color space, view and frame rate metadata. For tiled EXRs they write level 0 and report whether lower tile levels were discarded.
- Not supported: deep parts, subsampled channels, and parts whose data window differs from the display window (overscan)

#### `exr_sequence_to_video` details

Converts an EXR image sequence to video. The bundled ffmpeg binary is used automatically —
no external ffmpeg installation required.

- **`codec`**: `h264` (.mp4) · `h265` (.mp4) · `prores_hq` (.mov) · `prores_4444` (.mov)
- **`input_colorspace`**: `linear` (Rec.709 linear, default) · `acescg` (AP1 linear) · `srgb` (gamma-encoded)
- **`output_colorspace`**: `srgb` (default) · `linear` (Rec.709 linear) · `acescg` (AP1 linear). This controls the RGB conversion. FFmpeg color tags are not set explicitly.
- **`tonemap`**: `none` (clamp, default) · `reinhard` (soft roll-off, useful when source has HDR values > 1)
- **`crf`**: CRF quality for h264/h265 (0–51, lower = better; defaults: h264=18, h265=20). Ignored for ProRes, with a note in the result.
- **`exposure`**: Multiplier applied before tone mapping (default `1.0`)
- **`scale`**: Output resolution scale, e.g. `0.5` = 50% (default `1.0`)
- **`channels`**: null = auto-detect (`R`/`G`/`B`, plus `A` for ProRes 4444 alpha); or 3 names e.g. `["beauty.R","beauty.G","beauty.B"]`; or 1 packed name e.g. `["beauty.RGBA"]`

Use `get_exr_sequence_info` with the same pattern and `fps` to preview the groups, duplicate numbers and gaps.
The `preflight` summary uses all matching filenames. `max_files` limits the header scan.
Filename groups are defined by the text before and after the last number in the stem. The summary lists up to
20 groups, with up to 20 missing and duplicate numbers per group and separate totals.

Video export requires one group with unique frame numbers. Missing frames are skipped. Preflight reports the
estimated duration from the matched files and the duration of the full frame range for comparison. Frames
are rendered at their display window size. Frames that fail to render are skipped and listed in `frame_errors`.
The result includes the encoded duration. FFmpeg must succeed before replacing an existing output. Cancelling
before that replacement stops the encoder and discards its staged output.

The conversion is intended for review proxies. RGB is clamped to 0–1 and quantized to 8-bit before encoding,
including when the selected codec uses a higher bit-depth pixel format.

Typical usage:

| Source EXR | Target | Settings |
| ---------- | ------ | -------- |
| ACEScg render | sRGB review (mp4) | `input_colorspace='acescg'`, `output_colorspace='srgb'` |
| Linear render | sRGB review (mp4) | `input_colorspace='linear'`, `output_colorspace='srgb'` |
| ACEScg render | sRGB review proxy (ProRes) | `input_colorspace='acescg'`, `output_colorspace='srgb'`, `codec='prores_hq'` |

### TX (MIP-mapped textures)

TX files are MIP-mapped textures generated by `maketx` (OpenImageIO/Arnold),
used in RenderMan and Arnold rendering pipelines.

| Tool | Description |
| ---- | ----------- |
| `get_tx_info` | Resolution, MIP pyramid, channel list, tile size, color space |
| `get_tx_header` | Full metadata for a given MIP level |
| `get_tx_channels` | Channel names, pixel types, and tiling info |
| `get_tx_pixel_stats` | Pixel stats per channel; use a higher `mip_level` for fast approximate stats on large textures |
| `get_tx_sequence_info` | Inspect TX sequences, missing and duplicate frames, and inconsistencies |

### DPX

DPX (Digital Picture Exchange) files are commonly used in film scanning,
digital intermediate (DI), and VFX pipelines. Supports 8-, 10-, 12-, and 16-bit formats.

| Tool | Description |
| ---- | ----------- |
| `get_dpx_info` | Resolution, image element count, channel list, pixel format, bit depth, and color space |
| `get_dpx_header` | Full DPX header metadata including film/TV-specific fields; `subimage` selects the image element |
| `get_dpx_pixel_stats` | Pixel stats: min/max/mean, percentiles, NaN/Inf counts; `subimage` selects the image element |

## Tests

```bash
uv run pytest
```

## Claude Desktop Configuration

Add the following to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "openexr": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/mcp-server-openexr",
        "main.py"
      ]
    }
  }
}
```
