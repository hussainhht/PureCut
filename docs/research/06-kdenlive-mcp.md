# Research 06: kdenlive-mcp and Kdenlive/MLT Export Feasibility

Target repo: `https://github.com/SrijanCherupally/kdenlive-mcp` (commit `3bcb254`), local read-only clone at `.tools\repos\kdenlive-mcp`.
All relative paths below refer to that clone unless prefixed with PureCut's path.

## 1. Licences and Legal Implications for PureCut (Apache-2.0)

| Component | Licence | Source |
| --- | --- | --- |
| `kdenlive-mcp` | MIT | `LICENSE:1-21`, `package.json:19` |
| Kdenlive | GPL-3.0-or-later | `https://invent.kde.org/multimedia/kdenlive/-/raw/master/LICENSES/GPL-3.0-or-later.txt` |
| MLT core framework (`libmlt`) | LGPL-2.1-or-later | `https://raw.githubusercontent.com/mltframework/mlt/master/COPYING`, `https://raw.githubusercontent.com/mltframework/mlt/master/README.md` |
| MLT optional modules / filters | GPL-2.0 or GPL-3.0 (e.g. `volume` is GPLv2; `rotoscoping` is GPL) | `https://raw.githubusercontent.com/mltframework/mlt/master/GPL`, `https://raw.githubusercontent.com/mltframework/mlt/master/GPLv3`, `https://www.mltframework.org/plugins/FilterVolume/`, `https://www.mltframework.org/plugins/FilterRotoscoping/` |

What this means for PureCut (Apache-2.0):

- **Writing `.kdenlive` / MLT XML files only:** PureCut generates plain text XML conforming to an open file format. It does not link against Kdenlive or MLT and does not create a derivative work of either. PureCut remains Apache-2.0 with no copyleft obligations.
- **Calling `melt` (or `kdenlive --render`) as a separate process:** Spawning a user-installed `melt` executable via `subprocess` with CLI arguments and file paths is standard process separation, not linking. It does not impose GPL/LGPL terms on PureCut's Python code.
- **Boundary to avoid:** Do not link `libmlt` in-process with GPL modules enabled (Apache-2.0 is compatible with GPL-3.0, not GPL-2.0-only). If PureCut ever bundles/redistributes `melt.exe` or Kdenlive binaries in a package, PureCut must comply with GPL/LGPL redistribution rules for those bundled binaries (license notices and corresponding source offer).

## 2. Architecture, Versions, Tools, Limits, and Tests

### Architecture

`kdenlive-mcp` is a zero-dependency Node.js (>= 22) companion engine (`package.json:7-9`, `README.md:3-4,47-52`).

- **No D-Bus and no live GUI driving:** It does not connect to or control a running Kdenlive instance (`README.md:26,158-159`).
- **Transactional JSON source of truth:** All edits mutate an internal JSON document (`schemaVersion: 1`, `src/project.mjs:5,95-110`) with atomic temp-file-and-rename writes, timestamped backups in `.kdenlive-mcp-backups/`, and optimistic locking via `expectedRevision` (`src/project.mjs:555-586`).
- **Direct XML/OTIO writing:** `.kdenlive` (MLT XML) and `.otio` (OpenTimelineIO JSON) are generated directly by pure string/JSON builders (`src/exporters.mjs:100-154,288-383`).
- **Subprocess toolchain calls:** External binaries are spawned via `child_process.spawn` (`src/toolchain.mjs:70-91`):
  - `melt` validates exported `.kdenlive` XML headlessly (`src/toolchain.mjs:214-243`).
  - `kdenlive` is spawned detached to open a project in the GUI (`src/toolchain.mjs:245-268`), or synchronously/asynchronously with `--render --render-preset` to render (`src/toolchain.mjs:270-289`).
  - `ffprobe` / `ffmpeg` provide media inspection, preview frames, waveforms, contact sheets, and before/after effect comparisons (`src/toolchain.mjs:142-212`, `src/visualize.mjs:110-127`).
- **Shared CLI and MCP server:** `bin/kdenlive-cli.mjs` (`src/cli.mjs:1-65`) and `bin/kdenlive-mcp.mjs` (STDIO JSON-RPC 2.0 MCP server, `src/mcp-server.mjs:1-106`) dispatch through the same `TOOL_DEFINITIONS` and `callTool` registry (`src/tools.mjs:53-452`). Small generated images (SVG/PNG/JPG/WebP <= 5 MB) are base64-embedded into MCP tool responses (`src/mcp-server.mjs:18-37`).

### Targeted Kdenlive and MLT Versions

- `README.md:5` states support for Kdenlive 26.08+ and MLT 7.38 minimum.
- `src/exporters.mjs:306` hardcodes `<mlt ... version="7.38.0">`.
- `src/project.mjs:108` and `src/exporters.mjs:311-313` emit `kdenlive:docproperties.version="1.1"`, `patchversion="1"`, and `kdenliveversion="26.11.70"`.
- Internal metadata mismatch: `package.json:3` is `"0.3.0"`, while `src/mcp-server.mjs:6` and `src/project.mjs:107` report `"0.2.0"`.

### Tools Exposed (38 Total)

Defined in `src/tools.mjs:53-322` (verified count in `test/mcp.test.mjs:43`):

- **Project safety (5):** `project_create`, `project_inspect`, `project_validate`, `project_history`, `project_undo`
- **Timeline (8):** `track_add`, `track_remove`, `clip_add`, `clip_trim`, `clip_split`, `clip_move`, `clip_duplicate`, `clip_remove`
- **Finishing (4):** `clip_set_volume`, `clip_set_speed`, `transition_add`, `captions_add`
- **Effects (4):** `clip_effect_list`, `clip_effect_add`, `clip_effect_update`, `clip_effect_remove`
- **Graphics (4):** `graphic_templates`, `graphic_create`, `graphic_create_and_add`, `title_add`
- **Agent vision (6):** `visualize_timeline`, `visualize_effects`, `preview_frame`, `preview_contact_sheet`, `preview_waveform`, `preview_effect_comparison`
- **Interchange/output (5):** `project_export_otio`, `project_export_kdenlive`, `project_verify_kdenlive`, `project_open_kdenlive`, `project_render`
- **Discovery (2):** `doctor`, `media_inspect`

### Limits and Bugs Found in Source

1. **Transitions not built in `.kdenlive`:** `transition_add` only writes a custom JSON string into `kdenlive-mcp:transitions` on `main_bin`; it does not construct MLT/Kdenlive timeline mix objects (`README.md:26`, `src/exporters.mjs:322`).
2. **Broken `volume` filter units:** `src/exporters.mjs:185-189` writes linear `clip.volume` (where `0` = silent, `1` = unchanged per `src/tools.mjs:142`) into MLT's `level` property, and `src/exporters.mjs:277-281` writes `level=0` for `track.muted`. Per MLT `FilterVolume` documentation (`https://www.mltframework.org/plugins/FilterVolume/`), `level` is in **dB** (`0` dB = unity gain, not mute).
3. **Title positioning dropped in MLT export:** `addTitleClip` stores `style.x` and `style.y` (`src/project.mjs:154-164`), but `producerXml` (`src/exporters.mjs:161-171`) never emits geometry or alignment properties.
4. **`fade_out` starts at frame 0:** `src/exporters.mjs:247-249` emits `0=1;<duration>=0` instead of anchoring the fade at the end of the clip.
5. **Keyframe easing ignored:** `effectValue` (`src/exporters.mjs:198-203`) always emits linear `=` keyframes and ignores `keyframe.easing`.
6. **Raw `type="mlt"` effects ignore `keyframes`:** `src/exporters.mjs:250-252` copies `parameters.properties` verbatim without running `effectValue`.
7. **No guides/markers, no regional masks/blur, no audio tones, no range-based audio mute** (all not found in `src/project.mjs` or `src/exporters.mjs`).

### Tests

Uses Node's built-in test runner (`node --test`, `package.json:16`):

- `test/project.test.mjs:1-208` (8 tests): timeline editing, same-track overlap rejection, revisioned save/backup/undo/conflict, OTIO export, `.kdenlive` XML export and escaping, file writing, speed ripple and effects/keyframes/raw `mlt`, captions, SVG graphics and visualizations.
- `test/mcp.test.mjs:1-78` (3 tests): STDIO MCP `initialize` + `tools/list` (38 unique tools), inline base64 SVG embedding, and tool error reporting.
- **Gap:** No tests execute `melt`, `kdenlive`, `ffmpeg`, or `ffprobe`; XML validity against real MLT/Kdenlive is not exercised in the test suite.

## 3. Feature Capability Matrix (.kdenlive/MLT vs. `kdenlive-mcp`)

| Capability | Expressible in `.kdenlive` / MLT? | Implemented in `kdenlive-mcp`? | Details / MLT Service and Syntax |
| --- | --- | --- | --- |
| **Frame-exact cuts** | Yes | Yes (`src/exporters.mjs:256-267`) | `<playlist>` `<entry producer="..." in="F1" out="F2"/>` (inclusive integer frames) and `<blank length="N"/>`. `kdenlive-mcp` rounds seconds via `framesFromSeconds` (`src/project.mjs:629-631`). |
| **Keyframed regional blur or pixelate following a moving box** | Yes | Not built-in (full-frame `blur` only at `src/exporters.mjs:214,228`; possible only via 3 raw `type="mlt"` effects with pre-formatted strings) | Use a 3-filter chain on `<entry>`: (1) `mask_start` encapsulating `frei0r.alphaspot` (normalized `0..1` keyframed `filter.0` shape, `filter.1` X, `filter.2` Y, `filter.3` size X, `filter.4` size Y, `filter.6` feather), or `qtcrop` (keyframed `rect` `X/Y:WxH`, `color=#00000000`, `radius`), or `rotoscoping` (JSON cubic Bezier `spline` keyed by frame + `feather`); (2) `avfilter.gblur` (`av.sigma`) or `frei0r.pixeliz0r` (`0`, `1`); (3) `mask_apply` (`transition=qtblend`, `mlt_image_format=rgba`). MLT keyframe syntax: `frame=val;frame=val` (linear `=`, discrete `|=`, spline `~=`). Legacy `obscure` filter is deprecated. |
| **Audio mutes with ranges** | Yes | No (only whole-clip `volume` or whole-track `muted`, both with the dB bug at `src/exporters.mjs:185-189,277-281`) | Attach `volume` filter (`mlt_service="volume"`) and animate `level` (dB) using keyframes, e.g. `0\|=0;149=0;150=-70;299=-70;300=0` (or split audio clips and silence/remove the muted range). `channel_mask` bitmask selects channels. |
| **Audio tones (beeps)** | Yes | No (not found) | Built-in `tone` producer (`mlt_service="tone"`) with `frequency` (Hz, default `1000.0`), `phase` (degrees), and `level` (dB, default `0.0`), placed on an audio playlist and mixed with `mix` transition. |
| **Title clips (Arabic text)** | Yes (UTF-8 via Qt; Windows RTL shaping not runtime-verified) | Partial (`title_add` / `captions_add` at `src/exporters.mjs:161-171` use `qtext`, no RTL/layout props, `x`/`y` ignored) | Kdenlive uses `kdenlivetitle` producer (Qt XML in `xmldata`) or MLT `qtext`. Both render through Qt's text engine and accept UTF-8 Arabic in XML when an Arabic-capable font is installed. Exact Arabic BiDi/RTL alignment on Windows was not runtime-verified. |
| **Guides / markers with comments** | Yes (in `.kdenlive`; ignored by plain `melt`) | No (not found) | JSON array string in `<property name="kdenlive:docproperties.guides">` containing `[{"comment": "...", "pos": <frame>, "type": <int>}]`. |
| **Headless rendering with `melt` on Windows** | Yes | Verification only (`src/toolchain.mjs:228-235`); rendering calls `kdenlive --render` (`src/toolchain.mjs:270-289`) | Kdenlive on Windows bundles `melt.exe` (e.g. `C:\Program Files\kdenlive\bin\melt.exe`). Run `melt.exe project.kdenlive -consumer avformat:out.mp4 ...`. Note: Qt-based producers (`kdenlivetitle`, `qtext`, `qimage`) in headless Windows sessions may require Qt platform plugin setup; not runtime-verified. |

## 4. Minimal `.kdenlive` / MLT XML Example

Scenario: 1920x1080 at 30 fps, one source (`input.mp4`), two cuts (frames `0..149` and `300..449`, removing frames `150..299`), one keyframed regional blur on the first cut, and one timeline guide at frame `150`.

### Opened Documentation URLs

- MLT XML specification: `https://www.mltframework.org/docs/mltxml/`
- MLT Property Animation (keyframe syntax): `https://www.mltframework.org/docs/propertyanimation/`
- MLT `mask_start` filter: `https://www.mltframework.org/plugins/FilterMask_start/`
- MLT `frei0r.alphaspot` filter: `https://www.mltframework.org/plugins/FilterFrei0r-alphaspot/`
- MLT `avfilter.gblur` filter: `https://www.mltframework.org/plugins/FilterAvfilter-gblur/`
- MLT `mask_apply` filter: `https://www.mltframework.org/plugins/FilterMask_apply/`
- MLT `volume` filter: `https://www.mltframework.org/plugins/FilterVolume/`
- MLT `tone` producer: `https://www.mltframework.org/plugins/ProducerTone/`
- MLT `qtcrop` filter: `https://www.mltframework.org/plugins/FilterQtcrop/`
- MLT `rotoscoping` filter: `https://www.mltframework.org/plugins/FilterRotoscoping/`
- MLT `frei0r.pixeliz0r` filter: `https://www.mltframework.org/plugins/FilterFrei0r-pixeliz0r/`
- MLT `qtext` filter: `https://www.mltframework.org/plugins/FilterQtext/`
- MLT `kdenlivetitle` producer: `https://www.mltframework.org/plugins/ProducerKdenlivetitle/`
- MLT `melt` CLI docs: `https://www.mltframework.org/docs/melt/`
- Kdenlive Project File Details: `https://docs.kdenlive.org/en/project_and_asset_management/file_management/project_files.html`

### Minimal XML

```xml
<?xml version="1.0" encoding="utf-8"?>
<mlt LC_NUMERIC="C" producer="main_bin" version="7.38.0" root="C:/edits">
  <profile description="HD 1080p 30 fps" width="1920" height="1080"
           progressive="1" sample_aspect_num="1" sample_aspect_den="1"
           display_aspect_num="16" display_aspect_den="9"
           frame_rate_num="30" frame_rate_den="1" colorspace="709"/>

  <!-- Single media source -->
  <producer id="producer0" in="0" out="599">
    <property name="resource">C:/media/input.mp4</property>
    <property name="mlt_service">avformat-novalidate</property>
    <property name="kdenlive:id">1</property>
    <property name="kdenlive:clipname">input.mp4</property>
  </producer>

  <!-- Project bin and Kdenlive guide metadata (ignored by plain melt) -->
  <playlist id="main_bin">
    <property name="kdenlive:docproperties.version">1.1</property>
    <property name="kdenlive:docproperties.guides">[{"comment":"Cut review: removed 5.0s-10.0s","pos":150,"type":0}]</property>
    <property name="xml_retain">1</property>
    <entry producer="producer0" in="0" out="599"/>
  </playlist>

  <producer id="black_track" in="0" out="299">
    <property name="resource">black</property>
    <property name="mlt_service">color</property>
    <property name="eof">continue</property>
  </producer>

  <!-- Video track with two cuts of producer0 and one keyframed blur region -->
  <playlist id="playlist_v1">
    <!-- Cut 1: source frames 0..149 (5.0s) with moving regional blur -->
    <entry producer="producer0" in="0" out="149">
      <filter id="mask_start_0">
        <property name="mlt_service">mask_start</property>
        <property name="filter">frei0r.alphaspot</property>
        <property name="filter.0">0</property>
        <property name="filter.1">0=0.30;149=0.65</property>
        <property name="filter.2">0=0.40;149=0.45</property>
        <property name="filter.3">0=0.12;149=0.14</property>
        <property name="filter.4">0=0.15;149=0.15</property>
        <property name="filter.6">0.05</property>
      </filter>
      <filter id="blur_0">
        <property name="mlt_service">avfilter.gblur</property>
        <property name="av.sigma">20</property>
      </filter>
      <filter id="mask_apply_0">
        <property name="mlt_service">mask_apply</property>
        <property name="transition">qtblend</property>
        <property name="mlt_image_format">rgba</property>
      </filter>
    </entry>
    <!-- Cut 2: source frames 300..449 (5.0s), concatenated immediately after Cut 1 -->
    <entry producer="producer0" in="300" out="449"/>
  </playlist>

  <!-- Main timeline tractor -->
  <tractor id="tractor_main" in="0" out="299">
    <track producer="black_track"/>
    <track producer="playlist_v1"/>
    <transition id="transition0">
      <property name="a_track">0</property>
      <property name="b_track">1</property>
      <property name="mlt_service">qtblend</property>
      <property name="always_active">1</property>
    </transition>
  </tractor>
</mlt>
```

### Parts Not Runtime-Verified

1. **Live execution in `melt` / Kdenlive 26.x:** This XML was authored from the opened MLT documentation above and was not executed against `melt.exe` or opened in Kdenlive on this machine.
2. **Kdenlive 23.04+ multi-sequence project loader expectations:** Modern Kdenlive projects wrap each sequence in a dedicated `<tractor>` with `kdenlive:uuid`, `kdenlive:sequenceproperties.*`, and dual A/B playlists per track (as seen in `src/exporters.mjs:269-286,343-355`), and may read guides from the sequence tractor rather than `main_bin`. Opening the minimal XML above in Kdenlive may trigger an automatic project-format upgrade or require adding the A/B track-tractor wrapper.
3. **`frei0r.alphaspot` box coordinate semantics:** `FilterFrei0r-alphaspot` documents parameter indices `0..9` and `0..1` ranges, but does not state whether `Size X`/`Size Y` (`filter.3`, `filter.4`) are half-extents or full extents from `Position X`/`Position Y` (`filter.1`, `filter.2`). Verify empirically against `melt` before mapping PureCut's normalized bounding boxes.
4. **`kdenlive:docproperties.guides` JSON schema:** Confirmed from secondary Kdenlive/KDE references (`pos`, `comment`, `type`), not from an official XML schema file on `docs.kdenlive.org`.

## 5. "Export to Kdenlive Project" vs. FilmCraft Adapter for Human Review

In PureCut, `src\purecut\adapters\filmcraft\__init__.py` is currently empty, while PureCut's EDL (`src\purecut\schemas\edl.schema.json:71-136`) already defines `remove_segment`, `blur_region` (moving tracked boxes, `blur`/`pixelate`/`solid`, `strength`, `feather`), `blur_full`, `mute_audio` (`mute`/`beep`, `ranges`, `fill`, `channels`), `mask_subtitle`, and review metadata (`status`, `requires_review`, `reason`, `review.note`).

### Effort

- **Small (~250 to 450 lines of Python, 2 to 4 days including tests and Windows Kdenlive verification).**
- **Zero runtime dependencies:** Pure Python `xml.etree.ElementTree` + `json` from the standard library. No Node.js, no `kdenlive-mcp` server required.
- Direct mapping from PureCut EDL:
  - `remove_segment` -> kept `<entry>` cuts on video/audio playlists.
  - `blur_region` -> `mask_start` (`frei0r.alphaspot` or `qtcrop`) + `avfilter.gblur` / `frei0r.pixeliz0r` + `mask_apply` with keyframed coordinates.
  - `blur_full` -> `avfilter.gblur` on the entry.
  - `mute_audio` -> `volume` filter with dB keyframes on audio track, plus `tone` producer on a second audio track for `beep`.
  - Decisions needing review -> `kdenlive:docproperties.guides` entries with decision ID, category, and reason so the reviewer can jump through them in Kdenlive.

### Risks

1. **One-way review unless an importer is built:** Edits made by a human in Kdenlive will not automatically sync back to PureCut's `edl.json`. The human either finishes/renders directly in Kdenlive or uses Kdenlive visually to adjust PureCut's EDL.
2. **Visual parity with FFmpeg:** MLT's `avfilter.gblur` + `frei0r.alphaspot` feathering and box math will approximate, not pixel-match, PureCut's FFmpeg renderer.
3. **Kdenlive XML schema churn:** Multi-sequence properties (`kdenlive:sequenceproperties.*`, `chain` vs `producer`) can change across Kdenlive releases, requiring occasional golden-file testing against a real Kdenlive install.
4. **Partial feature gaps:** `room_tone` audio fill and `mask_subtitle` (external SRT/ASS text masking) do not map as cleanly into `.kdenlive` as cuts, blurs, mutes, and beeps.
5. **User prerequisite:** Reviewer must install Kdenlive (free, open-source, Windows/Linux/macOS, no account or cloud dependency).

### Recommendation

**Yes, build a small, dependency-free Python `.kdenlive` exporter** as PureCut's first human-review NLE export adapter (ahead of or instead of a heavier FilmCraft integration). Do not embed or depend on `kdenlive-mcp` (it is Node.js and lacks guides, regional blur, tones, and correct `volume` dB handling). Write a clean Python module in `src/purecut/adapters/kdenlive/` using stdlib XML, and validate the output against a real Kdenlive + `melt.exe` install on Windows to lock down the exact `frei0r.alphaspot` box math and Kdenlive 26.x guide placement.

## 6. Reusable Code List and Licence Obligations

Because `kdenlive-mcp` is JavaScript (Node.js ESM) and PureCut is Python, none of the code is drop-in; only small algorithms and XML structure patterns are worth porting or referencing.

| Source `path:lines` | What is reusable | Notes / Caveats |
| --- | --- | --- |
| `src/exporters.mjs:198-203` | MLT keyframe string formatter (`frame=value;...`) | Extend to support `\|=` (discrete) and `~=` (spline) keyframes. |
| `src/exporters.mjs:256-383` | Kdenlive `.kdenlive` skeleton (`main_bin`, `black_track`, dual A/B track playlists, track `<tractor>`s, main `<tractor>` with `mix` and `frei0r.cairoblend`) | Fix `volume` dB bug (`:185-189,277-281`); omit `kdenlive-mcp:*` custom properties; add `kdenlive:docproperties.guides`. |
| `src/toolchain.mjs:8-29,55-68` | Windows executable discovery paths for `kdenlive.exe` / `melt.exe` (`Program Files\kdenlive\bin`, `%LOCALAPPDATA%\Programs\Kdenlive\bin`) | Useful if PureCut adds optional `melt.exe` verification. |
| `src/toolchain.mjs:214-243` | Headless MLT XML verification invocation (`melt <file> in=0 out=0 -consumer null real_time=-1 -silent`) and stderr warning regex | Good lightweight smoke-test check in tests or CLI doctor. |
| `src/project.mjs:629-635` | Rational FPS conversion (`framesFromSeconds`, `secondsFromFrames`) | Simple math; PureCut may already have equivalent helpers. |

### Licence Obligations

- `kdenlive-mcp` is licensed under the **MIT License** (`LICENSE:1-21`).
- If PureCut ports or derives code from any of the files above, PureCut must preserve the MIT copyright notice (`Copyright (c) 2026 kdenlive-mcp contributors`) and MIT permission notice in PureCut's license/notices file (and optionally in the ported module header).
- If PureCut implements its `.kdenlive` exporter clean-room from the official MLT and Kdenlive documentation URLs in Section 4, no `kdenlive-mcp` licence obligation applies.
