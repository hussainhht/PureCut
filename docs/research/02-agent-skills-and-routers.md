# Technical Research: Provider-Agnostic Agent Skills & Local Video-Filtering Ecosystem

*Research date: 2026-12-27. Scope: research-only verification from primary documentation and primary source repositories. Every claim below includes its URL and primary-source verification status (`confirmed on primary page` / `confirmed in primary source` / `not verified`).*

---

## A. Agent Skills Specification (`agentskills.io` & `agentskills/agentskills`)

Primary sources verified:
- Spec Markdown: https://agentskills.io/specification.md (served by https://agentskills.io/specification; **confirmed on primary page**)
- Best Practices: https://agentskills.io/skill-creation/best-practices.md (**confirmed on primary page**)
- Reference validator repo: https://github.com/agentskills/agentskills (`skills-ref/README.md`, `skills-ref/pyproject.toml`, `skills-ref/src/skills_ref/validator.py`, `skills-ref/src/skills_ref/cli.py`; **confirmed in primary source**)

### 1. Frontmatter Fields & Exact Constraints

Verified verbatim from `specification.md` and `skills-ref/src/skills_ref/validator.py` (`MAX_SKILL_NAME_LENGTH = 64`, `MAX_DESCRIPTION_LENGTH = 1024`, `MAX_COMPATIBILITY_LENGTH = 500`, `ALLOWED_FIELDS = {"name", "description", "license", "allowed-tools", "metadata", "compatibility"}`):

| Field | Required | Exact Constraints | Primary Source |
| :--- | :--- | :--- | :--- |
| `name` | **Yes** | 1–64 characters (NFKC-normalized in `skills-ref`). Unicode lowercase alphanumeric characters (`a-z`, `0-9`, plus lowercase Unicode letters via `isalnum()`) and hyphens (`-`) only. Must not start or end with `-`. Must not contain consecutive hyphens (`--`). Must match the parent directory name. | https://agentskills.io/specification.md & `validator.py` (**confirmed**) |
| `description` | **Yes** | 1–1024 characters, non-empty string. Must describe both what the skill does and when to use it (with triggering keywords). | https://agentskills.io/specification.md & `validator.py` (**confirmed**) |
| `license` | No | Short string naming the license or referencing a bundled license file (e.g., `Apache-2.0`, `MIT`). No length cap enforced in `validator.py`. | https://agentskills.io/specification.md & `validator.py` (**confirmed**) |
| `compatibility` | No | 1–500 characters if provided; string describing environment requirements (intended product, system packages, network access). Spec notes most skills do not need it. | https://agentskills.io/specification.md & `validator.py` (**confirmed**) |
| `metadata` | No | Arbitrary mapping of string keys to string values (`dict[str, str]`) for client-specific or extra properties (e.g., `author`, `version`). | https://agentskills.io/specification.md (**confirmed**) |
| `allowed-tools` | No *(Experimental)* | Space-separated string of pre-approved tools (e.g., `Bash(git:*) Bash(jq:*) Read`). Support varies by agent implementation. | https://agentskills.io/specification.md (**confirmed**) |

**Critical validator rule (`skills-ref`):** `_validate_metadata_fields` in `skills-ref/src/skills_ref/validator.py` rejects **any** top-level frontmatter key outside the 6 allowed fields above (`Unexpected fields in frontmatter`). Extra properties (such as `version`, `author`, `triggers`, `category`) must live inside `metadata:` to remain strictly spec-compliant (**confirmed in primary source**).

### 2. Directory Layout

Verified from https://agentskills.io/specification.md (**confirmed on primary page**):

```text
skill-name/
├── SKILL.md          # Required: YAML frontmatter + Markdown instructions
├── scripts/          # Optional: executable code (self-contained or documented deps, helpful errors)
├── references/       # Optional: additional documentation loaded on demand (e.g. REFERENCE.md)
├── assets/           # Optional: static resources (templates, images, lookup tables, schemas)
└── ...               # Optional: any additional files or directories
```

### 3. Progressive Disclosure Guidance

Verified from https://agentskills.io/specification.md and https://agentskills.io/skill-creation/best-practices.md (**confirmed on primary page**):
1. **Metadata (~100 tokens):** `name` and `description` loaded at startup for all discovered skills.
2. **Instructions (< 5,000 tokens recommended; < 500 lines):** Full `SKILL.md` body loaded only when activated. Move detailed reference material into `references/` or other separate files.
3. **Resources (as needed):** `scripts/`, `references/`, and `assets/` loaded only when required. Best practices advise telling the agent *when* to read each reference file explicitly rather than generic "see references/".

### 4. File Reference Rules

Verified from https://agentskills.io/specification.md (**confirmed on primary page**):
- Always use **relative paths from the skill root** (e.g., `references/REFERENCE.md`, `scripts/extract.py`).
- Keep file references **one level deep** from `SKILL.md`; avoid deeply nested reference chains.

### 5. Nested Skills & Skill-to-Skill Dependencies

- **Nested skills:** **Not defined** by https://agentskills.io/specification.md (**confirmed on primary page** by full read of `specification.md` — a skill is a single directory containing `SKILL.md`, with no nested-skill construct).
- **Skill-to-skill dependencies:** **Not defined** in `specification.md` (neither frontmatter nor body defines a formal dependency graph; `compatibility` is free text for environment/package requirements only; **confirmed on primary page**).

### 6. Validating with `skills-ref`

Verified from https://raw.githubusercontent.com/agentskills/agentskills/main/skills-ref/README.md, `pyproject.toml`, and `cli.py` (**confirmed in primary source**):
- **PyPI status:** Not published on PyPI (`https://pypi.org/pypi/skills-ref/json` returned HTTP 404; **confirmed**). Requires Python `>=3.11` (`click>=8.0`, `strictyaml>=1.7.3`). README notes it is a demonstration reference library, not intended as a production runtime dependency.
- **Install from git clone (exact commands from `skills-ref/README.md`):**
  ```bash
  git clone https://github.com/agentskills/agentskills.git
  cd agentskills/skills-ref
  uv sync && source .venv/bin/activate   # Windows PS: uv sync; .venv\Scripts\Activate.ps1
  # Or with pip:
  python -m venv .venv && pip install -e .
  ```
- **One-shot execution via `uvx` (derived from `pyproject.toml` `[project.scripts]` `skills-ref = "skills_ref.cli:main"`):**
  ```bash
  uvx --from "git+https://github.com/agentskills/agentskills#subdirectory=skills-ref" skills-ref validate ./my-skill
  ```
- **Exact CLI commands (`cli.py`):**
  - `skills-ref validate ./my-skill` (also accepts path directly to `SKILL.md`; exit 0 valid, exit 1 errors)
  - `skills-ref read-properties ./my-skill` (outputs JSON)
  - `skills-ref to-prompt ./skill-a ./skill-b` (outputs `<available_skills>` XML)

---

## B. Agent Skill Discovery Paths Across 6 Coding Agents

| Agent | Project-Level Path(s) | User-Level Path(s) | Reads `.agents/skills`? | Nested Skill Folder Behavior | Official Docs URL & Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | `.claude/skills/<name>/SKILL.md` (also `<subdir>/.claude/skills/`, `--add-dir`, plugins, enterprise managed dir) | `~/.claude/skills/<name>/SKILL.md` (note: cloud/Cowork sessions do not read `~/.claude/skills/`, use claude.ai synced skills or repo `.claude/skills/`) | **No** (absent from official docs and docs search) | **Monorepo subdir discovery:** Walks parent `.claude/skills/` up to repo root; deeper `<subdir>/.claude/skills/` lazy-load when Claude reads/edits files there (disabled while sandbox is on); clashing names become `/<subdir>:<name>`. **Category nesting inside `.claude/skills/`:** not verified (undocumented). | https://code.claude.com/docs/en/skills.md (**confirmed on primary page**) |
| **OpenAI Codex** | `$CWD/.agents/skills`, parent dirs up to `$REPO_ROOT/.agents/skills` | `$HOME/.agents/skills` (also admin `/etc/codex/skills`, system bundled) | **Yes** (primary path) | **Monorepo ancestor scan:** Scans `.agents/skills` in every directory from `$CWD` up to `$REPO_ROOT`; follows symlinks. **Category nesting inside `.agents/skills/`:** not verified. *(Note: Codex CLI ≥0.176.0 omits `description` from initial list by default—only names & locations—unless `omit_skill_descriptions = false`.)* | https://developers.openai.com/codex/skills.md (canonical: https://learn.chatgpt.com/docs/build-skills.md) (**confirmed on primary page**) |
| **Gemini CLI** | `.gemini/skills/`, `.agents/skills/` (`.agents/skills/` wins over `.gemini/skills/` in same tier) | `~/.gemini/skills/`, `~/.agents/skills/` (`.agents/skills/` wins; also built-in & extension skills) | **Yes** (official alias, higher precedence than `.gemini/skills/`) | **Flat only inside skills dir:** Verified in `packages/core/src/skills/skillLoader.ts`: glob is strictly `['SKILL.md', '*/SKILL.md']`. Deeper category nesting like `skills/group/my-skill/SKILL.md` is **not** discovered. *(Banner on geminicli.com notes unpaid/Google One users transitioned to Antigravity CLI on 2026-06-18.)* | https://raw.githubusercontent.com/google-gemini/gemini-cli/main/docs/cli/skills.md & `packages/core/src/skills/skillLoader.ts` (**confirmed in primary source**) |
| **OpenCode** | `.opencode/skills`, `.claude/skills`, `.agents/skills` (precedence: `.claude` < `.agents` < global `.opencode` < project `.opencode` < `opencode.json` `skills`) | `~/.config/opencode/skills`, `~/.claude/skills`, `~/.agents/skills` | **Yes** (compatibility path, both scopes) | **Both ancestor walk & category nesting:** Walks from CWD to filesystem root. Inside each source, `SKILL.md` can be nested in grouping dirs (e.g., `skills/teams/release/SKILL.md`, ID = `release`) up to **6 levels deep**. Stops descending inside a directory that contains `SKILL.md`. | https://opencode.ai/docs/skills/ (**confirmed on primary page**) |
| **Cursor** *(docs redirect to Grok Build)* | `.agents/skills/`, `.cursor/skills/` *(Terminal UI: `./.grok/skills/`)* | `~/.agents/skills/`, `~/.cursor/skills/` *(Terminal UI: `~/.grok/skills/`)* | **Yes** (both scopes; `~/.agents/skills/` does not sync to Cloud Agents) | **Both category nesting & monorepo scoping:** Walks skills root recursively for category grouping dirs (e.g., `.cursor/skills/shipping/land-it/SKILL.md`, ID = `land-it`). Also auto-discovers `<subdir>/.cursor/skills/` & `<subdir>/.agents/skills/` and scopes them to files in `<subdir>`. | https://cursor.com/docs/context/skills → 308 → https://docs.grok.com/build/agents-window/skills (**confirmed on primary page**) |
| **GitHub Copilot** | `.github/skills`, `.claude/skills`, `.agents/skills` | `~/.copilot/skills`, `~/.agents/skills` *(cloud sandbox: `.copilot/skills` in dotfiles repo)* | **Yes** (both scopes) | Official docs specify one skill subfolder directly inside the skills dir (e.g., `.github/skills/webapp-testing/SKILL.md`). Recursive category folders or monorepo subdir scanning: **not verified** (not documented on primary pages). | https://docs.github.com/en/copilot/concepts/agents/about-agent-skills & https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/customize-cloud-agent/add-skills (**confirmed on primary page**) |

**Portability takeaway:** `.agents/skills/<skill-name>/SKILL.md` (project) and `~/.agents/skills/<skill-name>/SKILL.md` (user) work natively in **5 of 6** agents (Codex, Gemini CLI, OpenCode, Cursor, GitHub Copilot). **Claude Code** is the lone exception requiring `.claude/skills/<skill-name>/SKILL.md` (or `~/.claude/skills/`), though Claude Code explicitly supports symlinks (`<skill-name>` symlinked to a target dir). Furthermore, because **Gemini CLI** only globs `*/SKILL.md` (and Copilot/Codex do not guarantee deep category recursion), skills MUST be kept **flat** (one folder per skill directly inside `skills/`), never nested under category folders or inside another skill directory.

---

## C. Existing Open-Source Agent Skills for Video, Audio, Subtitles, Moderation & Scene Detection

*All third-party `SKILL.md` and script files were inspected strictly as static text data; nothing was installed or executed.*

### 1. `kajisho5/ffmpeg-skill` — FFmpeg Video/Audio Editing & Local Speech
- **Repo URL:** https://github.com/kajisho5/ffmpeg-skill (**confirmed**)
- **Commit / Release:** `0fb5316d31` / `v5.5.1` (**confirmed via `commits.atom` & `releases.atom`**)
- **License:** MIT (`LICENSE` file read: `MIT License, Copyright (c) 2026 kajisho5`; **confirmed in primary source**)
- **Stars / Last Update:** ~19k stars (`shields.io/github/stars`) / `2026-12-26T15:47:35Z` (**confirmed**)
- **Dependencies:** Single compiled Rust binary (`ffmpeg-skill-rs`, distributed via npm `npx ffmpeg-skill`), local `ffmpeg` / `ffprobe`. Optional local Whisper small (~250 MB from Hugging Face) or external `whisper.cpp` / `faster-whisper` / Parakeet.
- **What it does:** 88-line `skills/ffmpeg-skill/SKILL.md` driving one unified CLI (`ffmpeg-skill edit`, `make short`, `look`, `review`) and optional 4-tool MCP server. Supports single-encode cuts, joins, captions (`--captions auto`), silence/filler removal (`--no-pauses`, `--no-ums`), loudness, mute, and built-in output verification.
- **Security review (`SECURITY.md`, `PRIVACY.md` confirmed):** Strong local-first posture—no telemetry, `FFMPEG_SKILL_ROOTS` path confinement, `FFMPEG_SKILL_READ_ONLY=1`, localhost-only review UI. **Notable concerns:** `npx ffmpeg-skill setup` invokes OS package managers (`brew`/`winget`/`apt-get`) to install FFmpeg unless `--no-ffmpeg` is passed; `setup speech` downloads a 250 MB model from Hugging Face; npm install relies on registry trust. No `curl | sh` or credential harvesting found in `SECURITY.md`/`PRIVACY.md` (full Rust source not exhaustively audited—partial verification).
- **Fit:** **High reference value for architecture & UX** (single CLI + concise 88-line `SKILL.md` + `FFMPEG_SKILL_ROOTS` confinement + self-verifying edits), but **not a drop-in fit** for family-friendly censoring (no profanity lexicon/classifier, no EDL/MCF export, Rust binary rather than shared Python CLI).

### 2. `kajisho5/video-editing-skill` — Typed Deterministic Video Edit Contract
- **Repo URL:** https://github.com/kajisho5/video-editing-skill (**confirmed**)
- **Commit / Release:** `4512dbf5c9` / `v0.10.5` (**confirmed**)
- **License:** MIT (`LICENSE` read: `MIT License, Copyright (c) 2026 kajisho5`; **confirmed**)
- **Stars / Last Update:** 19 stars / `2026-12-22T07:15:08Z` (**confirmed**)
- **Dependencies:** Python ≥ 3.9 (stdlib only), `ffmpeg-skill` checkout, `ffmpeg`/`ffprobe` on `PATH`.
- **What it does:** Takes a strict JSON edit request on stdin (`video-editing run - --json --workspace DIR`), validates against an allowlisted operation schema, compiles an operation graph with exact source-to-timeline mapping, runs inside a workspace boundary, and outputs SHA-256 + probe provenance.
- **Security review (`docs/security.md` confirmed):** Exemplary threat model for LLM-driven video tools—explicit `FORBIDDEN_KEYS` rejecting `command`/`argv`/`filter_complex`/`env`/`token`, closed vocabularies for filter params, symlink-escape & Windows reserved-name (`CON`, `NUL`, `COM1`) blocking, workspace confinement, no network calls.
- **Fit:** **Excellent architectural pattern to adopt** for our shared Python CLI's security boundary (typed JSON edit-plan in → validated FFmpeg execution → provenance JSON out), though too narrow/coupled to `ffmpeg-skill` to reuse directly.

### 3. `storytold/filmcraft` & `gokalpgecekusu/artcraft-skills` — FilmCraft NLE & ArtCraft Skills
- **Repo 1 (App):** https://github.com/storytold/filmcraft (**confirmed**)
  - **Commit / Release:** `4ef95a732e` / Nightly `v0.21.1-nightly.20261226...` (**confirmed**)
  - **License:** Dual-licensed MIT OR Apache-2.0 (`LICENSE-MIT` and `LICENSE-APACHE` read; **confirmed**)
  - **Stars / Last Update:** ~20k stars / `2026-12-25T23:17:53Z` (**confirmed**)
  - **What it is:** Pure-Rust non-linear video editor (Premiere Pro workflow) with `filmcraft-cli`, stdio MCP (`filmcraft-cli mcp`), and tokened control channel. **Not an Agent Skill repo itself** (no `SKILL.md` in root; HTTP 404 confirmed). Explicitly has **no Whisper transcription** (confirmed in `artcraft-skills/filmcraft/SKILL.md`) and is alpha (~56% ready).
- **Repo 2 (Skills):** https://github.com/gokalpgecekusu/artcraft-skills (**confirmed**)
  - **Commit / Release:** `d795f58114` / `v4.1.1` (**confirmed**)
  - **License:** MIT (`LICENSE` read: `Copyright (c) 2026 gokalpgecekusu`; **confirmed**)
  - **Stars / Last Update:** 158 stars / `2026-12-26T17:11:17Z` (**confirmed**)
  - **Dependencies:** Pure Markdown skills + shell/PowerShell installers (`install.sh`, `install.ps1`); runtime depends on installing ArtCraft desktop/CLI binaries.
  - **What its scripts do & security review (`install.sh` read in full):** `install.sh` validates hardcoded skill names against `*[!a-z-]*`, skips existing installs unless `--force` (which runs `rm -rf "$dest/$s"` only on validated skill subdirectories), copies files with `tar`, makes **no network calls** and reads no credentials. `filmcraft/SKILL.md` uses `<!-- os:macos -->` / `<!-- os:windows -->` / `<!-- os:linux -->` notes and pins exact app versions (`Matches FilmCraft 0.21.1.`).
  - **Fit:** `filmcraft` itself is **not a fit** as our backend (heavy alpha Rust GUI NLE without Whisper/moderation; overkill vs. Python + FFmpeg). However, `artcraft-skills`'s **router + multi-agent install layout** is a **strong pattern to adopt** (see Section D).

### 4. `Tofuswang/video-subtitle-skill` — Local Whisper Transcription & Subtitle Burn-in
- **Repo URL:** https://github.com/Tofuswang/video-subtitle-skill (**confirmed**)
- **Commit / Release:** `6144b6fbfb` / no releases (**confirmed**)
- **License:** MIT (`LICENSE` read: `Copyright (c) 2026 Wang Tofu`; **confirmed**)
- **Stars / Last Update:** 5 stars / `2026-04-18T05:50:43Z` (**confirmed**)
- **Dependencies:** `ffmpeg` (with `libass` / `ffmpeg-full` on macOS), `mlx-whisper` or `openai-whisper`.
- **What its scripts do & security review:** Pure instruction-only skill (`skills/video-subtitle/SKILL.md` only—no bundled scripts; **confirmed**). Instructs agent to extract WAV with FFmpeg, run local Whisper to SRT, clean zero-duration hallucinations and proper nouns, and burn subtitles. No network calls (aside from first-run Whisper model weights), no credential access. Note: references Claude-specific `AskUserQuestion` tool and `claude install`.
- **Fit:** **Partial reference only** — good checklist for Whisper SRT cleanup (zero-duration hallucination removal, macOS `ffmpeg-full` / `libass` gotcha), but Claude-specific and lacks word-level timestamps needed for surgical profanity bleeping.

### 5. `SpillwaveSolutions/whisper-transcribe` — Context-Grounded Whisper Skill
- **Repo URL:** https://github.com/SpillwaveSolutions/whisper-transcribe (**confirmed**)
- **Commit / Release:** `b38795f380` / no releases (**confirmed**)
- **License:** **No `LICENSE` file in repo** (`LICENSE` returned HTTP 404; `SKILL.md` frontmatter claims `license: MIT`, which is legally ambiguous without a bundled license file; **confirmed**).
- **Stars / Last Update:** 4 stars / `2025-12-29T16:27:09Z` (**confirmed**)
- **Dependencies:** `openai-whisper`, `ffmpeg`, Python 3.
- **What its scripts do & security review (`scripts/transcribe_with_context.py` read in full):** Runs `whisper` CLI via `subprocess.run(cmd, check=True)` (list args, no `shell=True`), reads sibling `*.md` files for proper-noun regex replacements, writes `<stem>_grounded.txt`. No network calls, no deletes, no credential access. **Spec defect:** `SKILL.md` puts `version`, `category`, `triggers`, `author`, `tags` at top level of frontmatter (fails `skills-ref validate`). Outputs plain `.txt` only (no timestamps).
- **Fit:** **Low fit** — lacks timestamps, fails `skills-ref`, missing repo `LICENSE`.

### 6. `tenfoldmarc/video-edit-skill` — Talking-Head Vertical Reel Skill
- **Repo URL:** https://github.com/tenfoldmarc/video-edit-skill (**confirmed**)
- **Commit / Release:** `3f01f2ebad` / no releases (**confirmed**)
- **License:** **No `LICENSE` file in repo** (all rights reserved by default; **confirmed**).
- **Stars / Last Update:** 242 stars / `2026-10-15T16:59:13Z` (**confirmed**)
- **Dependencies:** Claude Code, FFmpeg, Node.js 22+ (`npx --yes hyperframes@0.8.34`), Python 3.10+.
- **What its scripts do & security review (`scripts/setup.sh`, `setup.py`, `hf.py` inspected):** Creates a local Python venv, runs `pip install`, downloads sound effects from `raw.githubusercontent.com/heygen-com/hyperframes/...` (falling back to `curl -fsSL`), and invokes `npx --yes hyperframes@0.8.34`. **Concerns:** No open-source license; third-party runtime downloads (`pip`, `npx`, GitHub raw assets); tightly coupled to Claude Code + Instagram Reels.
- **Fit:** **Avoid** (unlicensed, wrong domain, heavy Node/HyperFrames dependency).

### 7. Content Moderation / Profanity Bleeping & Scene Detection Skills
- **Dedicated open-source Agent Skills (`SKILL.md`) for video profanity bleeping, visual content moderation, or PySceneDetect scene detection:** **None verified** as mature standalone open-source skills. Web searches turned up only unrelated chat-history profanity auditors (`Claude Profanity Skill`), Chinese social-media text/OCR compliance skills (`xhs-check`), or general media libraries (`Breakthrough/PySceneDetect`—a Python library, not a `SKILL.md`).
- **Implication:** This is a genuine greenfield gap for a focused, provider-agnostic Agent Skill suite backed by a Python CLI integrating `faster-whisper` (word-level timestamps), `PySceneDetect` / FFmpeg scene detection, and deterministic FFmpeg audio/video filtering.

---

## D. Existing Skill-Router Patterns

Three concrete primary-source implementations verified:

### 1. Static Markdown Router Table — `gokalpgecekusu/artcraft-skills` (`artcraft/SKILL.md`)
- **URL:** https://github.com/gokalpgecekusu/artcraft-skills/blob/main/artcraft/SKILL.md (**confirmed in primary source**)
- **How it decides which skill to load:** Deterministic 5-step prose ladder inside a ~120-line router `SKILL.md`: (1) explicit app name match → (2) file extension/format lookup table → (3) job-intent table ("Use when") + explicit disambiguation notes for overlapping pairs → (4) ask one short clarifying question naming candidates → (5) invoke the sibling skill by name or read `<skills-root>/<skill>/SKILL.md`.
- **How it keeps context small:** The router carries *zero* CLI flags, commands, or capabilities—only one-line routing rows and a hard rule ("Not a substitute for the app skill itself: load the matching SKILL.md before acting"). Each target skill loads only when selected. Zero extra runtime dependencies; 100% provider-agnostic and `skills-ref`-compliant.

### 2. Pure-Markdown Dynamic Scanner with Human-in-the-Loop — `Liber1917/skill-router`
- **URL:** https://github.com/Liber1917/skill-router/blob/main/SKILL.md (**confirmed in primary source**, MIT claimed in README, no `LICENSE` file, 3 stars, commit `e10e884d3c`)
- **How it decides which skill to load:** Uses an `ENTRY GUARD` (skip casual chat) → mandatory `SCAN` (instructs agent to read every installed `SKILL.md`'s frontmatter) → `MATCH` (single, pipeline, parallel, or compose) → `LOAD GUARD` (proposes plan with `[skill-router]` audit prefix and waits for user approval before loading). Optional Python TF-IDF CLI in `cli/`.
- **Context trade-off (warning):** Scanning *all* installed `SKILL.md` files on disk on every request defeats progressive disclosure when many skills are installed, and non-standard top-level `triggers:` breaks `skills-ref`. Good lesson on why a **small static router table** beats runtime directory scanning for a known suite of 4–6 sub-skills.

### 3. Hook-Injected External Classifier & Route Card — `hussi9/skill-router`
- **URL:** https://github.com/hussi9/skill-router/blob/main/skills/skill-router/SKILL.md (**confirmed in primary source**, MIT `LICENSE` verified, 47 stars, commit `f82714c0e1`, v4.2)
- **How it decides which skill to load:** A Claude Code `UserPromptSubmit` hook runs an external classifier (`jev_choose.py` against `~/.claude/skill_index.json`, with lexical + Gemini Flash-Lite fallback) and injects a compact 5-line **route card** (domain skill + process skill + completion gates) before the agent's first tool call; a `PreToolUse` / `Stop` hook enforces hard vs. soft routes.
- **How it keeps context small:** Pre-filters outside the main LLM context window so the main agent only sees a tiny route card, and never re-cards an already-loaded skill. **Trade-off:** Heavily Claude Code hook-specific (`UserPromptSubmit`, `CLAUDE_PLUGIN_ROOT`) and relies on external model calls—**not provider-agnostic**.

**Router design conclusion for our project:** Adopt the **ArtCraft static router table** pattern (small `<150`-line router `SKILL.md` with clear decision rules + disambiguation notes + sibling sub-skills), because our suite has only a few focused sub-skills (e.g., transcribe/align, detect/review, render/export) and must stay 100% provider-agnostic without hooks or external APIs.

---

## E. Open-Source Local Movie Filtering Tools & Standard Formats

### 1. Open-Source Tools

| Tool | Repo URL | License (LICENSE read) | What It Does | Reuse / Compatibility Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **cleanvid** | https://github.com/mmguero/cleanvid (95 stars, `v1.8.0`, `cf81e699a3`) | **BSD-3-Clause** (**confirmed**) | Python CLI: takes video + `.srt` (or extracts/downloads via `subliminal`), matches against `swears.txt`, writes clean `.srt`, mutes audio via FFmpeg (video stream-copied), or exports MPlayer/Kodi `.edl` or PlexAutoSkip JSON. (**confirmed in README**) | Reuse concept of stream-copying video + re-encoding only audio during mute/bleep; study its `swears.txt` word-list format & EDL/PlexAutoSkip JSON exporters. |
| **monkeyplug** | https://github.com/mmguero/monkeyplug (45 stars, `v2.1.9`, `f35546846e`) | **BSD-3-Clause** (**confirmed**) | Sister Python CLI to `cleanvid`: transcribes audio/video using Whisper or Vosk (or loads saved transcript), matches words against `swears.txt` / JSON word list, mutes or **bleeps** via FFmpeg, remuxes copying video stream. (**confirmed in README**) | Directly relevant pattern: cached transcript reuse, word-level mute/bleep with FFmpeg, JSON swear-list format. |
| **PlexAutoSkip** | https://github.com/mdhiggins/PlexAutoSkip (220 stars, `abcbf00108`, maintenance mode) | **MIT** (**confirmed**) | Background Python daemon monitoring local Plex LAN playback via Plex Companion API to auto-skip or mute Plex markers or custom JSON definitions. (**confirmed in README**) | Optional export target (custom JSON skip/mute definitions) for Plex LAN users; note project is in maintenance mode and LAN-only. |
| **Hayaa for Plex (Cleanplex)** | https://github.com/nazmolla/Cleanplex (17 stars, `v0.2.9`, `47f49cff06`) | **GPL-3.0** (**confirmed**) | Self-hosted Plex service: pre-scans library locally for nudity & profanity (or imports skip files), stores segments in DB, skips/mutes per Plex account during playback; optional community sync. (**confirmed in README**) | Copyleft (GPL-3.0)—do **not** copy code into a permissive project; conceptually validates separating offline scan → reviewable segment list → playback/render action. |
| **MovieContentFilter (MCF)** | https://github.com/delight-im/MovieContentFilter (158 stars, `ab7faf7941`, last updated 2020) | **AGPL-3.0** (**confirmed**) | Open standard + PHP web platform for crowdsourced, category/severity/channel-tagged movie filter files (`.mcf`), plus export to EDL, M3U, XSPF. (**confirmed in README & PHP source**) | **AGPL-3.0**—do not copy code, but **be format-compatible** with `.mcf` import/export (plain-text WebVTT-derived schema, see below). |
| **Editarr** | https://github.com/Editarr-EDL/Editarr (1 star, `v0.1.31`, `7085a5c47f`) | **GPL-3.0** (**confirmed**) | Self-hosted Jellyfin companion: local AI scans (audio profanity/blasphemy, visual unsafe imagery, credits), interactive human review UI using MCF categories/severities, imports/exports `.edl`, `.mcf`, `.skp`. Never alters source media. (**confirmed in README**) | Validates the exact workflow our agent skill should orchestrate: local scan → human-in-the-loop review → EDL/MCF sidecar export (plus optional FFmpeg burned-in clean copy). |
| **jellyfin-edl** | https://github.com/Editarr-EDL/jellyfin-edl (0 stars, `v1.0.1`, `e8c626a856`) | **AGPL-3.0** (**confirmed**) | Jellyfin plugin serving per-user or default `.edl` and `.mcf` sidecars from `edl/<userId>/Movie.user-<id>.edl`, `edl/Movie.edl`, `mcf/<userId>/...`, `mcf/Movie.mcf`. (**confirmed in README**) | Good reference for Jellyfin sidecar path conventions if users choose non-destructive playback over FFmpeg re-encoding. |
| **jellyfin-plugin-moviecontentfilter** | https://github.com/jacob-willden/jellyfin-plugin-moviecontentfilter (18 stars, early WIP, moving to Codeberg) | **GPL-3.0-only** (**confirmed**) | Early Jellyfin plugin combining VideoSkip + Intro Skipper concepts for MCF playback filtering. (**confirmed in README**) | Informational only (early WIP). |

### 2. Exact File Format Specifications (Verified from Primary Source Code)

#### A. MPlayer / Kodi EDL (`.edl`)
Verified from MPlayer official docs (https://mplayerhq.hu/DOCS/HTML/en/edl.html; **confirmed on primary page**) and Kodi's primary C++ parser (`xbmc/cores/EdlEdit.h` and `xbmc/cores/VideoPlayer/Edl/EdlParsers/EdlFileParser.cpp` at https://github.com/xbmc/xbmc; **confirmed in primary source**; note `kodi.wiki/view/Edit_decision_list` was gated behind a Cloudflare challenge and not bypassed):

- **File naming:** Adjacent sidecar with same basename and `.edl` extension (e.g., `Movie.mkv` → `Movie.edl`; Kodi `CEdlFileParser::GetEdlFilePath`).
- **Line syntax:** One entry per line, whitespace-separated:
  ```text
  <start> <end> <action>
  ```
  - Kodi also accepts 2-field lines `<pos> <action>` (sets `end = start`, used for scene markers) and skips comment lines starting with `##`.
- **Timestamp formats:**
  - **MPlayer (universal subset):** Floating-point seconds only (e.g., `5.3 7.1 0`).
  - **Kodi extensions (`EdlFileParser.cpp`):** Also parses `HH:MM:SS` / `HH:MM:SS.sss` (ms padded/truncated to 3 digits) and `#12345` frame numbers (requires `fps > 0`).
- **Action codes (`EDL::Action` in `EdlEdit.h`):**
  - `0` = **CUT** (MPlayer: skip; Kodi: hard cut—removes cut duration from displayed timeline and seeking).
  - `1` = **MUTE** (MPlayer & Kodi: mute audio between `start` and `end`, video plays normally).
  - `2` = **SCENE** (Kodi extension: scene/chapter marker placed at `edit.end`).
  - `3` = **COMM_BREAK** (Kodi extension: commercial break auto-skipped once on forward playback, re-watchable on rewind; subject to Kodi's merge/min-length heuristics).
- **Example (universally compatible MPlayer + Kodi):**
  ```text
  5.300 7.100 0
  15.000 16.700 1
  ```
- **Compatibility recommendation:** Emit **floating-point seconds** with actions `0` (cut/skip) and `1` (mute) for universal MPlayer/Kodi/mpv compatibility; only emit `##` comments or actions `2`/`3` behind a `--kodi-extensions` flag.

#### B. Movie Content Filter (`.mcf`)
Verified directly from primary serialization/parser code in `delight-im/MovieContentFilter` (`Website/app/Lib/Mcf/Mcf.php`, `Annotation.php`, `Content.php`, `WebvttTiming.php`, `WebvttTimestamp.php`, and `Database/MySQL/02 Seeds.sql` at https://github.com/delight-im/MovieContentFilter; **confirmed in primary source**):

- **Container format:** Plain UTF-8 text modeled on WebVTT (`Mcf::VERSION_DEFAULT = '1.1.0'`).
- **Header & metadata (`Mcf::__toString()` & `Mcf::CONTAINER_REGEX`):**
  - Line 1: `WEBVTT MovieContentFilter 1.1.0`
  - Optional metadata `NOTE` block (keys emitted by `Mcf::__toString()`: `TITLE`, `YEAR`, `TYPE`, `SEASON`, `EPISODE`, `SOURCE`, `IMDB`, `RELEASE`, `COMMENT` — note `Mcf::CONTAINER_REGEX` actually expects `WEBVTT MovieContentFilter <ver>\n\nNOTE\nSTART <ts>\nEND <ts>\n\n<blocks>` when parsing back, so parsers should accept optional metadata `NOTE` blocks before the `START`/`END` `NOTE` block!).
  - Reference-duration `NOTE` block:
    ```text
    NOTE
    START 00:00:00.000
    END 01:45:12.500
    ```
- **Annotation blocks** (separated by blank lines `\R\R`, parsed by `Annotation::parse` + `WebvttTiming::parse` + `Content::parse`):
  - **Line 1 (timing):** `HH:MM:SS.mmm --> HH:MM:SS.mmm` (zero-padded 2+ digit hours, 2-digit min, 2-digit sec, 3-digit ms).
  - **Lines 2+ (one or more content lines per cue):** Must match `Content::REGEX = '/^([a-z]+)=([a-z]+)(?:=([a-z]+))?(?: # (.+?))?$/mi'`:
    ```text
    <category>=<severity>[=<channel>][ # <comment>]
    ```
    - `category`: alphabetic identifier from MCF taxonomy (`02 Seeds.sql` defines 9 topics: `Commercial content`, `Discrimination`, `Dispensable scenes`, `Drugs`, `Fear`, `Language`, `Nudity`, `Sex`, `Violence`; examples: `language`, `blasphemy`, `vulgarity`, `sexualDialogue`, `nudity`, `fullNudity`, `sex`, `violence`).
    - `severity`: `low` | `medium` | `high` (`none` exists in preferences only).
    - `channel` (optional, defaults to `both`): `both` | `video` | `audio`.
    - `# <comment>` (optional): free-text note or annotation URL.
- **Concrete valid `.mcf` example (matching `Mcf.php` + `Annotation.php` + `Content.php`):**
  ```text
  WEBVTT MovieContentFilter 1.1.0

  NOTE
  START 00:00:00.000
  END 01:32:10.000

  00:01:12.400 --> 00:01:13.150
  vulgarity=high=audio # profanity

  00:14:05.000 --> 00:14:28.500
  violence=high=both # graphic fight scene
  language=medium=audio
  ```
- **Compatibility recommendation:** Use an internal JSON edit-plan schema that carries `(start_ms, end_ms, category, severity, channel, action, confidence, reason)` so our Python CLI can losslessly **import and export** both **`.mcf`** (rich multi-profile semantic annotations) and **`.edl`** (universal MPlayer/Kodi player cut/mute instructions), as well as render a clean local video via FFmpeg (video stream-copy + audio mute/bleep, or re-encoded scene cuts).

---

## F. Summary: Adopt, Adapt, Avoid

### Adopt
1. **Strict Agent Skills spec compliance + CI validation:** Only use the 6 official frontmatter keys (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`), put extra metadata inside `metadata:`, keep `SKILL.md` < 500 lines / < 5,000 tokens, keep file references 1 level deep, keep skill folders **flat** (never nested in categories), and validate every skill with `skills-ref validate` in CI.
2. **Primary `.agents/skills/` layout + Claude Code bridge:** Ship skills at `.agents/skills/<skill-name>/SKILL.md` (works natively in Codex, Gemini CLI, OpenCode, Cursor, GitHub Copilot) plus a thin installer/symlink helper for `.claude/skills/` (`~/.claude/skills/`). Give every skill a self-descriptive kebab-case `name` (since Codex CLI ≥0.176.0 hides descriptions in the initial list by default).
3. **ArtCraft static router table pattern:** One small central router `SKILL.md` (~100–150 lines) with a task/format table and disambiguation rules pointing to 3–5 focused sibling sub-skills, all invoking one shared Python CLI.
4. **Typed JSON edit-plan + security boundary (`kajisho5/video-editing-skill`):** Never let the LLM pass raw `ffmpeg` argv or `filter_complex` strings; accept a validated JSON plan with workspace path confinement, symlink-escape checks, closed filter vocabularies, dry-run `plan` mode, and post-render `ffprobe` verification.
5. **Dual-format interoperability (`.edl` + `.mcf`) & non-destructive workflow:** Support local scan → human-in-the-loop review → export to universal MPlayer/Kodi `.edl` (float seconds, actions `0`/`1`) and rich `.mcf` v1.1.0, plus optional FFmpeg clean-copy render (video stream-copy for mute/bleep edits, like `cleanvid`/`monkeyplug`).

### Adapt
1. **SRT + local ASR pipeline (`cleanvid`, `monkeyplug`, `video-subtitle-skill`):** Combine existing subtitle inspection with local `faster-whisper` word-level timestamps and zero-duration hallucination cleanup, caching transcripts locally so users can re-filter with different strictness profiles without re-transcribing.
2. **Single-pass verification UX (`kajisho5/ffmpeg-skill`):** Have the shared Python CLI return compact structured JSON (duration, streams, applied edits, verification status) so the agent doesn't burn context turns probing outputs manually.
3. **Installer script (`artcraft-skills/install.sh`):** Provide offline-safe local install scripts (`install.sh` / `install.ps1`) with explicit target flags (`--claude`, `--opencode`, `--gemini`, default `~/.agents/skills`) and no network execution.

### Avoid
1. **Non-standard top-level frontmatter fields** (e.g., `triggers:`, `version:`, `tags:` outside `metadata:`), which break `skills-ref validate`.
2. **Nested category directories or skills-inside-skills:** Breaks Gemini CLI (`['SKILL.md', '*/SKILL.md']`) and isn't defined in the spec.
3. **Hook-coupled or directory-scanning routers** (`hussi9/skill-router`, `Liber1917/skill-router`): Either vendor-locked to Claude Code hooks or defeats progressive disclosure.
4. **Auto-downloading binaries/models or `curl | sh` at runtime** (`tenfoldmarc/video-edit-skill`, `ffmpeg-skill setup` auto-package-manager): Document prerequisites clearly and require explicit opt-in for any model download.
5. **Copyleft (GPL/AGPL) code copying or unlicensed skills:** Do not copy code from GPL/AGPL tools (`Editarr`, `Cleanplex`, `MovieContentFilter`) or unlicensed repos (`tenfoldmarc/video-edit-skill`, `whisper-transcribe`); implement clean-room Python compatible with the open `.edl` and `.mcf` file formats instead.
6. **Heavy NLE backends (`FilmCraft`, HyperFrames/Node):** Unnecessary complexity and alpha instability compared to a focused Python + FFmpeg CLI.
