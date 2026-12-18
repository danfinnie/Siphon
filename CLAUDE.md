# Siphon - Claude Code Guide

## What this is
Self-hosted podcast pipeline: YouTube channels + podcast RSS feeds → SponsorBlock cuts → Whisper transcription → LLM ad detection (Claude CLI or Gemini API) → clean RSS feeds served over the Tailnet to podcast apps.

## Running & Testing
```bash
# Run the app (config lives outside repo — never commit secrets)
python -m siphon -c "/path/to/siphon-data/config.yaml"

# Run tests (380+, must all pass before committing)
python -m pytest tests/ -x -q
```

## Security
This is a public repo. NEVER commit:
- config.yaml (contains API keys, auth credentials, Tailscale hostname)
- Database files (.db)
- Media files
- Personal paths, hostnames, or feed URLs
- temp.txt or any scratch files with personal data

All personal config/data lives outside the repo. The .gitignore covers config.yaml, *.db, media/, and temp.txt.

## Architecture
Three-queue pipeline: Download → Whisper → LLM (Claude or Gemini, `llm.provider`, default `claude`). Each runs independently on its own scheduler interval. Episodes flow: `pending` → `eligible` → `downloading` → `pending_whisper` → `pending_claude` → `done`. Feeds without LLM trim skip directly to `done`.

Key modules:
- `pipeline.py` — orchestrates all three workers, feed checking, download/whisper/LLM processing
- `db.py` — SQLite with WAL mode, all episode state management, migrations via ALTER TABLE
- `config.py` — Pydantic v2 models, `resolve_feed()` merges per-feed overrides onto defaults
- `app.py` — FastAPI factory with lifespan, APScheduler, security middleware
- `routes/ui.py` — Web UI (htmx SPA), stats dashboard, feed management, OPML import
- `youtube.py` — YouTube Data API v3 (playlistItems + videos.list for duration/region)
- `ad_detect.py` — `detect_ads` dispatches on `llm.provider`: `detect_ads_claude` (Claude Code CLI `claude -p`, prompt via a temp file on stdin, M:SS transcript, unchanged from before Gemini) or `detect_ads_gemini` (google-genai SDK); both use the JSON schema and the same `LLMError` family
- `cutter.py` — ffmpeg segment cutting via inversion (keep-ranges, not sequential cuts)
- `sponsorblock.py` — SponsorBlock API for segment count + duration
- `filters.py` — Pure functions for short/duration/title/date filtering

## Key Patterns

### DB updates use kwargs
```python
db.update_episode_status(video_id, feed_name, "done", file_size=123, duration=456)
```
Any column can be set via kwargs. Watch for NULL vs missing — use `(ep.get("col") or 0)` not `ep.get("col", 0)` because SQLite columns can be NULL.

### Config reload
Scheduler reloads config from disk before each job. UI routes also reload on each request. The config object has `_config_path` for save-back.

### htmx integration
Templates use conditional extends: `{% if not is_htmx %}{% extends "base.html" %}{% endif %}`. Routes use `_render()` which passes `is_htmx` to template context. POST actions use `_redirect()` which returns `HX-Redirect` header for htmx, 303 for normal requests.

### Feed type detection
YouTube URLs auto-detected from URL (youtube.com, youtu.be, m.youtube.com). Everything else is podcast. No manual type picker in add form.

### SponsorBlock
Categories must be sent as `json.dumps(list)` not `str(list)` — the API silently returns 0 with Python's `str()` format (single quotes). SB cuts happen in yt-dlp postprocessors (stream copy, `force_keyframes: False` — it re-encodes the whole file, and never once succeeded in production). Postprocessor order must match yt-dlp's CLI: SponsorBlock → ModifyChapters → FFmpegMetadata → EmbedThumbnail. Cutting after the thumbnail is embedded demotes the cover to a regular video track. `sb_cuts_applied` records what yt-dlp actually cut (`_SponsorBlockReport`), not the API count.

### Duration
YouTube Data API playlistItems.list does NOT return duration. We make a separate videos.list call (same 1 unit/50 videos cost) to get `contentDetails.duration` (ISO 8601) and `regionRestriction`. Post-download, ffprobe captures actual duration as safety net.

### Episode status transitions
Download functions set the correct next status atomically (`pending_whisper` if llm_trim, `done` if not). Do NOT set `done` then upgrade — that two-step pattern caused orphaned episodes on crash.

## Common Pitfalls
- `INSERT OR REPLACE` on feeds triggers CASCADE DELETE on episodes — use `ON CONFLICT DO UPDATE`
- Windows filenames can't have colons — sanitize video IDs with `re.sub(r'[^\w-]', '_', id)`
- `asyncio.create_task()` without saving reference → task gets garbage collected. Store in `app.state._background_tasks`
- YouTube API `search.list` costs 100 units/call vs `playlistItems.list` at 1 unit — never use search
- CUDA Whisper forced to 1 worker (CTranslate2 can't do concurrent GPU kernels)
- Whisper prompt piped via stdin, not CLI arg (Windows 32K char limit)
- Region-blocked videos filtered during discovery via `contentDetails.regionRestriction`
- Ad-detection failures are typed in `ad_detect.py` for both providers: `LLMAuthError` (Claude CLI logged out / Gemini key missing or rejected → worker pauses 10 min, alert in tray + activity footer), `LLMTransientError` (overload / usage or quota limit / 5xx / network → backoff, no strike), plain `LLMError` (3 strikes → `LLM: skipped`). The provider is read when an episode's turn comes, so switching `llm.provider` moves queued `pending_claude` episodes too. Gemini's key comes from `llm.gemini_api_key`, else `GEMINI_API_KEY` / `GOOGLE_API_KEY`
- The episode status `pending_claude`, the DB column `claude_duration_seconds` and the `"claude"` worker key in activity/UI stats are legacy names kept to avoid a data migration; they mean the LLM stage, whichever provider runs it. Per-feed `claude_prompt_extra` / `claude_prompt_override` and `llm.claude_concurrency` are still accepted as aliases
- YouTube player clients: don't pin them in code. Pins go stale silently: `web_embedded` (pinned 2026-08 when `web_creator` 403'd) became SABR-only around 2026-11-19, and every download was 360p for days. yt-dlp picks clients (override via `youtube.player_clients`), the muxed `/best` fallback refuses ≤360p (`_MIN_MUXED_FALLBACK_HEIGHT`) so a SABR'd client fails over to the anonymous retry, and yt-dlp warnings go to siphon.log (`yt-dlp: ...`). Downloads that suddenly 403 or drop quality across every feed = upgrade yt-dlp (`pip install --user -U "yt-dlp[default]"`) and check client selection, not cookies
- Media files go through ffmpeg stream copy in several places (`cutter.py`). Always map streams explicitly: ffmpeg's default selection keeps one video stream by its own ranking, and has picked a cover PNG over the real video. Every concat piece must carry the same streams (a piece with no video keyframe has no video track), and ffmpeg can exit 0 while writing an mp4 with no moov atom, so cut output is validated (duration, video present) before replacing the original
- Read subprocess output with `encoding="utf-8", errors="replace"`, never bare `text=True`: on Windows that decodes with cp1252 and a non-ASCII episode title in ffmpeg's output aborts the cut (`tests/test_encoding.py` has an AST guard). Stream-copied cut pieces are probed with `-f` set to the source's demuxer, because ffprobe can misidentify a headerless piece
- ffprobe's `format=duration` is only a bitrate guess for MP3 and ADTS AAC: a podcast stitched from pieces at different bitrates (dynamic ad insertion) read as 82 s when it ran 215 s, and every cut silently dropped everything after the guessed end. `cutter.get_duration` measures those formats by reading their packets, and the last keep-range has no `-to`
- A cut that fails twice serves the episode uncut with `high_confidence` emptied; the audit keeps them as `failed_cuts` plus `cut_error`, and records the `limits` it was judged with, so the Episodes page's "Why not cut" names the exact cause
- Episodes page (`routes/episodes.py`, `inspector.py`, `reprocess.py`) only has original audio and transcripts to show when `storage.keep_inspection_data` is on; `episode_files.remove_extras` must be called wherever an episode's file is deleted

## Commit Convention
Always run tests before committing. Include `Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>` in commit messages. Push after each commit. User prefers autonomous milestone commits, not batching.
