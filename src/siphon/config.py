"""Configuration models for Siphon, validated with Pydantic v2."""

from __future__ import annotations

import re
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import AliasChoices, BaseModel, Field, field_validator

# Quality type: an integer (e.g. 1080, 1440) or the literal "max"
Quality = Union[int, Literal["max"]]

DEFAULT_AD_PROMPT = textwrap.dedent("""\
    You are analyzing a podcast/video transcript to identify non-content segments
    that should be removed for personal use. Identify any of the following:
    - Paid sponsor reads or product promotions
    - Patreon, membership, or donation pitches
    - Merchandise promotion
    - Social media follow requests
    - Newsletter or mailing list signups
    - App review/subscribe/like requests
    - Live show or event ticket promotions
    - Cross-promotion of other shows or networks
    - Detailed credits or listing of all the individual contributors
    - The host's own book, course, or consulting pitch

    The transcript is provided in two formats:
    1. SEGMENTS — coarse time-stamped chunks for understanding context and flow
    2. WORD TIMESTAMPS — per-word timing for precise cut points

    Use the SEGMENTS to identify which parts of the content are ads vs real content.
    Then use the WORD TIMESTAMPS to pick the exact start and end times for each cut.
    Start each cut at the first word of the ad segment. End each cut after the last word
    before real content resumes. The closing line belongs to the ad: "Learn more at
    example.com", the web address, the offer, the disclaimer. Be precise — do not clip
    real content.

    Read to the very last line: long episodes usually have several ad breaks, including
    some after the credits. Check every "quick break", "support for this show comes from",
    "this message comes from", "brought to you by" and "sponsored by". Host-read ads can
    sound like conversation: a personal story about a product that ends in a web address,
    an offer or a code. Cut from where that pitch begins.

    All times you return are plain seconds from the start of the episode.

    Return ONLY JSON. No explanation, no markdown fences. Format:
    {
      "segments": [
        {
          "start": 0.0,
          "end": 0.0,
          "type": "ad",
          "label": "brief human-readable label",
          "confidence": 0.0
        }
      ]
    }
    Confidence is 0.0-1.0. Only include segments with confidence >= 0.5.
    If no ad segments found, return {"segments": []}.
""")


class ServerConfig(BaseModel):
    host: str
    port: int
    base_url: str
    media_base_url: str = ""
    timezone: str = "America/Los_Angeles"


class AuthConfig(BaseModel):
    username: str
    password: str


class StorageConfig(BaseModel):
    download_dir: str
    database: str
    max_disk_gb: int = 100
    # Keep each episode's original (pre-cut) audio and its transcript so the Episodes page can
    # show what was cut and let you compare. Uses roughly twice the disk per cut episode.
    keep_inspection_data: bool = False
    youtube_keep_per_feed: int = 50
    podcast_keep_per_feed: int = 200


class ScheduleConfig(BaseModel):
    check_interval_minutes: int = 30
    youtube_feeds_per_check: int = 10
    podcast_feeds_per_check: int = 30

    # YouTube — gentle on a single platform
    youtube_download_interval_minutes: int = 5
    youtube_download_workers: int = 2
    youtube_download_delay_seconds: int = 120
    youtube_max_downloads_per_hour: int = 10

    # Podcast — many different hosts, small files
    podcast_download_interval_minutes: int = 5
    podcast_download_workers: int = 10
    podcast_download_delay_seconds: int = 2
    podcast_max_downloads_per_hour: int = 120


class YouTubeConfig(BaseModel):
    api_key: str
    quota_cooldown_hours: int = 4
    country: str = "US"
    # yt-dlp player clients for cookie-authenticated downloads.  None lets
    # yt-dlp choose (recommended -- pins go stale as YouTube changes clients).
    player_clients: list[str] | None = None


class CookiesConfig(BaseModel):
    source: str = "browser"
    browser: str = "firefox"


class LLMConfig(BaseModel):
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_workers: int = 1
    # Transcribe in pieces of about this many minutes, so memory use does not grow with episode
    # length. 0 = the whole file at once.
    whisper_chunk_minutes: int = 20
    whisper_word_timestamps: bool = True
    word_timestamps_max_minutes: int = 45
    # Which model does ad detection: "claude" (the Claude Code CLI, `claude -p`,
    # signed in on this machine) or "gemini" (the Gemini API, needs an API key).
    # Episodes already queued go to whichever provider is set when their turn comes.
    provider: Literal["claude", "gemini"] = "claude"
    claude_model: str = "claude-sonnet-5-6"
    claude_effort: str = "medium"  # low | medium | high | max
    gemini_model: str = "gemini-4-hydrogen"
    # Falls back to the GEMINI_API_KEY / GOOGLE_API_KEY environment variable.
    gemini_api_key: Optional[str] = None
    # Gemini 3+ thinking depth ("low" | "high"); None uses the model default.
    gemini_thinking_level: Optional[str] = None
    default_ad_prompt: str = DEFAULT_AD_PROMPT
    confidence_threshold: float = 0.75
    min_segment_duration: int = 7
    # A longer block is sent back to the LLM once to be split into separate ads; anything still
    # over this is left in, as a guard against a runaway detection.
    max_segment_duration: int = 600
    # When a line like "support for this show comes from" was not flagged, ask the LLM about that
    # stretch again. Also covers the split above. Costs an extra call only when it finds something.
    recheck_missed_ads: bool = True
    # Move cut points into the pause next to them, so no scrap of an ad is left behind.
    snap_cuts_to_silence: bool = True
    # How far a cut's end may move forward to reach a pause (never more than 1.5).
    snap_window_seconds: float = Field(1.5, ge=0)
    # Detected ads this many seconds apart or closer are judged and cut as one
    # chunk, gap included: a lower-confidence or short segment next to a sure
    # ad goes with it. The cutter also drops content this short between cuts
    # or at either end of the file (never less than its own 1 s floor).
    merge_gap_seconds: float = Field(2.0, ge=0)
    # Insert a short chime wherever an ad was cut, so you can hear that something was removed.
    # One chime per cut: ads that were cut together get just one. mp3 and aac audio only.
    chime_on_cut: bool = False
    chime_volume: float = 0.5
    llm_concurrency: int = Field(3, validation_alias=AliasChoices("llm_concurrency", "claude_concurrency"))


def normalize_date_cutoff(v: object) -> str | None:
    """Coerce a date cutoff to ``YYYYMMDD``.

    Filters compare cutoffs to ``YYYYMMDD`` upload dates as strings, so any
    other format (``2026-01-01``, ``1/1/26``, a YAML date) silently breaks
    the comparison. Unrecognized strings are passed through unchanged.
    """
    if v is None or v == "":
        return None
    if hasattr(v, "strftime"):  # YAML parses bare 2026-01-01 as a date
        return v.strftime("%Y%m%d")
    s = str(v).strip()
    if re.fullmatch(r"\d{8}", s):
        return s
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    return s


class FeedDefaults(BaseModel):
    mode: Literal["video", "audio"] = "video"
    quality: Quality = 1440
    sponsorblock: bool = True
    sponsorblock_categories: list[str] = [
        "sponsor",
        "selfpromo",
        "interaction",
        "intro",
        "outro",
    ]
    sponsorblock_delay_minutes: int = 1440
    block_shorts: bool = True
    min_duration_seconds: int = 60
    date_cutoff: str | None = None
    # Rolling alternative to date_cutoff: ignore episodes older than this many days
    max_age_days: int | None = Field(None, ge=1)
    title_exclude: list[str] = []
    llm_trim: bool = False

    @field_validator("date_cutoff", mode="before")
    @classmethod
    def _validate_date_cutoff(cls, v: object) -> str | None:
        return normalize_date_cutoff(v)

    @field_validator("quality", mode="before")
    @classmethod
    def _validate_quality(cls, v: object) -> Quality:
        if isinstance(v, str):
            if v.lower() == "max":
                return "max"
            # Allow numeric strings like "1080"
            try:
                return int(v)
            except ValueError:
                raise ValueError(f"quality must be an integer or 'max', got {v!r}")
        return v  # type: ignore[return-value]


class FeedConfig(BaseModel):
    """Per-feed configuration. All FeedDefaults fields are optional so that
    omitted values inherit from the top-level defaults."""

    name: str
    url: str

    @field_validator("url", mode="before")
    @classmethod
    def _strip_url(cls, v: object) -> str:
        return v.strip() if isinstance(v, str) else v  # type: ignore[return-value]
    type: Literal["youtube", "podcast"] = "youtube"

    mode: Optional[Literal["video", "audio"]] = None
    quality: Optional[Quality] = None
    sponsorblock: Optional[bool] = None
    sponsorblock_categories: Optional[list[str]] = None
    sponsorblock_delay_minutes: Optional[int] = None
    block_shorts: Optional[bool] = None
    min_duration_seconds: Optional[int] = None
    date_cutoff: Optional[str] = None
    max_age_days: Optional[int] = Field(None, ge=1)
    title_exclude: Optional[list[str]] = None
    llm_trim: Optional[bool] = None

    # Per-feed prompt customization (not in FeedDefaults)
    # (the claude_* spellings are still accepted from older config files)
    prompt_extra: Optional[str] = Field(
        None, validation_alias=AliasChoices("prompt_extra", "claude_prompt_extra"))
    prompt_override: Optional[str] = Field(
        None, validation_alias=AliasChoices("prompt_override", "claude_prompt_override"))

    # Display name for RSS/UI (not in FeedDefaults)
    display_name: Optional[str] = None

    @field_validator("date_cutoff", mode="before")
    @classmethod
    def _validate_date_cutoff(cls, v: object) -> str | None:
        return normalize_date_cutoff(v)

    @field_validator("quality", mode="before")
    @classmethod
    def _validate_quality(cls, v: object) -> Quality | None:
        if v is None:
            return None
        if isinstance(v, str):
            if v.lower() == "max":
                return "max"
            try:
                return int(v)
            except ValueError:
                raise ValueError(f"quality must be an integer or 'max', got {v!r}")
        return v  # type: ignore[return-value]


class ResolvedFeed(BaseModel):
    """A feed with all defaults resolved — no Optional fields."""

    name: str
    url: str
    type: Literal["youtube", "podcast"]
    mode: Literal["video", "audio"]
    quality: Quality
    sponsorblock: bool
    sponsorblock_categories: list[str]
    sponsorblock_delay_minutes: int
    block_shorts: bool
    min_duration_seconds: int
    date_cutoff: str | None
    max_age_days: int | None = None
    title_exclude: list[str]
    llm_trim: bool

    # Per-feed prompt customization (no default fallback)
    prompt_extra: str | None = None
    prompt_override: str | None = None

    # Display name for RSS/UI (no default fallback)
    display_name: str | None = None


class SiphonConfig(BaseModel):
    server: ServerConfig
    auth: Optional[AuthConfig] = None  # None: feeds and API need no password
    storage: StorageConfig
    youtube: YouTubeConfig
    schedule: ScheduleConfig = ScheduleConfig()
    cookies: CookiesConfig = CookiesConfig()
    defaults: FeedDefaults = FeedDefaults()
    llm: LLMConfig = LLMConfig()
    feeds: list[FeedConfig]


def resolve_feed(feed: FeedConfig, defaults: FeedDefaults) -> ResolvedFeed:
    """Merge a FeedConfig onto FeedDefaults.

    For every field defined in FeedDefaults, use the feed-level value when it
    is not None; otherwise fall back to the corresponding default value.
    """
    merged: dict = {"name": feed.name, "url": feed.url, "type": feed.type}
    for field_name in FeedDefaults.model_fields:
        feed_value = getattr(feed, field_name)
        if feed_value is not None:
            merged[field_name] = feed_value
        else:
            merged[field_name] = getattr(defaults, field_name)
    # Per-feed-only fields (not in FeedDefaults)
    merged["prompt_extra"] = feed.prompt_extra
    merged["prompt_override"] = feed.prompt_override
    merged["display_name"] = feed.display_name
    # A rolling age limit becomes a date cutoff (YYYYMMDD); the later of the two wins
    if merged.get("max_age_days"):
        rolling = (datetime.now(timezone.utc) - timedelta(days=merged["max_age_days"])).strftime("%Y%m%d")
        explicit = merged.get("date_cutoff")
        merged["date_cutoff"] = max(explicit, rolling) if explicit else rolling
    return ResolvedFeed(**merged)


def load_config(path: str) -> SiphonConfig:
    """Read a YAML file and return a validated SiphonConfig."""
    raw = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    cfg = SiphonConfig(**data)
    # Store the source path so the UI can save back to it
    cfg._config_path = str(Path(path).resolve())  # type: ignore[attr-defined]
    return cfg
