"""Ad segment detection with structured output, through Claude or Gemini.

``llm.provider`` picks the backend: ``claude`` (the default) runs the Claude
Code CLI (``claude -p``), ``gemini`` calls the Gemini API through google-genai.
Both raise the same :class:`LLMError` family, so the pipeline's back-off and
strike logic does not care which one ran.
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from siphon.config import LLMConfig, ResolvedFeed

logger = logging.getLogger(__name__)

# JSON Schema for the structured output (both providers)
AD_SEGMENTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "type": {"type": "string"},
                    "label": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["start", "end", "label", "confidence"],
            },
        },
    },
    "required": ["segments"],
}

PROVIDER_NAMES = {"claude": "Claude", "gemini": "Gemini"}

REQUEST_TIMEOUT_SECONDS = 300
DEFAULT_MODEL = "gemini-4-hydrogen"
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

CLI_TIMEOUT_SECONDS = 300
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"


def provider_name(llm_config: LLMConfig | None) -> str:
    """Display name of the configured ad-detection provider ("Claude" / "Gemini")."""
    provider = getattr(llm_config, "provider", None) or "claude"
    return PROVIDER_NAMES.get(provider, provider.capitalize())


class LLMError(RuntimeError):
    """The ad-detection request failed for an episode-specific or unknown reason.

    The pipeline counts these against the episode (three strikes → skipped).
    """


class LLMAuthError(LLMError):
    """The provider can't be used until someone fixes its credentials.

    Gemini: no API key, or the key was rejected (``llm.gemini_api_key`` /
    ``GEMINI_API_KEY``).  Claude: the CLI is logged out or its OAuth session
    could not be refreshed (``claude /login`` on the host).

    Systemic: every request fails until that is fixed, so the pipeline pauses
    the worker and raises an alert instead of burning each episode's retries.
    """


class LLMTransientError(LLMError):
    """Server overload, rate/quota limit, timeout, or a network error.

    Expected to clear on its own; the pipeline backs off and retries later
    without penalising the episode.
    """


# ------------------------------------------------------------------ #
# Gemini failure classification
# ------------------------------------------------------------------ #

# Matched against the lower-cased error text when no HTTP status is known.
# Auth is checked first so "api key expired" can never be read as transient.
# Numeric HTTP codes need word boundaries: "150000 tokens" must not look like a 500.
_AUTH_RE = re.compile(
    r"api key not valid|api_key_invalid|invalid api key|api key expired|permission_denied"
    r"|unauthenticated|unauthorized|\b401\b|\b403\b"
)
_TRANSIENT_RE = re.compile(
    r"overloaded|unavailable|resource_exhausted|quota|rate.?limit|deadline_exceeded"
    r"|\b5(?:00|02|03|04)\b|\b429\b|internal server error|timed? ?out|timeout"
    r"|econnreset|etimedout|econnrefused|network error|connection error|connection reset"
)


def resolve_api_key(llm_config: LLMConfig | None = None) -> str | None:
    """API key from config, falling back to GEMINI_API_KEY / GOOGLE_API_KEY."""
    if llm_config is not None and llm_config.gemini_api_key:
        return llm_config.gemini_api_key
    for var in API_KEY_ENV_VARS:
        if os.environ.get(var):
            return os.environ[var]
    return None


def classify_failure(reason: str, status_code: int | None = None) -> type[LLMError]:
    """Map a Gemini failure to the exception class the pipeline should see."""
    if status_code in (401, 403):
        return LLMAuthError
    low = reason.lower()
    if _AUTH_RE.search(low):
        return LLMAuthError
    if status_code is not None and (status_code == 429 or status_code >= 500):
        return LLMTransientError
    if _TRANSIENT_RE.search(low):
        return LLMTransientError
    return LLMError


def resolve_prompt(feed: ResolvedFeed, llm_config: LLMConfig) -> str:
    """Build the final prompt for ad detection.

    If prompt_override is set, use it exclusively.
    Otherwise, use the global default_ad_prompt + any prompt_extra.
    """
    if feed.prompt_override:
        return feed.prompt_override
    prompt = llm_config.default_ad_prompt
    if feed.prompt_extra:
        prompt += "\n\nAdditional instructions:\n" + feed.prompt_extra
    return prompt


def build_transcript_for_llm(
    transcript_text: str,
    segments: list,
    words: list | None,
) -> str:
    """Build a dual-format transcript for the LLM with segments and word timestamps.

    Segment times are plain seconds, the same unit the model must answer in.
    An earlier ``[M:SS-M:SS]`` format made models answer ``14:29`` as 1429 or
    14.29 on long episodes (where word timestamps are dropped), which cut the
    wrong audio or nothing at all.

    When word timestamps are available, produces:
        SEGMENTS (for understanding content; times in seconds):
        [0.0-45.2] Welcome to the show...
        ...

        WORD TIMESTAMPS (for precise cut points):
        0.00 Welcome
        0.31 to
        ...

    When words are not available, falls back to segment-only format.
    """
    parts = []

    # Format segments as [start-end] text, in seconds
    if segments:
        parts.append("SEGMENTS (for understanding content; times in seconds):")
        for seg in segments:
            parts.append(f"[{seg['start']:.1f}-{seg['end']:.1f}] {seg['text']}")
        parts.append("")

    # Format word-level timestamps if available
    if words:
        parts.append("WORD TIMESTAMPS (for precise cut points):")
        for w in words:
            parts.append(f"{w['start']:.2f} {w['word']}")
        parts.append("")

    if parts:
        return "\n".join(parts)

    # Ultimate fallback: just use the raw text
    return transcript_text


def _make_client(api_key: str):
    """Build a Gemini client.  Split out so tests can patch it."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
    )


def _error_from_exception(exc: Exception) -> LLMError:
    """Translate a google-genai / httpx exception into an LLMError subclass."""
    status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int):
        status_code = None
    reason = " ".join(str(exc).split()) or type(exc).__name__
    try:
        import httpx

        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return LLMTransientError(f"Gemini request failed ({type(exc).__name__}): {reason[:300]}")
    except ImportError:  # pragma: no cover - httpx is a dependency of google-genai
        pass
    err_cls = classify_failure(reason, status_code)
    prefix = f"Gemini API error {status_code}" if status_code else "Gemini request failed"
    return err_cls(f"{prefix}: {reason[:300]}")


def _full_prompt(
    transcript_text: str,
    prompt: str,
    words: list | None,
    segments: list | None,
    title: str | None,
    feed_name: str | None,
) -> str:
    """Prompt + episode context + dual-format transcript, as sent to either provider."""
    formatted = build_transcript_for_llm(transcript_text, segments or [], words)
    context = ""
    if feed_name or title:
        context = "EPISODE CONTEXT:\n"
        if feed_name:
            context += f"Feed: {feed_name}\n"
        if title:
            context += f"Title: {title}\n"
        context += "\n"
    return f"{prompt}\n\n{context}TRANSCRIPT:\n{formatted}"


def detect_ads(
    transcript_text: str,
    prompt: str,
    llm_config: LLMConfig | None = None,
    words: list | None = None,
    segments: list | None = None,
    title: str | None = None,
    feed_name: str | None = None,
) -> dict[str, Any]:
    """Detect ad segments, then double-check the answer (see ``_recheck``).

    The provider is read at call time, so episodes already queued for ad
    detection go to whatever provider is configured when their turn comes.
    """
    llm_config = llm_config or LLMConfig()
    result = _detect_once(transcript_text, prompt, llm_config, words, segments, title, feed_name)
    found = [s for s in result.get("segments") or [] if isinstance(s, dict)]
    if llm_config.recheck_missed_ads and segments:
        found = _recheck(found, prompt, llm_config, words, segments, title, feed_name)
    return {**result, "segments": end_after_last_word(found, words)}


def _detect_once(
    transcript_text: str,
    prompt: str,
    llm_config: LLMConfig,
    words: list | None = None,
    segments: list | None = None,
    title: str | None = None,
    feed_name: str | None = None,
) -> dict[str, Any]:
    """One request to the configured provider."""
    if llm_config.provider == "gemini":
        return detect_ads_gemini(
            transcript_text, prompt,
            model=llm_config.gemini_model,
            thinking_level=llm_config.gemini_thinking_level,
            words=words, segments=segments, title=title, feed_name=feed_name,
            api_key=resolve_api_key(llm_config),
        )
    return detect_ads_claude(
        transcript_text, prompt,
        model=llm_config.claude_model,
        effort=llm_config.claude_effort,
        words=words, segments=segments, title=title, feed_name=feed_name,
    )


# ------------------------------------------------------------------ #
# Checking the answer
# ------------------------------------------------------------------ #

# How sponsor reads open. On its own this also matches a host talking about sponsors, so it only
# counts when an offer or web address follows within CUE_OFFER_SECONDS.
_SPONSOR_CUE_RE = re.compile(
    r"support for (?:this|the|our|today'?s) (?:show|podcast|episode|program) (?:comes|is provided)"
    r"|this (?:episode|show|podcast|message)[^.]{0,45}(?:brought to you|sponsored|comes from)"
    r"|is (?:brought to you|sponsored) by|today'?s sponsor|word from our sponsor",
    re.IGNORECASE,
)
_OFFER_RE = re.compile(
    r"(?:\.com|dot com|\.ai|\.org) ?(?:/|slash)|promo code|use code|terms (?:and conditions )?apply"
    r"|\d+% off|free trial|(?:visit|go to|head to) [\w .-]{2,25}(?:\.com|dot com)",
    re.IGNORECASE,
)
CUE_OFFER_SECONDS = 120
MAX_RECHECKS = 6                # per episode, so a strange transcript can't run up the bill

_MISSED_NOTE = """

SECOND LOOK: the transcript below is only an excerpt ({start:.0f}s to {end:.0f}s of the episode). It
contains a line that sounds like the start of a sponsor read, but a first pass flagged nothing there.
Apply the same rules to this excerpt. If it is not an ad, return {{"segments": []}}."""

_SPLIT_NOTE = """

SECOND LOOK: the transcript below is only an excerpt ({start:.0f}s to {end:.0f}s of the episode). A
first pass returned most of it as one very long block. For this answer, do NOT join neighbours: return
every ad, pitch or credits passage as its own segment, and leave out any real show content between them."""


def _seg_range(seg: dict) -> tuple[float, float] | None:
    try:
        start, end = float(seg["start"]), float(seg["end"])
    except (KeyError, TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def find_missed_cues(segments: list[dict], found: list[dict]) -> list[float]:
    """Start times of sponsor openings in the transcript that no detected segment covers."""
    ranges = [r for r in map(_seg_range, found) if r]
    cues = []
    for i, seg in enumerate(segments):
        start = seg["start"]
        # The opening is often split over two transcript lines
        text = " ".join(s["text"] for s in segments[i:i + 2])
        match = _SPONSOR_CUE_RE.search(text)
        if not match or match.start() >= len(seg["text"]):
            continue
        if any(a < start + 20 and b > start for a, b in ranges):
            continue
        following = " ".join(s["text"] for s in segments[i:] if s["start"] <= start + CUE_OFFER_SECONDS)
        if _OFFER_RE.search(following):
            cues.append(start)
    return cues


def _recheck(found, prompt, llm_config, words, segments, title, feed_name) -> list[dict]:
    """Ask again about blocks over the length limit and sponsor openings nobody flagged.

    Failures here never lose the first answer: the stretch is simply left as it was.
    """
    jobs = []       # (start, end, note, the over-long segment being replaced or None)
    for seg in found:
        rng = _seg_range(seg)
        if rng and rng[1] - rng[0] > llm_config.max_segment_duration:
            jobs.append((rng[0] - 5, rng[1] + 5, _SPLIT_NOTE, seg))
    windows: list[list[float]] = []
    for cue in find_missed_cues(segments, found):
        if windows and cue - 45 <= windows[-1][1]:
            windows[-1][1] = cue + 240
        else:
            windows.append([cue - 45, cue + 240])
    jobs += [(a, b, _MISSED_NOTE, None) for a, b in windows]
    if len(jobs) > MAX_RECHECKS:
        logger.warning("%d stretches look worth a second look, checking the first %d", len(jobs), MAX_RECHECKS)

    result = list(found)
    for start, end, note, replaced in jobs[:MAX_RECHECKS]:
        lines = [s for s in segments if s["end"] > start and s["start"] < end]
        if not lines:
            continue
        # Whole lines only, so the limits below are the times the model really saw
        start, end = lines[0]["start"], lines[-1]["end"]
        excerpt_words = [w for w in words if start <= w["start"] < end] if words else None
        try:
            answer = _detect_once(
                " ".join(s["text"] for s in lines), prompt + note.format(start=start, end=end),
                llm_config, excerpt_words, lines, title, feed_name,
            )
        except LLMError as exc:
            logger.warning("Second look at %.0f-%.0fs failed, keeping the first answer: %s", start, end, exc)
            continue
        extra = []
        for seg in answer.get("segments") or []:
            rng = _seg_range(seg) if isinstance(seg, dict) else None
            # Times outside the excerpt are a misread clock, not an ad
            if rng and rng[0] >= start - 1 and rng[1] <= end + 1:
                extra.append({**seg, "start": rng[0], "end": rng[1], "second_look": True})
        logger.info("Second look at %.0f-%.0fs: %d segments", start, end, len(extra))
        if extra and replaced is not None:
            result = [s for s in result if s is not replaced]
        result += extra
    return sorted(result, key=lambda s: (_seg_range(s) or (0.0, 0.0))[0])


def end_after_last_word(found: list[dict], words: list | None) -> list[dict]:
    """Move each segment's end to the end of its last word.

    The model is shown when each word *starts*, so "ends at the last word" comes back as the
    moment that word begins, and the cut left the word itself in the episode.
    """
    if not words:
        return found
    starts = [w["start"] for w in words]
    result = []
    for seg in found:
        rng = _seg_range(seg)
        if rng:
            i = bisect.bisect_right(starts, rng[1] + 0.02) - 1
            if i >= 0 and words[i]["end"] > rng[1]:
                seg = {**seg, "end": words[i]["end"]}
        result.append(seg)
    return result


# ------------------------------------------------------------------ #
# Gemini
# ------------------------------------------------------------------ #

def detect_ads_gemini(
    transcript_text: str,
    prompt: str,
    model: str = DEFAULT_MODEL,
    thinking_level: str | None = None,
    words: list | None = None,
    segments: list | None = None,
    title: str | None = None,
    feed_name: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Ask Gemini to detect ad segments in a transcript.

    Returns the structured output dict: {"segments": [...]}

    Raises :class:`LLMAuthError` / :class:`LLMTransientError` /
    :class:`LLMError` so the pipeline can tell a missing/invalid API key or an
    overloaded API apart from a failure specific to this episode.
    """
    full_prompt = _full_prompt(transcript_text, prompt, words, segments, title, feed_name)

    api_key = api_key or resolve_api_key()
    if not api_key:
        raise LLMAuthError(
            "No Gemini API key: set llm.gemini_api_key in config.yaml or the GEMINI_API_KEY environment variable"
        )

    from google.genai import types

    gen_config: dict[str, Any] = {
        "response_mime_type": "application/json",
        "response_json_schema": AD_SEGMENTS_SCHEMA,
    }
    if thinking_level:
        gen_config["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    logger.info("Calling Gemini for ad detection (model=%s, thinking=%s, prompt_len=%d)",
                model, thinking_level or "default", len(full_prompt))

    try:
        client = _make_client(api_key)
        response = client.models.generate_content(
            model=model,
            contents=full_prompt,
            config=types.GenerateContentConfig(**gen_config),
        )
    except LLMError:
        raise
    except Exception as exc:
        err = _error_from_exception(exc)
        logger.error("Gemini request failed (%s): %s", type(err).__name__, err)
        raise err from exc

    text = getattr(response, "text", None)
    if not text:
        finish = None
        try:
            finish = response.candidates[0].finish_reason
        except (AttributeError, IndexError, TypeError):
            pass
        block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
        logger.error("Gemini returned no text (finish_reason=%s, block_reason=%s)", finish, block)
        raise LLMError(f"Gemini returned no output (finish_reason={finish}, block_reason={block})")

    try:
        output = json.loads(text)
    except json.JSONDecodeError as e:
        logger.error("Gemini output is not valid JSON: %s", text[:500])
        raise LLMError(f"Gemini output is not valid JSON: {e}") from e

    if isinstance(output, dict) and isinstance(output.get("segments"), list):
        return {"segments": output["segments"]}

    logger.warning("Unexpected Gemini output structure: %s",
                   list(output.keys()) if isinstance(output, dict) else type(output).__name__)
    return {"segments": []}


# ------------------------------------------------------------------ #
# Claude (Claude Code CLI)
# ------------------------------------------------------------------ #

# Matched against the lower-cased CLI error text.  Auth is checked first so
# "OAuth session expired" can never be read as transient.  Numeric HTTP codes
# need word boundaries: "150000 tokens" must not look like a 500.
_CLAUDE_AUTH_RE = re.compile(
    r"failed to authenticate|oauth|not logged in|/login|authentication_error"
    r"|invalid api key|invalid x-api-key|unauthorized|\b401\b"
)
_CLAUDE_TRANSIENT_RE = re.compile(
    r"overloaded|\b5(?:00|02|03|04|29)\b|rate.?limit|usage limit|limit reached|resets at"
    r"|no stdin data received|internal server error|econnreset|etimedout|econnrefused"
    r"|network error|fetch failed|connection error"
)
_STDIN_RACE_MARKER = "no stdin data received"


def _cli_creationflags() -> int:
    """Process-creation flags for the CLI subprocess.

    Siphon itself runs at below-normal priority (see ``__main__``) and children
    inherit that.  The CLI must be spawned at NORMAL explicitly: its CPU cost
    is a few seconds of startup, but it guards stdin with a hard-coded 3 s
    timer, and a below-normal process starved by ffmpeg, Whisper or a game
    loses that race even though the prompt is already sitting in the pipe.
    """
    return 0x00000020 if sys.platform == "win32" else 0  # NORMAL_PRIORITY_CLASS


def cli_failure_reason(result: subprocess.CompletedProcess) -> str:
    """Best human-readable reason for a non-zero CLI exit.

    With ``--output-format json`` the CLI reports auth, overload and API errors
    inside the stdout envelope (``is_error: true``, ``result: "..."``) and
    leaves stderr empty, so stdout is consulted first.
    """
    text = ""
    try:
        payload = json.loads(result.stdout or "")
    except (json.JSONDecodeError, TypeError):
        payload = None
    if isinstance(payload, dict):
        text = str(payload.get("result") or payload.get("error") or payload.get("message") or "")
    if not text.strip():
        text = result.stderr or ""
    if not text.strip():
        text = f"exit code {result.returncode} with no output"
    return " ".join(text.split())


def classify_cli_failure(reason: str) -> type[LLMError]:
    """Map a Claude CLI failure message to the exception class the pipeline should see."""
    low = reason.lower()
    if _CLAUDE_AUTH_RE.search(low):
        return LLMAuthError
    if _CLAUDE_TRANSIENT_RE.search(low):
        return LLMTransientError
    return LLMError


def detect_ads_claude(
    transcript_text: str,
    prompt: str,
    model: str = DEFAULT_CLAUDE_MODEL,
    effort: str = "medium",
    words: list | None = None,
    segments: list | None = None,
    title: str | None = None,
    feed_name: str | None = None,
) -> dict[str, Any]:
    """Run the Claude Code CLI (``claude -p``) to detect ad segments.

    Returns the structured output dict: {"segments": [...]}

    Raises :class:`LLMAuthError` (CLI logged out) / :class:`LLMTransientError`
    (overload, usage limit, stdin race) / :class:`LLMError`.
    """
    full_prompt = _full_prompt(transcript_text, prompt, words, segments, title, feed_name)

    cmd = [
        "claude",
        "-p",
        "--model", model,
        "--output-format", "json",
        "--json-schema", json.dumps(AD_SEGMENTS_SCHEMA),
        "--effort", effort,
    ]

    logger.info("Running Claude CLI for ad detection (model=%s, effort=%s, prompt_len=%d)",
                model, effort, len(full_prompt))

    # Hand the CLI a real file on stdin, not a pipe.  The CLI guards stdin with
    # a hard 3 s timer that starts when it begins reading; feeding it through a
    # pipe (input=) makes that a race against Python's writer thread being
    # scheduled to fill the pipe, which loses under concurrency + CUDA Whisper
    # load, especially for 100 KB+ prompts that overflow the OS pipe buffer and
    # block the writer mid-send.  A file's bytes are available immediately, so
    # the CLI's first read always beats the timer.  Transcripts are also far
    # past the Windows 32 KB argv limit, which rules out a prompt argument.
    fd, prompt_path = tempfile.mkstemp(prefix="siphon-claude-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(full_prompt)

        result = None
        for attempt in (1, 2):
            with open(prompt_path, "r", encoding="utf-8") as stdin_f:
                # encoding= rather than text=True: on Windows text=True decodes
                # with cp1252 (tests/test_encoding.py guards every subprocess call).
                result = subprocess.run(
                    cmd,
                    stdin=stdin_f,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=CLI_TIMEOUT_SECONDS,
                    creationflags=_cli_creationflags(),
                )
            if result.returncode == 0:
                break
            reason = cli_failure_reason(result)
            if attempt == 1 and _STDIN_RACE_MARKER in reason.lower():
                # A file on stdin should never trip the CLI's 3 s guard; keep one
                # retry as a cheap safety net for any residual startup hiccup.
                logger.warning("Claude CLI missed its stdin window, retrying once: %s", reason[:160])
                time.sleep(2)
                continue
            err_cls = classify_cli_failure(reason)
            logger.error("Claude CLI failed (rc=%d, %s): %s", result.returncode, err_cls.__name__, reason[:500])
            raise err_cls(f"Claude CLI failed (exit code {result.returncode}): {reason[:300]}")
    finally:
        try:
            os.remove(prompt_path)
        except OSError:
            pass

    # Parse the JSON output: claude --output-format json wraps it in a result envelope
    try:
        output = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        logger.error("Claude CLI output is not valid JSON: %s", result.stdout[:500])
        raise LLMError(f"Claude CLI output is not valid JSON: {e}") from e

    # Extract structured_output from the envelope
    if "structured_output" in output:
        return output["structured_output"]

    # If the output is already the segments dict
    if "segments" in output:
        return output

    logger.warning("Unexpected Claude CLI output structure: %s", list(output.keys()))
    return {"segments": []}


def _merge_group(members: list[dict]) -> dict:
    """Collapse a group of back-to-back segments into one segment spanning all of them."""
    if len(members) == 1:
        return members[0]
    labels: list[str] = []
    for m in members:
        label = m.get("label", "")
        if label and label not in labels:
            labels.append(label)
    merged = dict(members[0])
    merged.update({
        "start": min(m["start"] for m in members),
        "end": max(m["end"] for m in members),
        "label": " + ".join(labels),
        "confidence": max(m.get("confidence", 0) for m in members),
        "merged_from": len(members),
    })
    return merged


def filter_segments(
    segments: list[dict],
    confidence_threshold: float = 0.75,
    min_duration: int = 7,
    max_duration: int = 600,
    merge_gap: float = 2.0,
) -> tuple[list[dict], list[dict]]:
    """Decide which detected segments to cut.

    Returns (high_confidence, marginal) where:
    - high_confidence: segments to cut. Segments that overlap, touch, or sit within
      ``merge_gap`` seconds of each other are merged into one chunk, so back-to-back ads
      are removed as a single piece (0:00-0:30 plus 0:30-1:00 becomes 0:00-1:00).
    - marginal: segments between 0.5 and the threshold (logged but not cut)

    Neighbouring segments are judged as a group, not one by one:
    - a group is cut when at least one member reaches ``confidence_threshold``, so a
      lower-confidence segment sitting right next to a confident ad is cut with it
      instead of being left behind;
    - ``min_duration`` applies to the merged group, so a short tag-line next to an ad is
      cut with it, while an isolated short segment is still ignored;
    - ``max_duration`` applies to each detected segment (a guard against a runaway
      detection), not to the merged group, so two long ads in a row are still removed.
    """
    candidates = []
    for seg in segments:
        start = seg.get("start", 0)
        end = seg.get("end", 0)
        duration = end - start
        confidence = seg.get("confidence", 0)

        # Skip segments outside duration bounds
        if duration <= 0 or duration > max_duration:
            logger.debug(
                "Skipping segment %.1f-%.1f (duration=%.1fs, over the %ds limit)",
                start, end, duration, max_duration,
            )
            continue
        if confidence < 0.5:
            continue
        candidates.append(seg)

    candidates.sort(key=lambda s: s["start"])

    groups: list[list[dict]] = []
    group_end = 0.0
    for seg in candidates:
        if groups and seg["start"] - group_end <= merge_gap:
            groups[-1].append(seg)
            group_end = max(group_end, seg["end"])
        else:
            groups.append([seg])
            group_end = seg["end"]

    high_confidence = []
    marginal = []
    for members in groups:
        span = max(m["end"] for m in members) - min(m["start"] for m in members)
        if span < min_duration:
            logger.debug("Skipping segment group %.1f-%.1f (duration=%.1fs, under %ds)",
                         members[0]["start"], members[-1]["end"], span, min_duration)
            continue

        if max(m.get("confidence", 0) for m in members) >= confidence_threshold:
            merged = _merge_group(members)
            if len(members) > 1:
                logger.info(
                    "Merged %d adjacent segments into one cut: %.1f-%.1f (%s)",
                    len(members), merged["start"], merged["end"], merged["label"],
                )
            high_confidence.append(merged)
        else:
            for m in members:
                marginal.append(m)
                logger.info(
                    "Marginal detection: %.1f-%.1f '%s' (confidence=%.2f)",
                    m.get("start", 0), m.get("end", 0), m.get("label", ""), m.get("confidence", 0),
                )

    return high_confidence, marginal
