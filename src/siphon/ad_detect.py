"""Ad segment detection using the Gemini API with structured output."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from siphon.config import LLMConfig, ResolvedFeed

logger = logging.getLogger(__name__)

# JSON Schema for Gemini's structured output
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

REQUEST_TIMEOUT_SECONDS = 300
DEFAULT_MODEL = "gemini-4-hydrogen"
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


class LLMError(RuntimeError):
    """The Gemini request failed for an episode-specific or unknown reason.

    The pipeline counts these against the episode (three strikes → skipped).
    """


class LLMAuthError(LLMError):
    """No API key, or Gemini rejected the key.

    Systemic: every request fails until someone fixes ``llm.gemini_api_key``
    (or ``GEMINI_API_KEY``), so the pipeline pauses the worker and raises an
    alert instead of burning each episode's retries.
    """


class LLMTransientError(LLMError):
    """Server overload, rate/quota limit, timeout, or a network error.

    Expected to clear on its own; the pipeline backs off and retries later
    without penalising the episode.
    """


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


def detect_ads(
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
    formatted = build_transcript_for_llm(
        transcript_text, segments or [], words,
    )
    context = ""
    if feed_name or title:
        context = "EPISODE CONTEXT:\n"
        if feed_name:
            context += f"Feed: {feed_name}\n"
        if title:
            context += f"Title: {title}\n"
        context += "\n"
    full_prompt = f"{prompt}\n\n{context}TRANSCRIPT:\n{formatted}"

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
    max_duration: int = 300,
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
