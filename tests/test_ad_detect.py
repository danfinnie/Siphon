"""Tests for siphon.ad_detect — Gemini API ad detection."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import httpx
from google.genai import errors as genai_errors

import pytest

from siphon import ad_detect
from siphon.ad_detect import (
    LLMAuthError,
    LLMError,
    LLMTransientError,
    classify_failure,
    detect_ads,
    resolve_api_key,
    filter_segments,
    resolve_prompt,
)
from siphon.config import FeedConfig, FeedDefaults, LLMConfig, resolve_feed


# ------------------------------------------------------------------ #
# Prompt resolution
# ------------------------------------------------------------------ #

class TestResolvePrompt:
    def test_default_prompt_used(self):
        llm = LLMConfig()
        defaults = FeedDefaults()
        feed_cfg = FeedConfig(name="f", url="http://x")
        feed = resolve_feed(feed_cfg, defaults)
        prompt = resolve_prompt(feed, llm)
        assert "sponsor" in prompt.lower()

    def test_prompt_extra_appended(self):
        llm = LLMConfig()
        defaults = FeedDefaults()
        feed_cfg = FeedConfig(name="f", url="http://x", prompt_extra="Also remove Discord promos.")
        feed = resolve_feed(feed_cfg, defaults)
        prompt = resolve_prompt(feed, llm)
        assert "Discord promos" in prompt
        assert "sponsor" in prompt.lower()  # default is still there

    def test_prompt_override_replaces(self):
        llm = LLMConfig()
        defaults = FeedDefaults()
        feed_cfg = FeedConfig(name="f", url="http://x", prompt_override="Only remove sponsor reads.")
        feed = resolve_feed(feed_cfg, defaults)
        prompt = resolve_prompt(feed, llm)
        assert prompt == "Only remove sponsor reads."


# ------------------------------------------------------------------ #
# Segment filtering
# ------------------------------------------------------------------ #

class TestFilterSegments:
    def test_high_confidence_passes(self):
        segments = [{"start": 0, "end": 30, "label": "ad", "confidence": 0.9}]
        high, marginal = filter_segments(segments, confidence_threshold=0.75)
        assert len(high) == 1
        assert len(marginal) == 0

    def test_marginal_confidence(self):
        segments = [{"start": 0, "end": 30, "label": "ad", "confidence": 0.6}]
        high, marginal = filter_segments(segments, confidence_threshold=0.75)
        assert len(high) == 0
        assert len(marginal) == 1

    def test_below_minimum_confidence_dropped(self):
        segments = [{"start": 0, "end": 30, "label": "ad", "confidence": 0.3}]
        high, marginal = filter_segments(segments, confidence_threshold=0.75)
        assert len(high) == 0
        assert len(marginal) == 0

    def test_too_short_filtered(self):
        segments = [{"start": 0, "end": 3, "label": "ad", "confidence": 0.9}]
        high, marginal = filter_segments(segments, min_duration=7)
        assert len(high) == 0

    def test_too_long_filtered(self):
        segments = [{"start": 0, "end": 600, "label": "ad", "confidence": 0.9}]
        high, marginal = filter_segments(segments, max_duration=300)
        assert len(high) == 0

    def test_mixed_segments(self):
        segments = [
            {"start": 0, "end": 30, "label": "sponsor", "confidence": 0.95},
            {"start": 100, "end": 120, "label": "self-promo", "confidence": 0.6},
            {"start": 200, "end": 202, "label": "tiny", "confidence": 0.99},
            {"start": 300, "end": 310, "label": "low-conf", "confidence": 0.3},
        ]
        high, marginal = filter_segments(
            segments, confidence_threshold=0.75, min_duration=7, max_duration=300
        )
        assert len(high) == 1  # sponsor
        assert high[0]["label"] == "sponsor"
        assert len(marginal) == 1  # self-promo
        assert marginal[0]["label"] == "self-promo"

    def test_empty_segments(self):
        high, marginal = filter_segments([])
        assert high == []
        assert marginal == []


# ------------------------------------------------------------------ #
# detect_ads (mocked Gemini client)
# ------------------------------------------------------------------ #

def _response(text, finish_reason="STOP"):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        prompt_feedback=None,
    )


@pytest.fixture
def client():
    """Patch the Gemini client factory; yields the mock client."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _response(json.dumps({"segments": []}))
    with patch("siphon.ad_detect._make_client", return_value=mock_client) as factory:
        mock_client.factory = factory
        yield mock_client


class TestDetectAds:
    def test_parses_structured_output(self, client):
        client.models.generate_content.return_value = _response(json.dumps({
            "segments": [{"start": 10.0, "end": 45.0, "label": "sponsor", "confidence": 0.9}]
        }))
        result = detect_ads("some transcript", "detect ads prompt", api_key="k")
        assert len(result["segments"]) == 1
        assert result["segments"][0]["label"] == "sponsor"

    def test_empty_result(self, client):
        assert detect_ads("transcript", "prompt", api_key="k") == {"segments": []}

    def test_unexpected_structure_returns_no_segments(self, client):
        client.models.generate_content.return_value = _response(json.dumps({"ads": []}))
        assert detect_ads("transcript", "prompt", api_key="k") == {"segments": []}

    def test_bad_json_raises(self, client):
        client.models.generate_content.return_value = _response("not json")
        with pytest.raises(LLMError, match="not valid JSON"):
            detect_ads("transcript", "prompt", api_key="k")

    def test_no_text_raises_strike_error(self, client):
        client.models.generate_content.return_value = _response(None, finish_reason="SAFETY")
        with pytest.raises(LLMError, match="SAFETY") as excinfo:
            detect_ads("transcript", "prompt", api_key="k")
        assert type(excinfo.value) is LLMError

    def test_sends_prompt_model_schema_and_key(self, client):
        detect_ads("some transcript text", "detect ads prompt", model="gemini-test",
                   title="Ep 1", feed_name="feed", api_key="secret")
        client.factory.assert_called_once_with("secret")
        kwargs = client.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-test"
        assert "detect ads prompt" in kwargs["contents"]
        assert "some transcript text" in kwargs["contents"]
        assert "Title: Ep 1" in kwargs["contents"]
        cfg = kwargs["config"]
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_json_schema == ad_detect.AD_SEGMENTS_SCHEMA
        assert cfg.thinking_config is None

    def test_thinking_level_passed_when_set(self, client):
        detect_ads("t", "p", thinking_level="low", api_key="k")
        cfg = client.models.generate_content.call_args.kwargs["config"]
        assert cfg.thinking_config.thinking_level.value.lower() == "low"


class TestApiKey:
    def test_config_key_wins(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "env")
        assert resolve_api_key(LLMConfig(gemini_api_key="cfg")) == "cfg"

    def test_env_fallback(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "google")
        assert resolve_api_key(LLMConfig()) == "google"

    def test_missing_key_is_auth_error(self, monkeypatch, client):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(LLMAuthError, match="No Gemini API key"):
            detect_ads("transcript", "prompt")
        client.models.generate_content.assert_not_called()


# ------------------------------------------------------------------ #
# Failure classification — auth / transient / other
# ------------------------------------------------------------------ #

def _api_error(code, status, message):
    cls = genai_errors.ServerError if code >= 500 else genai_errors.ClientError
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


class TestFailureClassification:
    @pytest.mark.parametrize("reason,code", [
        ("API key not valid. Please pass a valid API key.", 400),
        ("Permission denied", 403),
        ("Request had invalid authentication credentials", 401),
        ("API key expired. Please renew the API key.", None),
    ])
    def test_auth_errors(self, reason, code):
        assert classify_failure(reason, code) is LLMAuthError

    @pytest.mark.parametrize("reason,code", [
        ("You exceeded your current quota", 429),
        ("The model is overloaded. Please try again later.", 503),
        ("Internal error encountered.", 500),
        ("Deadline exceeded", 504),
        ("RESOURCE_EXHAUSTED", None),
        ("connection reset by peer", None),
    ])
    def test_transient_errors(self, reason, code):
        assert classify_failure(reason, code) is LLMTransientError

    @pytest.mark.parametrize("reason,code", [
        ("models/gemini-nope is not found", 404),
        ("The input token count (150000) exceeds the maximum", 400),  # '500' inside a number is not HTTP 500
        ("Request contains an invalid argument.", 400),
    ])
    def test_other_errors_count_as_strikes(self, reason, code):
        assert classify_failure(reason, code) is LLMError


class TestDetectAdsFailureHandling:
    def test_invalid_key_raises_auth_error(self, client):
        client.models.generate_content.side_effect = _api_error(
            400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")
        with pytest.raises(LLMAuthError, match="API key not valid"):
            detect_ads("transcript", "prompt", api_key="bad")

    def test_overloaded_raises_transient_error(self, client):
        client.models.generate_content.side_effect = _api_error(503, "UNAVAILABLE", "The model is overloaded.")
        with pytest.raises(LLMTransientError, match="503"):
            detect_ads("transcript", "prompt", api_key="k")

    def test_quota_raises_transient_error(self, client):
        client.models.generate_content.side_effect = _api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded")
        with pytest.raises(LLMTransientError):
            detect_ads("transcript", "prompt", api_key="k")

    def test_timeout_raises_transient_error(self, client):
        client.models.generate_content.side_effect = httpx.ReadTimeout("timed out")
        with pytest.raises(LLMTransientError):
            detect_ads("transcript", "prompt", api_key="k")

    def test_unknown_failure_is_plain_error(self, client):
        client.models.generate_content.side_effect = _api_error(404, "NOT_FOUND", "models/x is not found")
        with pytest.raises(LLMError) as excinfo:
            detect_ads("transcript", "prompt", api_key="k")
        assert type(excinfo.value) is LLMError
        assert client.models.generate_content.call_count == 1


class TestBuildTranscriptForLlm:
    def test_segment_times_are_seconds_not_minutes(self):
        # M:SS ("14:29") made models answer 1429 or 14.29 on long episodes.
        out = ad_detect.build_transcript_for_llm(
            "", [{"start": 869.86, "end": 872.1, "text": "Try Rips on Underdog."}], None,
        )
        assert "times in seconds" in out
        assert "[869.9-872.1] Try Rips on Underdog." in out
        assert "14:29" not in out

    def test_words_appended_after_segments(self):
        out = ad_detect.build_transcript_for_llm(
            "", [{"start": 0.0, "end": 1.0, "text": "Hi"}], [{"word": "Hi", "start": 0.0, "end": 0.4}],
        )
        assert out.index("SEGMENTS") < out.index("WORD TIMESTAMPS")
        assert "0.00 Hi" in out
