"""Tests for siphon.ad_detect — ad detection via the Claude CLI or the Gemini API."""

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
    classify_cli_failure,
    classify_failure,
    cli_failure_reason,
    detect_ads,
    detect_ads_claude,
    detect_ads_gemini,
    provider_name,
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


class TestAdjacentSegmentMerging:
    """Back-to-back ads must be removed whole, as a single chunk."""

    @staticmethod
    def _ad(start, end, label="ad", confidence=0.9):
        return {"start": start, "end": end, "label": label, "confidence": confidence}

    def test_exactly_back_to_back_ads_become_one_chunk(self):
        high, marginal = filter_segments([self._ad(0, 30, "A"), self._ad(30, 60, "B")])
        assert len(high) == 1
        assert (high[0]["start"], high[0]["end"]) == (0, 60)
        assert high[0]["label"] == "A + B"
        assert high[0]["merged_from"] == 2
        assert marginal == []

    def test_small_gap_between_ads_is_merged(self):
        # the sliver of music/silence between two ads is removed with them
        high, _ = filter_segments([self._ad(100, 130), self._ad(131.5, 160)])
        assert [(h["start"], h["end"]) for h in high] == [(100, 160)]

    def test_gap_larger_than_merge_gap_keeps_ads_separate(self):
        high, _ = filter_segments([self._ad(100, 130), self._ad(140, 170)], merge_gap=3.0)
        assert [(h["start"], h["end"]) for h in high] == [(100, 130), (140, 170)]

    def test_merge_gap_is_configurable(self):
        segments = [self._ad(100, 130), self._ad(140, 170)]
        high, _ = filter_segments(segments, merge_gap=10.0)
        assert [(h["start"], h["end"]) for h in high] == [(100, 170)]
        high, _ = filter_segments(segments, merge_gap=0)
        assert len(high) == 2

    def test_three_ads_in_a_row_become_one_chunk(self):
        high, _ = filter_segments([
            self._ad(0, 20, "A"), self._ad(20, 45, "B"), self._ad(46, 80, "C"),
        ])
        assert [(h["start"], h["end"]) for h in high] == [(0, 80)]
        assert high[0]["merged_from"] == 3

    def test_unsorted_and_overlapping_input(self):
        high, _ = filter_segments([self._ad(50, 90), self._ad(0, 60), self._ad(200, 230)])
        assert [(h["start"], h["end"]) for h in high] == [(0, 90), (200, 230)]

    def test_chunk_takes_highest_confidence(self):
        high, _ = filter_segments([
            self._ad(0, 30, confidence=0.8), self._ad(30, 60, confidence=0.95),
        ])
        assert high[0]["confidence"] == 0.95

    def test_marginal_neighbour_of_confident_ad_is_cut_with_it(self):
        # 0.6 is below the 0.75 threshold, but it is back-to-back with a sure ad
        high, marginal = filter_segments([
            self._ad(0, 30, "sure", 0.95), self._ad(30, 60, "unsure", 0.6),
        ])
        assert [(h["start"], h["end"]) for h in high] == [(0, 60)]
        assert marginal == []

    def test_isolated_marginal_segment_stays_marginal(self):
        high, marginal = filter_segments([
            self._ad(0, 30, "sure", 0.95), self._ad(100, 130, "unsure", 0.6),
        ])
        assert [(h["start"], h["end"]) for h in high] == [(0, 30)]
        assert [m["label"] for m in marginal] == ["unsure"]

    def test_marginal_neighbours_alone_stay_marginal(self):
        high, marginal = filter_segments([
            self._ad(0, 30, confidence=0.6), self._ad(30, 60, confidence=0.6),
        ])
        assert high == []
        assert len(marginal) == 2

    def test_short_tagline_next_to_an_ad_is_cut_with_it(self):
        # a 4 second tag-line is under min_duration alone, but it belongs to the ad
        high, _ = filter_segments([self._ad(0, 30, "ad"), self._ad(30, 34, "tagline")], min_duration=7)
        assert [(h["start"], h["end"]) for h in high] == [(0, 34)]

    def test_isolated_short_segment_is_still_ignored(self):
        high, _ = filter_segments([self._ad(0, 4), self._ad(100, 130)], min_duration=7)
        assert [(h["start"], h["end"]) for h in high] == [(100, 130)]

    def test_two_long_ads_in_a_row_are_not_dropped_by_max_duration(self):
        # each is within the 300s limit; together they are 400s and must still be cut
        high, _ = filter_segments([self._ad(0, 200), self._ad(200, 400)], max_duration=300)
        assert [(h["start"], h["end"]) for h in high] == [(0, 400)]

    def test_single_segment_over_max_duration_is_still_dropped(self):
        high, _ = filter_segments([self._ad(0, 600)], max_duration=300)
        assert high == []

    def test_single_segment_is_returned_unchanged(self):
        seg = self._ad(10, 40, "solo", 0.9)
        high, _ = filter_segments([seg])
        assert high == [seg]
        assert "merged_from" not in high[0]

    def test_input_segments_are_not_mutated(self):
        a, b = self._ad(0, 30, "A"), self._ad(30, 60, "B")
        filter_segments([a, b])
        assert (a["start"], a["end"], a["label"]) == (0, 30, "A")
        assert (b["start"], b["end"], b["label"]) == (30, 60, "B")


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


class TestDetectAdsGemini:
    def test_parses_structured_output(self, client):
        client.models.generate_content.return_value = _response(json.dumps({
            "segments": [{"start": 10.0, "end": 45.0, "label": "sponsor", "confidence": 0.9}]
        }))
        result = detect_ads_gemini("some transcript", "detect ads prompt", api_key="k")
        assert len(result["segments"]) == 1
        assert result["segments"][0]["label"] == "sponsor"

    def test_empty_result(self, client):
        assert detect_ads_gemini("transcript", "prompt", api_key="k") == {"segments": []}

    def test_unexpected_structure_returns_no_segments(self, client):
        client.models.generate_content.return_value = _response(json.dumps({"ads": []}))
        assert detect_ads_gemini("transcript", "prompt", api_key="k") == {"segments": []}

    def test_bad_json_raises(self, client):
        client.models.generate_content.return_value = _response("not json")
        with pytest.raises(LLMError, match="not valid JSON"):
            detect_ads_gemini("transcript", "prompt", api_key="k")

    def test_no_text_raises_strike_error(self, client):
        client.models.generate_content.return_value = _response(None, finish_reason="SAFETY")
        with pytest.raises(LLMError, match="SAFETY") as excinfo:
            detect_ads_gemini("transcript", "prompt", api_key="k")
        assert type(excinfo.value) is LLMError

    def test_sends_prompt_model_schema_and_key(self, client):
        detect_ads_gemini("some transcript text", "detect ads prompt", model="gemini-test",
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
        detect_ads_gemini("t", "p", thinking_level="low", api_key="k")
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
            detect_ads_gemini("transcript", "prompt")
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
            detect_ads_gemini("transcript", "prompt", api_key="bad")

    def test_overloaded_raises_transient_error(self, client):
        client.models.generate_content.side_effect = _api_error(503, "UNAVAILABLE", "The model is overloaded.")
        with pytest.raises(LLMTransientError, match="503"):
            detect_ads_gemini("transcript", "prompt", api_key="k")

    def test_quota_raises_transient_error(self, client):
        client.models.generate_content.side_effect = _api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded")
        with pytest.raises(LLMTransientError):
            detect_ads_gemini("transcript", "prompt", api_key="k")

    def test_timeout_raises_transient_error(self, client):
        client.models.generate_content.side_effect = httpx.ReadTimeout("timed out")
        with pytest.raises(LLMTransientError):
            detect_ads_gemini("transcript", "prompt", api_key="k")

    def test_unknown_failure_is_plain_error(self, client):
        client.models.generate_content.side_effect = _api_error(404, "NOT_FOUND", "models/x is not found")
        with pytest.raises(LLMError) as excinfo:
            detect_ads_gemini("transcript", "prompt", api_key="k")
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


# ------------------------------------------------------------------ #
# detect_ads: provider dispatch
# ------------------------------------------------------------------ #

class TestProviderDispatch:
    def test_claude_is_the_default_provider(self):
        assert LLMConfig().provider == "claude"
        assert provider_name(LLMConfig()) == "Claude"
        assert provider_name(LLMConfig(provider="gemini")) == "Gemini"

    def test_unknown_provider_rejected(self):
        with pytest.raises(Exception):
            LLMConfig(provider="openai")

    def test_claude_provider_runs_the_cli_with_its_settings(self):
        cfg = LLMConfig(provider="claude", claude_model="claude-test", claude_effort="low")
        with patch("siphon.ad_detect.detect_ads_claude", return_value={"segments": []}) as claude, \
             patch("siphon.ad_detect.detect_ads_gemini") as gemini:
            detect_ads("t", "p", cfg, title="Ep", feed_name="f")
        gemini.assert_not_called()
        assert claude.call_args.kwargs["model"] == "claude-test"
        assert claude.call_args.kwargs["effort"] == "low"
        assert claude.call_args.kwargs["title"] == "Ep"

    def test_gemini_provider_calls_the_api_with_its_settings(self):
        cfg = LLMConfig(provider="gemini", gemini_model="gemini-test",
                        gemini_api_key="k", gemini_thinking_level="low")
        with patch("siphon.ad_detect.detect_ads_claude") as claude, \
             patch("siphon.ad_detect.detect_ads_gemini", return_value={"segments": []}) as gemini:
            detect_ads("t", "p", cfg)
        claude.assert_not_called()
        kw = gemini.call_args.kwargs
        assert (kw["model"], kw["api_key"], kw["thinking_level"]) == ("gemini-test", "k", "low")


# ------------------------------------------------------------------ #
# detect_ads_claude (mocked CLI)
# ------------------------------------------------------------------ #

def _cli_result(returncode=1, stdout="", stderr=""):
    return MagicMock(returncode=returncode, stdout=stdout, stderr=stderr)


def _error_envelope(text):
    """What `claude -p --output-format json` prints on a failed run (stderr stays empty)."""
    return json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": text})


def _ok(segments):
    return _cli_result(returncode=0, stdout=json.dumps({"structured_output": {"segments": segments}}))


class TestDetectAdsClaude:
    @patch("siphon.ad_detect.subprocess.run")
    def test_parses_structured_output(self, mock_run):
        mock_run.return_value = _ok([{"start": 10.0, "end": 45.0, "label": "sponsor", "confidence": 0.9}])
        result = detect_ads_claude("some transcript", "detect ads prompt")
        assert result["segments"][0]["label"] == "sponsor"

    @patch("siphon.ad_detect.subprocess.run")
    def test_handles_direct_output(self, mock_run):
        mock_run.return_value = _cli_result(returncode=0, stdout=json.dumps({
            "segments": [{"start": 5.0, "end": 35.0, "label": "ad", "confidence": 0.8}]
        }))
        assert len(detect_ads_claude("t", "p")["segments"]) == 1

    @patch("siphon.ad_detect.subprocess.run")
    def test_unexpected_structure_returns_no_segments(self, mock_run):
        mock_run.return_value = _cli_result(returncode=0, stdout=json.dumps({"result": "hi"}))
        assert detect_ads_claude("t", "p") == {"segments": []}

    @patch("siphon.ad_detect.subprocess.run")
    def test_transcript_times_are_plain_seconds(self, mock_run):
        """M:SS was rounded down to whole seconds, and was once read back as minutes."""
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["prompt"] = kwargs["stdin"].read()
            return _ok([])

        mock_run.side_effect = fake_run
        detect_ads_claude("t", "p", segments=[{"start": 65.0, "end": 130.5, "text": "hello"}])
        assert "65.0" in seen["prompt"] and "130.5" in seen["prompt"]
        assert "1:05" not in seen["prompt"]

    @patch("siphon.ad_detect.subprocess.run")
    def test_bad_json_raises(self, mock_run):
        mock_run.return_value = _cli_result(returncode=0, stdout="not json")
        with pytest.raises(LLMError, match="not valid JSON"):
            detect_ads_claude("t", "p")

    @patch("siphon.ad_detect.subprocess.run")
    def test_passes_model_effort_and_schema(self, mock_run):
        mock_run.return_value = _ok([])
        detect_ads_claude("t", "p", model="claude-haiku-test", effort="low")
        cmd = mock_run.call_args[0][0]
        assert cmd[:2] == ["claude", "-p"]
        assert cmd[cmd.index("--model") + 1] == "claude-haiku-test"
        assert cmd[cmd.index("--effort") + 1] == "low"
        assert json.loads(cmd[cmd.index("--json-schema") + 1]) == ad_detect.AD_SEGMENTS_SCHEMA

    @patch("siphon.ad_detect.subprocess.run")
    def test_output_decoded_as_utf8(self, mock_run):
        mock_run.return_value = _ok([])
        detect_ads_claude("t", "p")
        kwargs = mock_run.call_args.kwargs
        assert kwargs["encoding"] == "utf-8" and kwargs["errors"] == "replace"
        assert "text" not in kwargs

    @patch("siphon.ad_detect.subprocess.run")
    def test_prompt_is_fed_from_a_file_not_a_pipe(self, mock_run):
        """A real file on stdin makes the prompt bytes instantly available, so the
        CLI's hard-coded 3 s stdin guard cannot lose a scheduling race under load."""
        seen = {}

        def fake_run(cmd, **kwargs):
            assert "input" not in kwargs
            seen["stdin_content"] = kwargs["stdin"].read()
            seen["path"] = kwargs["stdin"].name
            return _ok([])

        mock_run.side_effect = fake_run
        detect_ads_claude("some transcript text", "detect ads prompt", title="Ep 1", feed_name="feed")

        assert "detect ads prompt" in seen["stdin_content"]
        assert "some transcript text" in seen["stdin_content"]
        assert "Title: Ep 1" in seen["stdin_content"]
        import os
        assert not os.path.exists(seen["path"])

    @patch("siphon.ad_detect.subprocess.run")
    def test_cli_spawned_at_normal_priority_on_windows(self, mock_run):
        mock_run.return_value = _ok([])
        with patch.object(ad_detect.sys, "platform", "win32"):
            detect_ads_claude("t", "p")
        assert mock_run.call_args.kwargs["creationflags"] == 0x00000020


class TestClaudeFailureHandling:
    def test_reason_prefers_stdout_result_over_empty_stderr(self):
        r = _cli_result(stdout=_error_envelope("Failed to authenticate: OAuth session expired"))
        assert cli_failure_reason(r) == "Failed to authenticate: OAuth session expired"

    def test_reason_falls_back_to_stderr_then_exit_code(self):
        assert cli_failure_reason(_cli_result(stderr="  Error: boom\n")) == "Error: boom"
        assert cli_failure_reason(_cli_result(returncode=3)) == "exit code 3 with no output"

    @pytest.mark.parametrize("text", [
        "Failed to authenticate: OAuth session expired and could not be refreshed",
        "Not logged in. Please run /login",
        "API Error: 401 authentication_error",
    ])
    def test_auth_errors(self, text):
        assert classify_cli_failure(text) is LLMAuthError

    @pytest.mark.parametrize("text", [
        "API Error: 529 Overloaded. This is a server-side issue, usually temporary",
        "Claude AI usage limit reached|1755990000",
        "You've hit your limit. Your limit resets at 3pm",
        "Warning: no stdin data received in 3s, proceeding without it.",
        "API Error: 503 Service Unavailable",
        "fetch failed: ECONNRESET",
    ])
    def test_transient_errors(self, text):
        assert classify_cli_failure(text) is LLMTransientError

    @pytest.mark.parametrize("text", [
        "Error: model not found",
        "Prompt is too long: 150000 tokens > 100000 maximum",  # '500' inside a number is not HTTP 500
        "exit code 1 with no output",
    ])
    def test_other_errors_count_as_strikes(self, text):
        assert classify_cli_failure(text) is LLMError

    @patch("siphon.ad_detect.subprocess.run")
    def test_auth_failure_raises_auth_error_with_real_reason(self, mock_run):
        mock_run.return_value = _cli_result(stdout=_error_envelope("Failed to authenticate: OAuth session expired"))
        with pytest.raises(LLMAuthError, match="OAuth session expired"):
            detect_ads_claude("t", "p")

    @patch("siphon.ad_detect.subprocess.run")
    def test_overloaded_raises_transient_error(self, mock_run):
        mock_run.return_value = _cli_result(stdout=_error_envelope("API Error: 529 Overloaded."))
        with pytest.raises(LLMTransientError, match="529"):
            detect_ads_claude("t", "p")

    @patch("siphon.ad_detect.time.sleep")
    @patch("siphon.ad_detect.subprocess.run")
    def test_stdin_race_is_retried_once(self, mock_run, mock_sleep):
        race = _cli_result(stderr="Warning: no stdin data received in 3s, proceeding without it.")
        mock_run.side_effect = [race, _ok([])]
        assert detect_ads_claude("t", "p") == {"segments": []}
        assert mock_run.call_count == 2

    @patch("siphon.ad_detect.time.sleep")
    @patch("siphon.ad_detect.subprocess.run")
    def test_stdin_race_twice_is_transient(self, mock_run, mock_sleep):
        race = _cli_result(stderr="Warning: no stdin data received in 3s, proceeding without it.")
        mock_run.side_effect = [race, race]
        with pytest.raises(LLMTransientError):
            detect_ads_claude("t", "p")
        assert mock_run.call_count == 2

    @patch("siphon.ad_detect.subprocess.run")
    def test_unknown_failure_is_plain_error_without_retry(self, mock_run):
        mock_run.return_value = _cli_result(stderr="Error: model not found")
        with pytest.raises(LLMError) as excinfo:
            detect_ads_claude("t", "p")
        assert type(excinfo.value) is LLMError
        assert mock_run.call_count == 1
