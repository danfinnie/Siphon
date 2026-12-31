"""Second look at missed ads, exact cut ends, pause snapping, and incomplete transcripts."""

import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from siphon import ad_detect, cutter, transcribe
from siphon.ad_detect import LLMError, detect_ads, end_after_last_word, find_missed_cues
from siphon.config import LLMConfig
from siphon.inspector import transcript_shortfall

RATE = transcribe.SAMPLE_RATE
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")


def _seg(start, end, text="talk"):
    return {"start": float(start), "end": float(end), "text": text}


def _ad(start, end, **extra):
    return {"start": float(start), "end": float(end), "type": "ad", "label": "x", "confidence": 0.95, **extra}


SHOW = [_seg(i * 10, i * 10 + 10) for i in range(200)]
SPONSORED = [dict(s) for s in SHOW]
SPONSORED[100]["text"] = "Support for this show comes from Acme."
SPONSORED[103]["text"] = "Go to acme.com slash show for details."


class TestMissedCues:
    def test_uncovered_sponsor_opening_is_found(self):
        assert find_missed_cues(SPONSORED, []) == [1000.0]

    def test_covered_opening_is_not(self):
        assert find_missed_cues(SPONSORED, [_ad(995, 1050)]) == []

    def test_opening_split_over_two_lines(self):
        lines = [dict(s) for s in SPONSORED]
        lines[100]["text"], lines[101]["text"] = "Support for this", "show comes from Acme."
        assert find_missed_cues(lines, []) == [1000.0]

    def test_talk_about_sponsors_without_an_offer_is_ignored(self):
        lines = [dict(s) for s in SHOW]
        lines[100]["text"] = "This podcast is sponsored by nobody, we joked."
        assert find_missed_cues(lines, []) == []


class TestSecondLook:
    def _run(self, answers, segments=SPONSORED, **cfg):
        with patch("siphon.ad_detect._detect_once", side_effect=answers) as once:
            return detect_ads("t", "p", LLMConfig(**cfg), segments=segments)["segments"], once

    def test_missed_ad_is_added(self):
        found, once = self._run([{"segments": [_ad(0, 30)]}, {"segments": [_ad(1000, 1040)]}])
        assert [(s["start"], s["end"]) for s in found] == [(0, 30), (1000, 1040)]
        assert len(once.call_args_list[1].args[4]) < 40     # an excerpt, not the whole episode

    def test_nothing_suspicious_means_one_request(self):
        _, once = self._run([{"segments": [_ad(1000, 1040)]}])
        assert once.call_count == 1

    def test_can_be_turned_off(self):
        _, once = self._run([{"segments": []}], recheck_missed_ads=False)
        assert once.call_count == 1

    def test_failure_keeps_the_first_answer(self):
        found, _ = self._run([{"segments": [_ad(0, 30)]}, LLMError("busy")])
        assert [(s["start"], s["end"]) for s in found] == [(0, 30)]

    def test_times_outside_the_excerpt_are_dropped(self):
        found, _ = self._run([{"segments": []}, {"segments": [_ad(10, 40)]}])
        assert found == []

    def test_over_long_block_is_split(self):
        found, _ = self._run([{"segments": [_ad(100, 900)]}, {"segments": [_ad(100, 200), _ad(800, 900)]}], SHOW)
        assert [(s["start"], s["end"]) for s in found] == [(100, 200), (800, 900)]

    def test_over_long_block_stays_when_the_split_finds_nothing(self):
        found, _ = self._run([{"segments": [_ad(100, 900)]}, {"segments": []}], SHOW)
        assert [(s["start"], s["end"]) for s in found] == [(100, 900)]

    def test_number_of_requests_is_capped(self):
        lines = [_seg(i * 10, i * 10 + 10) for i in range(1000)]
        for i in range(0, 1000, 60):
            lines[i]["text"] = "Support for this show comes from Acme. Go to acme.com slash show"
        _, once = self._run(lambda *a: {"segments": []}, lines)
        assert once.call_count == 1 + ad_detect.MAX_RECHECKS


class TestEndAfterLastWord:
    WORDS = [{"word": "example", "start": 10.0, "end": 10.4}, {"word": "dot com", "start": 10.4, "end": 11.1},
             {"word": "Welcome", "start": 12.0, "end": 12.5}]

    def test_end_moves_past_the_word_it_points_at(self):
        assert end_after_last_word([_ad(0, 10.4)], self.WORDS)[0]["end"] == 11.1

    def test_end_in_a_gap_is_unchanged(self):
        assert end_after_last_word([_ad(0, 11.5)], self.WORDS)[0]["end"] == 11.5

    def test_no_words(self):
        assert end_after_last_word([_ad(0, 10.4)], None)[0]["end"] == 10.4


class TestSnapping:
    def _snap(self, pauses, start=100.0, end=200.0, window=1.5):
        def find(path, a, b):
            return [p for p in pauses if p[1] > a and p[0] < b]
        with patch("siphon.cutter._find_pauses", side_effect=find):
            seg = cutter.snap_to_pauses("/a.mp3", [_ad(start, end)], 1000.0, window)[0]
        return round(seg["start"], 2), round(seg["end"], 2)

    def test_end_moves_forward_to_the_pause(self):
        assert self._snap([(200.6, 201.0)]) == (100.0, 200.8)

    def test_end_never_moves_back(self):
        assert self._snap([(199.3, 199.6)]) == (100.0, 200.0)

    def test_end_already_in_a_pause_stays(self):
        assert self._snap([(199.9, 200.4)]) == (100.0, 200.0)

    def test_start_moves_back_a_little_only(self):
        assert self._snap([(99.6, 99.8)]) == (99.7, 200.0)
        assert self._snap([(98.8, 99.1)]) == (100.0, 200.0)

    def test_wide_window_is_limited(self):
        assert self._snap([(202.5, 202.9)], window=10) == (100.0, 200.0)

    @needs_ffmpeg
    def test_finds_a_real_pause(self, tmp_path):
        path = str(tmp_path / "a.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "sine=duration=10,volume=enable='between(t,5,5.5)':volume=0", path], check=True)
        (start, end), = cutter._find_pauses(path, 4, 7)
        assert start == pytest.approx(5.0, abs=0.05) and end == pytest.approx(5.5, abs=0.05)


class TestSkippedSpeech:
    def _fill(self, audio, found):
        calls = []

        def again(clip, **kwargs):
            calls.append((len(clip) / RATE, kwargs))
            return iter([SimpleNamespace(start=1.0, end=3.0, words=[], no_speech_prob=0.1, avg_logprob=-0.3)]), None

        model = SimpleNamespace(transcribe=again)
        return transcribe._fill_gaps(model, audio, found, "en", False), calls

    def _line(self, start, end):
        return SimpleNamespace(start=start, end=end, words=[])

    def test_loud_hole_is_transcribed_again(self):
        audio = np.full(60 * RATE, 0.1, np.float32)
        lines, calls = self._fill(audio, [self._line(0, 10), self._line(40, 60)])
        assert [round(offset + s.start, 1) for offset, s in lines] == [0, 11.2, 40]
        assert calls[0][1]["vad_filter"] is True

    def test_silence_and_short_holes_are_left_alone(self):
        assert self._fill(np.zeros(60 * RATE, np.float32), [self._line(0, 10)])[1] == []
        assert self._fill(np.full(20 * RATE, 0.1, np.float32), [self._line(0, 10)])[1] == []


class TestShortfall:
    def test_reports_a_transcript_that_stops_early(self):
        assert transcript_shortfall([_seg(0, 1775)], 7857) == {"stops_at": 1775.0, "missing": 6082.0}

    def test_normal_outro_is_fine(self):
        assert transcript_shortfall([_seg(0, 1000)], 1060) is None
        assert transcript_shortfall([], 1000) is None
        assert transcript_shortfall([_seg(0, 10)], None) is None
