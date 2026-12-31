"""Tests for siphon.transcribe: long episodes are read and transcribed in pieces."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from siphon import transcribe as t
from siphon.config import LLMConfig

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
RATE = t.SAMPLE_RATE


def _pieces(samples, piece_seconds, returncode=0, stderr=b""):
    """Run _audio_pieces with a stand-in ffmpeg that outputs ``samples``."""
    import io

    class FakeProc:
        def __init__(self, cmd, stdin, stdout, stderr):
            stderr.write(stderr_text)
            self.stdout = io.BytesIO(samples.astype("<i2").tobytes())

        def wait(self):
            return returncode

        def poll(self):
            return returncode

    stderr_text = stderr
    with patch("siphon.transcribe.subprocess.Popen", FakeProc):
        return list(t._audio_pieces("/a.mp3", piece_seconds))


def _noise(seconds, level=3000):
    return (np.random.default_rng(0).normal(0, level, int(seconds * RATE))).clip(-32000, 32000).astype(np.int16)


class TestAudioPieces:
    def test_nothing_is_lost_repeated_or_moved(self):
        audio = _noise(95)
        pieces = _pieces(audio, 20)
        assert len(pieces) > 1
        assert np.array_equal(np.concatenate([p for _, p in pieces]), audio.astype(np.float32) / 32768.0)
        position = 0
        for start, piece in pieces:
            assert start == position / RATE
            position += len(piece)

    def test_short_audio_is_one_piece(self):
        assert [(start, len(p)) for start, p in _pieces(_noise(25), 20)] == [(0.0, 25 * RATE)]

    def test_no_piece_exceeds_one_and_a_half_times_the_target(self):
        for seconds in (29.9, 30, 30.1, 61, 140):
            pieces = _pieces(_noise(seconds), 20)
            assert max(len(p) for _, p in pieces) <= 30 * RATE
            assert min(len(p) for _, p in pieces) > 1 * RATE     # and no tiny leftover

    def test_splits_in_the_middle_of_a_pause(self):
        audio = _noise(95)
        audio[int(17.0 * RATE):int(17.6 * RATE)] = 0               # a pause near the 20 s target
        start = _pieces(audio, 20)[1][0]
        assert 17.0 < start < 17.6

    def test_empty_audio_gives_no_pieces(self):
        assert _pieces(np.empty(0, dtype=np.int16), 20) == []

    def test_a_decoding_failure_is_reported(self):
        with pytest.raises(RuntimeError, match="moov atom not found"):
            _pieces(_noise(5), 20, returncode=1, stderr=b"moov atom not found")

    @needs_ffmpeg
    def test_real_ffmpeg_output_matches_the_file(self, tmp_path):
        path = str(tmp_path / "a.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=50", "-ar", "44100",
                        "-ac", "2", path], check=True)
        pieces = list(t._audio_pieces(path, 10))
        assert len(pieces) >= 4
        assert sum(len(p) for _, p in pieces) == pytest.approx(50 * RATE, abs=RATE // 10)

    @needs_ffmpeg
    def test_stopping_early_does_not_leave_ffmpeg_running(self, tmp_path):
        path = str(tmp_path / "a.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=600", path], check=True)
        started = []
        real = subprocess.Popen
        with patch("siphon.transcribe.subprocess.Popen", side_effect=lambda *a, **k: started.append(real(*a, **k)) or started[-1]):
            pieces = t._audio_pieces(path, 10)
            next(pieces)
            pieces.close()
        assert started[0].poll() is not None

    def test_real_missing_file_raises(self):
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available")
        with pytest.raises(RuntimeError, match="could not decode"):
            list(t._audio_pieces("/no/such/file.mp3", 10))


class FakeModel:
    """Says one sentence at 1-2 s into every piece, and one that runs past the piece's end."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        length = 100.0 if isinstance(audio, str) else len(audio) / RATE
        word = SimpleNamespace(word=" hi", start=1.0, end=2.0)
        segments = [
            SimpleNamespace(start=1.0, end=2.0, text=" hi ", words=[word]),
            SimpleNamespace(start=length - 1, end=length + 4, text="end", words=[]),
        ]
        return iter(segments), SimpleNamespace(duration=length, language="fr")


def _transcribe(pieces, **kwargs):
    model = FakeModel()
    with patch("siphon.transcribe._get_model", return_value=model), \
         patch("siphon.transcribe._audio_pieces", return_value=iter(pieces)):
        return t.transcribe("/a.mp3", **kwargs), model


class TestTranscribe:
    PIECES = [(0.0, np.zeros(20 * RATE, np.float32)), (20.0, np.zeros(10 * RATE, np.float32))]

    def test_times_are_put_back_on_the_full_timeline(self):
        result, _ = _transcribe(self.PIECES)
        assert [(s["start"], s["end"]) for s in result["segments"]] == [(1, 2), (19, 20), (21, 22), (29, 30)]
        assert [(w["start"], w["end"]) for w in result["words"]] == [(1, 2), (21, 22)]
        assert result["duration"] == 30
        assert result["text"] == "hi end hi end"

    def test_language_is_detected_once_and_reused(self):
        result, model = _transcribe(self.PIECES)
        assert [kwargs["language"] for _, kwargs in model.calls] == [None, "fr"]
        assert result["language"] == "fr"

    def test_zero_hands_over_the_whole_file(self):
        result, model = _transcribe(self.PIECES, chunk_minutes=0)
        assert [len(audio) for audio, _ in model.calls] == [30 * RATE]
        assert result["duration"] == 30

    def test_no_audio_is_an_error_not_an_empty_transcript(self):
        with pytest.raises(RuntimeError, match="No audio"):
            _transcribe([])

    def test_pieces_are_on_by_default(self):
        assert LLMConfig().whisper_chunk_minutes == 20
