"""Tests for siphon.cutter — ffmpeg-based segment cutting."""

from __future__ import annotations

import os
import random
import subprocess
from unittest.mock import patch, MagicMock

import pytest

from siphon.cutter import (
    cut_segments,
    extract_audio,
    get_duration,
    has_real_video_stream,
    merge_segments,
)


def _has_ffmpeg() -> bool:
    """Check if ffmpeg is available on PATH."""
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


needs_ffmpeg = pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg not available")


# ------------------------------------------------------------------ #
# Unit tests with mocked subprocess
# ------------------------------------------------------------------ #

class TestExtractAudioMocked:
    @patch("siphon.cutter.subprocess.run")
    def test_calls_ffmpeg(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        extract_audio("/input.mp4", "/output.wav")
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "ffmpeg"
        assert "/input.mp4" in cmd
        assert "/output.wav" in cmd

    @patch("siphon.cutter.subprocess.run")
    def test_raises_on_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stderr="error")
        with pytest.raises(RuntimeError, match="extraction failed"):
            extract_audio("/input.mp4", "/output.wav")


class TestGetDurationMocked:
    @patch("siphon.cutter.subprocess.run")
    def test_parses_duration(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="123.456\n", stderr="")
        duration = get_duration("/file.mp3")
        assert duration == pytest.approx(123.456)


class TestHasRealVideoStreamMocked:
    @patch("siphon.cutter.subprocess.run")
    def test_real_h264_video(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="h264,27000\n", stderr="")
        assert has_real_video_stream("/file.mp4") is True

    @patch("siphon.cutter.subprocess.run")
    def test_vp9_video_unknown_frame_count(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="vp9,N/A\n", stderr="")
        assert has_real_video_stream("/file.mp4") is True

    @patch("siphon.cutter.subprocess.run")
    def test_png_thumbnail_only(self, mock_run):
        # The matt-mcmuscles shape: PNG "video" with 7 frames
        mock_run.return_value = MagicMock(returncode=0, stdout="png,7\n", stderr="")
        assert has_real_video_stream("/file.mp4") is False

    @patch("siphon.cutter.subprocess.run")
    def test_mjpeg_thumbnail_only(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="mjpeg,1\n", stderr="")
        assert has_real_video_stream("/file.mp4") is False

    @patch("siphon.cutter.subprocess.run")
    def test_no_video_stream_at_all(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        assert has_real_video_stream("/file.mp3") is False

    @patch("siphon.cutter.subprocess.run")
    def test_png_plus_real_video(self, mock_run):
        # Real video with an attached thumbnail — must detect the real one
        mock_run.return_value = MagicMock(returncode=0, stdout="png,1\nh264,27000\n", stderr="")
        assert has_real_video_stream("/file.mp4") is True

    @patch("siphon.cutter.subprocess.run")
    def test_ffprobe_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        assert has_real_video_stream("/file.mp4") is False


class TestCutSegmentsMocked:
    def test_no_segments_returns_input(self):
        result = cut_segments("/file.mp3", [])
        assert result == "/file.mp3"

    @patch("shutil.move")
    @patch("siphon.cutter.validate_file")
    @patch("siphon.cutter.get_duration")
    @patch("siphon.cutter.subprocess.run")
    def test_calls_ffmpeg_for_segments(self, mock_run, mock_duration, mock_validate, mock_move):
        mock_duration.return_value = 600.0
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        mock_validate.return_value = True

        result = cut_segments(
            "/tmp/test.mp3",
            [{"start": 10.0, "end": 40.0}],
            output_path="/tmp/output.mp3",
        )

        assert result == "/tmp/output.mp3"
        # Should have called ffmpeg multiple times (segment extraction + concat)
        assert mock_run.call_count >= 2
        # Should have validated the output
        mock_validate.assert_called_once()


def _segs(*pairs):
    return [{"start": float(a), "end": float(b)} for a, b in pairs]


class TestMergeSegments:
    @pytest.mark.parametrize(
        "segments, max_gap, expected",
        [
            pytest.param([(10, 20), (15, 25)], 0.0, [(10, 25)], id="overlap-merged-even-with-no-gap"),
            pytest.param([(10, 20), (20, 30)], 0.0, [(10, 30)], id="touching-merged-with-no-gap"),
            pytest.param([(10, 20), (21, 30)], 0.0, [(10, 20), (21, 30)], id="small-gap-kept-when-disabled"),
            pytest.param([(10, 20), (21.5, 30)], 2.0, [(10, 30)], id="gap-under-threshold"),
            pytest.param([(10, 20), (22, 30)], 2.0, [(10, 30)], id="gap-exactly-at-threshold"),
            pytest.param([(10, 20), (22.01, 30)], 2.0, [(10, 20), (22.01, 30)], id="gap-just-over-threshold"),
            pytest.param([(21.5, 30), (10, 20)], 2.0, [(10, 30)], id="unsorted-input"),
            pytest.param(
                [(10, 20), (21, 30), (31.5, 40), (60, 70)], 2.0, [(10, 40), (60, 70)],
                id="chain-of-close-cuts",
            ),
            pytest.param([(10, 50), (20, 30)], 2.0, [(10, 50)], id="contained-cut-keeps-outer-end"),
            pytest.param([(10, 50), (20, 30), (51, 55)], 2.0, [(10, 55)], id="gap-measured-from-outer-end"),
            pytest.param([(10, 20), (21, 30)], -1.0, [(10, 20), (21, 30)], id="negative-gap-treated-as-zero"),
            pytest.param([(10, 20), (21, 30)], None, [(10, 20), (21, 30)], id="none-gap-treated-as-zero"),
            pytest.param([], 2.0, [], id="empty"),
        ],
    )
    def test_merging_between_cuts(self, segments, max_gap, expected):
        assert merge_segments(_segs(*segments), max_gap=max_gap) == _segs(*expected)

    @pytest.mark.parametrize(
        "segments, max_gap, expected",
        [
            pytest.param([(1.5, 30)], 2.0, [(0, 30)], id="lead-in-under-threshold-dropped"),
            pytest.param([(2, 30)], 2.0, [(0, 30)], id="lead-in-at-threshold-dropped"),
            pytest.param([(2.5, 30)], 2.0, [(2.5, 30)], id="lead-in-over-threshold-kept"),
            pytest.param([(500, 598.5)], 2.0, [(500, 600)], id="tail-under-threshold-dropped"),
            pytest.param([(500, 598)], 2.0, [(500, 600)], id="tail-at-threshold-dropped"),
            pytest.param([(500, 597)], 2.0, [(500, 597)], id="tail-over-threshold-kept"),
            pytest.param([(0.5, 30), (500, 599.5)], 0.0, [(0.5, 30), (500, 599.5)], id="edges-kept-when-disabled"),
            pytest.param([(1, 299), (300.5, 599)], 2.0, [(0, 600)], id="everything-collapses-to-one-cut"),
            pytest.param([(500, 610)], 2.0, [(500, 610)], id="cut-past-end-not-shortened"),
        ],
    )
    def test_extends_cuts_to_file_edges(self, segments, max_gap, expected):
        result = merge_segments(_segs(*segments), max_gap=max_gap, total_duration=600.0)
        assert result == _segs(*expected)

    def test_tail_untouched_without_total_duration(self):
        assert merge_segments(_segs((500, 599.9)), max_gap=2.0) == _segs((500, 599.9))

    def test_does_not_mutate_input(self):
        segs = [{"start": 1.0, "end": 20.0, "label": "a"}, {"start": 21.0, "end": 30.0}]
        merge_segments(segs, max_gap=2.0, total_duration=31.0)
        assert segs == [{"start": 1.0, "end": 20.0, "label": "a"}, {"start": 21.0, "end": 30.0}]

    @pytest.mark.parametrize("seed", range(25))
    def test_invariants_on_random_input(self, seed):
        """Output is sorted, gaps exceed max_gap, and every input second stays cut."""
        rng = random.Random(seed)
        total, max_gap = 600.0, rng.choice([0.0, 0.5, 2.0, 5.0])
        segs = []
        for _ in range(rng.randint(1, 12)):
            a = round(rng.uniform(0, total - 1), 2)
            segs.append({"start": a, "end": round(min(total, a + rng.uniform(0.1, 60)), 2)})

        merged = merge_segments(segs, max_gap=max_gap, total_duration=total)

        for prev, nxt in zip(merged, merged[1:]):
            assert nxt["start"] - prev["end"] > max_gap
        for seg in merged:
            assert seg["start"] < seg["end"]
        if max_gap:
            assert merged[0]["start"] == 0.0 or merged[0]["start"] > max_gap
            assert merged[-1]["end"] == total or total - merged[-1]["end"] > max_gap
        for seg in segs:
            assert any(m["start"] <= seg["start"] and seg["end"] <= m["end"] for m in merged)

    @patch("shutil.move")
    @patch("siphon.cutter.validate_file")
    @patch("siphon.cutter.get_duration")
    @patch("siphon.cutter.subprocess.run")
    def test_cut_segments_uses_merge_gap(self, mock_run, mock_duration, mock_validate, mock_move):
        mock_duration.return_value = 600.0
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        mock_validate.return_value = True

        cut_segments(
            "/tmp/test.mp3",
            [{"start": 10.0, "end": 40.0}, {"start": 41.0, "end": 60.0}],
            output_path="/tmp/output.mp3",
            merge_gap=2.0,
        )

        # One merged cut leaves two keep-ranges (0-10, 60-600): 2 extractions + 1 concat
        assert mock_run.call_count == 3

    @patch("shutil.move")
    @patch("siphon.cutter.validate_file")
    @patch("siphon.cutter.get_duration")
    @patch("siphon.cutter.subprocess.run")
    def test_cut_segments_extends_to_edges(self, mock_run, mock_duration, mock_validate, mock_move):
        mock_duration.return_value = 600.0
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        mock_validate.return_value = True

        cut_segments(
            "/tmp/test.mp3",
            [{"start": 1.0, "end": 40.0}, {"start": 500.0, "end": 599.0}],
            output_path="/tmp/output.mp3",
            merge_gap=2.0,
        )

        # Edge scraps dropped: one keep-range (40-500) = 1 extraction + 1 concat
        assert mock_run.call_count == 2
        extract_cmd = mock_run.call_args_list[0][0][0]
        assert extract_cmd[extract_cmd.index("-ss") + 1] == "40.0"
        assert extract_cmd[extract_cmd.index("-to") + 1] == "500.0"


# ------------------------------------------------------------------ #
# Integration tests with real ffmpeg
# ------------------------------------------------------------------ #

@needs_ffmpeg
class TestCutterIntegration:
    def _create_test_audio(self, path: str, duration: float = 10.0) -> None:
        """Create a silent WAV test file."""
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono",
            "-t", str(duration),
            path,
        ], capture_output=True, check=True)

    def test_extract_audio_from_wav(self, tmp_path):
        input_file = str(tmp_path / "input.wav")
        output_file = str(tmp_path / "output.wav")
        self._create_test_audio(input_file, 5.0)

        extract_audio(input_file, output_file)
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_get_duration(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        self._create_test_audio(test_file, 5.0)

        duration = get_duration(test_file)
        assert 4.5 <= duration <= 5.5  # Allow some tolerance

    def test_cut_segments_removes_middle(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        output_file = str(tmp_path / "output.wav")
        self._create_test_audio(test_file, 10.0)

        original_duration = get_duration(test_file)

        # Cut out 3 seconds from the middle
        cut_segments(
            test_file,
            [{"start": 3.0, "end": 6.0}],
            output_path=output_file,
        )

        new_duration = get_duration(output_file)
        # Should be roughly 7 seconds (10 - 3)
        assert 6.0 <= new_duration <= 8.0

    def test_cut_segments_overwrites_in_place(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        self._create_test_audio(test_file, 10.0)

        cut_segments(
            test_file,
            [{"start": 2.0, "end": 5.0}],
        )

        # Original file should now be shorter
        new_duration = get_duration(test_file)
        assert 6.0 <= new_duration <= 8.0

    def test_merge_gap_removes_sliver_between_ads(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        self._create_test_audio(test_file, 20.0)
        ads = [{"start": 5.0, "end": 8.0}, {"start": 9.0, "end": 12.0}]

        unmerged = str(tmp_path / "unmerged.wav")
        cut_segments(test_file, ads, output_path=unmerged)
        merged = str(tmp_path / "merged.wav")
        cut_segments(test_file, ads, output_path=merged, merge_gap=2.0)

        # Without merging the 1s gap survives (20 - 6 = 14s); with it, 5-12 goes (13s)
        assert get_duration(unmerged) == pytest.approx(14.0, abs=0.1)
        assert get_duration(merged) == pytest.approx(13.0, abs=0.1)

    def test_merge_gap_keeps_content_over_threshold(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        output_file = str(tmp_path / "output.wav")
        self._create_test_audio(test_file, 20.0)

        cut_segments(
            test_file,
            [{"start": 5.0, "end": 8.0}, {"start": 11.0, "end": 14.0}],
            output_path=output_file,
            merge_gap=2.0,
        )

        # The 3s gap is real content and must be kept: 20 - 6 = 14s
        assert get_duration(output_file) == pytest.approx(14.0, abs=0.1)

    def test_merge_gap_drops_scraps_at_file_edges(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        output_file = str(tmp_path / "output.wav")
        self._create_test_audio(test_file, 20.0)

        cut_segments(
            test_file,
            [{"start": 1.0, "end": 5.0}, {"start": 15.0, "end": 18.5}],
            output_path=output_file,
            merge_gap=2.0,
        )

        # Only 5-15 survives; the 1s lead-in and 1.5s tail are cut too
        assert get_duration(output_file) == pytest.approx(10.0, abs=0.1)
