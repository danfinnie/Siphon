"""Tests for siphon.cutter — ffmpeg-based segment cutting."""

from __future__ import annotations

import math
import os
import struct
import subprocess
from unittest.mock import patch, MagicMock

import pytest

from siphon.cutter import (
    MIN_KEEP_SECONDS,
    _keep_ranges,
    audio_stream_info,
    cut_segments,
    extract_audio,
    get_duration,
    has_real_video_stream,
    make_chime,
    normalize_timestamps,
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
    @patch("siphon.cutter._probe_streams")
    @patch("siphon.cutter.validate_file")
    @patch("siphon.cutter.get_duration")
    @patch("siphon.cutter.subprocess.run")
    def test_calls_ffmpeg_for_segments(self, mock_run, mock_duration, mock_validate, mock_probe, mock_move):
        mock_duration.side_effect = [600.0, 570.0]  # input, then cut output
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        mock_validate.return_value = True
        mock_probe.return_value = [{"index": 0, "codec_type": "audio", "codec_name": "mp3"}]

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


class TestKeepRanges:
    def test_simple_inversion(self):
        n, keep = _keep_ranges([{"start": 10.0, "end": 40.0}], 600.0)
        assert n == 1
        assert keep == [(0.0, 10.0), (40.0, 600.0)]

    def test_abutting_segments_leave_no_sliver(self):
        """Claude's segments often abut with 20 ms gaps -- those slivers used
        to become their own (empty) pieces and break the concat."""
        segs = [{"start": 0, "end": 14.68}, {"start": 14.7, "end": 25.16},
                {"start": 164.68, "end": 247.88}, {"start": 658.74, "end": 665},
                {"start": 665.02, "end": 685.24}, {"start": 685.26, "end": 738}]
        n, keep = _keep_ranges(segs, 738.0)
        assert n == 3
        assert keep == [(25.16, 164.68), (247.88, 658.74)]

    def test_short_head_and_tail_are_cut(self):
        n, keep = _keep_ranges([{"start": 0.5, "end": 50.0}, {"start": 100.0, "end": 599.5}], 600.0)
        assert keep == [(50.0, 100.0)]

    def test_short_but_real_pieces_are_kept(self):
        # A 2 s gap is real content; whether it survives depends on the piece's
        # streams (checked in cut_segments), not on its length.
        n, keep = _keep_ranges([{"start": 2.0, "end": 5.0}, {"start": 7.0, "end": 9.0}], 10.0)
        assert keep == [(0.0, 2.0), (5.0, 7.0), (9.0, 10.0)]

    def test_everything_cut(self):
        n, keep = _keep_ranges([{"start": 0.0, "end": 600.0}], 600.0)
        assert keep == []

    def test_gap_of_exactly_minimum_is_kept(self):
        n, keep = _keep_ranges([{"start": 10.0, "end": 20.0}, {"start": 20.0 + MIN_KEEP_SECONDS, "end": 40.0}], 100.0)
        assert (20.0, 20.0 + MIN_KEEP_SECONDS) in keep


    # merge_gap: content this short between cuts is cut too

    def test_merge_gap_cuts_sliver_between_ads(self):
        segs = [{"start": 10.0, "end": 40.0}, {"start": 41.5, "end": 70.0}]
        assert _keep_ranges(segs, 600.0)[1] == [(0.0, 10.0), (40.0, 41.5), (70.0, 600.0)]
        n, keep = _keep_ranges(segs, 600.0, merge_gap=2.0)
        assert n == 1
        assert keep == [(0.0, 10.0), (70.0, 600.0)]

    def test_merge_gap_is_inclusive(self):
        segs = [{"start": 10.0, "end": 40.0}, {"start": 42.0, "end": 70.0}]
        assert _keep_ranges(segs, 600.0, merge_gap=2.0)[1] == [(0.0, 10.0), (70.0, 600.0)]

    def test_merge_gap_keeps_longer_content(self):
        segs = [{"start": 10.0, "end": 40.0}, {"start": 42.5, "end": 70.0}]
        assert (40.0, 42.5) in _keep_ranges(segs, 600.0, merge_gap=2.0)[1]

    def test_merge_gap_applies_at_file_edges(self):
        segs = [{"start": 1.5, "end": 50.0}, {"start": 100.0, "end": 598.0}]
        assert _keep_ranges(segs, 600.0, merge_gap=2.0)[1] == [(50.0, 100.0)]

    def test_merge_gap_never_lowers_the_minimum(self):
        segs = [{"start": 10.0, "end": 20.0}, {"start": 20.5, "end": 40.0}]
        assert _keep_ranges(segs, 100.0, merge_gap=0.1)[1] == [(0.0, 10.0), (40.0, 100.0)]
        assert _keep_ranges(segs, 100.0, merge_gap=0)[1] == [(0.0, 10.0), (40.0, 100.0)]

    def test_merge_gap_unsorted_and_overlapping(self):
        segs = [{"start": 50.0, "end": 60.0}, {"start": 10.0, "end": 30.0},
                {"start": 25.0, "end": 48.5}]
        n, keep = _keep_ranges(segs, 100.0, merge_gap=2.0)
        assert n == 1
        assert keep == [(0.0, 10.0), (60.0, 100.0)]


class TestCutSegmentsApplied:
    """cut_segments reports what it really removed, for the Episodes page."""

    @staticmethod
    def _run(segments, applied, total=600.0, kept=None, **kwargs):
        # kept: expected output length, so the post-cut duration check passes
        audio = [{"index": 0, "codec_type": "audio", "codec_name": "mp3"}]
        with patch("shutil.move"), \
             patch("siphon.cutter.validate_file", return_value=True), \
             patch("siphon.cutter.get_duration",
                   side_effect=lambda p: total if p == "/tmp/test.mp3" else kept), \
             patch("siphon.cutter._content_streams", return_value=audio), \
             patch("siphon.cutter.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stderr="")
            cut_segments("/tmp/test.mp3", segments, output_path="/tmp/out.mp3", applied=applied, **kwargs)

    def test_reports_merged_ranges(self):
        applied = []
        self._run([{"start": 100, "end": 130}, {"start": 130.5, "end": 160}, {"start": 300, "end": 330}],
                  applied, kept=510.0)
        assert applied == [{"start": 100, "end": 160}, {"start": 300, "end": 330}]

    def test_reports_merge_gap_and_edge_scraps(self):
        applied = []
        self._run([{"start": 1.5, "end": 130}, {"start": 131.5, "end": 160}, {"start": 300, "end": 599}],
                  applied, kept=140.0, merge_gap=2.0)
        assert applied == [{"start": 0.0, "end": 160}, {"start": 300, "end": 600.0}]

    def test_left_alone_when_there_is_nothing_to_cut(self):
        applied = [{"start": 1, "end": 2}]
        assert cut_segments("/tmp/test.mp3", [], applied=applied) == "/tmp/test.mp3"
        assert applied == [{"start": 1, "end": 2}]

    def test_optional(self):
        self._run([{"start": 100, "end": 130}], None, kept=570.0)


MP3_INFO = {"codec": "mp3", "sample_rate": 44100, "channels": 2, "has_video": False}


class TestChimeInsertionMocked:
    """Where the chimes go in the list of pieces that ffmpeg joins."""

    @staticmethod
    def _run(segments, total=600.0, info=MP3_INFO, chime_length=1.7, **kwargs):
        lists, commands, ranges = [], [], {}

        def fake_run(cmd, *args, **kw):
            commands.append(cmd)
            if "-ss" in cmd:
                # the last piece has no -to: it runs to the end of the file
                end = float(cmd[cmd.index("-to") + 1]) if "-to" in cmd else total
                ranges[os.path.basename(cmd[-1])] = end - float(cmd[cmd.index("-ss") + 1])
            if "-f" in cmd and cmd[cmd.index("-f") + 1] == "concat":
                with open(cmd[cmd.index("-i") + 1], encoding="utf-8") as f:
                    lists.append([os.path.basename(line.split("'")[1]) for line in f.read().splitlines()])
            return MagicMock(returncode=0, stderr="", stdout="")

        def fake_duration(path):
            if path == "/tmp/test.mp3":
                return total
            # the joined output: its pieces plus the chimes
            return sum(ranges.get(n, chime_length or 0) for n in lists[0])

        report = {}
        audio = [{"index": 0, "codec_type": "audio", "codec_name": "mp3"}]
        with patch("shutil.move"), \
             patch("siphon.cutter.validate_file", return_value=True), \
             patch("siphon.cutter.get_duration", side_effect=fake_duration), \
             patch("siphon.cutter._content_streams", return_value=audio), \
             patch("siphon.cutter.audio_stream_info", return_value=info), \
             patch("siphon.cutter.make_chime", return_value=chime_length) as mock_chime, \
             patch("siphon.cutter.subprocess.run", side_effect=fake_run):
            cut_segments("/tmp/test.mp3", segments, output_path="/tmp/out.mp3", report=report, **kwargs)
        return {"order": lists[0], "report": report, "commands": commands, "make_chime": mock_chime}

    @staticmethod
    def _shape(order):
        return ["chime" if name.startswith("chime") else "piece" for name in order]

    def test_chime_between_pieces_at_a_middle_cut(self):
        out = self._run([{"start": 100, "end": 130}], chime=True)
        assert self._shape(out["order"]) == ["piece", "chime", "piece"]
        assert out["report"] == {"chime_seconds": 1.7, "chime_count": 1}

    def test_one_chime_per_cut(self):
        out = self._run([{"start": 100, "end": 130}, {"start": 300, "end": 330}], chime=True)
        assert self._shape(out["order"]) == ["piece", "chime", "piece", "chime", "piece"]
        assert out["report"]["chime_count"] == 2

    def test_ads_cut_together_get_a_single_chime(self):
        # back-to-back and near-touching ads merge into one cut, so one chime
        out = self._run([{"start": 100, "end": 130}, {"start": 130, "end": 160}, {"start": 160.5, "end": 190}], chime=True)
        assert self._shape(out["order"]) == ["piece", "chime", "piece"]
        assert out["report"]["chime_count"] == 1

    def test_chime_at_the_start_when_the_episode_opens_with_an_ad(self):
        out = self._run([{"start": 0, "end": 30}], chime=True)
        assert self._shape(out["order"]) == ["chime", "piece"]

    def test_chime_at_the_end_when_the_episode_closes_with_an_ad(self):
        out = self._run([{"start": 570, "end": 600}], chime=True)
        assert self._shape(out["order"]) == ["piece", "chime"]

    def test_chimes_at_both_ends_and_the_middle(self):
        out = self._run([{"start": 0, "end": 20}, {"start": 300, "end": 330}, {"start": 580, "end": 600}], chime=True)
        assert self._shape(out["order"]) == ["chime", "piece", "chime", "piece", "chime"]

    def test_same_chime_file_is_reused(self):
        out = self._run([{"start": 100, "end": 130}, {"start": 300, "end": 330}], chime=True)
        chimes = [n for n in out["order"] if n.startswith("chime")]
        assert len(chimes) == 2 and len(set(chimes)) == 1
        out["make_chime"].assert_called_once()

    def test_off_by_default(self):
        out = self._run([{"start": 100, "end": 130}])
        assert self._shape(out["order"]) == ["piece", "piece"]
        assert out["report"] == {}
        out["make_chime"].assert_not_called()

    def test_volume_is_passed_on(self):
        out = self._run([{"start": 100, "end": 130}], chime=True, chime_volume=0.3)
        assert out["make_chime"].call_args.args[2] == 0.3

    @pytest.mark.parametrize("info", [
        None,
        {"codec": "pcm_s16le", "sample_rate": 16000, "channels": 1, "has_video": False},
        {"codec": "aac", "sample_rate": 44100, "channels": 2, "has_video": True},     # a video file
        {"codec": "mp3", "sample_rate": 0, "channels": 2, "has_video": False},
    ])
    def test_unsupported_files_are_cut_without_a_chime(self, info):
        out = self._run([{"start": 100, "end": 130}], info=info, chime=True)
        assert self._shape(out["order"]) == ["piece", "piece"]
        assert out["report"] == {}
        out["make_chime"].assert_not_called()

    def test_a_failed_chime_does_not_fail_the_cut(self):
        out = self._run([{"start": 100, "end": 130}], chime=True, chime_length=None)
        assert self._shape(out["order"]) == ["piece", "piece"]
        assert out["report"] == {}

    def test_pieces_carry_only_the_audio_stream_either_way(self):
        for kwargs in ({"chime": True}, {}):
            out = self._run([{"start": 100, "end": 130}], **kwargs)
            extractions = [c for c in out["commands"] if "-ss" in c]
            assert extractions and all(c[c.index("-map") + 1] == "0:0" for c in extractions)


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
        ads = [{"start": 5.0, "end": 8.0}, {"start": 9.5, "end": 12.0}]

        unmerged = str(tmp_path / "unmerged.wav")
        cut_segments(test_file, ads, output_path=unmerged)
        merged = str(tmp_path / "merged.wav")
        cut_segments(test_file, ads, output_path=merged, merge_gap=2.0)

        # Without merging the 1.5s gap survives (20 - 5.5 = 14.5s); with it, 5-12 goes (13s)
        assert get_duration(unmerged) == pytest.approx(14.5, abs=0.1)
        assert get_duration(merged) == pytest.approx(13.0, abs=0.1)

    def test_merge_gap_drops_scraps_at_file_edges(self, tmp_path):
        test_file = str(tmp_path / "test.wav")
        output_file = str(tmp_path / "output.wav")
        self._create_test_audio(test_file, 20.0)

        cut_segments(
            test_file,
            [{"start": 1.5, "end": 5.0}, {"start": 15.0, "end": 18.5}],
            output_path=output_file,
            merge_gap=2.0,
        )

        # Only 5-15 survives; the 1.5s lead-in and tail are cut too
        assert get_duration(output_file) == pytest.approx(10.0, abs=0.1)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                   capture_output=True, check=True)


def _streams(path: str) -> list[tuple[str, str, int]]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name:stream_disposition=attached_pic", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    result = []
    for line in out:
        name, ctype, apic = line.split(",")
        result.append((ctype, name, int(apic)))
    return result


@needs_ffmpeg
class TestCutterVideoIntegration:
    """Real-ffmpeg reproductions of the 2026-11 cut failures."""

    @pytest.fixture()
    def long_gop_video(self, tmp_path) -> str:
        """60 s 320x180 video, one keyframe every 10 s, AAC audio, PNG cover
        art and chapter markers (which mp4 stores as an extra text track)."""
        plain = str(tmp_path / "plain.mp4")
        cover = str(tmp_path / "cover.png")
        chapters = tmp_path / "chapters.txt"
        out = str(tmp_path / "video.mp4")
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                "-t", "60", "-c:v", "mpeg4", "-g", "300", "-keyint_min", "300",
                "-c:a", "aac", "-shortest", plain)
        _ffmpeg("-f", "lavfi", "-i", "color=c=red:size=640x360", "-frames:v", "1", cover)
        chapters.write_text(
            ";FFMETADATA1\n"
            + "".join(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={a * 1000}\nEND={b * 1000}\ntitle=Part {a}\n"
                      for a, b in ((0, 15), (15, 35), (35, 60)))
        )
        _ffmpeg("-i", plain, "-i", cover, "-i", str(chapters), "-map", "0", "-map", "1",
                "-map_chapters", "2", "-c", "copy", "-disposition:v:1", "attached_pic", out)
        return out

    def test_chapter_track_does_not_disqualify_pieces(self, long_gop_video, tmp_path):
        """Chapters were copied into each piece as a data track, so the piece
        stream check rejected every piece that overlapped a chapter."""
        out = str(tmp_path / "cut.mp4")
        cut_segments(long_gop_video, [{"start": 20.0, "end": 30.0}], output_path=out)
        assert 48.0 <= get_duration(out) <= 52.0
        assert [t for t, _, _ in _streams(out)] == ["video", "audio"]

    def test_short_gap_between_ads_yields_valid_video(self, long_gop_video, tmp_path):
        """A 2 s keep-range between two ads has no keyframe; its stream-copy
        piece was audio-only and the concat wrote an mp4 with no moov atom."""
        out = str(tmp_path / "cut.mp4")
        cut_segments(long_gop_video, [{"start": 12.0, "end": 20.0}, {"start": 22.0, "end": 31.0}],
                     output_path=out)
        assert 37.0 <= get_duration(out) <= 43.0
        assert has_real_video_stream(out)

    def test_piece_without_keyframe_is_dropped_not_fatal(self, long_gop_video, tmp_path):
        """A 5 s keep-range (above the minimum) between keyframes 10 s apart
        has no video; it is dropped instead of corrupting the output."""
        out = str(tmp_path / "cut.mp4")
        cut_segments(long_gop_video, [{"start": 12.0, "end": 20.5}, {"start": 25.5, "end": 31.0}],
                     output_path=out)
        assert has_real_video_stream(out)
        assert 34.0 <= get_duration(out) <= 43.0

    def test_cover_art_is_not_turned_into_a_video_track(self, long_gop_video, tmp_path):
        out = str(tmp_path / "cut.mp4")
        cut_segments(long_gop_video, [{"start": 20.0, "end": 30.0}], output_path=out)
        types = [(t, n) for t, n, _ in _streams(out)]
        assert types == [("video", "mpeg4"), ("audio", "aac")]

    def test_mp3_with_abutting_segments(self, tmp_path):
        src = str(tmp_path / "ep.mp3")
        out = str(tmp_path / "cut.mp3")
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "120",
                "-c:a", "libmp3lame", src)
        cut_segments(src, [{"start": 0, "end": 14.68}, {"start": 14.7, "end": 25.16},
                           {"start": 60.0, "end": 70.0}, {"start": 70.02, "end": 80.0}],
                     output_path=out)
        assert 72.0 <= get_duration(out) <= 76.0


def _embed_cover_with_mutagen(mp4_path: str, png_path: str) -> None:
    """Embed cover art the way yt-dlp's EmbedThumbnail does (an iTunes covr atom)."""
    from mutagen.mp4 import MP4, MP4Cover

    m = MP4(mp4_path)
    with open(png_path, "rb") as fh:
        m["covr"] = [MP4Cover(fh.read(), imageformat=MP4Cover.FORMAT_PNG)]
    m.save()


@needs_ffmpeg
class TestNormalizeTimestampsIntegration:
    @pytest.fixture()
    def plain_video(self, tmp_path) -> str:
        path = str(tmp_path / "plain.mp4")
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                "-t", "60", "-c:v", "mpeg4", "-g", "60", "-c:a", "aac", "-shortest", path)
        return path

    def test_keeps_real_video_when_demoted_cover_comes_first(self, plain_video, tmp_path):
        """Reproduces the jakkuh episode that became a still image.

        yt-dlp embedded a ~2.5 MB PNG cover, then its stream-copy SponsorBlock
        cut demoted the cover to a regular multi-frame track at the head of
        the file, with the real streams starting 16 s in.  Normalizing without
        explicit maps (and with the default probe budget, used up by the PNG
        frames) kept the cover and dropped the real video."""
        cover = str(tmp_path / "cover.png")
        _ffmpeg("-f", "lavfi", "-i", "nullsrc=s=1280x720,geq=random(1)*255:random(2)*255:random(3)*255",
                "-frames:v", "1", cover)
        _embed_cover_with_mutagen(plain_video, cover)
        # The same inpoint/outpoint concat yt-dlp's ModifyChapters runs
        source = plain_video.replace("\\", "/")
        concat = tmp_path / "list.txt"
        concat.write_text(
            "ffconcat version 1.0\n"
            f"file '{source}'\ninpoint 17.5\noutpoint 30\n"
            f"file '{source}'\ninpoint 40\noutpoint 50\n"
            f"file '{source}'\ninpoint 55\n"
        )
        src = str(tmp_path / "ep.mp4")
        _ffmpeg("-f", "concat", "-safe", "0", "-i", str(concat),
                "-map", "0", "-dn", "-ignore_unknown", "-c", "copy", src)
        assert ("video", "png", 0) in _streams(src)  # the demoted cover track
        assert has_real_video_stream(src)

        assert normalize_timestamps(src) is True

        assert has_real_video_stream(src)
        assert [(t, n) for t, n, _ in _streams(src)] == [("video", "mpeg4"), ("audio", "aac")]

    def test_keeps_proper_cover_art(self, plain_video, tmp_path):
        cover = str(tmp_path / "cover.png")
        _ffmpeg("-f", "lavfi", "-i", "color=c=red:size=640x360", "-frames:v", "1", cover)
        _embed_cover_with_mutagen(plain_video, cover)
        src = str(tmp_path / "ep.mp4")
        _ffmpeg("-itsoffset", "5", "-i", plain_video, "-map", "0", "-c", "copy", src)

        assert normalize_timestamps(src) is True

        assert _streams(src) == [("video", "mpeg4", 0), ("audio", "aac", 0), ("video", "png", 1)]



@needs_ffmpeg
class TestMisprobedPieces:
    def test_a_piece_ffprobe_cannot_identify_is_never_dropped_silently(self, tmp_path):
        """ffmpeg 6.1 guesses some stream-copied pieces of this pure tone to be VVC video.
        Such a piece used to be dropped as streamless, silently losing 20 s of the episode.
        Now the cut either comes out whole or fails (and the pipeline serves it uncut)."""
        src = str(tmp_path / "ep.mp3")
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=40",
                "-ac", "2", "-c:a", "libmp3lame", "-b:a", "128k", src)
        out = str(tmp_path / "out.mp3")
        try:
            cut_segments(src, [{"start": 12, "end": 20}], output_path=out)
        except RuntimeError:
            assert not os.path.exists(out)
        else:
            assert get_duration(out) == pytest.approx(32, abs=0.3)


def _tone_power(path, start, length, freq):
    """Power of one frequency in a slice of the file (Goertzel); decodes with ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(length), "-i", path,
         "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    xs = [v / 32768 for v in struct.unpack("<%dh" % (len(raw) // 2), raw)]
    n = len(xs)
    k = round(n * freq / 8000)
    coeff = 2 * math.cos(2 * math.pi * k / n)
    s1 = s2 = 0.0
    for x in xs:
        s1, s2 = x + coeff * s1 - s2, s1
    return (s1 * s1 + s2 * s2 - coeff * s1 * s2) / n / n


@needs_ffmpeg
class TestChimeWithRealFfmpeg:
    TWO_ADS_BACK_TO_BACK_AND_ONE_MORE = [
        {"start": 10, "end": 15}, {"start": 15, "end": 18}, {"start": 25, "end": 28},
    ]

    @staticmethod
    def _tone(tmp_path, name, args, rate=44100, channels=2, seconds=40, cover=False):
        path = str(tmp_path / name)
        plain = str(tmp_path / f"plain_{name}") if cover else path
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={rate}:duration={seconds}",
                        "-ac", str(channels), *args, plain], capture_output=True, check=True)
        if cover:
            png = str(tmp_path / "cover.png")
            subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=300x300:d=1", "-frames:v", "1", png],
                           capture_output=True, check=True)
            subprocess.run(["ffmpeg", "-y", "-i", plain, "-i", png, "-map", "0:0", "-map", "1:0", "-c", "copy",
                            "-id3v2_version", "3", path], capture_output=True, check=True)
        return path

    def _cut(self, tmp_path, path, segments, **kwargs):
        out, report = str(tmp_path / ("out_" + os.path.basename(path))), {}
        cut_segments(path, segments, output_path=out, chime=True, report=report, **kwargs)
        return out, report

    @staticmethod
    def _chime_level(out, splice):
        """Power of the chime's two notes in the first half second after a splice."""
        return _tone_power(out, splice + 0.2, 0.5, 880) + _tone_power(out, splice + 0.2, 0.5, 1318.5)

    def test_chime_is_audible_at_each_splice_and_ads_in_a_row_get_one(self, tmp_path):
        path = self._tone(tmp_path, "ep.mp3", ["-c:a", "libmp3lame", "-b:a", "128k"])
        out, report = self._cut(tmp_path, path, self.TWO_ADS_BACK_TO_BACK_AND_ONE_MORE)

        chime = report["chime_seconds"]
        assert report["chime_count"] == 2                        # 10-18 is one cut, 25-28 another
        assert get_duration(out) == pytest.approx(40 - 8 - 3 + 2 * chime, abs=0.3)

        episode_tone = _tone_power(out, 4, 0.5, 440)             # before the first cut: just the episode
        assert episode_tone > 5e-4
        assert self._chime_level(out, 4) < episode_tone / 100    # and no chime there
        # first splice, at 10s: the episode tone gives way to the chime...
        assert _tone_power(out, 10.2, 0.5, 440) < episode_tone / 50
        assert self._chime_level(out, 10) > episode_tone / 10
        # ...and the episode carries on after it
        assert _tone_power(out, 10 + chime + 1, 0.5, 440) > episode_tone / 2
        # second splice: 7s of episode (18s-25s) after the first chime
        second = 10 + chime + (25 - 18)
        assert self._chime_level(out, second) > episode_tone / 10
        assert _tone_power(out, second + 0.2, 0.5, 440) < episode_tone / 50

    def test_chime_at_the_very_start(self, tmp_path):
        path = self._tone(tmp_path, "ep.mp3", ["-c:a", "libmp3lame", "-b:a", "128k"])
        out, report = self._cut(tmp_path, path, [{"start": 0, "end": 6}])
        assert report["chime_count"] == 1
        episode_tone = _tone_power(out, report["chime_seconds"] + 2, 0.5, 440)
        assert self._chime_level(out, 0) > episode_tone / 10
        assert get_duration(out) == pytest.approx(34 + report["chime_seconds"], abs=0.3)

    # (48 kHz stereo at 128k is avoided: ffmpeg 6.1 probes some stream-copied pieces of that
    # pure test tone as VVC video, which has nothing to do with the chime.)
    @pytest.mark.parametrize("rate,channels,bitrate", [(22050, 1, "64k"), (48000, 2, "160k")])
    def test_other_mp3_sample_rates_and_channels(self, tmp_path, rate, channels, bitrate):
        path = self._tone(tmp_path, "ep.mp3", ["-c:a", "libmp3lame", "-b:a", bitrate], rate=rate, channels=channels)
        out, report = self._cut(tmp_path, path, [{"start": 12, "end": 20}])
        info = audio_stream_info(out)
        assert (info["sample_rate"], info["channels"]) == (rate, channels)   # the chime matched the episode
        assert get_duration(out) == pytest.approx(32 + report["chime_seconds"], abs=0.3)

    def test_aac_in_m4a(self, tmp_path):
        path = self._tone(tmp_path, "ep.m4a", ["-c:a", "aac", "-b:a", "96k"])
        out, report = self._cut(tmp_path, path, self.TWO_ADS_BACK_TO_BACK_AND_ONE_MORE)
        assert report["chime_count"] == 2
        assert audio_stream_info(out)["codec"] == "aac"
        assert get_duration(out) == pytest.approx(29 + 2 * report["chime_seconds"], abs=0.4)

    def test_mp3_with_cover_art_still_cuts_and_chimes(self, tmp_path):
        path = self._tone(tmp_path, "cover.mp3", ["-c:a", "libmp3lame", "-b:a", "128k"], cover=True)
        out, report = self._cut(tmp_path, path, [{"start": 10, "end": 18}])
        assert report["chime_count"] == 1
        pictures = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_name",
                                   "-of", "csv=p=0", out], capture_output=True, text=True).stdout.split()
        assert pictures == []                                    # embedded art is left out when chiming

    def test_wav_is_cut_without_a_chime(self, tmp_path):
        path = self._tone(tmp_path, "ep.wav", ["-c:a", "pcm_s16le"], rate=16000, channels=1)
        out, report = self._cut(tmp_path, path, [{"start": 10, "end": 18}])
        assert report == {}
        assert get_duration(out) == pytest.approx(32, abs=0.2)

    def test_make_chime_matches_the_requested_format(self, tmp_path):
        path = str(tmp_path / "chime.mp3")
        length = make_chime(path, {"codec": "mp3", "sample_rate": 32000, "channels": 1}, volume=0.5)
        assert 1.6 <= length <= 1.9
        info = audio_stream_info(path)
        assert (info["codec"], info["sample_rate"], info["channels"]) == ("mp3", 32000, 1)

    def test_chime_volume_is_clamped_so_it_cannot_clip(self, tmp_path):
        quiet, loud = str(tmp_path / "q.mp3"), str(tmp_path / "l.mp3")
        info = {"codec": "mp3", "sample_rate": 44100, "channels": 1}
        assert make_chime(quiet, info, volume=-3) is not None
        assert make_chime(loud, info, volume=50) is not None      # no error; 50 is treated as 0.9
        assert _tone_power(loud, 0.4, 0.5, 880) > _tone_power(quiet, 0.4, 0.5, 880)


@needs_ffmpeg
class TestMp3WithMisleadingLength:
    """A podcast stitched from pieces at different bitrates (a dynamically inserted ad in front
    of the show) has no header that gives its true length; ffprobe guesses from the first frames."""

    @staticmethod
    def _stitched(tmp_path) -> str:
        preroll, body, out = (str(tmp_path / n) for n in ("preroll.mp3", "body.mp3", "ep.mp3"))
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=300:r=44100:d=15",
            "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k", preroll,
        ], check=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=500:r=44100:d=200",
            "-ac", "2", "-c:a", "libmp3lame", "-b:a", "64k", "-write_xing", "0", "-id3v2_version", "0", body,
        ], check=True)
        with open(out, "wb") as f:
            for part in (preroll, body):
                with open(part, "rb") as p:
                    f.write(p.read())
        return out

    def test_get_duration_measures_the_whole_file(self, tmp_path):
        assert get_duration(self._stitched(tmp_path)) == pytest.approx(215, abs=0.5)

    def test_cut_keeps_everything_after_the_estimated_end(self, tmp_path):
        path = self._stitched(tmp_path)
        cut_segments(path, [{"start": 20, "end": 50}])
        # ffprobe alone put the end near 80 s; the cut used to stop there
        assert get_duration(path) == pytest.approx(185, abs=0.5)
