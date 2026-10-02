"""Tests for siphon.cutter — ffmpeg-based segment cutting."""

from __future__ import annotations

import os
import subprocess
from unittest.mock import patch, MagicMock

import pytest

from siphon.cutter import (
    MIN_KEEP_SECONDS,
    _keep_ranges,
    cut_segments,
    extract_audio,
    get_duration,
    has_real_video_stream,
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
