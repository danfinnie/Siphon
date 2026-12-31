"""ffmpeg-based segment cutting for ad removal."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile

logger = logging.getLogger(__name__)


def extract_audio(video_path: str, output_path: str) -> None:
    """Extract audio track from a video file for Whisper transcription."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # WAV format for Whisper
        "-ar", "16000",           # 16kHz sample rate (Whisper's native rate)
        "-ac", "1",               # mono
        output_path,
    ]
    logger.info("Extracting audio from %s to %s", video_path, output_path)
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr[:300]}")


# Containers whose header holds no reliable length.  For these ffprobe's
# format=duration is a guess from the bitrate of the first frames (or from a
# Xing header that only describes the first stitched-in piece), so a podcast
# with a 192 kbps pre-roll ad in front of a 64 kbps show was reported as 82 s
# long when it ran 215 s.  The length is measured by reading the packets.
_ESTIMATED_DURATION_FORMATS = {"mp3", "aac"}


def _scanned_duration(file_path: str) -> float | None:
    """Length of the first audio stream, from reading every packet (stream copy, no decoding)."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-v", "error",
        "-i", file_path, "-map", "0:a:0", "-c", "copy", "-f", "null",
        "-progress", "pipe:1", "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not isinstance(result.stdout, str):
        return None
    found = re.findall(r"^out_time_us=(\d+)\s*$", result.stdout, re.MULTILINE)
    seconds = int(found[-1]) / 1_000_000 if found else 0.0
    return seconds if seconds > 0 else None


def get_duration(file_path: str) -> float:
    """Get the duration of a media file in seconds.

    MP3 and ADTS AAC files are measured by reading their packets, because
    ffprobe only estimates their length (see ``_ESTIMATED_DURATION_FORMATS``).
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr[:300]}")
    duration = float(result.stdout.strip())
    if _container_format(file_path) in _ESTIMATED_DURATION_FORMATS:
        scanned = _scanned_duration(file_path)
        if scanned is not None:
            if abs(scanned - duration) > 1.0:
                logger.info("%s is %.1fs long, not the %.1fs its header suggests", file_path, scanned, duration)
            return scanned
    return duration


def validate_file(file_path: str) -> bool:
    """Validate a media file using ffprobe. Returns True if the file is valid."""
    if not os.path.exists(file_path):
        return False
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        logger.warning("File validation failed for %s: %s", file_path, result.stderr[:200])
        return False
    try:
        dur = float(result.stdout.strip())
        if dur <= 0:
            logger.warning("File validation failed for %s: duration is %s", file_path, dur)
            return False
    except (ValueError, TypeError):
        logger.warning("File validation failed for %s: could not parse duration", file_path)
        return False
    return True


_THUMBNAIL_CODECS = {"png", "mjpeg", "bmp", "gif", "tiff", "webp"}

# Input options for ffmpeg runs that stream-copy whole files.  A cover image
# demoted to a regular track by a stream-copy cut puts several ~1 MB PNG
# frames at the head of the file; with ffmpeg's default 5 MB probe budget the
# real streams were never examined (output failed with "dimensions not set",
# or ffmpeg picked the cover over the video).
_PROBE_ARGS = ["-probesize", "100M", "-analyzeduration", "100M"]


def has_real_video_stream(file_path: str) -> bool:
    """Return True if the file has a real (non-thumbnail) video stream.

    Detects the audio-only-with-embedded-thumbnail shape that yt-dlp's
    `/best` fallback can produce: an mp4 container with opus audio and
    a PNG cover image masquerading as a video stream (codec=png,
    nb_frames typically 1-10).
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v",
        "-show_entries", "stream=codec_name,nb_frames",
        "-of", "csv=p=0",
        file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        return False
    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.split(",")
        codec = parts[0].strip().lower()
        if codec in _THUMBNAIL_CODECS:
            continue
        try:
            nb_frames = int(parts[1]) if len(parts) > 1 and parts[1].strip() not in ("", "N/A") else -1
        except ValueError:
            nb_frames = -1
        # Real video: known video codec + either unknown frame count (streaming) or > 10 frames
        if nb_frames == -1 or nb_frames > 10:
            return True
    return False


def normalize_timestamps(file_path: str) -> bool:
    """Normalize a media file's timestamps to start at zero.

    Fixes audio/video desync caused by SponsorBlock stream-copy cuts
    leaving non-zero start times. Stream copy — no re-encoding.
    Returns True if normalization was applied, False if not needed.
    """
    # Check if start times are non-zero
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=start_time",
        "-of", "csv=p=0",
        file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        return False

    needs_fix = False
    for line in result.stdout.strip().split("\n"):
        try:
            start = float(line.strip())
            if start > 0.5:  # More than 500ms offset
                needs_fix = True
                break
        except (ValueError, TypeError):
            continue

    if not needs_fix:
        return False

    logger.info("Normalizing timestamps for %s (non-zero start detected)", file_path)

    # Streams are mapped explicitly: audio, real video and proper cover art.
    # Left to choose, ffmpeg keeps one video stream by its own ranking, and a
    # cover image that had lost its attached-pic flag in a stream-copy cut
    # (several ~1 MB PNG frames at the head of the file, using up ffmpeg's
    # probe budget) outranked the real video -- the result was an mp4 holding
    # only the thumbnail and the audio.  Such a demoted cover track is dropped
    # here; it is garbage, and copying it fails ("dimensions not set").
    streams = _probe_streams(file_path)
    maps = [
        arg for s in streams
        if s.get("codec_type") == "audio" or _is_real_video(s) or _is_cover_art(s)
        for arg in ("-map", f"0:{s['index']}")
    ]

    ext = os.path.splitext(file_path)[1]
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_output = os.path.join(tmpdir, f"normalized{ext}")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            *_PROBE_ARGS, "-i", file_path,
            *maps,
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            temp_output,
        ]
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        if result.returncode != 0:
            logger.warning("Timestamp normalization failed: %s", result.stderr[-300:])
            return False

        if not validate_file(temp_output):
            logger.warning("Normalized file failed validation, keeping original")
            return False

        if has_real_video_stream(file_path) and not has_real_video_stream(temp_output):
            logger.warning("Normalized file lost its video stream, keeping original: %s", file_path)
            return False

        import shutil
        shutil.move(temp_output, file_path)
        logger.info("Timestamps normalized for %s", file_path)
        return True


# Keep-ranges shorter than this are removed together with the cuts around
# them.  Claude's ad segments often abut with ~20 ms gaps (Whisper segment
# boundaries), and stream copy cannot produce a usable piece that short (an
# MP3 piece came out empty and broke the concat).  Longer pieces that still
# contain no video keyframe come out audio-only; cut_segments drops those
# after checking each piece's streams.
MIN_KEEP_SECONDS = 1.0


def _probe_streams(file_path: str, fmt: str | None = None) -> list[dict]:
    cmd = [
        "ffprobe", "-v", "error",
        *(["-f", fmt] if fmt else []),
        "-show_entries", "stream=index,codec_type,codec_name:stream_disposition=attached_pic",
        "-of", "json",
        file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {file_path}: {result.stderr[-300:]}")
    return json.loads(result.stdout or "{}").get("streams", [])


def _is_real_video(stream: dict) -> bool:
    return (
        stream.get("codec_type") == "video"
        and (stream.get("codec_name") or "").lower() not in _THUMBNAIL_CODECS
        and not (stream.get("disposition") or {}).get("attached_pic")
    )


def _is_cover_art(stream: dict) -> bool:
    return stream.get("codec_type") == "video" and bool((stream.get("disposition") or {}).get("attached_pic"))


def _content_streams(file_path: str, fmt: str | None = None) -> list[dict]:
    """Audio streams and real video streams -- no cover art, data or text tracks."""
    return [s for s in _probe_streams(file_path, fmt) if s.get("codec_type") == "audio" or _is_real_video(s)]


def _container_format(file_path: str) -> str | None:
    """The demuxer ffprobe picked for ``file_path`` (e.g. ``mp3``, ``mov``), or None."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=format_name", "-of", "csv=p=0", file_path]
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = result.stdout if result.returncode == 0 and isinstance(result.stdout, str) else ""
    name = out.strip().split(",")[0]
    return name if re.fullmatch(r"\w+", name) else None


def _stream_signature(streams: list[dict]) -> list[str]:
    return sorted(s.get("codec_type", "") for s in streams)


def _keep_ranges(
    segments: list[dict],
    total_duration: float,
    merge_gap: float = 0.0,
) -> tuple[int, list[tuple[float, float]]]:
    """Invert cut segments into keep-ranges.

    A stretch of content between two cuts (or between a cut and the start or
    end of the file) is cut too when it is shorter than MIN_KEEP_SECONDS
    (stream copy can't produce it) or no longer than ``merge_gap`` seconds
    (a sliver of audio between back-to-back ads).  ``merge_gap`` of 0 leaves
    only the MIN_KEEP_SECONDS floor.

    Returns ``(number_of_merged_cuts, keep_ranges)``.
    """
    merge_gap = max(0.0, float(merge_gap or 0.0))

    def too_short(length: float) -> bool:
        return length < MIN_KEEP_SECONDS or length <= merge_gap

    merged: list[list[float]] = []
    for seg in sorted(segments, key=lambda s: s["start"]):
        start, end = float(seg["start"]), float(seg["end"])
        if merged and too_short(start - merged[-1][1]):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    keep: list[tuple[float, float]] = []
    prev_end = 0.0
    for start, end in merged:
        if not too_short(start - prev_end):
            keep.append((prev_end, start))
        prev_end = max(prev_end, end)
    if not too_short(total_duration - prev_end):
        keep.append((prev_end, total_duration))
    return len(merged), keep


MAX_SNAP_SECONDS = 1.5          # further than this, the pause found belongs to the show


def _find_pauses(file_path: str, start: float, end: float) -> list[tuple[float, float]]:
    """Pauses of at least 0.15 s between ``start`` and ``end``, in seconds from the file's start."""
    start = max(0.0, start)
    cmd = [
        "ffmpeg", "-v", "info", "-nostats", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
        "-i", file_path, "-vn", "-af", "silencedetect=noise=-40dB:duration=0.15", "-f", "null", "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Looking for a pause near %.1fs failed: %s", start, exc)
        return []
    pauses = []
    opened = None
    for kind, value in re.findall(r"silence_(start|end): (-?[\d.]+)", result.stderr or ""):
        if kind == "start":
            opened = max(0.0, float(value))
        elif opened is not None:
            pauses.append((start + opened, start + float(value)))
            opened = None
    if opened is not None:
        pauses.append((start + opened, end))
    return pauses


def snap_to_pauses(file_path: str, segments: list[dict], total_duration: float, window: float) -> list[dict]:
    """Move cut points into a pause next to them, if there is one.

    A cut's end only moves forward, up to ``window`` seconds: ends come out early, and moving to
    the *nearest* pause could go back into the ad. A cut's start only moves back, by at most half
    a second, because further back is the show itself. With no pause in reach a point stays put.
    """
    window = min(max(0.0, window), MAX_SNAP_SECONDS)
    back = min(window, 0.5)
    snapped = []
    for seg in segments:
        start, end = float(seg["start"]), float(seg["end"])
        if start > back:
            before = [p for p in _find_pauses(file_path, start - back, start + 0.2) if p[0] < start]
            if before and before[-1][1] < start:
                start = (before[-1][0] + before[-1][1]) / 2
        if end + window < total_duration:
            after = [p for p in _find_pauses(file_path, end - 0.2, end + window) if p[1] > end]
            if after and after[0][0] > end:
                end = (after[0][0] + after[0][1]) / 2
        snapped.append({**seg, "start": start, "end": end})
    return snapped


# Chime marking where an ad was cut: two soft bell notes (A5 then E6) with a short lead-in.
CHIME_SECONDS = 1.7
_CHIME_ENCODERS = {"mp3": ("libmp3lame", "128k"), "aac": ("aac", "96k")}


def _chime_expression(volume: float) -> str:
    """ffmpeg aevalsrc expression for the chime: decaying bell notes with a 3 ms attack."""
    def note(freq: float, start: float) -> str:
        u = f"(t-{start})"
        partials = f"(sin(2*PI*{freq}*{u})+0.35*sin(4*PI*{freq}*{u})+0.12*sin(6*PI*{freq}*{u}))"
        return f"if(gte(t\\,{start})\\,min(1\\,{u}*300)*exp(-4.5*{u})*{partials}\\,0)"
    return f"{volume}*0.45*({note(880, 0.15)}+{note(1318.51, 0.40)})"


def audio_stream_info(file_path: str) -> dict | None:
    """Codec, sample rate and channels of the first audio stream, and whether there is real video."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type,codec_name,sample_rate,channels",
        "-of", "json", file_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
        streams = json.loads(result.stdout or "{}").get("streams", [])
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    audio = next((st for st in streams if st.get("codec_type") == "audio"), None)
    if audio is None:
        return None
    return {
        "codec": audio.get("codec_name"),
        "sample_rate": int(audio.get("sample_rate") or 0),
        "channels": int(audio.get("channels") or 0),
        "has_video": has_real_video_stream(file_path),
    }


def make_chime(output_path: str, info: dict, volume: float = 0.5) -> float | None:
    """Write the chime to ``output_path`` in the episode's codec, sample rate and channel count.

    Matching the episode means it can be joined to the cut audio without re-encoding anything.
    Returns the chime's length in seconds, or None if it could not be made.
    """
    encoder, bitrate = _CHIME_ENCODERS[info["codec"]]
    volume = min(max(float(volume), 0.05), 0.9)   # 0.9 keeps the two overlapping notes from clipping
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"aevalsrc={_chime_expression(volume)}:s={info['sample_rate']}:d={CHIME_SECONDS}",
        "-ac", str(info["channels"]), "-ar", str(info["sample_rate"]),
        "-c:a", encoder, "-b:a", bitrate,
        output_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        if result.returncode != 0:
            logger.warning("Could not make the chime: %s", result.stderr[-300:])
            return None
        return get_duration(output_path)
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
        logger.warning("Could not make the chime: %s", exc)
        return None


def _removed_ranges(kept: list[tuple[float, float]], total_duration: float) -> list[dict]:
    """The parts of ``[0, total_duration]`` not covered by ``kept`` (sorted, non-overlapping)."""
    removed = []
    prev_end = 0.0
    for start, end in kept:
        if start - prev_end > 0.01:
            removed.append({"start": prev_end, "end": start})
        prev_end = end
    if total_duration - prev_end > 0.01:
        removed.append({"start": prev_end, "end": total_duration})
    return removed


def cut_segments(
    input_path: str,
    segments: list[dict],
    output_path: str | None = None,
    merge_gap: float = 0.0,
    applied: list | None = None,
    chime: bool = False,
    chime_volume: float = 0.5,
    report: dict | None = None,
    snap_window: float = 0.0,
) -> str:
    """Remove ad segments from a media file using ffmpeg concat demuxer.

    Segments are the parts to REMOVE. This function inverts them to get
    keep-ranges, then concatenates those ranges (stream copy).  Only audio
    and real video streams are carried over: an embedded cover image would
    otherwise be copied into every piece and come out as a multi-frame video
    track.

    Writes to a temp file first and validates it (playable, expected
    duration, video still present) before replacing the original.  If
    validation fails, the original file is preserved.

    Content left between cuts that is ``merge_gap`` seconds or shorter is cut
    along with them (see ``_keep_ranges``), so back-to-back ads don't leave a
    sliver of audio behind.

    If ``applied`` is a list, it is filled with the ranges that were actually removed
    (``{"start", "end"}`` in seconds on the original timeline): the cuts after merging,
    plus any scraps and keyframe-less pieces that were dropped with them.

    With ``chime`` a short chime is inserted at every cut (including one at the very start or end
    of the episode) so a listener can hear where an ad was removed. Ads that were merged into one
    cut get one chime. It is only added to audio-only mp3 and aac files with a single audio
    stream; for anything else the cut is made without it. If ``report`` is a dict it receives
    ``chime_seconds`` and ``chime_count`` when chimes were inserted.

    With ``snap_window`` above 0 the cut points are first moved into a nearby pause
    (see ``snap_to_pauses``).

    If output_path is None, overwrites the input file.
    Returns the final output path.
    """
    if not segments:
        logger.info("No segments to cut, skipping")
        return input_path

    total_duration = get_duration(input_path)
    if snap_window > 0:
        segments = snap_to_pauses(input_path, segments, total_duration, snap_window)
    n_cuts, keep_ranges = _keep_ranges(segments, total_duration, merge_gap)

    if not keep_ranges:
        logger.warning("All content would be cut — skipping")
        return input_path

    logger.info(
        "Cutting %d segments from %s, keeping %d ranges",
        n_cuts, input_path, len(keep_ranges),
    )

    ext = os.path.splitext(input_path)[1]
    content = _content_streams(input_path)
    # Probe the pieces as the same container as the source. A stream-copied piece has no
    # header for ffprobe to go on, and ffmpeg 6.1 has guessed an mp3 piece to be VVC video,
    # which got the piece dropped as streamless.
    source_format = _container_format(input_path)
    if not content:
        raise RuntimeError(f"No audio or video streams found in {input_path}")
    expected_signature = _stream_signature(content)

    chime_info = None
    if chime:
        info = audio_stream_info(input_path)
        if (info and not info["has_video"] and len(content) == 1
                and info["codec"] in _CHIME_ENCODERS and info["sample_rate"] > 0):
            chime_info = info
        else:
            logger.info("Not adding a chime to %s: only audio-only mp3 and aac files are supported", input_path)
    maps = [arg for s in content for arg in ("-map", f"0:{s['index']}")]

    # Use temp dir for intermediate files
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create individual segment files
        segment_files = []
        kept_ranges: list[tuple[float, float]] = []
        kept_duration = 0.0
        for i, (start, end) in enumerate(keep_ranges):
            seg_path = os.path.join(tmpdir, f"seg_{i:04d}{ext}")
            # The last piece runs to the end of the file rather than to total_duration,
            # so nothing past the measured length can be lost.
            is_tail = i == len(keep_ranges) - 1 and end >= total_duration
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                *_PROBE_ARGS, "-i", input_path,
                "-ss", str(start),
                *([] if is_tail else ["-to", str(end)]),
                *maps,
                # Chapter markers describe the uncut timeline; they would also
                # be written into each piece as an extra text track.
                "-map_chapters", "-1",
                "-c", "copy",
                seg_path,
            ]
            result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
            if result.returncode != 0:
                logger.error("ffmpeg segment extraction failed: %s", result.stderr[-300:])
                raise RuntimeError(f"ffmpeg segment extraction failed for range {start}-{end}")
            # Every piece must carry the same streams or the concat demuxer
            # mismatches them; a piece with no video keyframe has no video.
            seg_signature = _stream_signature(_content_streams(seg_path, source_format))
            if seg_signature != expected_signature:
                logger.warning(
                    "Dropping %.1fs piece %.1f-%.1f of %s: streams %s, expected %s",
                    end - start, start, end, input_path, seg_signature, expected_signature,
                )
                continue
            segment_files.append(seg_path)
            kept_ranges.append((start, end))
            kept_duration += end - start

        if not segment_files:
            raise RuntimeError(f"No usable pieces left after cutting {input_path}")

        chime_path = None
        chime_length = 0.0
        if chime_info is not None:
            chime_path = os.path.join(tmpdir, f"chime{ext}")
            made = make_chime(chime_path, chime_info, chime_volume)
            if made is None:
                chime_path = None   # carry on without it rather than fail the cut
            else:
                chime_length = made

        # Concat list: the kept pieces in order, with a chime wherever something was removed
        # (one per removed range, so ads cut together get one chime)
        def _concat_line(path: str) -> str:
            # ffmpeg concat requires forward slashes and escaped single quotes
            escaped = path.replace("\\", "/").replace("'", "'\\''")
            return f"file '{escaped}'\n"

        list_path = os.path.join(tmpdir, "concat.txt")
        chimes_added = 0
        prev_end = 0.0
        with open(list_path, "w", encoding="utf-8") as f:
            for seg_path, (start, end) in zip(segment_files, kept_ranges):
                if chime_path is not None and start - prev_end > 0.01:
                    f.write(_concat_line(chime_path))
                    chimes_added += 1
                f.write(_concat_line(seg_path))
                prev_end = end
            if chime_path is not None and total_duration - prev_end > 0.01:
                f.write(_concat_line(chime_path))
                chimes_added += 1
        kept_duration += chimes_added * chime_length

        # Concat to temp file (not directly to output)
        temp_output = os.path.join(tmpdir, f"output{ext}")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_path,
            "-map", "0",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            temp_output,
        ]
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        if result.returncode != 0:
            logger.error("ffmpeg concat failed: %s", result.stderr[-300:])
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr[-300:]}")

        # Validate the output before replacing the original
        if not validate_file(temp_output):
            raise RuntimeError(f"Cut output failed validation for {input_path}")
        out_duration = get_duration(temp_output)
        if abs(out_duration - kept_duration) > max(5.0, 0.02 * kept_duration):
            raise RuntimeError(
                f"Cut output is {out_duration:.1f}s, expected {kept_duration:.1f}s for {input_path}"
            )
        if "video" in expected_signature and not has_real_video_stream(temp_output):
            raise RuntimeError(f"Cut output lost its video stream for {input_path}")

        # Move validated output to final destination
        import shutil
        final = output_path or input_path
        shutil.move(temp_output, final)
        if applied is not None:
            applied[:] = _removed_ranges(kept_ranges, total_duration)
        if report is not None and chimes_added:
            report["chime_seconds"] = chime_length
            report["chime_count"] = chimes_added
        return final
