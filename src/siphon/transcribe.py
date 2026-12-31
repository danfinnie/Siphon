"""Whisper transcription utility using faster-whisper."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Singleton model management — avoids reloading on every transcription
# ------------------------------------------------------------------ #

_model = None
_model_lock = threading.Lock()
_model_config: tuple = (None, None, None, None)  # (model_size, device, compute_type, num_workers)


def _ensure_cuda_dlls():
    """Add pip-installed NVIDIA DLL paths to os.environ['PATH'] on Windows."""
    import sys
    if sys.platform != "win32":
        return
    try:
        import importlib.util
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    bin_dir = os.path.join(loc, "bin")
                    if os.path.isdir(bin_dir) and bin_dir not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                        logger.info("Added CUDA DLL path: %s", bin_dir)
    except Exception as e:
        logger.warning("Could not add CUDA DLL paths: %s", e)


def _get_model(model_size: str, device: str, num_workers: int = 1):
    """Return a shared WhisperModel instance, loading only when config changes."""
    global _model, _model_config
    compute_type = "float16" if device == "cuda" else "int8"
    # CUDA doesn't support multiple workers — force to 1
    if device == "cuda" and num_workers > 1:
        logger.warning("CUDA does not support num_workers > 1, forcing to 1")
        num_workers = 1
    config = (model_size, device, compute_type, num_workers)
    with _model_lock:
        if _model is None or _model_config != config:
            if device == "cuda":
                _ensure_cuda_dlls()

            from faster_whisper import WhisperModel

            logger.info(
                "Loading Whisper model %s on %s (num_workers=%d)",
                model_size, device, num_workers,
            )
            _model = WhisperModel(
                model_size, device=device, compute_type=compute_type,
                cpu_threads=4, num_workers=num_workers,
            )
            _model_config = config
        return _model


# ------------------------------------------------------------------ #
# Reading long episodes in pieces
# ------------------------------------------------------------------ #

SAMPLE_RATE = 16000        # what Whisper works in
_SPLIT_SEARCH_SECONDS = 30  # look this far either side of the target for a quiet place to split
_FRAME = SAMPLE_RATE // 50  # 20 ms loudness frames
_QUIET_FRAMES = 15          # judge quietness over 0.3 s, so a gap between syllables does not win


def _quietest_split(samples, target: int) -> int:
    """Index near ``target`` in the middle of the quietest 0.3 s, so no word is split."""
    import numpy as np

    reach = min(_SPLIT_SEARCH_SECONDS * SAMPLE_RATE, target // 4)
    low = target - reach
    window = samples[low:target + reach]
    frames = len(window) // _FRAME
    if frames <= _QUIET_FRAMES:
        return target
    energy = (window[:frames * _FRAME].astype(np.float32).reshape(frames, _FRAME) ** 2).mean(axis=1)
    smoothed = np.convolve(energy, np.ones(_QUIET_FRAMES) / _QUIET_FRAMES, mode="valid")
    return low + int(smoothed.argmin()) * _FRAME + (_QUIET_FRAMES * _FRAME) // 2


def _audio_pieces(audio_path: str, piece_seconds: float) -> Iterator[tuple[float, Any]]:
    """Yield ``(start_seconds, samples)`` for consecutive pieces of about ``piece_seconds``.

    One ffmpeg process decodes the file from start to end and is read as needed, so memory stays
    flat however long the file is. Positions are counted in decoded samples; seeking to each piece
    instead would drift on variable-bitrate MP3s. The last piece can be up to 1.5 times as long,
    which avoids a tiny leftover.
    """
    import numpy as np

    target = int(piece_seconds * SAMPLE_RATE)
    limit = target * 3 // 2
    cmd = [
        "ffmpeg", "-v", "error", "-i", audio_path,
        "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
    ]
    # stderr goes to a file: an unread pipe could fill up and block ffmpeg
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        try:
            position = 0
            pending = np.empty(0, dtype=np.int16)
            while True:
                data = proc.stdout.read((limit - len(pending)) * 2)
                data = data[:len(data) - len(data) % 2]
                pending = np.concatenate([pending, np.frombuffer(data, dtype="<i2")])
                at_end = len(pending) < limit
                if at_end and proc.wait() != 0:
                    errors.seek(0)
                    message = errors.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ffmpeg could not decode {audio_path}: {message[-300:]}")
                split = len(pending) if at_end else _quietest_split(pending, target)
                if split:
                    yield position / SAMPLE_RATE, pending[:split].astype(np.float32) / 32768.0
                if at_end:
                    return
                position += split
                pending = pending[split:].copy()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


# ------------------------------------------------------------------ #
# Second try at stretches Whisper skipped
# ------------------------------------------------------------------ #

GAP_RETRY_SECONDS = 15.0        # a hole this long between two lines is worth a second try
_GAP_MARGIN = 0.2               # don't re-hear the words on either side
_SOUND_LEVEL = 0.005            # RMS (about -46 dB); quieter than this is silence


def _speech_end(seg) -> float:
    """Where a line's speech stops (its last word when known; a line's own end can run long)."""
    words = getattr(seg, "words", None)
    return words[-1].end if words else seg.end


def _fill_gaps(model, audio, found: list, language: str | None, word_timestamps: bool) -> list[tuple[float, Any]]:
    """Return ``(offset, segment)`` pairs for a piece, with skipped speech filled in.

    Whisper sometimes jumps over half a minute of clear speech, and an ad in there would never be
    seen. Each long hole that isn't silent is transcribed again on its own, with the voice filter
    on so that music is not turned into made-up words.
    """
    import numpy as np

    result = [(0.0, seg) for seg in found]
    edges = [0.0]
    for seg in found:
        edges += [seg.start, _speech_end(seg)]
    edges.append(len(audio) / SAMPLE_RATE)
    for gap_start, gap_end in zip(edges[::2], edges[1::2]):
        if gap_end - gap_start < GAP_RETRY_SECONDS:
            continue
        start = gap_start + _GAP_MARGIN
        clip = audio[int(start * SAMPLE_RATE):int((gap_end - _GAP_MARGIN) * SAMPLE_RATE)]
        if float(np.sqrt(np.mean(np.square(clip)))) < _SOUND_LEVEL:
            continue
        extra, _ = model.transcribe(
            clip, beam_size=5, word_timestamps=word_timestamps, language=language,
            vad_filter=True, condition_on_previous_text=False,
        )
        kept = [(start, seg) for seg in extra if seg.no_speech_prob < 0.6 and seg.avg_logprob > -1.0]
        if kept:
            logger.info("Recovered %d lines Whisper had skipped (%.0f s hole)", len(kept), gap_end - gap_start)
        result += kept
    return sorted(result, key=lambda item: item[0] + item[1].start)


def _whole_file(audio_path: str):
    """The whole file as one array, read with ffmpeg.

    faster-whisper's own reader stops without an error at the first damaged frame, which is common
    where an ad was spliced into an mp3: a two-hour episode came out as its first 30 minutes.
    """
    import numpy as np

    return np.concatenate([samples for _, samples in _audio_pieces(audio_path, 3600)] or [np.empty(0, np.float32)])


def transcribe(
    audio_path: str,
    model_size: str = "base",
    device: str = "cpu",
    word_timestamps: bool = True,
    num_workers: int = 1,
    chunk_minutes: float = 20,
) -> dict[str, Any]:
    """Transcribe an audio file using faster-whisper.

    The audio is transcribed in pieces of about ``chunk_minutes``, split at a quiet moment, and the
    timestamps are put back on the full file's timeline. faster-whisper prepares whatever it is
    given in one go (about 1.2 GB per hour of audio for one array alone), so handing it a whole
    three-hour episode can run out of memory. ``chunk_minutes=0`` hands over the whole file.

    Returns a dict with:
        {
            "segments": [
                {"start": 0.0, "end": 5.2, "text": "Hello world..."}
            ],
            "words": [
                {"word": "Hello", "start": 0.0, "end": 0.3},
                {"word": "world", "start": 0.4, "end": 0.7},
            ],
            "text": "Full transcript text...",
            "language": "en",
            "duration": 300.0,
        }
    """
    model = _get_model(model_size, device, num_workers)

    logger.info("Transcribing %s (word_timestamps=%s)", audio_path, word_timestamps)

    segments = []
    words = []
    full_text_parts = []
    duration = 0.0
    language = None

    pieces = _audio_pieces(audio_path, chunk_minutes * 60) if chunk_minutes > 0 else [(0.0, _whole_file(audio_path))]
    for offset, audio in pieces:
        if not len(audio):
            continue
        # Later pieces reuse the first one's language, as Whisper does within a single file
        segments_iter, info = model.transcribe(
            audio, beam_size=5, word_timestamps=word_timestamps, language=language,
        )
        language = info.language
        piece_end = offset + info.duration
        duration = piece_end
        if offset:
            logger.info("Transcribing %s: continuing from %.0f min", audio_path, offset / 60)

        def on_timeline(seconds: float) -> float:
            # Whisper pads the last window, so a time can land just past the end of the piece
            return round(min(offset + seconds, piece_end), 2)

        for shift, seg in _fill_gaps(model, audio, list(segments_iter), language, word_timestamps):
            segments.append({
                "start": on_timeline(shift + seg.start),
                "end": on_timeline(shift + seg.end),
                "text": seg.text.strip(),
            })
            full_text_parts.append(seg.text.strip())

            # Extract word-level timestamps when available
            if word_timestamps and hasattr(seg, "words") and seg.words:
                for w in seg.words:
                    words.append({
                        "word": w.word,
                        "start": on_timeline(shift + w.start),
                        "end": on_timeline(shift + w.end),
                    })

    if language is None:
        raise RuntimeError(f"No audio could be decoded from {audio_path}")

    full_text = " ".join(full_text_parts)
    logger.info(
        "Transcribed %s: %d segments, %d words, %.1f seconds, language=%s",
        audio_path, len(segments), len(words), duration, language,
    )

    return {
        "segments": segments,
        "words": words,
        "text": full_text,
        "language": language,
        "duration": duration,
    }
