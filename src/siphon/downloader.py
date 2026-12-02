"""Wraps yt-dlp as a Python module.

All yt-dlp interaction in Siphon goes through this module.
"""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Sequence

import yt_dlp
from yt_dlp.postprocessor.common import PostProcessor

from siphon.config import CookiesConfig, ResolvedFeed

logger = logging.getLogger(__name__)

# Player clients for cookie-authenticated YouTube downloads are left to
# yt-dlp unless ``youtube.player_clients`` is configured.  yt-dlp's defaults
# follow YouTube's changes release by release, while a pin goes stale
# silently: ``web_embedded`` (pinned 2026-08 when ``web_creator`` 403'd) was
# moved to SABR-only streaming around 2026-11-19 and served nothing but the
# 360p progressive format 18 for days.  A client that YouTube breaks now
# fails loudly instead -- see :data:`_MIN_MUXED_FALLBACK_HEIGHT` -- and
# :func:`download_video` retries such failures anonymously.

# A muxed (progressive) format at or below this height is never accepted as
# the ``/best`` fallback of a video download.  When YouTube forces SABR
# streaming on a player client, the DASH formats vanish and the only thing
# left is the 360p progressive format 18; letting the fallback pick it turns
# a broken client into a silent quality collapse instead of a failure that
# the anonymous retry can recover from.  Every normal video still has DASH
# video-only formats (matched by ``bestvideo``) at any resolution.
_MIN_MUXED_FALLBACK_HEIGHT = 360

# Files yt-dlp leaves next to the final download that must never be mistaken
# for it: partial/resume data and thumbnails (intermediate merge/keyframe files
# are matched by name below).
_NON_MEDIA_SUFFIXES = (".part", ".ytdl", ".webp", ".jpg", ".jpeg", ".png")


class _YtDlpLogger:
    """Route yt-dlp's warnings into Siphon's log.

    yt-dlp's warnings are often the only early sign of a YouTube-side change
    ("formats have been skipped ... SABR-only streaming", "Some SponsorBlock
    segments are from a video of different duration").  Errors are left to
    the exception the caller logs; progress chatter is dropped.
    """

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        logger.warning("yt-dlp: %s", msg.removeprefix("WARNING: "))

    def error(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)


class _SponsorBlockReport(PostProcessor):
    """Record which SponsorBlock segments yt-dlp actually cut.

    Runs after ModifyChapters.  yt-dlp can end up with fewer segments than
    the SponsorBlock API lists for the same video (it drops segments whose
    recorded video duration differs from the download's, and queries a
    different endpoint), so the counts shown to the user come from here
    rather than from a separate API query.
    """

    def __init__(self, categories: Sequence[str]) -> None:
        super().__init__()
        self._categories = set(categories)
        self.segments = 0
        self.seconds = 0.0

    def run(self, info: dict) -> tuple[list, dict]:
        ranges = sorted(
            (float(c["start_time"]), float(c["end_time"]))
            for c in info.get("sponsorblock_chapters") or []
            if c.get("category") in self._categories
        )
        self.segments = len(ranges)
        total, cur_start, cur_end = 0.0, None, None
        for start, end in ranges:
            if cur_end is None or start > cur_end:
                if cur_end is not None:
                    total += cur_end - cur_start
                cur_start, cur_end = start, end
            else:
                cur_end = max(cur_end, end)
        if cur_end is not None:
            total += cur_end - cur_start
        self.seconds = round(total, 1)
        return [], info


def _video_format(quality: int | str) -> str:
    if quality == "max":
        return f"bestvideo+bestaudio/best[vcodec!=none][height>{_MIN_MUXED_FALLBACK_HEIGHT}]"
    floor = f"[height>{_MIN_MUXED_FALLBACK_HEIGHT}]" if int(quality) > _MIN_MUXED_FALLBACK_HEIGHT else ""
    return f"bestvideo[height<={quality}]+bestaudio/best[height<={quality}][vcodec!=none]{floor}"


def build_extract_opts(cookies: CookiesConfig, max_entries: int | None = None) -> dict:
    """Return yt-dlp options for flat playlist extraction."""
    opts = {
        "extract_flat": True,
        "quiet": True,
        "no_warnings": True,
        "cookiesfrombrowser": (cookies.browser,),
    }
    if max_entries is not None:
        opts["playlistend"] = max_entries
    return opts


def build_download_opts(
    feed: ResolvedFeed,
    cookies: CookiesConfig,
    download_dir: str,
    player_clients: Sequence[str] | None = None,
    *,
    use_cookies: bool = True,
) -> dict:
    """Build full yt-dlp download options based on feed config.

    With ``use_cookies`` the browser cookie jar is attached, and yt-dlp's
    player-client selection is pinned to ``player_clients`` when given
    (otherwise yt-dlp chooses).  Without cookies yt-dlp's own anonymous
    client defaults are always used.
    """
    postprocessors: list[dict] = []

    if feed.mode == "video":
        opts: dict = {
            "format": _video_format(feed.quality),
            "merge_output_format": "mp4",
        }
    else:
        opts = {
            "format": "bestaudio/best",
        }
        postprocessors.append(
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        )

    # Postprocessor order follows yt-dlp's own CLI: SponsorBlock cuts happen
    # before metadata and thumbnail embedding.  Cutting after EmbedThumbnail
    # (the order used until 2026-11) broke two ways: the stream-copy concat
    # turned the cover-art stream into a regular multi-frame video track
    # (which a later ffmpeg pass could then pick over the real video), and
    # the embedded chapters described the uncut timeline.
    if feed.sponsorblock:
        postprocessors.append(
            {
                "key": "SponsorBlock",
                "categories": feed.sponsorblock_categories,
            }
        )
        postprocessors.append(
            {
                "key": "ModifyChapters",
                "remove_sponsor_segments": feed.sponsorblock_categories,
                # force_keyframes re-encodes the *entire* video (not just the
                # cut points) with ffmpeg's default encoder.  It was enabled
                # in 2026-03 to avoid frozen frames/macroblocking at cut
                # points, but with the cover art already embedded the
                # re-encode failed on every single video and the download
                # was retried with stream copy -- so stream-copy cuts are what
                # has always shipped.  A working re-encode would mean CPU-
                # pegged, hour-long transcodes of long videos to H.264.
                "force_keyframes": False,
            }
        )

    postprocessors.append({"key": "FFmpegMetadata"})
    postprocessors.append({"key": "EmbedThumbnail"})

    opts.update(
        {
            "outtmpl": f"{download_dir}/{feed.name}/%(id)s.%(ext)s",
            "quiet": True,
            "no_warnings": False,
            "noprogress": True,
            "logger": _YtDlpLogger(),
            # Always download afresh.  Reusing a file left by an earlier
            # failed attempt makes ModifyChapters enforce a strict check that
            # the file's duration matches YouTube's metadata within 1 s, which
            # livestream VODs routinely miss -- every retry then failed with
            # "Cannot cut video since the real and expected durations mismatch".
            "overwrites": True,
            "writethumbnail": True,
            "postprocessors": postprocessors,
        }
    )

    if use_cookies:
        opts["cookiesfrombrowser"] = (cookies.browser,)
        if player_clients:
            opts["extractor_args"] = {"youtube": {"player_client": list(player_clients)}}

    return opts


def extract_feed_metadata(
    url: str, cookies: CookiesConfig, max_entries: int | None = None
) -> dict:
    """Extract flat playlist metadata without downloading."""
    opts = build_extract_opts(cookies, max_entries=max_entries)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        return info  # type: ignore[return-value]
    except yt_dlp.utils.DownloadError as exc:
        raise Exception(str(exc)) from exc


def _run_download(video_url: str, opts: dict, feed: ResolvedFeed) -> dict:
    """One yt-dlp download.  Raises ``yt_dlp.utils.DownloadError`` on failure.

    For SponsorBlock feeds the returned info carries
    ``siphon_sponsorblock = (segments_cut, seconds_cut)``.
    """
    report = _SponsorBlockReport(feed.sponsorblock_categories) if feed.sponsorblock else None
    with yt_dlp.YoutubeDL(opts) as ydl:
        if report is not None:
            ydl.add_post_processor(report, when="post_process")
        info = ydl.extract_info(video_url, download=True)
    if report is not None and isinstance(info, dict):
        info["siphon_sponsorblock"] = (report.segments, report.seconds)
    return info  # type: ignore[return-value]


def download_video(
    video_url: str,
    feed: ResolvedFeed,
    cookies: CookiesConfig,
    download_dir: str,
    player_clients: Sequence[str] | None = None,
) -> dict:
    """Download a single video and return its info dict.

    If the cookie-authenticated download fails — YouTube rejecting the
    logged-in player clients with HTTP 403, a client reduced to SABR-only
    streaming (no acceptable format), a video whose owner disabled embedding,
    an expired browser session — the whole download is retried anonymously
    with yt-dlp's default clients.  That gives up Premium and members-only
    access for that one video rather than not downloading it.

    Raises a plain ``Exception`` carrying yt-dlp's message when both attempts
    fail.
    """
    try:
        return _run_download(
            video_url,
            build_download_opts(feed, cookies, download_dir, player_clients, use_cookies=True),
            feed,
        )
    except yt_dlp.utils.DownloadError as exc:
        cookie_err = str(exc).strip()

    logger.warning(
        "Cookie-authenticated download failed for %s (%s) — retrying anonymously",
        video_url, cookie_err[:160],
    )
    try:
        return _run_download(
            video_url,
            build_download_opts(feed, cookies, download_dir, player_clients, use_cookies=False),
            feed,
        )
    except yt_dlp.utils.DownloadError as exc:
        anon_err = str(exc).strip()
        if anon_err == cookie_err:
            raise Exception(anon_err) from exc
        raise Exception(f"{anon_err} (with cookies: {cookie_err})") from exc


def test_youtube_cookies(cookies: CookiesConfig) -> dict:
    """Test if YouTube cookies can be read from the browser and user is logged in.

    Returns a dict with:
        ok: bool — True if cookies were successfully extracted
        logged_in: bool — True if YouTube login cookies found
        message: str — human-readable status
        cookie_count: int — number of cookies extracted
    """
    LOGIN_COOKIE_NAMES = {"SID", "SSID", "HSID", "LOGIN_INFO", "__Secure-1PSID"}

    try:
        opts = {
            "quiet": True,
            "no_warnings": True,
            "cookiesfrombrowser": (cookies.browser,),
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            jar = ydl.cookiejar
            total = len(list(jar))
            login_cookies = [
                c for c in jar
                if c.name in LOGIN_COOKIE_NAMES
                and (".youtube.com" in c.domain or ".google.com" in c.domain)
            ]
    except Exception as exc:
        msg = str(exc)
        return {
            "ok": False,
            "logged_in": False,
            "message": f"Cannot read {cookies.browser} cookies — try closing the browser. ({msg[:100]})",
            "cookie_count": 0,
        }

    logged_in = len(login_cookies) > 0

    if total == 0:
        return {
            "ok": False,
            "logged_in": False,
            "message": f"No cookies found in {cookies.browser}.",
            "cookie_count": 0,
        }

    if logged_in:
        msg = f"Logged in ({total} cookies from {cookies.browser})"
    else:
        msg = f"Cookies loaded but not logged into YouTube ({total} cookies from {cookies.browser})"

    return {
        "ok": True,
        "logged_in": logged_in,
        "message": msg,
        "cookie_count": total,
    }


def _is_final_media_file(path: str) -> bool:
    name = os.path.basename(path).lower()
    if name.endswith(_NON_MEDIA_SUFFIXES):
        return False
    return ".temp." not in name and ".keyframes." not in name


def find_downloaded_file(
    download_dir: str,
    feed_name: str,
    video_id: str,
) -> tuple[str, int] | None:
    """Locate a downloaded file by video ID.

    Partial downloads, merge/keyframe intermediates and thumbnails that yt-dlp
    may leave next to the real file are ignored.  Returns
    ``(file_path, file_size)`` or ``None`` when no matching file exists.
    """
    pattern = os.path.join(download_dir, feed_name, f"{video_id}.*")
    matches = sorted(m for m in glob.glob(pattern) if _is_final_media_file(m))
    if not matches:
        return None
    file_path = matches[0]
    file_size = os.path.getsize(file_path)
    return file_path, file_size
