"""Tests for siphon.downloader — yt-dlp is always mocked."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from siphon.config import CookiesConfig, ResolvedFeed
from siphon.downloader import (
    _SponsorBlockReport,
    build_download_opts,
    build_extract_opts,
    download_video,
    extract_feed_metadata,
    find_downloaded_file,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def cookies() -> CookiesConfig:
    return CookiesConfig(source="browser", browser="firefox")


@pytest.fixture()
def video_feed() -> ResolvedFeed:
    return ResolvedFeed(
        name="testfeed",
        url="https://www.youtube.com/feeds/videos.xml?channel_id=TEST",
        type="youtube",
        mode="video",
        quality=1080,
        sponsorblock=False,
        sponsorblock_categories=["sponsor"],
        sponsorblock_delay_minutes=1440,

        block_shorts=True,
        min_duration_seconds=60,
        date_cutoff=None,
        title_exclude=[],
        llm_trim=False,
    )


@pytest.fixture()
def audio_feed() -> ResolvedFeed:
    return ResolvedFeed(
        name="audiofeed",
        url="https://www.youtube.com/feeds/videos.xml?channel_id=AUDIO",
        type="youtube",
        mode="audio",
        quality=1440,
        sponsorblock=False,
        sponsorblock_categories=["sponsor"],
        sponsorblock_delay_minutes=1440,

        block_shorts=True,
        min_duration_seconds=60,
        date_cutoff=None,
        title_exclude=[],
        llm_trim=False,
    )


@pytest.fixture()
def sponsorblock_feed() -> ResolvedFeed:
    return ResolvedFeed(
        name="sbfeed",
        url="https://www.youtube.com/feeds/videos.xml?channel_id=SB",
        type="youtube",
        mode="video",
        quality=720,
        sponsorblock=True,
        sponsorblock_categories=["sponsor", "selfpromo"],
        sponsorblock_delay_minutes=1440,

        block_shorts=True,
        min_duration_seconds=60,
        date_cutoff=None,
        title_exclude=[],
        llm_trim=False,
    )


@pytest.fixture()
def max_quality_feed() -> ResolvedFeed:
    return ResolvedFeed(
        name="maxfeed",
        url="https://www.youtube.com/feeds/videos.xml?channel_id=MAX",
        type="youtube",
        mode="video",
        quality="max",
        sponsorblock=False,
        sponsorblock_categories=["sponsor"],
        sponsorblock_delay_minutes=1440,

        block_shorts=True,
        min_duration_seconds=60,
        date_cutoff=None,
        title_exclude=[],
        llm_trim=False,
    )


# ---------------------------------------------------------------------------
# build_extract_opts
# ---------------------------------------------------------------------------

class TestBuildExtractOpts:
    def test_returns_correct_structure(self, cookies: CookiesConfig) -> None:
        opts = build_extract_opts(cookies)
        assert opts["extract_flat"] is True
        assert opts["quiet"] is True
        assert opts["no_warnings"] is True
        assert opts["cookiesfrombrowser"] == ("firefox",)


# ---------------------------------------------------------------------------
# build_download_opts — video mode
# ---------------------------------------------------------------------------

class TestBuildDownloadOptsVideo:
    def test_format_string(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        assert opts["format"] == (
            "bestvideo[height<=1080]+bestaudio/best[height<=1080][vcodec!=none][height>360]"
        )

    def test_format_string_max_quality(
        self, max_quality_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(max_quality_feed, cookies, "/tmp/dl")
        assert opts["format"] == "bestvideo+bestaudio/best[vcodec!=none][height>360]"

    def test_low_quality_cap_has_no_muxed_floor(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        feed = video_feed.model_copy(update={"quality": 360})
        opts = build_download_opts(feed, cookies, "/tmp/dl")
        assert opts["format"] == "bestvideo[height<=360]+bestaudio/best[height<=360][vcodec!=none]"

    def test_muxed_fallback_rejects_sabr_only_format_18(
        self, max_quality_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        """A client reduced to SABR-only streaming offers nothing but the 360p
        progressive format 18 -- that must fail (and retry anonymously), not
        silently produce a 360p download."""
        import yt_dlp

        opts = build_download_opts(max_quality_feed, cookies, "/tmp/dl")
        fmt18 = {"format_id": "18", "ext": "mp4", "vcodec": "avc1.42001E", "acodec": "mp4a.40.2",
                 "height": 360, "width": 640, "url": "http://x/18", "protocol": "https"}
        hls = {"format_id": "96", "ext": "mp4", "vcodec": "avc1.640028", "acodec": "mp4a.40.2",
               "height": 1080, "width": 1920, "url": "http://x/96", "protocol": "m3u8_native"}
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            select = ydl.build_format_selector(opts["format"])
            ctx = {"formats": [fmt18], "incomplete_formats": False, "has_merged_format": True}
            assert list(select(ctx)) == []
            ctx = {"formats": [fmt18, hls], "incomplete_formats": False, "has_merged_format": True}
            assert [f["format_id"] for f in select(ctx)] == ["96"]

    def test_merge_output_format(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        assert opts["merge_output_format"] == "mp4"

    def test_outtmpl(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        assert opts["outtmpl"] == "/tmp/dl/testfeed/%(id)s.%(ext)s"

    def test_common_options(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        assert opts["quiet"] is True
        assert opts["no_warnings"] is False  # warnings go to Siphon's log via the logger
        assert opts["logger"] is not None
        assert opts["overwrites"] is True  # never reuse a leftover file from a failed attempt
        assert opts["writethumbnail"] is True
        assert opts["cookiesfrombrowser"] == ("firefox",)

    def test_metadata_and_thumbnail_postprocessors(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        keys = [pp["key"] for pp in opts["postprocessors"]]
        assert "FFmpegMetadata" in keys
        assert "EmbedThumbnail" in keys


# ---------------------------------------------------------------------------
# build_download_opts — audio mode
# ---------------------------------------------------------------------------

class TestBuildDownloadOptsAudio:
    def test_format_string(
        self, audio_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(audio_feed, cookies, "/tmp/dl")
        assert opts["format"] == "bestaudio/best"

    def test_no_merge_output_format(
        self, audio_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(audio_feed, cookies, "/tmp/dl")
        assert "merge_output_format" not in opts

    def test_extract_audio_postprocessor(
        self, audio_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(audio_feed, cookies, "/tmp/dl")
        pp_keys = [pp["key"] for pp in opts["postprocessors"]]
        assert "FFmpegExtractAudio" in pp_keys
        extract = next(
            pp for pp in opts["postprocessors"]
            if pp["key"] == "FFmpegExtractAudio"
        )
        assert extract["preferredcodec"] == "mp3"
        assert extract["preferredquality"] == "192"


# ---------------------------------------------------------------------------
# build_download_opts — sponsorblock
# ---------------------------------------------------------------------------

class TestBuildDownloadOptsSponsorblock:
    def test_sponsorblock_enabled(
        self, sponsorblock_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(sponsorblock_feed, cookies, "/tmp/dl")
        pp_keys = [pp["key"] for pp in opts["postprocessors"]]
        assert "SponsorBlock" in pp_keys
        assert "ModifyChapters" in pp_keys

        sb = next(
            pp for pp in opts["postprocessors"] if pp["key"] == "SponsorBlock"
        )
        assert sb["categories"] == ["sponsor", "selfpromo"]

        mc = next(
            pp for pp in opts["postprocessors"]
            if pp["key"] == "ModifyChapters"
        )
        assert mc["remove_sponsor_segments"] == ["sponsor", "selfpromo"]
        assert mc["force_keyframes"] is False

    def test_sponsorblock_cuts_before_metadata_and_thumbnail(
        self, sponsorblock_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        """Cutting after EmbedThumbnail turned the cover art into a regular
        video track; yt-dlp's own CLI cuts first."""
        opts = build_download_opts(sponsorblock_feed, cookies, "/tmp/dl")
        keys = [pp["key"] for pp in opts["postprocessors"]]
        assert keys == ["SponsorBlock", "ModifyChapters", "FFmpegMetadata", "EmbedThumbnail"]

    def test_audio_mode_extracts_before_cutting(
        self, audio_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        feed = audio_feed.model_copy(update={"sponsorblock": True})
        opts = build_download_opts(feed, cookies, "/tmp/dl")
        keys = [pp["key"] for pp in opts["postprocessors"]]
        assert keys == [
            "FFmpegExtractAudio", "SponsorBlock", "ModifyChapters", "FFmpegMetadata", "EmbedThumbnail",
        ]

    def test_sponsorblock_disabled(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        pp_keys = [pp["key"] for pp in opts["postprocessors"]]
        assert "SponsorBlock" not in pp_keys
        assert "ModifyChapters" not in pp_keys


# ---------------------------------------------------------------------------
# extract_feed_metadata (mocked)
# ---------------------------------------------------------------------------

class TestExtractFeedMetadata:
    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_calls_extract_info(
        self, mock_ydl_cls: MagicMock, cookies: CookiesConfig
    ) -> None:
        mock_ydl = MagicMock()
        mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        mock_ydl_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ydl.extract_info.return_value = {"title": "Test Playlist"}

        result = extract_feed_metadata("https://example.com/playlist", cookies)

        mock_ydl.extract_info.assert_called_once_with(
            "https://example.com/playlist", download=False
        )
        assert result == {"title": "Test Playlist"}

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_wraps_download_error(
        self, mock_ydl_cls: MagicMock, cookies: CookiesConfig
    ) -> None:
        import yt_dlp.utils

        mock_ydl = MagicMock()
        mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        mock_ydl_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ydl.extract_info.side_effect = yt_dlp.utils.DownloadError(
            "network error"
        )

        with pytest.raises(Exception, match="network error"):
            extract_feed_metadata("https://example.com/bad", cookies)


# ---------------------------------------------------------------------------
# download_video (mocked)
# ---------------------------------------------------------------------------

class TestDownloadVideo:
    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_calls_extract_info_with_download(
        self,
        mock_ydl_cls: MagicMock,
        video_feed: ResolvedFeed,
        cookies: CookiesConfig,
    ) -> None:
        mock_ydl = MagicMock()
        mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        mock_ydl_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ydl.extract_info.return_value = {"id": "abc123", "title": "Vid"}

        result = download_video(
            "https://youtu.be/abc123", video_feed, cookies, "/tmp/dl"
        )

        mock_ydl.extract_info.assert_called_once_with(
            "https://youtu.be/abc123", download=True
        )
        assert result["id"] == "abc123"

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_wraps_download_error(
        self,
        mock_ydl_cls: MagicMock,
        video_feed: ResolvedFeed,
        cookies: CookiesConfig,
    ) -> None:
        import yt_dlp.utils

        mock_ydl = MagicMock()
        mock_ydl_cls.return_value.__enter__ = MagicMock(return_value=mock_ydl)
        mock_ydl_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ydl.extract_info.side_effect = yt_dlp.utils.DownloadError(
            "download failed"
        )

        with pytest.raises(Exception, match="download failed"):
            download_video(
                "https://youtu.be/bad", video_feed, cookies, "/tmp/dl"
            )


# ---------------------------------------------------------------------------
# find_downloaded_file
# ---------------------------------------------------------------------------

class TestFindDownloadedFile:
    def test_finds_existing_file(self, tmp_path) -> None:
        feed_dir = tmp_path / "myfeed"
        feed_dir.mkdir()
        video_file = feed_dir / "abc123.mp4"
        video_file.write_bytes(b"x" * 1024)

        result = find_downloaded_file(str(tmp_path), "myfeed", "abc123")

        assert result is not None
        path, size = result
        assert path == str(video_file)
        assert size == 1024

    def test_returns_none_when_no_file(self, tmp_path) -> None:
        feed_dir = tmp_path / "myfeed"
        feed_dir.mkdir()

        result = find_downloaded_file(str(tmp_path), "myfeed", "nonexistent")

        assert result is None

    def test_finds_mp3_file(self, tmp_path) -> None:
        feed_dir = tmp_path / "audiofeed"
        feed_dir.mkdir()
        audio_file = feed_dir / "xyz789.mp3"
        audio_file.write_bytes(b"a" * 512)

        result = find_downloaded_file(str(tmp_path), "audiofeed", "xyz789")

        assert result is not None
        path, size = result
        assert path == str(audio_file)
        assert size == 512


# ---------------------------------------------------------------------------
# Player client selection (YouTube 403 with Premium cookies, 2026-08)
# ---------------------------------------------------------------------------

class TestPlayerClients:
    def test_client_choice_left_to_ytdlp_by_default(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl")
        assert opts["cookiesfrombrowser"] == ("firefox",)
        assert "extractor_args" not in opts

    def test_configured_clients_are_pinned(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl", ["tv", "mweb"])
        assert opts["extractor_args"]["youtube"]["player_client"] == ["tv", "mweb"]

    def test_empty_override_leaves_choice_to_ytdlp(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl", [])
        assert "extractor_args" not in opts

    def test_anonymous_opts_never_pin_clients(
        self, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        opts = build_download_opts(video_feed, cookies, "/tmp/dl", ["tv"], use_cookies=False)
        assert "cookiesfrombrowser" not in opts
        assert "extractor_args" not in opts
        # Everything else is unchanged
        assert opts["format"] == (
            "bestvideo[height<=1080]+bestaudio/best[height<=1080][vcodec!=none][height>360]"
        )
        assert opts["outtmpl"] == "/tmp/dl/testfeed/%(id)s.%(ext)s"


# ---------------------------------------------------------------------------
# download_video fallbacks
# ---------------------------------------------------------------------------

def _ydl_factory(mock_ydl_cls: MagicMock, *instances: MagicMock) -> None:
    """Make each YoutubeDL(...) call hand out the next mock instance."""
    it = iter(instances)

    def make(opts: dict) -> MagicMock:
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=next(it))
        cm.__exit__ = MagicMock(return_value=False)
        return cm

    mock_ydl_cls.side_effect = make


class TestDownloadVideoFallbacks:
    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_retries_anonymously_when_cookie_download_fails(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        import yt_dlp.utils

        authed, anon = MagicMock(), MagicMock()
        authed.extract_info.side_effect = yt_dlp.utils.DownloadError(
            "ERROR: unable to download video data: HTTP Error 403: Forbidden"
        )
        anon.extract_info.return_value = {"id": "abc123"}
        _ydl_factory(mock_ydl_cls, authed, anon)

        result = download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl")

        assert result["id"] == "abc123"
        first_opts, second_opts = (c.args[0] for c in mock_ydl_cls.call_args_list)
        assert first_opts["cookiesfrombrowser"] == ("firefox",)
        assert "cookiesfrombrowser" not in second_opts
        assert "extractor_args" not in second_opts
        anon.extract_info.assert_called_once_with("https://youtu.be/abc123", download=True)

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_no_anonymous_retry_on_success(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        authed = MagicMock()
        authed.extract_info.return_value = {"id": "abc123"}
        _ydl_factory(mock_ydl_cls, authed)

        download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl")

        assert mock_ydl_cls.call_count == 1

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_passes_configured_clients_to_cookie_attempt(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        authed = MagicMock()
        authed.extract_info.return_value = {"id": "abc123"}
        _ydl_factory(mock_ydl_cls, authed)

        download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl", ["tv"])

        opts = mock_ydl_cls.call_args_list[0].args[0]
        assert opts["extractor_args"]["youtube"]["player_client"] == ["tv"]

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_reports_both_errors_when_anonymous_retry_also_fails(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        import yt_dlp.utils

        authed, anon = MagicMock(), MagicMock()
        authed.extract_info.side_effect = yt_dlp.utils.DownloadError("HTTP Error 403: Forbidden")
        anon.extract_info.side_effect = yt_dlp.utils.DownloadError(
            "Sign in to confirm you're not a bot"
        )
        _ydl_factory(mock_ydl_cls, authed, anon)

        with pytest.raises(Exception) as excinfo:
            download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl")

        msg = str(excinfo.value)
        assert msg.startswith("Sign in to confirm you're not a bot")
        assert "with cookies: HTTP Error 403: Forbidden" in msg

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_identical_errors_are_reported_once(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        import yt_dlp.utils

        authed, anon = MagicMock(), MagicMock()
        err = "Video unavailable. This video is private"
        authed.extract_info.side_effect = yt_dlp.utils.DownloadError(err)
        anon.extract_info.side_effect = yt_dlp.utils.DownloadError(err)
        _ydl_factory(mock_ydl_cls, authed, anon)

        with pytest.raises(Exception) as excinfo:
            download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl")

        assert str(excinfo.value) == err

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_postprocessing_failure_is_not_rerun_on_the_same_file(
        self, mock_ydl_cls: MagicMock, sponsorblock_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        """The old force_keyframes -> stream-copy rerun reused the file on disk,
        which made ModifyChapters' strict duration check fail every retry of a
        livestream VOD.  A failure now goes straight to the anonymous retry,
        which downloads afresh (overwrites=True)."""
        import yt_dlp.utils

        authed, anon = MagicMock(), MagicMock()
        authed.extract_info.side_effect = yt_dlp.utils.DownloadError(
            "ERROR: Postprocessing: Conversion failed!"
        )
        anon.extract_info.return_value = {"id": "abc123"}
        _ydl_factory(mock_ydl_cls, authed, anon)

        download_video("https://youtu.be/abc123", sponsorblock_feed, cookies, "/tmp/dl")

        assert mock_ydl_cls.call_count == 2
        first_opts, second_opts = (c.args[0] for c in mock_ydl_cls.call_args_list)
        assert first_opts["cookiesfrombrowser"] == ("firefox",)
        assert "cookiesfrombrowser" not in second_opts
        assert second_opts["overwrites"] is True


# ---------------------------------------------------------------------------
# SponsorBlock cut reporting
# ---------------------------------------------------------------------------

class TestSponsorBlockReport:
    def test_counts_only_removed_categories_and_merges_overlaps(self) -> None:
        report = _SponsorBlockReport(["sponsor", "intro"])
        info = {"sponsorblock_chapters": [
            {"start_time": 110.0, "end_time": 130.0, "category": "intro"},
            {"start_time": 129.9, "end_time": 160.7, "category": "sponsor"},
            {"start_time": 500.0, "end_time": 510.0, "category": "selfpromo"},  # not removed
            {"start_time": 900.0, "end_time": 905.5, "category": "sponsor"},
        ]}
        files, out = report.run(info)
        assert files == [] and out is info
        assert report.segments == 3
        assert report.seconds == round((160.7 - 110.0) + 5.5, 1)

    def test_no_segments(self) -> None:
        report = _SponsorBlockReport(["sponsor"])
        report.run({})
        assert (report.segments, report.seconds) == (0, 0.0)

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_download_returns_what_ytdlp_cut(
        self, mock_ydl_cls: MagicMock, sponsorblock_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        ydl = MagicMock()

        def extract(url, download):
            report = ydl.add_post_processor.call_args.args[0]
            report.run({"sponsorblock_chapters": [
                {"start_time": 10.0, "end_time": 40.0, "category": "sponsor"},
            ]})
            return {"id": "abc123"}

        ydl.extract_info.side_effect = extract
        _ydl_factory(mock_ydl_cls, ydl)

        info = download_video("https://youtu.be/abc123", sponsorblock_feed, cookies, "/tmp/dl")

        assert ydl.add_post_processor.call_args.kwargs == {"when": "post_process"}
        assert info["siphon_sponsorblock"] == (1, 30.0)

    @patch("siphon.downloader.yt_dlp.YoutubeDL")
    def test_no_report_without_sponsorblock(
        self, mock_ydl_cls: MagicMock, video_feed: ResolvedFeed, cookies: CookiesConfig
    ) -> None:
        ydl = MagicMock()
        ydl.extract_info.return_value = {"id": "abc123"}
        _ydl_factory(mock_ydl_cls, ydl)

        info = download_video("https://youtu.be/abc123", video_feed, cookies, "/tmp/dl")

        ydl.add_post_processor.assert_not_called()
        assert "siphon_sponsorblock" not in info


# ---------------------------------------------------------------------------
# find_downloaded_file ignores yt-dlp leftovers
# ---------------------------------------------------------------------------

class TestFindDownloadedFileIgnoresLeftovers:
    def test_prefers_final_file_over_partials_and_thumbnails(self, tmp_path) -> None:
        feed_dir = tmp_path / "myfeed"
        feed_dir.mkdir()
        # "abc123.f400.mp4.part" sorts before "abc123.mp4" — the old glob()[0]
        # picker would have returned the partial download.
        (feed_dir / "abc123.f400.mp4.part").write_bytes(b"p" * 10)
        (feed_dir / "abc123.f251.webm.ytdl").write_bytes(b"y" * 10)
        (feed_dir / "abc123.webp").write_bytes(b"t" * 10)
        (feed_dir / "abc123.temp.mp4").write_bytes(b"m" * 10)
        (feed_dir / "abc123.keyframes.temp.mp4").write_bytes(b"k" * 10)
        final = feed_dir / "abc123.mp4"
        final.write_bytes(b"x" * 2048)

        result = find_downloaded_file(str(tmp_path), "myfeed", "abc123")

        assert result == (str(final), 2048)

    def test_returns_none_when_only_leftovers_exist(self, tmp_path) -> None:
        feed_dir = tmp_path / "myfeed"
        feed_dir.mkdir()
        (feed_dir / "abc123.f400.mp4.part").write_bytes(b"p" * 10)
        (feed_dir / "abc123.webp").write_bytes(b"t" * 10)

        assert find_downloaded_file(str(tmp_path), "myfeed", "abc123") is None
