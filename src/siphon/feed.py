"""RSS feed generation with iTunes namespace for podcast app compatibility."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import formatdate
from calendar import timegm


# ------------------------------------------------------------------ #
# iTunes namespace
# ------------------------------------------------------------------ #

ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"
ET.register_namespace("itunes", ITUNES_NS)


# ------------------------------------------------------------------ #
# Helper functions
# ------------------------------------------------------------------ #


def format_duration(seconds: int | None) -> str:
    """Convert *seconds* to ``HH:MM:SS``.  Returns ``"00:00:00"`` for *None*."""
    if seconds is None:
        return "00:00:00"
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_pubdate(upload_date: str | None) -> str:
    """Convert a ``YYYYMMDD`` string to RFC 2822.

    If *upload_date* is *None* or cannot be parsed, the current UTC time is
    used instead.
    """
    if upload_date is not None:
        try:
            dt = datetime.strptime(upload_date, "%Y%m%d").replace(tzinfo=timezone.utc)
            return formatdate(timegm(dt.timetuple()), usegmt=True)
        except ValueError:
            pass
    return formatdate(timegm(datetime.now(timezone.utc).timetuple()), usegmt=True)


def get_file_extension(mime_type: str) -> str:
    """Map a MIME type to a file extension.

    >>> get_file_extension("video/mp4")
    'mp4'
    >>> get_file_extension("audio/mpeg")
    'mp3'
    """
    mapping = {
        "video/mp4": "mp4",
        "audio/mpeg": "mp3",
        "audio/mp4": "m4a",
        "video/webm": "webm",
        "audio/ogg": "ogg",
    }
    return mapping.get(mime_type, "mp4")


# ------------------------------------------------------------------ #
# Feed generation
# ------------------------------------------------------------------ #


def generate_feed_xml(
    feed_name: str,
    episodes: list[dict],
    base_url: str,
    channel_name: str | None = None,
    *,
    display_name: str | None = None,
    image_url: str | None = None,
    media_base_url: str | None = None,
    sponsorblock_active: bool = False,
) -> str:
    """Return an RSS 2.0 XML string with iTunes extensions.

    Parameters
    ----------
    feed_name:
        Internal feed name, used as a fallback title.
    episodes:
        List of episode dicts (``status='done'``).  Expected keys:
        ``video_id``, ``feed_name``, ``title``, ``description``,
        ``thumbnail_url``, ``channel_name``, ``duration``,
        ``upload_date``, ``file_path``, ``file_size``, ``mime_type``.
        Optional: ``sb_cuts_applied`` (int or None),
        ``llm_cuts_applied`` (int or None).
    base_url:
        Server base URL for constructing media URLs.
    channel_name:
        Optional display name.  Falls back to the first episode's
        ``channel_name`` if available, then *feed_name*.
    display_name:
        Explicit display name from config (takes highest priority for title).
    image_url:
        Channel-level artwork URL (e.g. from podcast RSS).
    media_base_url:
        Separate base URL for enclosure URLs.  Falls back to
        *base_url* when not provided.
    sponsorblock_active:
        Whether SponsorBlock is enabled for this feed (used in the
        processing tag prepended to episode descriptions).
    """

    # Resolve display name: display_name > channel_name > first episode > feed_name
    title = display_name
    if title is None:
        title = channel_name
    if title is None and episodes:
        title = episodes[0].get("channel_name") or feed_name
    if title is None:
        title = feed_name

    # Build the tree – register_namespace already handles the xmlns declaration
    rss = ET.Element("rss", version="2.0")

    channel = ET.SubElement(rss, "channel")

    _text(channel, "title", title)
    _text(channel, "link", base_url)
    _text(channel, "description", f"Siphon feed: {feed_name}")
    _text(channel, "language", "en")
    _text(channel, f"{{{ITUNES_NS}}}author", title)
    _text(channel, f"{{{ITUNES_NS}}}explicit", "false")

    # Channel-level artwork: explicit image_url > first episode thumbnail
    artwork_url = image_url
    if not artwork_url and episodes and episodes[0].get("thumbnail_url"):
        artwork_url = episodes[0]["thumbnail_url"]
    if artwork_url:
        ET.SubElement(
            channel,
            f"{{{ITUNES_NS}}}image",
            href=artwork_url,
        )

    # Resolve media URL base: prefer explicit media_base_url, fall back to base_url
    _media_base = media_base_url or base_url

    # Episodes (already ordered by upload_date DESC from the DB)
    for ep in episodes:
        item = ET.SubElement(channel, "item")

        _text(item, "title", ep.get("title", ""))

        # Build processing tag
        desc_parts: list[str] = []
        llm_status = ep.get("llm_trim_status")
        llm_cuts = ep.get("llm_cuts_applied")
        sb_cuts = ep.get("sb_cuts_applied")

        tag_parts = []
        # LLM status
        if llm_status == "error":
            tag_parts.append("LLM: TRIM ERROR")
        elif llm_status == "pending":
            tag_parts.append("LLM: processing")
        elif llm_status == "skipped":
            tag_parts.append("LLM: skipped")
        elif llm_status == "done":
            tag_parts.append(f"LLM: {llm_cuts or 0} cuts")
        # SB status
        if sb_cuts is not None:
            tag_parts.append(f"SB: {sb_cuts} cuts")
        elif sponsorblock_active:
            tag_parts.append("SB: on")

        if tag_parts:
            desc_parts.append(f"[Siphon | {' | '.join(tag_parts)}]")
        else:
            desc_parts.append("[Siphon]")

        original_desc = ep.get("description") or ""
        if original_desc:
            desc_parts.append(original_desc)
        _text(item, "description", "\n".join(desc_parts))

        guid = ET.SubElement(item, "guid", isPermaLink="false")
        guid.text = ep.get("video_id", "")

        _text(item, "pubDate", format_pubdate(ep.get("upload_date")))

        mime = ep.get("mime_type", "video/mp4")
        # Use actual filename from file_path (handles both old and new naming)
        file_path = ep.get("file_path", "")
        if file_path:
            import os
            actual_filename = os.path.basename(file_path)
        else:
            ext = get_file_extension(mime)
            actual_filename = f"{ep.get('video_id', '')}.{ext}"
        enc_url = f"{_media_base}/media/{feed_name}/{actual_filename}"
        ET.SubElement(
            item,
            "enclosure",
            url=enc_url,
            length=str(ep.get("file_size") or 0),
            type=mime,
        )

        _text(item, f"{{{ITUNES_NS}}}duration", format_duration(ep.get("duration")))
        _text(item, f"{{{ITUNES_NS}}}explicit", "false")

        if ep.get("thumbnail_url"):
            ET.SubElement(
                item,
                f"{{{ITUNES_NS}}}image",
                href=ep["thumbnail_url"],
            )

        _text(item, f"{{{ITUNES_NS}}}author", ep.get("channel_name") or channel_name)

    # Pretty-print (Python 3.9+)
    try:
        ET.indent(rss)
    except AttributeError:
        pass  # older Python – skip indentation

    tree = ET.ElementTree(rss)
    # Write to string with XML declaration
    from io import BytesIO
    buf = BytesIO()
    tree.write(buf, encoding="utf-8", xml_declaration=True)
    return buf.getvalue().decode("utf-8")


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #


def _text(parent: ET.Element, tag: str, text: str) -> ET.Element:
    """Create a sub-element with the given *text* content."""
    el = ET.SubElement(parent, tag)
    el.text = text
    return el
