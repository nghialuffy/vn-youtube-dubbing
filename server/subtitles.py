"""
Server-side YouTube subtitle fetcher.

Strategy (in order):
  1. yt-dlp: most reliable, handles auto-generated captions too
  2. Requests fallback: direct timedtext API (works for manually captioned videos)

Returns a list of SubtitleSegment dicts: { startTime, endTime, text }
"""

from __future__ import annotations

import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import TypedDict

import requests

logger = logging.getLogger(__name__)

REQUESTS_TIMEOUT = 15  # seconds


class SubtitleSegment(TypedDict):
    startTime: float
    endTime: float
    text: str


# ============================================================
# Public API
# ============================================================


def fetch_subtitles(video_id: str, lang: str = "en") -> list[SubtitleSegment]:
    """
    Fetch and parse English subtitles for a YouTube video.
    Returns [] if no subtitles are available.
    """
    logger.info("Fetching subtitles for video %s (lang=%s)", video_id, lang)
    t_total = time.perf_counter()

    # Try yt-dlp first (handles ASR / auto-generated captions)
    t0 = time.perf_counter()
    segments = _fetch_via_ytdlp(video_id, lang)
    ytdlp_ms = (time.perf_counter() - t0) * 1000
    if segments:
        logger.info(
            "Got %d segments via yt-dlp in %.0f ms (total fetch: %.0f ms)",
            len(segments), ytdlp_ms, (time.perf_counter() - t_total) * 1000,
        )
        return segments
    logger.info("yt-dlp: no subtitles in %.0f ms — trying timedtext fallback", ytdlp_ms)

    # Fallback: direct timedtext API
    t0 = time.perf_counter()
    segments = _fetch_via_timedtext_api(video_id, lang)
    timedtext_ms = (time.perf_counter() - t0) * 1000
    if segments:
        logger.info(
            "Got %d segments via timedtext API in %.0f ms (total fetch: %.0f ms)",
            len(segments), timedtext_ms, (time.perf_counter() - t_total) * 1000,
        )
        return segments

    logger.warning(
        "No subtitles found for video %s (yt-dlp: %.0f ms, timedtext: %.0f ms)",
        video_id, ytdlp_ms, timedtext_ms,
    )
    return []


# ============================================================
# Strategy 1: yt-dlp
# ============================================================


def _fetch_via_ytdlp(video_id: str, lang: str) -> list[SubtitleSegment]:
    try:
        import yt_dlp  # type: ignore

        ydl_opts = {
            "skip_download": True,
            "writesubtitles": False,
            "writeautomaticsub": False,
            "quiet": True,
            "no_warnings": True,
        }

        url = f"https://www.youtube.com/watch?v={video_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        if not info:
            return []

        # Prefer manual subtitles → automatic captions
        subtitle_url: str | None = None
        for sub_dict_key in ("subtitles", "automatic_captions"):
            sub_dict = info.get(sub_dict_key) or {}
            # Try exact lang, then lang prefix (e.g. "en" matches "en-US")
            candidates = sub_dict.get(lang) or next(
                (v for k, v in sub_dict.items() if k.startswith(lang)), None
            )
            if candidates:
                # Prefer json3 → srv3 → ttml → vtt formats (all parseable)
                for fmt in ("json3", "srv3", "ttml", "vtt", "xml"):
                    entry = next((c for c in candidates if c.get("ext") == fmt), None)
                    if entry and entry.get("url"):
                        subtitle_url = entry["url"]
                        break
                if subtitle_url:
                    break

        if not subtitle_url:
            return []

        resp = requests.get(subtitle_url, timeout=REQUESTS_TIMEOUT)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")

        if "json" in content_type or subtitle_url.endswith(".json3"):
            return _parse_json3(resp.json())
        else:
            return _parse_xml(resp.text)

    except ImportError:
        logger.debug("yt-dlp not installed — skipping")
        return []
    except Exception as exc:
        logger.warning("yt-dlp subtitle fetch failed: %s", exc)
        return []


# ============================================================
# Strategy 2: Direct timedtext API
# ============================================================


def _fetch_via_timedtext_api(video_id: str, lang: str) -> list[SubtitleSegment]:
    """
    Hit YouTube's public timedtext endpoint directly.
    Works for manually captioned videos; may not return ASR captions.
    """
    try:
        # Try srv3 format first, fall back to plain xml
        for fmt in ("srv3", None):
            url = f"https://www.youtube.com/api/timedtext?v={video_id}&lang={lang}&fmt={fmt or ''}"
            resp = requests.get(url, timeout=REQUESTS_TIMEOUT, headers={
                "User-Agent": "Mozilla/5.0 (compatible; YTSubFetcher/1.0)"
            })
            if resp.ok and resp.text.strip():
                segments = _parse_xml(resp.text)
                if segments:
                    return segments
        return []
    except Exception as exc:
        logger.warning("timedtext API fetch failed: %s", exc)
        return []


# ============================================================
# Parsers
# ============================================================


def _parse_json3(data: dict) -> list[SubtitleSegment]:
    """Parse YouTube json3 subtitle format."""
    segments: list[SubtitleSegment] = []
    try:
        events = data.get("events", [])
        for event in events:
            t_ms = event.get("tStartMs", 0)
            d_ms = event.get("dDurationMs", 0)
            segs = event.get("segs")
            if not segs:
                continue
            text = "".join(s.get("utf8", "") for s in segs).strip()
            text = html.unescape(text)
            if not text or text == "\n":
                continue
            segments.append({
                "startTime": t_ms / 1000.0,
                "endTime": (t_ms + d_ms) / 1000.0,
                "text": _clean(text),
            })
    except Exception as exc:
        logger.warning("json3 parse error: %s", exc)
    return _merge_short(segments)


def _parse_xml(xml_text: str) -> list[SubtitleSegment]:
    """Parse YouTube timedtext XML (both srv3 <p t=...> and plain <text start=...> formats)."""
    segments: list[SubtitleSegment] = []
    try:
        # Python's expat-based ET.fromstring is safe against XXE by default
        # (external entities are not resolved).  Wrap bytes to avoid BOM issues.
        root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)

        # srv3 format: <timedtext><body><p t="ms" d="ms">...</p></body></timedtext>
        p_elements = root.findall(".//p[@t]")
        if p_elements:
            for p in p_elements:
                t_ms = int(p.get("t", "0"))
                d_ms = int(p.get("d", "0"))
                text = _extract_text(p).strip()
                if not text:
                    continue
                segments.append({
                    "startTime": t_ms / 1000.0,
                    "endTime": (t_ms + d_ms) / 1000.0,
                    "text": _clean(text),
                })
            return _merge_short(segments)

        # Plain timedtext: <text start="s" dur="s">text</text>
        for el in root.findall(".//text"):
            try:
                start = float(el.get("start", "0"))
                dur = float(el.get("dur", "2"))
            except ValueError:
                continue
            text = (el.text or "").strip()
            if not text:
                continue
            segments.append({
                "startTime": start,
                "endTime": start + dur,
                "text": _clean(text),
            })

    except ET.ParseError as exc:
        logger.warning("XML parse error: %s", exc)

    return _merge_short(segments)


def _extract_text(el: ET.Element) -> str:
    """Recursively collect all text from an element."""
    parts = [el.text or ""]
    for child in el:
        parts.append(_extract_text(child))
        parts.append(child.tail or "")
    return " ".join(p for p in parts if p.strip())


def _clean(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _merge_short(segments: list[SubtitleSegment], min_dur: float = 0.3) -> list[SubtitleSegment]:
    """Merge segments shorter than min_dur seconds into the next one."""
    merged: list[SubtitleSegment] = []
    i = 0
    # Work on a shallow copy so we don't mutate the caller's list
    segs = list(segments)
    while i < len(segs):
        seg = segs[i]
        dur = seg["endTime"] - seg["startTime"]
        # Skip invalid segments where endTime ≤ startTime
        if dur <= 0:
            logger.debug("Skipping invalid segment (dur=%.3f): %r", dur, seg.get("text", ""))
            i += 1
            continue
        if dur < min_dur and i < len(segs) - 1:
            nxt = segs[i + 1]
            segs[i + 1] = {
                "startTime": nxt["startTime"],
                "endTime": nxt["endTime"],
                "text": seg["text"] + " " + nxt["text"],
            }
        else:
            merged.append(seg)
        i += 1
    return merged
