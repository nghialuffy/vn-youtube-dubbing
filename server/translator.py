"""
Ollama Translator — batch translation via Ollama (gemma model).
Translates English text to Vietnamese using a local Ollama instance.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time

import requests

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "translategemma")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
# Number of subtitle segments to group into one translation call.
OLLAMA_SEGMENTS_PER_CHUNK = int(os.environ.get("OLLAMA_SEGMENTS_PER_CHUNK", "2"))


# ============================================================
# System prompt template
# ============================================================

_SYSTEM_PROMPT = """\
You are a concise English-to-Vietnamese subtitle translator.

Rules:
- Return ONLY the Vietnamese translation — no explanations, no extra text.
- Keep the translation SHORT: match or be shorter than the original. Cut filler words.
- Preserve proper nouns (names, brands, places) exactly as in the original.
- Preserve the original tone (formal, casual, emotional, humorous).
- Sound natural to native Vietnamese readers.\
"""

_CONTEXT_BLOCK = """\

Previous subtitles for context (do NOT translate these again):
{context}\
"""

_CHUNK_BLOCK = """\

Text to translate:
{chunk}\
"""

_SINGLE_INSTRUCTION = (
    "Return ONLY the Vietnamese translation, no explanation."
)
_BATCH_INSTRUCTION = (
    "Return ONLY a numbered list in the exact same format, no explanation."
)


def _build_prompt(chunk: str, instruction: str, context: str = "") -> str:
    """Assemble the full prompt from template parts."""
    parts = [_SYSTEM_PROMPT]
    if context:
        parts.append(_CONTEXT_BLOCK.format(context=context))
    parts.append(_CHUNK_BLOCK.format(chunk=chunk))
    parts.append(instruction)
    return "\n".join(parts)


# ============================================================
# Public API
# ============================================================


def check_ollama_available() -> bool:
    """Return True if Ollama is reachable and the configured model is available."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if resp.status_code != 200:
            return False
        models = resp.json().get("models", [])
        model_names = [m.get("name", "") for m in models]
        base = OLLAMA_MODEL.split(":")[0]
        return any(base in name for name in model_names)
    except Exception:
        return False


def translate_batch(texts: list[str]) -> list[str]:
    """
    Translate a list of English strings to Vietnamese using Ollama.
    Groups texts into fixed-size chunks.
    Returns the same list length; falls back to original text on failure.
    """
    if not texts:
        return []

    batch_start = time.perf_counter()
    chunks = _fixed_chunks(texts, OLLAMA_SEGMENTS_PER_CHUNK)
    logger.info(
        "[translator] translate_batch: %d segments → %d chunks of ≤%d",
        len(texts), len(chunks), OLLAMA_SEGMENTS_PER_CHUNK,
    )

    results: list[str] = []
    for chunk_idx, chunk in enumerate(chunks, 1):
        # Pass the last 2 translated pairs as rolling context for consistency.
        # Use the tail of results (most recent), not the head.
        tail_start = max(0, len(results) - 2)
        context = "\n".join(
            f"{texts[i]} → {results[i]}" for i in range(tail_start, len(results))
        )
        t0 = time.perf_counter()
        translated = _translate_chunk(chunk, context=context)
        tr_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "[translator] Chunk %d/%d (%d segments): %.0f ms",
            chunk_idx, len(chunks), len(chunk), tr_ms,
        )
        results.extend(translated)

    total_ms = (time.perf_counter() - batch_start) * 1000
    logger.info(
        "[translator] translate_batch DONE: %.0f ms total | %d segments in %d chunks",
        total_ms, len(texts), len(chunks),
    )
    return results


async def translate_single_async(text: str, context: str = "") -> str:
    """
    Translate one subtitle segment asynchronously (runs in thread-pool executor).
    context: the last 1-2 segments as "EN → VI" lines for consistency.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _translate_single, text, context)


# ============================================================
# Internal helpers
# ============================================================


def _fixed_chunks(texts: list[str], size: int) -> list[list[str]]:
    """Split texts into consecutive fixed-size groups."""
    return [texts[i:i + size] for i in range(0, len(texts), size)]


def _translate_chunk(texts: list[str], context: str = "") -> list[str]:
    """Translate a single chunk of texts as a numbered list."""
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    prompt = _build_prompt(chunk=numbered, instruction=_BATCH_INSTRUCTION, context=context)

    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        ollama_ms = (time.perf_counter() - t0) * 1000
        response_text = resp.json().get("response", "")
        logger.debug("[translator] _translate_chunk Ollama call: %.0f ms", ollama_ms)
        parsed = _parse_numbered_response(response_text, len(texts))
        if parsed:
            logger.debug("[translator] chunk parsed OK:\n%s", response_text)
            return parsed
        logger.warning("[translator] Failed to parse numbered response — falling back to per-item")
        return _translate_per_item(texts, context=context)

    except Exception as exc:
        logger.warning("[translator] Chunk translation failed: %s — using original text", exc)
        return list(texts)


def _translate_single(text: str, context: str = "") -> str:
    """Translate a single English text string to Vietnamese via Ollama."""
    prompt = _build_prompt(chunk=text, instruction=_SINGLE_INSTRUCTION, context=context)
    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        ollama_ms = (time.perf_counter() - t0) * 1000
        translated = resp.json().get("response", "").strip()
        logger.debug("[translator] _translate_single: %.0f ms  %r", ollama_ms, text[:60])
        return translated if translated else text
    except Exception as exc:
        logger.warning("[translator] Single translation failed: %s — using original", exc)
        return text


def _translate_per_item(texts: list[str], context: str = "") -> list[str]:
    """Fallback: translate each text individually."""
    results = []
    for i, text in enumerate(texts):
        try:
            t0 = time.perf_counter()
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": _build_prompt(chunk=text, instruction=_SINGLE_INSTRUCTION, context=context),
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=OLLAMA_TIMEOUT,
            )
            resp.raise_for_status()
            ollama_ms = (time.perf_counter() - t0) * 1000
            translated = resp.json().get("response", "").strip()
            logger.debug("[translator] per-item %d: %.0f ms", i, ollama_ms)
            results.append(translated if translated else text)
        except Exception as exc:
            logger.warning("[translator] Per-item translation failed: %s", exc)
            results.append(text)
    return results


def _parse_numbered_response(response: str, expected_count: int) -> list[str] | None:
    """
    Parse a numbered list response like:
      1. Xin chào
      2. Thế giới
    Returns list of strings (stripped), or None if parsing fails.
    """
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    result: dict[int, str] = {}

    for line in lines:
        m = re.match(r"^(\d+)[.)]\s*(.+)$", line)
        if m:
            idx = int(m.group(1))
            result[idx] = m.group(2).strip()

    if len(result) != expected_count:
        return None

    try:
        return [result[i + 1] for i in range(expected_count)]
    except KeyError:
        return None
