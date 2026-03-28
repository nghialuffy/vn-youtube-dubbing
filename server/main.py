"""
FastAPI server for YouTube Vietnamese Dubbing extension.
Provides: translation (Ollama) + TTS (VieNeu-TTS) → WAV URLs via streaming pipeline.

Run with: uvicorn main:app --host 127.0.0.1 --port 8000 --env-file .env
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, field_validator

from subtitles import fetch_subtitles
from translator import (
    check_ollama_available,
    translate_single_async,
)
from tts import CACHE_DIR, VietTTS

LOG_DIR = Path(os.environ.get("LOG_DIR", Path(__file__).parent / "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),                                          # stdout (terminal)
        logging.FileHandler(LOG_DIR / "server.log", encoding="utf-8"),   # file
    ],
)
logger = logging.getLogger(__name__)

app = FastAPI(title="YouTube VN Dubbing Server", version="1.0.0")

# Allow requests from Chrome extension and localhost only
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"(chrome-extension://[a-z0-9]{32}|https?://localhost(:\d+)?|https?://127\.0\.0\.1(:\d+)?|https?://www\.youtube\.com)",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

# Singleton TTS engine — loads VietTTS model at startup
tts_engine = VietTTS()

# ---- Serve cached MP3 files ----
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Request / Response models
# ============================================================


class PipelineRequest(BaseModel):
    videoId: str
    speakerId: int = 0

    @field_validator("videoId")
    @classmethod
    def validate_video_id(cls, v: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,20}", v):
            raise ValueError("Invalid YouTube video ID format")
        return v

    @field_validator("speakerId")
    @classmethod
    def validate_speaker_id(cls, v: int) -> int:
        if not 0 <= v <= 5:
            raise ValueError(f"speakerId must be between 0 and 5, got {v}")
        return v


class SubtitleSegmentOut(BaseModel):
    startTime: float
    endTime: float
    text: str
    translatedText: str
    audioUrl: str


class PipelineResponse(BaseModel):
    segments: list[SubtitleSegmentOut]


# ============================================================
# Endpoints
# ============================================================


@app.get("/health")
def health_check() -> dict:
    """Quick health probe — used by the extension to detect server availability."""
    return {
        "status": "ok",
        "ollama": check_ollama_available(),
        "tts_ready": tts_engine.ready,
    }


# ============================================================
# Streaming pipeline helpers
# ============================================================


def _ndjson(obj: dict) -> str:
    """Serialize a dict as a single NDJSON line."""
    return json.dumps(obj, ensure_ascii=False) + "\n"


async def _pipeline_stream_generator(
    req: PipelineRequest, request: Request
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields one NDJSON line per subtitle segment.

    Translation and TTS are overlapped: a background producer translates
    segment N+1 while the main loop runs TTS for segment N, hiding Ollama
    network latency behind model inference time.

    Order is preserved — segments are always yielded in subtitle order.
    Stops immediately when the client disconnects.
    """
    loop = asyncio.get_event_loop()
    pipeline_start = time.perf_counter()

    # Build the base URL for serving audio files back to the extension.
    # Prefer the Host header so it works regardless of the configured bind address.
    host = request.headers.get("host", "localhost:8000")
    scheme = request.url.scheme or "http"
    audio_base_url = f"{scheme}://{host}"

    async def disconnected() -> bool:
        return await request.is_disconnected()

    # 1. Fetch subtitles
    t0 = time.perf_counter()
    subtitle_segments: list[dict] = await loop.run_in_executor(
        None, fetch_subtitles, req.videoId
    )
    fetch_ms = (time.perf_counter() - t0) * 1000
    logger.info("[stream] subtitle fetch: %.0f ms → %d segments", fetch_ms, len(subtitle_segments))

    if await disconnected():
        logger.info("[stream] Client disconnected after subtitle fetch — aborting")
        return

    if not subtitle_segments:
        yield _ndjson({"type": "error", "message": f"No subtitles found for video {req.videoId}"})
        return

    total = len(subtitle_segments)
    yield _ndjson({"type": "init", "totalSegments": total})

    # 2. Translation producer — runs concurrently, 1 segment ahead of TTS
    #    Queue holds (index, vi_text, translate_ms) tuples; sentinel is None.
    translate_queue: asyncio.Queue = asyncio.Queue(maxsize=2)
    stop_event = asyncio.Event()

    async def _translate_producer() -> None:
        # Keep the last 2 translated segments as context: "EN → VI" pairs
        recent: list[tuple[str, str]] = []
        for idx, seg in enumerate(subtitle_segments):
            if stop_event.is_set():
                break
            context = "\n".join(f"{en} → {vi}" for en, vi in recent)
            t0 = time.perf_counter()
            vi_text = await translate_single_async(seg["text"], context=context)
            tr_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "[stream] seg %d/%d translate: %.0f ms  %r → %r",
                idx + 1, total, tr_ms, seg["text"][:50], vi_text[:50],
            )
            recent.append((seg["text"], vi_text))
            if len(recent) > 2:
                recent.pop(0)
            # Use a loop so we can respect stop_event even when the queue is full
            while not stop_event.is_set():
                try:
                    translate_queue.put_nowait((idx, vi_text, tr_ms))
                    break
                except asyncio.QueueFull:
                    await asyncio.sleep(0.05)
        if not stop_event.is_set():
            await translate_queue.put(None)  # sentinel

    producer_task = asyncio.create_task(_translate_producer())

    # 3. Main loop: consume translated text → TTS → yield
    translate_total_ms = 0.0
    tts_total_ms = 0.0
    tts_cache_hits = 0

    try:
        for index, seg in enumerate(subtitle_segments):
            if await disconnected():
                logger.info("[stream] Client disconnected at segment %d/%d — aborting", index, total)
                stop_event.set()
                break

            # Wait for this segment's translation (queue guarantees ordering)
            item = await translate_queue.get()
            if item is None:
                break
            _, vi_text, tr_ms = item
            translate_total_ms += tr_ms

            if await disconnected():
                logger.info("[stream] Client disconnected after translating segment %d — aborting", index)
                stop_event.set()
                break

            # Synthesise TTS (runs in thread-pool; translation of next segment
            # is already in-flight concurrently via the producer task)
            audio_url = ""
            if tts_engine.ready:
                try:
                    t0 = time.perf_counter()
                    wav_bytes = await loop.run_in_executor(
                        None, tts_engine.synthesize, vi_text, req.speakerId
                    )
                    tts_ms = (time.perf_counter() - t0) * 1000
                    tts_total_ms += tts_ms

                    cache_key = hashlib.md5(f"{vi_text}:{req.speakerId}".encode()).hexdigest()
                    audio_url = f"{audio_base_url}/audio/{cache_key}.wav"

                    if tts_ms < 5:
                        tts_cache_hits += 1
                        logger.debug("[stream] seg %d/%d TTS: %.1f ms (cache hit)", index + 1, total, tts_ms)
                    else:
                        logger.debug("[stream] seg %d/%d TTS: %.0f ms  %d bytes", index + 1, total, tts_ms, len(wav_bytes))
                except Exception as exc:
                    logger.warning("[stream] TTS failed for segment %d: %s", index, exc)

            yield _ndjson({
                "type": "segment",
                "index": index,
                "startTime": seg["startTime"],
                "endTime": seg["endTime"],
                "text": seg["text"],
                "translatedText": vi_text,
                "audioUrl": audio_url,
            })
    finally:
        stop_event.set()
        producer_task.cancel()
        try:
            await producer_task
        except asyncio.CancelledError:
            pass

    # Final summary
    pipeline_ms = (time.perf_counter() - pipeline_start) * 1000
    logger.info(
        "[stream] DONE  total=%.0f ms | subtitle_fetch=%.0f ms | "
        "translate_total=%.0f ms (avg %.0f ms/seg) | "
        "tts_total=%.0f ms (avg %.0f ms/seg, %d cache hits) | segments=%d",
        pipeline_ms,
        fetch_ms,
        translate_total_ms,
        translate_total_ms / total if total else 0,
        tts_total_ms,
        tts_total_ms / total if total else 0,
        tts_cache_hits,
        total,
    )

    yield _ndjson({"type": "done", "totalSegments": total})


@app.post("/pipeline/stream")
async def pipeline_stream(req: PipelineRequest, request: Request) -> StreamingResponse:
    """
    Streaming pipeline: yields each segment as an NDJSON line immediately
    after it is translated + synthesized.  Clients can start playing audio
    after the first segment arrives (~5-8 s) while the rest is still
    being processed.  Stops immediately when the client disconnects.
    """
    logger.info(
        "Streaming pipeline request for videoId=%s speakerId=%d",
        req.videoId, req.speakerId,
    )
    return StreamingResponse(
        _pipeline_stream_generator(req, request),
        media_type="application/x-ndjson",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/audio/{filename}")
def serve_audio(filename: str) -> FileResponse:
    """Serve cached WAV files."""
    if not re.fullmatch(r"[0-9a-f]{32}\.wav", filename):
        raise HTTPException(status_code=400, detail="Invalid filename")

    wav_path = CACHE_DIR / filename
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=86400"},
    )


# ============================================================
# Startup
# ============================================================


@app.on_event("startup")
async def on_startup() -> None:
    """Probe the viet-tts server on startup."""
    import asyncio
    loop = asyncio.get_event_loop()
    logger.info("Loading VieNeu TTS model …")
    t0 = time.perf_counter()
    await loop.run_in_executor(None, tts_engine.load)
    load_ms = (time.perf_counter() - t0) * 1000
    logger.info("Server ready. TTS ready: %s  (model load: %.0f ms)", tts_engine.ready, load_ms)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )
