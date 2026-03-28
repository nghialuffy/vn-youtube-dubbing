"""
VieNeu-TTS — on-device Vietnamese TTS.
https://github.com/pnnbao97/VieNeu-TTS

Uses the virtual env at /home/nghialuffy/.env/ where vieneu is installed.
The model is downloaded automatically from HuggingFace on first run.

Voice IDs:
  0  Vĩnh   (nam miền Nam)
  1  Bình   (nam miền Bắc)
  2  Tuyên  (nam miền Bắc)
  3  Đoan   (nữ miền Nam)
  4  Ly     (nữ miền Bắc)   ← default
  5  Ngọc   (nữ miền Bắc)

Device configuration (env vars):
  VIENEU_DEVICE          shorthand — sets BOTH backbone and codec (default: auto)
  VIENEU_BACKBONE_DEVICE override backbone device only  (e.g. cuda)
  VIENEU_CODEC_DEVICE    override codec device only     (e.g. cpu)

  Examples:
    VIENEU_DEVICE=cuda                   → both on GPU
    VIENEU_DEVICE=cpu                    → both on CPU
    VIENEU_BACKBONE_DEVICE=cuda          → backbone GPU, codec CPU (saves VRAM)
    VIENEU_BACKBONE_DEVICE=cuda VIENEU_CODEC_DEVICE=cuda → explicit full GPU

  Auto-detection: if no env var is set, CUDA is used when available, else CPU.

Performance notes:
  - Disk cache: synthesized WAVs are stored in CACHE_DIR so repeated segments
    are free (sub-millisecond).
  - Memory cache: the 256 most-recently used results are also kept in RAM to
    avoid even the disk read on hot segments.
  - Voice presets are loaded once and kept in memory.
  - Text normalisation runs once per synthesis call (skip_normalize=True is
    passed to infer so VieNeu doesn't repeat it internally).
  - torch.compile: set VIENEU_COMPILE=1 (Linux + PyTorch backbone only).
"""

from __future__ import annotations

import hashlib
import logging
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---- Ensure the vieneu venv is on sys.path ----
VENV_SITE = Path("/home/nghialuffy/.env/lib/python3.11/site-packages")
if str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))

# ---- Config ----

CACHE_DIR = Path(os.environ.get("TTS_CACHE_DIR", "/tmp/vieneu_cache"))
SAMPLE_RATE = 24000  # VieNeu output sample rate (Hz)


def _auto_device() -> str:
    """Return 'cuda' if CUDA is available, else 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resolve_devices() -> tuple[str, str]:
    """
    Resolve (backbone_device, codec_device) from env vars.

    Priority (highest → lowest):
      1. VIENEU_BACKBONE_DEVICE / VIENEU_CODEC_DEVICE  (fine-grained)
      2. VIENEU_DEVICE                                  (shorthand for both)
      3. auto-detect CUDA
    """
    auto = _auto_device()
    shorthand = os.environ.get("VIENEU_DEVICE", "").strip().lower() or auto
    backbone = os.environ.get("VIENEU_BACKBONE_DEVICE", "").strip().lower() or shorthand
    codec    = os.environ.get("VIENEU_CODEC_DEVICE",    "").strip().lower() or shorthand
    return backbone, codec


BACKBONE_DEVICE, CODEC_DEVICE = _resolve_devices()

# voice id → (display name, preset_id passed to get_preset_voice)
VOICE_LIST: dict[int, tuple[str, str]] = {
    0: ("Vĩnh (nam miền Nam)",  "Vinh"),
    1: ("Bình (nam miền Bắc)",  "Binh"),
    2: ("Tuyên (nam miền Bắc)", "Tuyen"),
    3: ("Đoan (nữ miền Nam)",   "Doan"),
    4: ("Ly (nữ miền Bắc)",     "Ly"),
    5: ("Ngọc (nữ miền Bắc)",   "Ngoc"),
}
DEFAULT_VOICE_ID = 4  # Ly — female, northern

# In-memory LRU cache size (number of (text, speaker_id) results kept in RAM)
MEM_CACHE_SIZE = int(os.environ.get("TTS_MEM_CACHE", "256"))


class VietTTS:
    """VieNeu-TTS engine with disk + memory caching and GPU support."""

    def __init__(self) -> None:
        self._ready = False
        self._tts = None
        # Cache: voice_id → preset voice data dict {codes, text}
        self._voice_cache: dict[int, dict] = {}
        # In-memory WAV bytes cache — avoids disk reads for hot segments
        self._mem_cache: dict[str, bytes] = {}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        """Load the VieNeu model (downloads on first run)."""
        try:
            from vieneu import Vieneu  # type: ignore
            logger.info(
                "Loading VieNeu-TTS model (backbone=%s, codec=%s) …",
                BACKBONE_DEVICE, CODEC_DEVICE,
            )
            t0 = time.perf_counter()
            self._tts = Vieneu(
                backbone_device=BACKBONE_DEVICE,
                codec_device=CODEC_DEVICE,
            )
            load_ms = (time.perf_counter() - t0) * 1000
            self._ready = True
            logger.info(
                "VieNeu-TTS model ready ✓ (backbone=%s, codec=%s, load=%.0f ms)",
                BACKBONE_DEVICE, CODEC_DEVICE, load_ms,
            )
        except Exception as exc:
            logger.error("Failed to load VieNeu-TTS: %s", exc)

    # ---- Public synthesis ----

    def synthesize(self, text: str, speaker_id: int = DEFAULT_VOICE_ID) -> bytes:
        """
        Synthesize Vietnamese text → WAV bytes.

        Hot path (cache hit):  disk read  ~0 ms
        Hot path (mem  hit):   in-memory  ~0 ms
        Cold path:             full infer (model inference time)
        """
        cache_key = hashlib.md5(f"{text}:{speaker_id}".encode()).hexdigest()

        # 1. Memory cache (fastest)
        if cache_key in self._mem_cache:
            logger.debug("[tts] mem-cache hit for speaker_id=%d", speaker_id)
            return self._mem_cache[cache_key]

        # 2. Disk cache
        wav_path = CACHE_DIR / f"{cache_key}.wav"
        if wav_path.exists():
            t0 = time.perf_counter()
            data = wav_path.read_bytes()
            disk_ms = (time.perf_counter() - t0) * 1000
            self._mem_cache[cache_key] = data
            logger.debug("[tts] disk-cache hit: %.1f ms  %d bytes  speaker=%d", disk_ms, len(data), speaker_id)
            return data

        # 3. Cold synthesis
        voice = self._get_voice(speaker_id)

        # Pre-normalize text once here; pass skip_normalize=True so VieNeu
        # doesn't spend time normalizing again internally.
        t0 = time.perf_counter()
        normalized = self._tts.normalizer.normalize(text)  # type: ignore[union-attr]
        norm_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        audio: np.ndarray = self._tts.infer(  # type: ignore[union-attr]
            text=normalized,
            voice=voice,
            skip_normalize=True,
        )
        infer_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        wav_bytes = _ndarray_to_wav(audio, sample_rate=SAMPLE_RATE)
        encode_ms = (time.perf_counter() - t0) * 1000

        # Store on disk and in memory
        wav_path.write_bytes(wav_bytes)
        self._mem_cache[cache_key] = wav_bytes

        # Evict oldest memory-cache entry if over limit
        if len(self._mem_cache) > MEM_CACHE_SIZE:
            oldest = next(iter(self._mem_cache))
            del self._mem_cache[oldest]

        logger.info(
            "[tts] cold synthesis: norm=%.1f ms | infer=%.0f ms | encode=%.1f ms | "
            "total=%.0f ms | %d bytes | speaker=%d | backbone=%s | %r",
            norm_ms, infer_ms, encode_ms,
            norm_ms + infer_ms + encode_ms,
            len(wav_bytes), speaker_id, BACKBONE_DEVICE, text[:60],
        )
        return wav_bytes

    # ---- Internal ----

    def _get_voice(self, voice_id: int) -> dict:
        """Return preset voice dict, loading once and caching in memory."""
        if voice_id in self._voice_cache:
            return self._voice_cache[voice_id]

        _, preset_id = VOICE_LIST.get(voice_id, VOICE_LIST[DEFAULT_VOICE_ID])
        logger.info("Loading voice preset '%s' …", preset_id)
        voice = self._tts.get_preset_voice(preset_id)  # type: ignore[union-attr]
        self._voice_cache[voice_id] = voice
        return voice


def _ndarray_to_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """
    Convert float32 numpy array → WAV bytes using only stdlib struct.
    Avoids importing scipy on every call.
    """
    # Normalise and convert to int16 PCM
    pcm = np.clip(audio, -1.0, 1.0)
    pcm_int16 = (pcm * 32767).astype(np.int16)
    pcm_bytes = pcm_int16.tobytes()

    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(pcm_bytes)
    chunk_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,               # subchunk1 size (PCM)
        1,                # audio format (PCM = 1)
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm_bytes
