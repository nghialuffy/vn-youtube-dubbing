# YouTube Vietnamese Dubbing

Watch any YouTube video dubbed in Vietnamese. A local Python server handles subtitle fetching, Ollama translation, and VieNeu-TTS synthesis. A Chrome extension streams the results and plays dubbed audio in sync with the video.

```
dubbing-vn/
├── extension/   — Manifest V3 Chrome extension (TypeScript + Vite)
└── server/      — FastAPI Python server (translation + TTS)
```

---

## Server

### Requirements

- Python 3.11
- [Ollama](https://ollama.ai/) running locally with a translation model pulled
- VieNeu-TTS installed in a separate venv at `~/.env/` (see below)
- CUDA-capable GPU recommended (CPU works but is slower for TTS)

### Setup

**1. Install Ollama and pull the translation model**

```bash
# Install Ollama: https://ollama.ai/download
ollama pull translategemma
```

Any Ollama model works — set `OLLAMA_MODEL` in `.env` to match.

**2. Install VieNeu-TTS**

VieNeu-TTS must live in a dedicated venv so its heavy dependencies don't conflict with the server's:

```bash
python3.11 -m venv ~/.env
~/.env/bin/pip install vieneu
```

The server automatically adds `~/.env/lib/python3.11/site-packages` to `sys.path` at startup — no manual activation needed.

**3. Install server dependencies**

```bash
cd server/
pip install -r requirements.txt
```

**4. Configure environment**

```bash
cp server/.env.example server/.env
# Edit .env — at minimum review VIENEU_DEVICE and OLLAMA_MODEL
```

**5. Start the server**

```bash
bash server/start.sh
# Equivalent to: uvicorn main:app --host 127.0.0.1 --port 8000 --env-file .env
```

On first startup the VieNeu model downloads from HuggingFace and is cached at `~/.cache/huggingface/hub/`. Set `HF_HUB_OFFLINE=1` in `.env` once cached to block further network calls.

### Environment Variables

See `server/.env.example` for the full list. Key variables:

| Variable | Default | Description |
|---|---|---|
| `VIENEU_DEVICE` | auto | TTS device: `cuda`, `cpu`, or blank for auto-detect |
| `VIENEU_BACKBONE_DEVICE` | — | Override backbone device only |
| `VIENEU_CODEC_DEVICE` | — | Override codec device only |
| `VIENEU_COMPILE` | — | Set `1` to enable `torch.compile` (Linux, PyTorch backbone) |
| `TTS_CACHE_DIR` | `/tmp/vieneu_cache` | WAV cache directory (cleared on reboot) |
| `TTS_MEM_CACHE` | `256` | In-memory LRU cache size (number of WAVs) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `translategemma` | Ollama model name |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `OLLAMA_SEGMENTS_PER_CHUNK` | `2` | Subtitle segments grouped per Ollama call |
| `OLLAMA_CONTEXT_CHARS` | `300` | Max characters of previous output kept as translation context |
| `HF_HUB_OFFLINE` | `0` | Set `1` to block HuggingFace network access after first download |

### API

**`GET /health`** — Used by the extension to detect server availability.
```json
{ "status": "ok", "ollama": true, "tts_ready": true }
```

**`POST /pipeline/stream`** — Main endpoint. Accepts `{ videoId, speakerId }` and streams one NDJSON line per segment as each is translated and synthesized. Translation of segment N+1 runs concurrently with TTS for segment N.

```
{"type": "init", "totalSegments": 42}
{"type": "segment", "index": 0, "startTime": 1.2, "endTime": 4.8,
 "text": "Hello world", "translatedText": "Xin chào", "audioUrl": "http://localhost:8000/audio/<hash>.wav"}
{"type": "done", "totalSegments": 42}
{"type": "error", "message": "No subtitles found for video abc123"}
```

**`GET /audio/{hash}.wav`** — Serves a cached WAV file by its MD5 hash.

### Voices

| ID | Name | Type |
|----|------|------|
| 0 | Vĩnh | Male, Southern |
| 1 | Bình | Male, Northern |
| 2 | Tuyên | Male, Northern |
| 3 | Đoan | Female, Southern |
| 4 | Ly *(default)* | Female, Northern |
| 5 | Ngọc | Female, Northern |

### Quick Test

```bash
curl http://localhost:8000/health

curl -N -X POST http://localhost:8000/pipeline/stream \
  -H 'Content-Type: application/json' \
  -d '{"videoId": "dQw4w9WgXcQ", "speakerId": 4}'
```

Logs are written to both stdout and `server/logs/server.log`.

---

## Extension

### Requirements

- Chrome 120+
- Node.js 18+ (for building)
- The local server running at `http://localhost:8000`

### Build

```bash
cd extension/
npm install
npm run build        # Production build → dist/
npm run dev          # Watch mode — rebuilds on every change
npx tsc --noEmit     # Standalone type check
```

### Load in Chrome

1. Go to `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** → select the `dist/` folder

After any rebuild, click the reload icon on the extension card.

### Usage

1. Start the local server
2. Open any YouTube video with English subtitles
3. Click the extension icon in the toolbar
4. Toggle **Enable Dubbing** ON
5. The first dubbed segment starts playing within a few seconds while the rest loads in the background

### Popup UI

<table>
  <tr>
    <td align="center"><img src="assets/idle.png" width="200"/><br/><sub><b>Idle</b> — server offline, waiting for a video</sub></td>
    <td align="center"><img src="assets/processing.png" width="200"/><br/><sub><b>Processing</b> — translating &amp; synthesizing segments</sub></td>
    <td align="center"><img src="assets/playing.png" width="200"/><br/><sub><b>Playing</b> — dubbed audio streaming in sync</sub></td>
  </tr>
</table>

### Popup Controls

| Control | Description |
|---------|-------------|
| Enable Dubbing | Starts/stops the entire dubbing pipeline |
| Mute original audio | Silences the YouTube video's own audio track |
| Vietnamese Voice | Selects from 6 VieNeu voices |
| Local Server URL | Address of the Python server (default `http://localhost:8000`) |
| Use local server | Toggle between server mode and browser fallback |
| ↻ | Re-check server availability |

### How It Works

```
YouTube page
  └─► Content script (content/index.ts)
        ├─ Detect video & navigate events (youtube.ts)
        ├─ POST /pipeline/stream → local Python server
        │     streams NDJSON — one segment per line as
        │     translate + TTS completes concurrently
        ├─ Mute original audio (audio.ts — Web Audio GainNode)
        └─ TTSSynchronizer (sync.ts)
              video.timeupdate → binary-search current segment
              → play pre-synthesized WAV from server
              → auto-adjust playback rate to fit wall-clock window
                 (accounts for video.playbackRate: 1×, 1.5×, 2×, etc.)
```

The background service worker (`background/index.ts`) manages per-tab state, server health checks, and message routing between the popup and content script. Persistent settings (`enabled`, `speakerId`, `serverUrl`, `useServer`, `muteOriginal`) are saved to `chrome.storage.local`.
