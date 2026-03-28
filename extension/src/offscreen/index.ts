// ============================================================
// Offscreen Document — lightweight fallback for Whisper ASR
//
// valtec-tts has been moved to the Python server (server/tts.py).
// This document now only handles Whisper transcription as a
// fallback when no subtitles are available on YouTube.
// ============================================================

import type { ExtensionMessage, WhisperTranscribeMessage } from '../shared/messages';
import type { SubtitleSegment } from '../shared/types';

// ---- Whisper ASR (lazy-loaded) ----

let whisperPipeline: ((audio: Float32Array, opts: object) => Promise<{ chunks?: Array<{ text: string; timestamp: [number, number] }> }>) | null = null;
let whisperLoading = false;

async function loadWhisper(): Promise<void> {
  if (whisperPipeline || whisperLoading) return;
  whisperLoading = true;
  try {
    const { pipeline } = await import('@xenova/transformers');
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    whisperPipeline = await (pipeline as any)('automatic-speech-recognition', 'Xenova/whisper-base', {
      dtype: 'q8',
    }) as typeof whisperPipeline;
    whisperLoading = false;
    chrome.runtime.sendMessage({ type: 'MODEL_READY', modelName: 'whisper' });
    console.log('[offscreen] Whisper ready');
  } catch (err) {
    whisperLoading = false;
    console.error('[offscreen] Whisper load failed:', err);
  }
}

async function transcribeAudio(audioData: Float32Array): Promise<SubtitleSegment[]> {
  if (!whisperPipeline) await loadWhisper();
  if (!whisperPipeline) throw new Error('Whisper not available');

  const result = await whisperPipeline(audioData, {
    chunk_length_s: 30,
    stride_length_s: 5,
    return_timestamps: true,
  });

  const segments: SubtitleSegment[] = [];
  for (const chunk of result?.chunks ?? []) {
    const [start, end] = chunk.timestamp;
    if (start === undefined || end === undefined) continue;
    segments.push({ startTime: start, endTime: end, text: chunk.text.trim() });
  }
  return segments;
}

// ---- Message handler ----

chrome.runtime.onMessage.addListener(
  (message: ExtensionMessage, _sender, sendResponse) => {
    if (!('target' in message) || message.target !== 'offscreen') return false;
    handleOffscreenMessage(message).then(sendResponse).catch((err) => {
      console.error('[offscreen] Error:', err);
      sendResponse({ error: String(err) });
    });
    return true;
  }
);

async function handleOffscreenMessage(message: ExtensionMessage): Promise<unknown> {
  switch (message.type) {
    case 'WHISPER_TRANSCRIBE': {
      try {
        const msg = message as WhisperTranscribeMessage;
        const audio = new Float32Array(msg.audioData);
        const segments = await transcribeAudio(audio);
        return { type: 'WHISPER_RESULT', segments };
      } catch (err) {
        return { type: 'WHISPER_ERROR', error: String(err) };
      }
    }
  }
  return undefined;
}

console.log('[offscreen] Offscreen document loaded (Whisper only — TTS handled by Python server)');
