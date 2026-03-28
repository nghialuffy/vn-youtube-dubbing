// ============================================================
// Content Script — Main Orchestrator
// Injected into every YouTube page.
// All processing (subtitles + translation + TTS) is done by the local Python server.
// This script only: detects the video, calls the server, plays the audio.
// ============================================================

import { YouTubeObserver } from './youtube';
import { AudioController } from './audio';
import { TTSSynchronizer } from './sync';
import { sendToBackground } from '../shared/messages';
import type { ExtensionMessage } from '../shared/messages';
import type { ExtensionState } from '../shared/types';
import { DEFAULT_STATE } from '../shared/types';

// ---- State ----
let enabled = false;
let speakerId = DEFAULT_STATE.speakerId;
let serverUrl = DEFAULT_STATE.serverUrl;
let muteOriginal = DEFAULT_STATE.muteOriginal;

let audioCtrl: AudioController | null = null;
let syncCtrl: TTSSynchronizer | null = null;
let currentVideoId: string | null = null;
let currentVideo: HTMLVideoElement | null = null;

// Prevent re-entrant pipeline launches
let pipelineRunning = false;

// AbortController for the active /pipeline/stream fetch.
// Cancelled whenever the video is removed or replaced.
let streamAbortController: AbortController | null = null;

// ---- Bootstrap ----

async function init(): Promise<void> {
  const state = await sendToBackground({ type: 'GET_STATE' }) as ExtensionState | undefined;
  if (state) {
    enabled = state.enabled;
    speakerId = state.speakerId;
    serverUrl = state.serverUrl ?? DEFAULT_STATE.serverUrl;
    muteOriginal = state.muteOriginal ?? DEFAULT_STATE.muteOriginal;
  }

  const observer = new YouTubeObserver(onVideoChanged, onVideoRemoved);
  observer.start();
}

// ---- YouTube video lifecycle ----

async function onVideoChanged(video: HTMLVideoElement, videoId: string): Promise<void> {
  currentVideoId = videoId;
  currentVideo = video;
  pipelineRunning = false;

  tearDown();
  await sendToBackground({ type: 'VIDEO_CHANGED', videoId });

  if (!enabled) {
    return;
  }

  audioCtrl = new AudioController(video);
  if (muteOriginal) audioCtrl.mute();
  syncCtrl = new TTSSynchronizer(video, audioCtrl);

  await runStreamingPipeline(video, videoId);
}

function onVideoRemoved(): void {
  currentVideoId = null;
  currentVideo = null;
  pipelineRunning = false;
  tearDown();
  postStatus('idle', 'Off');
}

function tearDown(): void {
  // Abort any in-flight streaming pipeline request so the server stops
  // translate + TTS work for a video the user has already left.
  if (streamAbortController) {
    streamAbortController.abort();
    streamAbortController = null;
  }
  syncCtrl?.dispose();
  syncCtrl = null;
  audioCtrl?.dispose();
  audioCtrl = null;
}

// ---- Server pipeline ----

// NDJSON event types emitted by /pipeline/stream
type StreamEvent =
  | { type: 'init'; totalSegments: number }
  | {
      type: 'segment';
      index: number;
      startTime: number;
      endTime: number;
      text: string;
      translatedText: string;
      audioUrl: string;
    }
  | { type: 'done'; totalSegments: number }
  | { type: 'error'; message: string };

async function runStreamingPipeline(video: HTMLVideoElement, videoId: string): Promise<void> {
  if (pipelineRunning) {
    return;
  }
  pipelineRunning = true;

  // Create a fresh AbortController for this pipeline run.
  // tearDown() will call .abort() if the user navigates away mid-stream.
  const abortCtrl = new AbortController();
  streamAbortController = abortCtrl;

  try {
    postStatus('server_pipeline', 'Connecting…');

    const resp = await fetch(`${serverUrl}/pipeline/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ videoId, speakerId }),
      signal: abortCtrl.signal,
    });

    if (!resp.ok || !resp.body) {
      const body = await resp.text().catch(() => String(resp.status));
      throw new Error(`Server error ${resp.status}: ${body}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let firstSegment = false;  // reset for each pipeline run
    let receivedCount = 0;
    let totalSegments = 0;

    // eslint-disable-next-line no-constant-condition
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      // Keep any incomplete trailing line for the next iteration
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        if (!line.trim()) continue;

        let event: StreamEvent;
        try {
          event = JSON.parse(line) as StreamEvent;
        } catch {
          console.warn('[content] Could not parse stream line:', line);
          continue;
        }

        if (event.type === 'init') {
          totalSegments = event.totalSegments;
          postStatus('server_pipeline', `Processing 0 / ${totalSegments}…`);

        } else if (event.type === 'segment') {
          if (!firstSegment) {
            firstSegment = true;
            syncCtrl?.initStreaming();
            postStatus('ready', 'Playing (loading more…)');
          }

          syncCtrl?.addSegment({
            startTime: event.startTime,
            endTime: event.endTime,
            text: event.text,
            translatedText: event.translatedText,
            audioUrl: event.audioUrl || undefined,
            audioReady: Boolean(event.audioUrl),
          });

          receivedCount++;
          if (receivedCount % 5 === 0 || receivedCount === totalSegments) {
            postStatus('ready', `Playing (${receivedCount} / ${totalSegments})…`);
          }

        } else if (event.type === 'done') {
          postStatus('ready', 'Playback complete');

        } else if (event.type === 'error') {
          throw new Error(event.message);
        }
      }
    }
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      // user navigated away — silent
    } else {
      console.error('[content] Streaming pipeline error:', err);
      postStatus('error', `Server error: ${(err as Error).message}`);
    }
  } finally {
    // Clear the ref only if it still points to this run's controller
    if (streamAbortController === abortCtrl) streamAbortController = null;
    pipelineRunning = false;
  }
}

// ---- Extension state changes from popup/background ----

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  handleMessage(message).then(sendResponse).catch(console.error);
  return true;
});

async function handleMessage(message: ExtensionMessage): Promise<unknown> {
  switch (message.type) {
    case 'GET_STATE': {
      return buildLocalState();
    }

    case 'STATE_UPDATE': {
      const incoming = message.state;

      const prevEnabled = enabled;
      const prevSpeakerId = speakerId;
      const prevServerUrl = serverUrl;
      const prevMuteOriginal = muteOriginal;

      enabled = incoming.enabled;
      speakerId = incoming.speakerId;
      serverUrl = incoming.serverUrl ?? serverUrl;
      muteOriginal = incoming.muteOriginal ?? muteOriginal;

      // Only react if a user-controlled setting actually changed.
      // This ignores echoed-back postStatus() pipeline-stage messages that
      // carry the same enabled/speakerId/serverUrl values we already have.
      const settingsChanged =
        enabled !== prevEnabled ||
        speakerId !== prevSpeakerId ||
        serverUrl !== prevServerUrl ||
        muteOriginal !== prevMuteOriginal;

      if (!settingsChanged) break;

      // Live mute toggle — apply immediately without restarting the pipeline
      if (muteOriginal !== prevMuteOriginal && audioCtrl) {
        audioCtrl.setMuted(muteOriginal);
      }

      if (enabled && !prevEnabled) {
        // Toggled ON
        if (currentVideo && currentVideoId) {
          pipelineRunning = false;
          if (!audioCtrl) {
            audioCtrl = new AudioController(currentVideo);
            if (muteOriginal) audioCtrl.mute();
          }
          if (!syncCtrl) { syncCtrl = new TTSSynchronizer(currentVideo, audioCtrl); }
          await runStreamingPipeline(currentVideo, currentVideoId);
        }
      } else if (!enabled && prevEnabled) {
        pipelineRunning = false;
        tearDown();
        postStatus('idle', 'Off');
      } else if (enabled && !pipelineRunning && (speakerId !== prevSpeakerId || serverUrl !== prevServerUrl)) {
        // Speaker or URL changed while already enabled — re-run pipeline
        if (streamAbortController) {
          streamAbortController.abort();
          streamAbortController = null;
        }
        syncCtrl?.dispose();
        syncCtrl = null;
        if (currentVideo && currentVideoId) {
          if (!audioCtrl) {
            audioCtrl = new AudioController(currentVideo);
            if (muteOriginal) audioCtrl.mute();
          }
          syncCtrl = new TTSSynchronizer(currentVideo, audioCtrl);
          await runStreamingPipeline(currentVideo, currentVideoId);
        }
      }
      break;
    }
  }
  return undefined;
}

// ---- Helpers ----

function buildLocalState(): Partial<ExtensionState> {
  return {
    enabled,
    speakerId,
    currentVideoId,
    serverUrl,
    muteOriginal,
    useServer: true,
    serverAvailable: true,
    valtecReady: false,
    translatorAvailable: false,
    status: enabled ? 'playing' : 'idle',
    statusMessage: enabled ? 'Active' : 'Off',
    modelLoadProgress: 0,
  };
}

function postStatus(status: string, msg: string): void {
  void sendToBackground({
    type: 'STATE_UPDATE',
    state: {
      ...buildLocalState(),
      status: status as ExtensionState['status'],
      statusMessage: msg,
    } as ExtensionState,
  });
}

// ---- Entry ----

init().catch(console.error);
