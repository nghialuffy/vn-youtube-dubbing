// ============================================================
// TTS Synchronizer — server URL mode only
// Watches video.currentTime and plays pre-synthesized WAVs
// served by the local Python server.
// ============================================================

import type { TranslatedSegment } from '../shared/types';
import type { AudioController } from './audio';

export class TTSSynchronizer {
  private video: HTMLVideoElement;
  private audioCtrl: AudioController;
  private segments: TranslatedSegment[] = [];

  /** The last segment that was played (by segmentId) */
  private lastPlayedId: string | null = null;
  /** Currently active HTMLAudioElement */
  private currentAudioElement: HTMLAudioElement | null = null;
  /** End time (video-time seconds) of the currently playing segment */
  private currentSegmentEndTime = 0;

  private boundTimeUpdate = this.onTimeUpdate.bind(this);
  private boundPause = this.onPause.bind(this);
  private boundPlay = this.onPlay.bind(this);
  private boundSeeked = this.onSeeked.bind(this);
  private boundRateChange = this.onRateChange.bind(this);

  constructor(video: HTMLVideoElement, audioCtrl: AudioController) {
    this.video = video;
    this.audioCtrl = audioCtrl;
  }

  // ---- Streaming setup ----

  /**
   * Streaming mode — call when the very first segment arrives from
   * `/pipeline/stream`. Attaches video listeners so playback starts
   * immediately without waiting for all segments.
   */
  initStreaming(): void {
    this.segments = [];
    this.lastPlayedId = null;
    this.stop();
    this.attachListeners();
  }

  /**
   * Append a single segment received from the NDJSON stream.
   * Preloads audio for the first few segments eagerly.
   */
  addSegment(seg: TranslatedSegment): void {
    this.segments.push(seg);
    const idx = this.segments.length - 1;
    // Prefetch the first 5 segments eagerly as they arrive
    if (idx < 5) {
      this.prefetchUrlSegments(idx, idx + 1);
    }
  }

  stop(): void {
    this.detachListeners();
    this.stopCurrentPlayback();
  }

  dispose(): void {
    this.stop();
    this.segments = [];
  }

  // ---- Video event handlers ----

  private attachListeners(): void {
    this.video.addEventListener('timeupdate', this.boundTimeUpdate);
    this.video.addEventListener('pause', this.boundPause);
    this.video.addEventListener('play', this.boundPlay);
    this.video.addEventListener('seeked', this.boundSeeked);
    this.video.addEventListener('ratechange', this.boundRateChange);
  }

  private detachListeners(): void {
    this.video.removeEventListener('timeupdate', this.boundTimeUpdate);
    this.video.removeEventListener('pause', this.boundPause);
    this.video.removeEventListener('play', this.boundPlay);
    this.video.removeEventListener('seeked', this.boundSeeked);
    this.video.removeEventListener('ratechange', this.boundRateChange);
  }

  private onTimeUpdate(): void {
    if (this.segments.length === 0) return;
    const now = this.video.currentTime;
    const seg = this.findSegmentAt(now);
    if (!seg) {
      if (this.lastPlayedId !== null) {
        this.stopCurrentPlayback();
        this.lastPlayedId = null;
      }
      return;
    }
    const id = segmentId(seg);
    if (id === this.lastPlayedId) return;
    this.playSegment(seg, now);
    const idx = this.findSegmentIndex(now);
    if (idx >= 0) this.prefetchUrlSegments(idx + 1, idx + 5);
  }

  private onPause(): void {
    this.stopCurrentPlayback();
  }

  private onPlay(): void {
    this.lastPlayedId = null;
    this.onTimeUpdate();
  }

  private onSeeked(): void {
    this.stopCurrentPlayback();
    this.lastPlayedId = null;
    // Use requestAnimationFrame instead of a hardcoded timeout — fires after
    // the browser has updated currentTime following the seek.
    requestAnimationFrame(() => this.onTimeUpdate());
  }

  /**
   * Called whenever the video playback rate changes (e.g. user picks 1.5× or 2×).
   * Re-calculates the playback rate of the currently-playing audio so it still
   * fits inside the remaining wall-clock window of the current segment.
   */
  private onRateChange(): void {
    const audio = this.currentAudioElement;
    if (!audio || audio.duration <= 0) return;
    const now = this.video.currentTime;
    const videoRemaining = this.currentSegmentEndTime - now;
    if (videoRemaining <= 0) return;
    const wallRemaining = videoRemaining / this.video.playbackRate;
    const audioRemaining = audio.duration - audio.currentTime;
    const idealRate = audioRemaining / wallRemaining;
    audio.playbackRate = idealRate < 0.85
      ? 1.0
      : Math.min(idealRate, 4.0);
  }

  // ---- Playback ----

  private playSegment(seg: TranslatedSegment, currentTime: number): void {
    const id = segmentId(seg);
    this.lastPlayedId = id;
    this.currentSegmentEndTime = seg.endTime;
    this.stopCurrentPlayback();

    const remaining = seg.endTime - currentTime;   // seconds in video-time
    if (remaining <= 0.1) return;

    const url = seg.audioUrl;
    if (!url) return;

    const audio = new Audio(url);
    audio.preload = 'auto';
    this.currentAudioElement = audio;

    audio.addEventListener('loadedmetadata', () => {
      if (this.currentAudioElement !== audio) return;
      if (audio.duration <= 0) return;

      // Re-sample currentTime right now — loading the audio takes non-zero
      // wall time, so the stale `currentTime` from when playSegment() was
      // called would over-estimate the available window and make the voice
      // play too slowly.
      const now = this.video.currentTime;
      const videoRemaining = Math.max(0, seg.endTime - now);
      if (videoRemaining <= 0.05) return; // segment already over

      // Wall-clock seconds available = video-time remaining / playbackRate
      const wallRemaining = videoRemaining / this.video.playbackRate;

      // Ideal rate: fit the whole WAV into the remaining window.
      // Clamp to [0.75, 4.0]:
      //   - floor 0.75: below this, speech becomes unintelligible
      //   - ceil  4.0:  above this, browsers refuse to honour it anyway
      // If the WAV is significantly shorter than the window (ratio < 0.75),
      // play at natural speed (1.0) rather than artificially slowing down —
      // slowing below ~0.85 sounds unnatural; it's better to just finish
      // early and let the segment gap be silent.
      const idealRate = audio.duration / wallRemaining;
      audio.playbackRate = idealRate < 0.85
        ? 1.0                                       // short WAV — play natural, finish early
        : Math.min(idealRate, 4.0);                 // long WAV — speed up to fit

      audio.play().catch((err) => {
        console.warn('[sync] Audio playback failed:', err);
      });
    });

    audio.addEventListener('ended', () => {
      if (this.currentAudioElement === audio) this.currentAudioElement = null;
    });

    // Start loading — do NOT call play() here; it runs inside loadedmetadata
    // so playbackRate is always set before the first decoded frame plays.
    audio.load();
  }

  private prefetchUrlSegments(start: number, end: number): void {
    for (let i = start; i < Math.min(end, this.segments.length); i++) {
      const seg = this.segments[i]!;
      if (seg.audioUrl) {
        const link = document.createElement('link');
        link.rel = 'preload';
        link.as = 'audio';
        link.href = seg.audioUrl;
        document.head.appendChild(link);
      }
    }
  }

  // ---- Stop ----

  private stopCurrentPlayback(): void {
    if (this.currentAudioElement) {
      this.currentAudioElement.pause();
      this.currentAudioElement.src = '';
      this.currentAudioElement = null;
    }
  }

  // ---- Helpers ----

  /**
   * Binary search for the segment active at `time`.
   * Segments are assumed to be sorted by startTime (server always sends them in order).
   * O(log n) vs the previous O(n) linear scan — important because this runs on every
   * timeupdate event (≥ 4 Hz while playing).
   */
  private findSegmentAt(time: number): TranslatedSegment | null {
    const idx = this.findSegmentIndex(time);
    return idx >= 0 ? this.segments[idx]! : null;
  }

  /**
   * Returns the index of the segment active at `time`, or -1 if none.
   */
  private findSegmentIndex(time: number): number {
    const segs = this.segments;
    let lo = 0;
    let hi = segs.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const seg = segs[mid]!;
      if (time < seg.startTime - 0.1) {
        hi = mid - 1;
      } else if (time >= seg.endTime) {
        lo = mid + 1;
      } else {
        return mid;
      }
    }
    return -1;
  }
}

function segmentId(seg: TranslatedSegment): string {
  return `${seg.startTime.toFixed(3)}`;
}

