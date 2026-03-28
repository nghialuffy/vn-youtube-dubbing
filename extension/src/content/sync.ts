// ============================================================
// TTS Synchronizer — precise startTime-aligned playback
//
// Uses setTimeout to schedule each segment at exactly its startTime.
// Each WAV is stretched/compressed to exactly fill its subtitle window:
//   playbackRate = audio.duration / segmentDuration
// clamped to [RATE_MIN, RATE_MAX] to stay intelligible.
// ============================================================

import type { TranslatedSegment } from '../shared/types';
import type { AudioController } from './audio';

// How far ahead (video-time) to preload audio
const LOOKAHEAD_SECONDS = 12;
// Clamp playback rate so speech stays intelligible
const RATE_MIN = 0.75;
const RATE_MAX = 1.8;

export class TTSSynchronizer {
  private video: HTMLVideoElement;
  private audioCtrl: AudioController;

  // Full segment list (appended by addSegment as stream arrives)
  private segments: TranslatedSegment[] = [];

  // Index of the next segment to schedule
  private nextPlayIdx = 0;
  // Index into this.segments[] for the next segment to consider preloading
  private nextEnqueueIdx = 0;
  // Preloaded Audio elements keyed by audioUrl
  private preloaded = new Map<string, HTMLAudioElement>();

  // Currently playing audio
  private playingAudio: HTMLAudioElement | null = null;
  private playingSegment: TranslatedSegment | null = null;

  // setTimeout handle for the next scheduled segment
  private scheduleTimer: ReturnType<typeof setTimeout> | null = null;

  // ---- Event bindings ----
  private boundTimeUpdate = this.onTimeUpdate.bind(this);
  private boundPause      = this.onPause.bind(this);
  private boundPlay       = this.onPlay.bind(this);
  private boundSeeked     = this.onSeeked.bind(this);
  private boundRateChange = this.onRateChange.bind(this);

  constructor(video: HTMLVideoElement, audioCtrl: AudioController) {
    this.video = video;
    this.audioCtrl = audioCtrl;
  }

  // ============================================================
  // Public API
  // ============================================================

  initStreaming(): void {
    this.reset();
    this.attachListeners();
  }

  addSegment(seg: TranslatedSegment): void {
    this.segments.push(seg);
    const now = this.video.currentTime;
    this.preloadUpcoming(now);
    // If no timer is active, schedule in case this segment is up next
    if (this.scheduleTimer === null && this.playingAudio === null) {
      this.scheduleNext(now);
    }
  }

  stop(): void {
    this.detachListeners();
    this.reset();
  }

  dispose(): void {
    this.stop();
    this.segments = [];
  }

  // ============================================================
  // Video event handlers
  // ============================================================

  private attachListeners(): void {
    this.video.addEventListener('timeupdate',  this.boundTimeUpdate);
    this.video.addEventListener('pause',       this.boundPause);
    this.video.addEventListener('play',        this.boundPlay);
    this.video.addEventListener('seeked',      this.boundSeeked);
    this.video.addEventListener('ratechange',  this.boundRateChange);
  }

  private detachListeners(): void {
    this.video.removeEventListener('timeupdate',  this.boundTimeUpdate);
    this.video.removeEventListener('pause',       this.boundPause);
    this.video.removeEventListener('play',        this.boundPlay);
    this.video.removeEventListener('seeked',      this.boundSeeked);
    this.video.removeEventListener('ratechange',  this.boundRateChange);
  }

  private onTimeUpdate(): void {
    if (this.segments.length === 0) return;
    const now = this.video.currentTime;
    this.preloadUpcoming(now);
    // Re-schedule if no timer running and nothing playing — catches the first segment
    if (this.scheduleTimer === null && this.playingAudio === null) {
      this.scheduleNext(now);
    }
  }

  private onPause(): void {
    this.clearScheduleTimer();
    this.playingAudio?.pause();
  }

  private onPlay(): void {
    if (this.playingAudio && this.playingAudio.paused) {
      // Resume the paused audio alongside the video
      this.playingAudio.play().catch(() => {});
    }
    // Always re-arm the schedule timer so the next segment is queued up.
    // (scheduleNext is a no-op if there's nothing upcoming.)
    this.scheduleNext(this.video.currentTime);
  }

  private onRateChange(): void {
    // When the video playback rate changes, the pending setTimeout was computed
    // with the old rate. Reschedule it so the delay reflects the new rate.
    if (this.scheduleTimer !== null) {
      this.scheduleNext(this.video.currentTime);
    }
  }

  private onSeeked(): void {
    this.clearScheduleTimer();
    this.stopCurrent();
    requestAnimationFrame(() => {
      const now = this.video.currentTime;
      this.nextPlayIdx = this.firstSegmentIdxAt(now);
      this.nextEnqueueIdx = this.nextPlayIdx;
      this.preloadUpcoming(now);
      this.scheduleNext(now);
    });
  }

  // ============================================================
  // Scheduling
  // ============================================================

  /**
   * Schedule the next unplayed segment using setTimeout so it fires
   * at exactly the segment's startTime rather than waiting for timeupdate.
   */
  private scheduleNext(now: number): void {
    this.clearScheduleTimer();

    // Skip past segments that already ended
    while (this.nextPlayIdx < this.segments.length) {
      const seg = this.segments[this.nextPlayIdx]!;
      if (now >= seg.endTime) {
        this.nextPlayIdx++;
      } else {
        break;
      }
    }

    if (this.nextPlayIdx >= this.segments.length) return;

    // Skip segments without audio (or already ended) using a loop — not
    // recursion — to avoid stack overflow when many consecutive segments
    // have no audio URL.
    while (this.nextPlayIdx < this.segments.length) {
      const candidate = this.segments[this.nextPlayIdx]!;
      if (now >= candidate.endTime || !candidate.audioUrl) {
        this.nextPlayIdx++;
      } else {
        break;
      }
    }

    if (this.nextPlayIdx >= this.segments.length) return;

    const seg = this.segments[this.nextPlayIdx]!;

    const delayMs = Math.max(0, (seg.startTime - now) / this.video.playbackRate * 1000);

    this.scheduleTimer = setTimeout(() => {
      this.scheduleTimer = null;
      if (!this.video.paused) {
        this.playSegment(seg);
      }
    }, delayMs);
  }

  // ============================================================
  // Playback
  // ============================================================

  private playSegment(seg: TranslatedSegment): void {
    const url = seg.audioUrl!;
    const audio = this.preloaded.get(url) ?? new Audio(url);
    this.preloaded.delete(url);

    this.playingAudio = audio;
    this.playingSegment = seg;
    this.nextPlayIdx++;

    const segDuration = seg.endTime - seg.startTime;

    const doPlay = () => {
      if (this.playingAudio !== audio) return;
      // Stretch/compress the WAV to exactly fill the subtitle window
      if (audio.duration > 0 && segDuration > 0) {
        const rate = audio.duration / segDuration;
        audio.playbackRate = Math.max(RATE_MIN, Math.min(rate, RATE_MAX));
      } else {
        audio.playbackRate = 1.0;
      }
      audio.play().catch((err) => {
        console.warn('[sync] play() failed:', err);
        this.onSegmentEnded(audio);
      });
    };

    audio.addEventListener('ended', () => this.onSegmentEnded(audio), { once: true });
    audio.addEventListener('error', () => {
      if (this.playingAudio !== audio) return;
      console.warn('[sync] Audio load error for', url);
      this.onSegmentEnded(audio);
    }, { once: true });

    // Play immediately if data is ready, otherwise wait for it
    if (audio.readyState >= 2 /* HAVE_CURRENT_DATA */) {
      doPlay();
    } else {
      audio.addEventListener('canplay', doPlay, { once: true });
      if (audio.readyState === 0) audio.load();
    }
  }

  private onSegmentEnded(audio: HTMLAudioElement): void {
    if (this.playingAudio !== audio) return;
    this.playingAudio = null;
    this.playingSegment = null;
    // Schedule the next segment precisely
    this.scheduleNext(this.video.currentTime);
  }

  // ============================================================
  // Preloading
  // ============================================================

  private preloadUpcoming(currentTime: number): void {
    const horizon = currentTime + LOOKAHEAD_SECONDS;
    // Evict preloaded entries that are now in the past (behind currentTime)
    // to prevent unbounded memory growth on long videos.
    for (const [url, audio] of this.preloaded) {
      // Find the segment for this url; if it's already past, release it.
      const seg = this.segments.find(s => s.audioUrl === url);
      if (!seg || seg.endTime <= currentTime) {
        audio.src = '';
        this.preloaded.delete(url);
      }
    }
    while (this.nextEnqueueIdx < this.segments.length) {
      const seg = this.segments[this.nextEnqueueIdx]!;
      if (seg.endTime <= currentTime) {
        this.nextEnqueueIdx++;
        continue;
      }
      if (seg.startTime > horizon) break;
      if (seg.audioUrl && !this.preloaded.has(seg.audioUrl)) {
        const audio = new Audio(seg.audioUrl);
        audio.preload = 'auto';
        audio.load();
        this.preloaded.set(seg.audioUrl, audio);
      }
      this.nextEnqueueIdx++;
    }
  }

  // ============================================================
  // Reset / flush
  // ============================================================

  private stopCurrent(): void {
    if (this.playingAudio) {
      this.playingAudio.pause();
      this.playingAudio.src = '';
      this.playingAudio = null;
    }
    this.playingSegment = null;
  }

  private reset(): void {
    this.clearScheduleTimer();
    this.stopCurrent();
    for (const audio of this.preloaded.values()) {
      audio.src = '';
    }
    this.preloaded.clear();
    this.nextPlayIdx = 0;
    this.nextEnqueueIdx = 0;
  }

  private clearScheduleTimer(): void {
    if (this.scheduleTimer !== null) {
      clearTimeout(this.scheduleTimer);
      this.scheduleTimer = null;
    }
  }

  // ============================================================
  // Helpers
  // ============================================================

  /**
   * Binary search: index of the first segment whose endTime > currentTime.
   */
  private firstSegmentIdxAt(currentTime: number): number {
    const segs = this.segments;
    if (segs.length === 0) return 0;
    let lo = 0;
    let hi = segs.length - 1;
    let result = segs.length;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (segs[mid]!.endTime > currentTime) {
        result = mid;
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }
    return result;
  }
}
