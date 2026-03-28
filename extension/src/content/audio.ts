// ============================================================
// Audio controller: mute/restore the original video audio
// ============================================================

export class AudioController {
  private video: HTMLVideoElement;
  private audioCtx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private source: MediaElementAudioSourceNode | null = null;
  private mutedByVolume = false;
  private savedVolume = 1;

  constructor(video: HTMLVideoElement) {
    this.video = video;
  }

  /** Mute the original video audio */
  mute(): void {
    // Strategy 1: Web Audio API gain control (cleanest)
    try {
      if (!this.audioCtx) {
        this.audioCtx = new AudioContext();
        this.source = this.audioCtx.createMediaElementSource(this.video);
        this.gainNode = this.audioCtx.createGain();
        this.source.connect(this.gainNode);
        this.gainNode.connect(this.audioCtx.destination);
      }
      this.gainNode!.gain.value = 0;
      return;
    } catch (err) {
      console.warn('[audio] Web Audio API mute failed (CORS?), falling back to volume=0:', err);
    }

    // Strategy 2: set video volume to 0
    this.savedVolume = this.video.volume;
    this.video.volume = 0;
    this.mutedByVolume = true;
  }

  /** Restore original audio */
  restore(): void {
    if (this.gainNode) {
      this.gainNode.gain.value = 1;
    }
    if (this.mutedByVolume) {
      this.video.volume = this.savedVolume;
      this.mutedByVolume = false;
    }
  }

  /**
   * Toggle mute on or off without tearing down the audio graph.
   * Safe to call at any time while dubbing is active.
   */
  setMuted(muted: boolean): void {
    if (muted) {
      this.mute();
    } else {
      this.restore();
    }
  }

  /** Fully tear down audio nodes (call when extension disabled or video changes) */
  dispose(): void {
    try {
      if (this.source) {
        this.source.disconnect();
        this.source = null;
      }
      if (this.gainNode) {
        this.gainNode.disconnect();
        this.gainNode = null;
      }
      if (this.audioCtx) {
        void this.audioCtx.close();
        this.audioCtx = null;
      }
    } catch {
      // ignore
    }
    if (this.mutedByVolume) {
      this.video.volume = this.savedVolume;
      this.mutedByVolume = false;
    }
  }
}
