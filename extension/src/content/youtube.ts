// ============================================================
// YouTube SPA navigation detection and video element finder
// ============================================================

export type VideoChangeCallback = (video: HTMLVideoElement, videoId: string) => void;
export type VideoRemovedCallback = () => void;

export class YouTubeObserver {
  private onVideoChange: VideoChangeCallback;
  private onVideoRemoved: VideoRemovedCallback;
  private currentVideoId: string | null = null;
  private videoElement: HTMLVideoElement | null = null;
  private checkInterval: ReturnType<typeof setInterval> | null = null;
  /** Prevents duplicate onVideoChange calls for the same videoId */
  private pipelineStarted = false;
  private lastUrl = '';

  // Store bound references so start() and stop() use the same function identity
  private boundHandleNavigation = this.handleNavigation.bind(this);
  private boundCheckForVideo = this.checkForVideo.bind(this);

  constructor(onVideoChange: VideoChangeCallback, onVideoRemoved: VideoRemovedCallback) {
    this.onVideoChange = onVideoChange;
    this.onVideoRemoved = onVideoRemoved;
  }

  start(): void {
    // YouTube fires 'yt-navigate-finish' on every SPA navigation
    document.addEventListener('yt-navigate-finish', this.boundHandleNavigation);

    // Poll for the video element (YouTube loads it asynchronously after navigation)
    // Also doubles as a URL-change detector — cheaper than MutationObserver on the whole DOM
    this.checkInterval = setInterval(this.boundCheckForVideo, 500);

    // Initial check for the page we're already on
    this.handleNavigation();
  }

  stop(): void {
    document.removeEventListener('yt-navigate-finish', this.boundHandleNavigation);
    if (this.checkInterval) {
      clearInterval(this.checkInterval);
      this.checkInterval = null;
    }
  }

  private handleNavigation(): void {
    const url = window.location.href;
    this.lastUrl = url;
    const videoId = extractVideoId(url);

    if (videoId === this.currentVideoId) return;  // same video, nothing to do

    this.currentVideoId = videoId;
    this.pipelineStarted = false;
    this.videoElement = null;

    if (!videoId) {
      this.onVideoRemoved();
      return;
    }
    // Video element might not be in DOM yet after SPA nav — polling will pick it up
    const video = findVideoElement();
    if (video) {
      this.videoElement = video;
      this.pipelineStarted = true;
      this.onVideoChange(video, videoId);
    }
  }

  private checkForVideo(): void {
    // Also detect URL changes that yt-navigate-finish might miss
    const url = window.location.href;
    if (url !== this.lastUrl) {
      this.handleNavigation();
      return;
    }

    if (!this.currentVideoId || this.pipelineStarted) return;

    const video = findVideoElement();
    if (video) {
      this.videoElement = video;
      this.pipelineStarted = true;
      this.onVideoChange(video, this.currentVideoId);
    }
  }
}

export function extractVideoId(url: string): string | null {
  try {
    const u = new URL(url);
    // Match youtube.com, www.youtube.com, m.youtube.com (mobile)
    if (u.hostname === 'youtube.com' || u.hostname === 'www.youtube.com' || u.hostname === 'm.youtube.com') {
      const videoId = u.searchParams.get('v');
      // Validate: YouTube IDs are exactly 11 alphanumeric/dash/underscore chars
      return videoId && /^[a-zA-Z0-9_-]{11}$/.test(videoId) ? videoId : null;
    }
  } catch {
    // ignore
  }
  return null;
}

export function findVideoElement(): HTMLVideoElement | null {
  // YouTube's main player video element
  const selectors = [
    'ytd-player video',
    '#movie_player video',
    '.html5-video-player video',
    'video.html5-main-video',
    'video',
  ];
  for (const sel of selectors) {
    const el = document.querySelector<HTMLVideoElement>(sel);
    if (el && el.src) return el;
  }
  return null;
}
