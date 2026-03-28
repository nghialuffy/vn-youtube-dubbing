// ============================================================
// Core data types shared across all extension components
// ============================================================

export interface SubtitleSegment {
  /** Start time in seconds from video beginning */
  startTime: number;
  /** End time in seconds from video beginning */
  endTime: number;
  /** Original text (usually English) */
  text: string;
}

export interface TranslatedSegment extends SubtitleSegment {
  /** Vietnamese translated text */
  translatedText: string;
  /** Whether TTS audio has been synthesized for this segment */
  audioReady?: boolean;
  /** Pre-synthesized audio URL from server (WAV) */
  audioUrl?: string;
}

export type ExtensionStatus =
  | 'idle'
  | 'loading_subtitles'
  | 'translating'
  | 'loading_models'
  | 'server_pipeline'
  | 'ready'
  | 'playing'
  | 'error';

export interface ExtensionState {
  enabled: boolean;
  status: ExtensionStatus;
  statusMessage: string;
  speakerId: number;
  /** 0-100, only relevant during model loading */
  modelLoadProgress: number;
  /** Whether Chrome AI Translator is available */
  translatorAvailable: boolean;
  /** Whether valtec ONNX is loaded (browser-side, legacy) */
  valtecReady: boolean;
  currentVideoId: string | null;
  /** Base URL of the local Python server */
  serverUrl: string;
  /** Whether to prefer server over in-browser pipeline */
  useServer: boolean;
  /** Whether the server responded to the last health check */
  serverAvailable: boolean;
  /** Whether to mute the original video audio while dubbing is active */
  muteOriginal: boolean;
}

export const DEFAULT_STATE: ExtensionState = {
  enabled: false,
  status: 'idle',
  statusMessage: 'Off',
  speakerId: 4, // Ly (nữ miền Bắc) — default
  modelLoadProgress: 0,
  translatorAvailable: false,
  valtecReady: false,
  currentVideoId: null,
  serverUrl: 'http://localhost:8000',
  useServer: true,
  serverAvailable: false,
  muteOriginal: true,
};

export interface VoiceOption {
  id: number;
  name: string;
  label: string;
}

export const VOICE_OPTIONS: VoiceOption[] = [
  { id: 0, name: 'Vinh',  label: 'Vĩnh (Nam miền Nam)' },
  { id: 1, name: 'Binh',  label: 'Bình (Nam miền Bắc)' },
  { id: 2, name: 'Tuyen', label: 'Tuyên (Nam miền Bắc)' },
  { id: 3, name: 'Doan',  label: 'Đoan (Nữ miền Nam)' },
  { id: 4, name: 'Ly',    label: 'Ly (Nữ miền Bắc)' },
  { id: 5, name: 'Ngoc',  label: 'Ngọc (Nữ miền Bắc)' },
];
