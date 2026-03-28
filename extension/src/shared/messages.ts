// ============================================================
// Typed message protocol for all extension communication
// ============================================================

import type { ExtensionState } from './types';

export type MessageType =
  // State management (popup ↔ background)
  | 'GET_STATE'
  | 'SET_ENABLED'
  | 'SET_SPEAKER'
  | 'SET_MUTE_ORIGINAL'
  | 'STATE_UPDATE'

  // Server config (popup → background)
  | 'SET_SERVER_URL'
  | 'CHECK_SERVER'
  | 'SERVER_STATUS'

  // Lifecycle
  | 'VIDEO_CHANGED'

  // Offscreen document messages
  | 'WHISPER_TRANSCRIBE'
  | 'MODEL_READY';

export interface BaseMessage {
  type: MessageType;
  tabId?: number;
}

export interface GetStateMessage extends BaseMessage { type: 'GET_STATE' }
export interface SetEnabledMessage extends BaseMessage { type: 'SET_ENABLED'; enabled: boolean }
export interface SetSpeakerMessage extends BaseMessage { type: 'SET_SPEAKER'; speakerId: number }
export interface SetMuteOriginalMessage extends BaseMessage { type: 'SET_MUTE_ORIGINAL'; muteOriginal: boolean }
export interface StateUpdateMessage extends BaseMessage { type: 'STATE_UPDATE'; state: ExtensionState }

export interface SetServerUrlMessage extends BaseMessage {
  type: 'SET_SERVER_URL';
  serverUrl: string;
}
export interface CheckServerMessage extends BaseMessage {
  type: 'CHECK_SERVER';
}
export interface ServerStatusMessage extends BaseMessage {
  type: 'SERVER_STATUS';
  available: boolean;
  ollamaReady: boolean;
  ttsReady: boolean;
  serverUrl: string;
}

export interface VideoChangedMessage extends BaseMessage {
  type: 'VIDEO_CHANGED';
  videoId: string | null;
}

export interface WhisperTranscribeMessage extends BaseMessage {
  type: 'WHISPER_TRANSCRIBE';
  target: 'offscreen';
  audioData: ArrayBuffer;
}

export interface ModelReadyMessage extends BaseMessage {
  type: 'MODEL_READY';
  modelName: string;
}

export type ExtensionMessage =
  | GetStateMessage
  | SetEnabledMessage
  | SetSpeakerMessage
  | SetMuteOriginalMessage
  | StateUpdateMessage
  | SetServerUrlMessage
  | CheckServerMessage
  | ServerStatusMessage
  | VideoChangedMessage
  | WhisperTranscribeMessage
  | ModelReadyMessage;

// ---- Helper: send message from content/popup to background ----
export function sendToBackground<T extends ExtensionMessage>(
  msg: T
): Promise<ExtensionMessage | undefined> {
  return chrome.runtime.sendMessage(msg);
}

// ---- Helper: send message to a specific tab's content script ----
export function sendToTab(
  tabId: number,
  msg: ExtensionMessage
): Promise<void> {
  return chrome.tabs.sendMessage(tabId, msg);
}
