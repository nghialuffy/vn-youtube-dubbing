// ============================================================
// Background Service Worker
// - Tracks per-tab extension state
// - Relays state updates between content script and popup
// - Checks local Python server health
// ============================================================

import { loadState, saveState } from '../shared/storage';
import type {
  ExtensionMessage,
  ServerStatusMessage,
  StateUpdateMessage,
} from '../shared/messages';
import type { ExtensionState } from '../shared/types';
import { DEFAULT_STATE } from '../shared/types';

// ---- Server health check ----

async function checkServerHealth(
  serverUrl: string
): Promise<{ available: boolean; ollamaReady: boolean; ttsReady: boolean }> {
  try {
    const resp = await fetch(`${serverUrl}/health`, {
      signal: AbortSignal.timeout(3000),
    });
    if (!resp.ok) return { available: false, ollamaReady: false, ttsReady: false };
    const data = (await resp.json()) as { status: string; ollama: boolean; tts_ready: boolean };
    return {
      available: data.status === 'ok',
      ollamaReady: data.ollama === true,
      ttsReady: data.tts_ready === true,
    };
  } catch {
    return { available: false, ollamaReady: false, ttsReady: false };
  }
}

// ---- Per-tab state cache ----

const tabStates = new Map<number, ExtensionState>();

async function getTabState(tabId: number): Promise<ExtensionState> {
  if (!tabStates.has(tabId)) {
    const stored = await loadState();
    tabStates.set(tabId, {
      ...stored,
      status: 'idle',
      statusMessage: stored.enabled ? 'Ready' : 'Off',
      modelLoadProgress: 0,
      currentVideoId: null,
    });
  }
  return tabStates.get(tabId)!;
}

/** Persistent fields that warrant a chrome.storage.local write */
const PERSISTENT_KEYS: Array<keyof ExtensionState> = ['enabled', 'speakerId', 'serverUrl', 'useServer', 'muteOriginal'];

async function updateTabState(
  tabId: number,
  patch: Partial<ExtensionState>,
  persist = false,
): Promise<void> {
  const current = await getTabState(tabId);
  const next = { ...current, ...patch };
  tabStates.set(tabId, next);

  // Only hit chrome.storage.local when a persistent setting actually changed
  const shouldPersist =
    persist ||
    PERSISTENT_KEYS.some((k) => patch[k] !== undefined && patch[k] !== current[k]);

  if (shouldPersist) {
    await saveState({
      enabled: next.enabled,
      speakerId: next.speakerId,
      serverUrl: next.serverUrl,
      useServer: next.useServer,
      muteOriginal: next.muteOriginal,
    });
  }

  const update: StateUpdateMessage = { type: 'STATE_UPDATE', state: next };
  try { await chrome.tabs.sendMessage(tabId, update); } catch { /* content script may not be ready */ }
  try { await chrome.runtime.sendMessage(update); } catch { /* popup may be closed */ }
}

// ---- Message routing ----

chrome.runtime.onMessage.addListener(
  (message: ExtensionMessage, sender, sendResponse) => {
    handleMessage(message, sender).then(sendResponse).catch((err) => {
      console.error('[background] Error handling message:', message.type, err);
      sendResponse({ error: String(err) });
    });
    return true;
  }
);

async function handleMessage(
  message: ExtensionMessage,
  sender: chrome.runtime.MessageSender
): Promise<unknown> {
  // Prefer sender.tab.id (verified by Chrome) — only fall back to message.tabId
  // for messages from the popup/background itself (which have no sender.tab).
  const tabId = sender.tab?.id ?? message.tabId;

  switch (message.type) {
    case 'GET_STATE': {
      if (tabId) return getTabState(tabId);
      return loadState();
    }

    case 'SET_ENABLED': {
      if (!tabId) return;
      await updateTabState(tabId, {
        enabled: message.enabled,
        status: message.enabled ? 'loading_subtitles' : 'idle',
        statusMessage: message.enabled ? 'Starting…' : 'Off',
      });
      break;
    }

    case 'SET_SPEAKER': {
      if (!tabId) return;
      await updateTabState(tabId, { speakerId: message.speakerId });
      break;
    }

    case 'SET_MUTE_ORIGINAL': {
      if (!tabId) return;
      await updateTabState(tabId, { muteOriginal: message.muteOriginal });
      break;
    }

    case 'SET_SERVER_URL': {
      if (!tabId) return;
      const health = await checkServerHealth(message.serverUrl);
      await updateTabState(tabId, {
        serverUrl: message.serverUrl,
        serverAvailable: health.available,
      });
      const statusMsg: ServerStatusMessage = {
        type: 'SERVER_STATUS',
        available: health.available,
        ollamaReady: health.ollamaReady,
        ttsReady: health.ttsReady,
        serverUrl: message.serverUrl,
      };
      try { await chrome.runtime.sendMessage(statusMsg); } catch { /* popup closed */ }
      break;
    }

    case 'CHECK_SERVER': {
      let serverUrl = DEFAULT_STATE.serverUrl;
      if (tabId) {
        const state = await getTabState(tabId);
        serverUrl = state.serverUrl;
      } else {
        const stored = await loadState();
        serverUrl = stored.serverUrl;
      }
      const health = await checkServerHealth(serverUrl);
      if (tabId) {
        await updateTabState(tabId, { serverAvailable: health.available });
      }
      const statusMsg: ServerStatusMessage = {
        type: 'SERVER_STATUS',
        available: health.available,
        ollamaReady: health.ollamaReady,
        ttsReady: health.ttsReady,
        serverUrl,
      };
      try { await chrome.runtime.sendMessage(statusMsg); } catch { /* popup closed */ }
      return statusMsg;
    }

    case 'VIDEO_CHANGED': {
      if (tabId) {
        await updateTabState(tabId, {
          currentVideoId: message.videoId,
          status: 'loading_subtitles',
          statusMessage: 'Loading subtitles…',
        });
      }
      break;
    }

    case 'STATE_UPDATE': {
      if (tabId) {
        const current = await getTabState(tabId);
        const patch = message.state;
        tabStates.set(tabId, {
          ...current,
          status: patch.status ?? current.status,
          statusMessage: patch.statusMessage ?? current.statusMessage,
          modelLoadProgress: patch.modelLoadProgress ?? current.modelLoadProgress,
          currentVideoId: patch.currentVideoId ?? current.currentVideoId,
          serverAvailable: patch.serverAvailable ?? current.serverAvailable,
        });
      }
      try { await chrome.runtime.sendMessage(message); } catch { /* popup closed */ }
      break;
    }

    default:
      break;
  }
  return undefined;
}

// ---- Tab lifecycle cleanup ----

chrome.tabs.onRemoved.addListener((tabId) => {
  tabStates.delete(tabId);
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {
  if (changeInfo.url) {
    const existing = tabStates.get(tabId);
    if (existing) {
      tabStates.set(tabId, {
        ...existing,
        status: existing.enabled ? 'loading_subtitles' : 'idle',
        statusMessage: existing.enabled ? 'Loading subtitles…' : 'Off',
        modelLoadProgress: 0,
        currentVideoId: null,
      });
    }
  }
});

chrome.runtime.onInstalled.addListener(() => {
  // Extension installed/updated — nothing to log
});

