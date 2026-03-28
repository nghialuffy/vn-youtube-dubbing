// ============================================================
// Popup UI controller
// Handles: toggle, voice selector, mute control, status display, server config
// ============================================================

import type { ExtensionMessage, ServerStatusMessage } from '../shared/messages';
import { sendToBackground } from '../shared/messages';
import type { ExtensionState } from '../shared/types';

// ---- DOM refs ----
const enableToggle = document.getElementById('enableToggle') as HTMLInputElement;
const muteOriginalToggle = document.getElementById('muteOriginalToggle') as HTMLInputElement;
const statusDot = document.getElementById('statusDot') as HTMLElement;
const statusText = document.getElementById('statusText') as HTMLElement;
const progressRow = document.getElementById('progressRow') as HTMLElement;
const progressFill = document.getElementById('progressFill') as HTMLElement;
const progressLabel = document.getElementById('progressLabel') as HTMLElement;
const voiceSelect = document.getElementById('voiceSelect') as HTMLSelectElement;
const aiNotice = document.getElementById('aiNotice') as HTMLElement;

// Server section
const serverDot = document.getElementById('serverDot') as HTMLElement;
const serverStatusText = document.getElementById('serverStatusText') as HTMLElement;
const recheckBtn = document.getElementById('recheckBtn') as HTMLButtonElement;
const serverUrlInput = document.getElementById('serverUrlInput') as HTMLInputElement;
const useServerToggle = document.getElementById('useServerToggle') as HTMLInputElement;
const activeMode = document.getElementById('activeMode') as HTMLElement;

// ---- Status → UI mapping ----
type DotClass = 'idle' | 'loading' | 'active' | 'error';

function statusToDot(status: ExtensionState['status']): DotClass {
  switch (status) {
    case 'idle': return 'idle';
    case 'loading_subtitles':
    case 'translating':
    case 'loading_models':
    case 'server_pipeline': return 'loading';
    case 'ready':
    case 'playing': return 'active';
    case 'error': return 'error';
  }
}

function applyState(state: ExtensionState): void {
  // Toggle
  enableToggle.checked = state.enabled;

  // Mute original checkbox
  muteOriginalToggle.checked = state.muteOriginal ?? true;

  // Status dot
  const dotClass = statusToDot(state.status);
  statusDot.className = `status-dot ${dotClass}`;
  statusText.textContent = state.statusMessage;

  // Voice selector
  voiceSelect.value = String(state.speakerId);

  // Model load progress
  if (state.status === 'loading_models' && state.modelLoadProgress < 100) {
    progressRow.style.display = 'flex';
    const pct = Math.max(0, Math.min(100, state.modelLoadProgress));
    progressFill.style.width = `${pct}%`;
    progressLabel.textContent = `${pct}%`;
  } else {
    progressRow.style.display = 'none';
  }

  // Chrome AI availability notice (only show if in local mode without Chrome AI)
  aiNotice.style.display = (
    state.enabled && !state.translatorAvailable && !state.useServer
  ) ? 'block' : 'none';

  // Server section
  serverUrlInput.value = state.serverUrl ?? 'http://localhost:8000';
  useServerToggle.checked = state.useServer ?? true;
  applyServerStatus(state.serverAvailable ?? false, null, null);

  // Footer mode label
  updateModeLabel(state);
}

function applyServerStatus(
  available: boolean,
  ollamaReady: boolean | null,
  _ttsReady: boolean | null
): void {
  if (available) {
    serverDot.className = 'server-dot online';
    const ollamaStr = ollamaReady === false ? ' (Ollama offline)' : '';
    serverStatusText.textContent = `Connected${ollamaStr}`;
  } else {
    serverDot.className = 'server-dot offline';
    serverStatusText.textContent = 'Server offline';
  }
}

function setServerChecking(): void {
  serverDot.className = 'server-dot checking';
  serverStatusText.textContent = 'Checking…';
}

function updateModeLabel(state: ExtensionState): void {
  if (!state.enabled) {
    activeMode.textContent = 'Off';
    return;
  }
  if (state.useServer && state.serverAvailable) {
    activeMode.textContent = 'Server mode';
  } else if (state.translatorAvailable) {
    activeMode.textContent = 'Browser AI mode';
  } else {
    activeMode.textContent = 'Web Speech fallback';
  }
}

// ---- Event handlers ----

async function getActiveTabId(): Promise<number | undefined> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab?.id;
}

enableToggle.addEventListener('change', async () => {
  const enabled = enableToggle.checked;
  const tabId = await getActiveTabId();
  await sendToBackground({ type: 'SET_ENABLED', enabled, tabId });
});

voiceSelect.addEventListener('change', async () => {
  const speakerId = parseInt(voiceSelect.value, 10);
  const tabId = await getActiveTabId();
  await sendToBackground({ type: 'SET_SPEAKER', speakerId, tabId });
});

muteOriginalToggle.addEventListener('change', async () => {
  const muteOriginal = muteOriginalToggle.checked;
  const tabId = await getActiveTabId();
  await sendToBackground({ type: 'SET_MUTE_ORIGINAL', muteOriginal, tabId });
});

recheckBtn.addEventListener('click', async () => {
  setServerChecking();
  const tabId = await getActiveTabId();
  await sendToBackground({ type: 'CHECK_SERVER', tabId });
});

// Debounce URL input changes
let urlDebounce: ReturnType<typeof setTimeout> | null = null;
serverUrlInput.addEventListener('input', () => {
  if (urlDebounce) clearTimeout(urlDebounce);
  urlDebounce = setTimeout(async () => {
    const serverUrl = serverUrlInput.value.trim();
    if (!serverUrl) return;
    // Validate URL format before sending — prevents confusing "Server offline"
    // error when the user has simply typed an invalid URL.
    try { new URL(serverUrl); } catch { return; }
    setServerChecking();
    const tabId = await getActiveTabId();
    await sendToBackground({ type: 'SET_SERVER_URL', serverUrl, tabId });
  }, 600);
});

useServerToggle.addEventListener('change', async () => {
  const serverUrl = serverUrlInput.value.trim() || 'http://localhost:8000';
  setServerChecking();
  const tabId = await getActiveTabId();
  await sendToBackground({ type: 'SET_SERVER_URL', serverUrl, tabId });
});

// ---- Listen for state updates from background ----

chrome.runtime.onMessage.addListener((message: ExtensionMessage) => {
  if (message.type === 'STATE_UPDATE') {
    applyState(message.state);
  }
  if (message.type === 'SERVER_STATUS') {
    const msg = message as ServerStatusMessage;
    applyServerStatus(msg.available, msg.ollamaReady, msg.ttsReady);
  }
});

// ---- Initial load ----

async function init(): Promise<void> {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) return;

    const response = await chrome.tabs.sendMessage(tab.id, { type: 'GET_STATE' });
    if (response && 'status' in response) {
      applyState(response as ExtensionState);
    } else {
      // Fallback: ask background directly
      const state = await sendToBackground({ type: 'GET_STATE', tabId: tab.id });
      if (state && 'status' in (state as object)) {
        applyState(state as unknown as ExtensionState);
      }
    }

    // Trigger a server health check on popup open
    setServerChecking();
    await sendToBackground({ type: 'CHECK_SERVER', tabId: tab.id });
  } catch {
    // Content script not injected yet (non-YouTube tab)
    statusDot.className = 'status-dot idle';
    statusText.textContent = 'Open a YouTube video';
    enableToggle.disabled = true;
    // Still check server availability
    setServerChecking();
    await sendToBackground({ type: 'CHECK_SERVER' });
  }
}

init().catch(console.error);
