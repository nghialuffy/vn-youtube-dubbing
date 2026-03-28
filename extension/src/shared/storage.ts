// ============================================================
// chrome.storage.local wrapper with typed helpers
// ============================================================

import type { ExtensionState } from './types';
import { DEFAULT_STATE } from './types';

const STATE_KEY = 'extensionState';

export async function loadState(): Promise<ExtensionState> {
  const result = await chrome.storage.local.get(STATE_KEY);
  return { ...DEFAULT_STATE, ...(result[STATE_KEY] as Partial<ExtensionState> | undefined) };
}

export async function saveState(state: Partial<ExtensionState>): Promise<void> {
  const current = await loadState();
  const next = { ...current, ...state };
  await chrome.storage.local.set({ [STATE_KEY]: next });
}

export async function clearState(): Promise<void> {
  await chrome.storage.local.set({ [STATE_KEY]: DEFAULT_STATE });
}
