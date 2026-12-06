// Shared HTTP client for the settings API.
//
// The dashboard is served by Vite and talks to the FastAPI backend through the
// dev proxy at /api. A standalone build can point VITE_API_BASE_URL at the
// backend directly. When the backend requires auth, the same token used by the
// WebSocket is sent as X-API-Key; it is kept in localStorage so a fresh tab
// does not have to ask again.

const TOKEN_KEY = 'alvin.apiKey';
const BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, status, payload) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.payload = payload;
  }
}

export function apiUrl(path) {
  return `${BASE}${path}`;
}

export function getApiToken() {
  try {
    return window.localStorage.getItem(TOKEN_KEY) || import.meta.env.VITE_API_KEY || '';
  } catch {
    return import.meta.env.VITE_API_KEY || '';
  }
}

export function setApiToken(token) {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Storage can be unavailable in private contexts; the env token still works.
  }
}

export async function apiFetch(path, options = {}) {
  const headers = { Accept: 'application/json', ...(options.headers || {}) };
  const token = getApiToken();
  if (token) headers['X-API-Key'] = token;
  if (options.body && !headers['Content-Type']) headers['Content-Type'] = 'application/json';

  let response;
  try {
    response = await fetch(apiUrl(path), { ...options, headers });
  } catch (error) {
    throw new ApiError('Cannot reach the Alvin backend. Is it running on port 8000?', 0, null);
  }

  let payload = null;
  const text = await response.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }

  if (!response.ok) {
    const detail = payload && typeof payload === 'object' ? payload.detail : null;
    let message = response.statusText || `HTTP ${response.status}`;
    if (typeof detail === 'string') message = detail;
    else if (detail && typeof detail === 'object' && detail.message) message = detail.message;
    throw new ApiError(message, response.status, payload);
  }
  return payload;
}
