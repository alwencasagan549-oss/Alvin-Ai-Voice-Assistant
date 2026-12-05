import { useCallback, useEffect, useRef, useState } from 'react';

// Read-only backend health for the configuration dashboard. The dashboard never
// opens the voice WebSocket: it only displays what the backend reports.
const configuredApi = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
const configuredWs = (import.meta.env.VITE_WS_URL || '').trim();

const API_ROOT = configuredApi || '/api';
const HEALTH_URL = API_ROOT.endsWith('/api') ? `${API_ROOT}/health` : `${API_ROOT}/api/health`;

function normalizeWsUrl(raw) {
  if (!raw) return '';
  const trimmed = String(raw).trim();
  if (trimmed.startsWith('ws://') || trimmed.startsWith('wss://')) return trimmed;
  if (trimmed.startsWith('https://')) return `wss://${trimmed.slice(8)}`;
  if (trimmed.startsWith('http://')) return `ws://${trimmed.slice(7)}`;
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${scheme}//${trimmed}`;
}

function deriveWsUrl() {
  if (configuredWs) return normalizeWsUrl(configuredWs);
  if (configuredApi) {
    return normalizeWsUrl(`${configuredApi.replace(/\/api$/, '')}/ws/transcribe`);
  }
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${scheme}//${window.location.host}/ws/transcribe`;
}

export default function useHealth() {
  const [serverStatus, setServerStatus] = useState('checking');
  const [serverHealth, setServerHealth] = useState(null);
  const mountedRef = useRef(true);

  const fetchHealth = useCallback(async () => {
    try {
      const response = await fetch(HEALTH_URL, { cache: 'no-store' });
      if (!response.ok) throw new Error(`Health endpoint returned HTTP ${response.status}`);
      const data = await response.json();
      if (!mountedRef.current) return;
      setServerHealth(data);
      setServerStatus('online');
    } catch {
      if (!mountedRef.current) return;
      setServerStatus('offline');
      setServerHealth(null);
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    fetchHealth();
    const interval = window.setInterval(fetchHealth, 15000);
    return () => {
      mountedRef.current = false;
      window.clearInterval(interval);
    };
  }, [fetchHealth]);

  return { serverStatus, serverHealth, fetchHealth, wsUrl: deriveWsUrl() };
}
