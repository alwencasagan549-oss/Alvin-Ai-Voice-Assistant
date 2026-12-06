import { useEffect, useState } from 'react';
import { ApiError, apiFetch } from '../lib/api.js';

/**
 * Poll the backend's rolling turn telemetry.
 *
 * The server keeps counters and bounded sample deques in memory; this hook
 * mirrors them for the monitor cards. Polling is deliberately slow (5 s) —
 * it is a dashboard, not an audio path.
 */
export default function useMetrics(intervalMs = 5000) {
  const [snapshot, setSnapshot] = useState(null);
  const [error, setError] = useState('');
  const [updatedAt, setUpdatedAt] = useState(null);

  useEffect(() => {
    let cancelled = false;
    let timer;

    const poll = async () => {
      try {
        const data = await apiFetch('/api/metrics');
        if (cancelled) return;
        setSnapshot(data);
        setUpdatedAt(new Date());
        setError('');
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) setError('auth');
        else setError(err.message || 'Metrics unavailable.');
      } finally {
        if (!cancelled) timer = window.setTimeout(poll, intervalMs);
      }
    };

    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [intervalMs]);

  return { snapshot, error, updatedAt };
}
