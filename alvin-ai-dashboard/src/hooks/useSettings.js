import { useCallback, useEffect, useMemo, useState } from 'react';
import { ApiError, apiFetch, setApiToken } from '../lib/api.js';

const NUMERIC = new Set(['int', 'float']);

function initialDraft(data) {
  const draft = {};
  for (const [key, field] of Object.entries(data.fields)) {
    draft[key] = field.kind === 'secret' ? '' : field.value;
  }
  return draft;
}

function fieldDirty(field, value) {
  if (field.kind === 'secret') {
    return value === null || (typeof value === 'string' && value.length > 0);
  }
  return value !== field.value;
}

function localErrorsFor(data, draft) {
  const errors = {};
  for (const [key, field] of Object.entries(data.fields)) {
    if (!fieldDirty(field, draft[key])) continue;
    const value = draft[key];
    if (NUMERIC.has(field.kind)) {
      if (value === '' || value === null || Number.isNaN(Number(value))) {
        errors[key] = 'Enter a number.';
        continue;
      }
      const number = Number(value);
      if (field.min != null && number < field.min) errors[key] = `Minimum is ${field.min}.`;
      else if (field.max != null && number > field.max) errors[key] = `Maximum is ${field.max}.`;
    } else if (field.kind === 'select') {
      if (!field.options.some((option) => option.value === value)) {
        errors[key] = 'Pick one of the available options.';
      }
    }
  }
  return errors;
}

/**
 * Load, edit and save the backend's runtime settings.
 *
 * Values are edited as a local draft and only sent when saved. Secrets are
 * never returned by the API, so their draft starts empty: typing replaces the
 * stored value, while an explicit clear sends null.
 */
export default function useSettings() {
  const [data, setData] = useState(null);
  const [draft, setDraft] = useState({});
  const [status, setStatus] = useState('loading');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [serverErrors, setServerErrors] = useState({});
  const [warnings, setWarnings] = useState([]);
  const [toast, setToast] = useState(null);
  const [lastSaved, setLastSaved] = useState(null);
  const [testResult, setTestResult] = useState(null);
  const [testing, setTesting] = useState(false);

  const load = useCallback(async ({ quiet = false } = {}) => {
    if (!quiet) setStatus('loading');
    try {
      const payload = await apiFetch('/api/settings');
      setData(payload);
      setDraft(initialDraft(payload));
      setServerErrors({});
      setError('');
      setStatus('ready');
      return payload;
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setStatus('locked');
        setError('');
      } else {
        setStatus('error');
        setError(err.message || 'Could not load settings.');
      }
      return null;
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const dirtyKeys = useMemo(() => {
    if (!data) return [];
    return Object.keys(data.fields).filter((key) => fieldDirty(data.fields[key], draft[key]));
  }, [data, draft]);

  const errors = useMemo(() => {
    if (!data) return serverErrors;
    return { ...localErrorsFor(data, draft), ...serverErrors };
  }, [data, draft, serverErrors]);

  const setValue = useCallback((key, value) => {
    setDraft((previous) => ({ ...previous, [key]: value }));
    setServerErrors((previous) => {
      if (!(key in previous)) return previous;
      const next = { ...previous };
      delete next[key];
      return next;
    });
  }, []);

  const clearSecret = useCallback((key) => {
    setDraft((previous) => ({ ...previous, [key]: null }));
  }, []);

  const discard = useCallback(() => {
    if (!data) return;
    setDraft(initialDraft(data));
    setServerErrors({});
    setWarnings([]);
  }, [data]);

  const save = useCallback(async () => {
    if (!data) return null;
    const local = localErrorsFor(data, draft);
    if (Object.keys(local).length) {
      setServerErrors(local);
      setToast({ tone: 'error', message: 'Fix the highlighted settings before saving.' });
      return null;
    }

    const values = {};
    for (const key of dirtyKeys) {
      const field = data.fields[key];
      let value = draft[key];
      if (field.kind === 'secret' && value === '') continue;
      if (NUMERIC.has(field.kind) && value !== null) value = Number(value);
      values[key] = value;
    }
    if (!Object.keys(values).length) return null;

    setSaving(true);
    setServerErrors({});
    try {
      const result = await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({ values }),
      });
      setData(result.settings);
      setDraft(initialDraft(result.settings));
      setWarnings(result.warnings || []);
      setLastSaved(new Date());
      const count = result.updated?.length || 0;
      const restarts = result.restart_required?.length || 0;
      setToast({
        tone: result.warnings?.length ? 'warn' : 'success',
        message: `${count} setting${count === 1 ? '' : 's'} applied live${restarts ? ` · ${restarts} need a restart` : ''}.`,
      });
      return result;
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setStatus('locked');
      const fieldErrors = err?.payload?.detail?.errors;
      if (fieldErrors && typeof fieldErrors === 'object') setServerErrors(fieldErrors);
      setToast({ tone: 'error', message: err.message || 'Save failed.' });
      return null;
    } finally {
      setSaving(false);
    }
  }, [data, draft, dirtyKeys]);

  const unlock = useCallback(async (token) => {
    setApiToken(token);
    return load();
  }, [load]);

  const testBrain = useCallback(async (prompt) => {
    setTesting(true);
    setTestResult(null);
    try {
      const result = await apiFetch('/api/brain/test', {
        method: 'POST',
        body: JSON.stringify({ prompt: prompt || undefined }),
      });
      setTestResult(result);
      return result;
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setStatus('locked');
      const failure = { ok: false, error: err.message || 'Brain test failed.' };
      setTestResult(failure);
      return failure;
    } finally {
      setTesting(false);
    }
  }, []);

  return {
    data,
    draft,
    status,
    error,
    errors,
    dirtyKeys,
    dirtyCount: dirtyKeys.length,
    hasDirty: dirtyKeys.length > 0,
    saving,
    warnings,
    toast,
    lastSaved,
    testResult,
    testing,
    load,
    refresh: () => load({ quiet: true }),
    setValue,
    clearSecret,
    discard,
    save,
    unlock,
    testBrain,
    dismissToast: () => setToast(null),
    clearWarnings: () => setWarnings([]),
  };
}
