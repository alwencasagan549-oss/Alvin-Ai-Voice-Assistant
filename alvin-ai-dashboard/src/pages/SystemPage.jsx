import { useState } from 'react';
import Icon from '../components/Icon.jsx';
import { apiUrl } from '../lib/api.js';
import {
  EmptyState,
  SectionCard,
  SettingRow,
  StatTile,
  StatusPill,
  Tag,
} from '../components/ui.jsx';

function formatUptime(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const total = Math.max(0, Math.round(seconds));
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (days) return `${days}d ${hours}h`;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${total % 60}s`;
  return `${total}s`;
}

function formatWhen(epochSeconds) {
  if (!Number.isFinite(epochSeconds)) return '—';
  return new Date(epochSeconds * 1000).toLocaleString([], {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export default function SystemPage({ settings, api, metrics }) {
  const { data, draft, errors, lastSaved } = settings;
  const [copied, setCopied] = useState(false);
  if (!data) return null;

  const snapshot = metrics.snapshot;
  const counters = snapshot?.counters || {};
  const health = api.serverHealth;
  const providerChain = data.providers.providers
    .filter((provider) => provider.enabled && provider.configured)
    .map((provider) => provider.label)
    .join(' → ') || 'No provider ready';
  const activeProvider = data.providers.providers.find((provider) => provider.id === data.providers.active);

  const row = (key) => (
    <SettingRow
      key={key}
      field={data.fields[key]}
      value={draft[key]}
      error={errors[key]}
      onChange={(value) => settings.setValue(key, value)}
      onClear={() => settings.clearSecret(key)}
    />
  );

  async function copyHealth() {
    try {
      await navigator.clipboard.writeText(JSON.stringify(health || { status: api.serverStatus }, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="page-stack">
      <header className="page-head">
        <div>
          <p className="eyebrow">SYSTEM SETTINGS / SYSTEM</p>
          <h1>Runtime <span>&amp; security</span></h1>
          <p className="page-subtitle">Connection limits, credentials, logging and the live health of the backend.</p>
        </div>
        <div className="page-actions">
          <StatusPill tone={health ? 'online' : 'offline'}>{health ? 'API HEALTHY' : 'API OFFLINE'}</StatusPill>
          <button type="button" className="ghost-button" onClick={api.fetchHealth}>
            <Icon name="refresh" size={14} /> Refresh health
          </button>
        </div>
      </header>

      <div className="stat-grid">
        <StatTile label="Uptime" value={formatUptime(snapshot?.uptime_sec)} detail={`Revision ${data.revision}`} />
        <StatTile
          label="Connections"
          value={Number.isFinite(snapshot?.connections) ? String(snapshot.connections).padStart(2, '0') : '—'}
          detail={`of ${snapshot?.max_connections ?? health?.max_connections ?? '—'} accepted`}
        />
        <StatTile label="Brain turns" value={(counters.llm_turns || 0).toLocaleString()} detail={`${counters.llm_errors || 0} failed · ${counters.llm_fallbacks || 0} fallback`} />
        <StatTile label="Speech turns" value={(counters.stt_turns || 0).toLocaleString()} detail={`${counters.stt_errors || 0} failed · ${counters.intent_matches || 0} commands`} />
      </div>

      <div className="settings-grid">
        <SectionCard
          icon={<Icon name="server" size={17} />}
          title="Connection limits"
          description="Protects the audio loop from overload."
        >
          <div className="setting-rows">
            {['max_connections', 'transcription_queue_maxsize', 'audio_worker_threads', 'max_frame_size'].map(row)}
          </div>
        </SectionCard>

        <SectionCard
          icon={<Icon name="shield" size={17} />}
          title="Security"
          description="The same token guards the WebSocket and the settings API."
          aside={<Tag tone={draft.api_key ? 'good' : 'warn'}>{draft.api_key ? 'auth on' : 'auth off'}</Tag>}
        >
          <div className="setting-rows">{row('api_key')}</div>
          <div className="inline-note">
            <Icon name="lock" size={14} />
            With no key, anyone who can reach this machine can start a voice session. Set a key and
            give the dashboard the same value in <code>VITE_API_KEY</code>.
          </div>
        </SectionCard>
      </div>

      <SectionCard
        icon={<Icon name="terminal" size={17} />}
        title="Diagnostics"
        description="Logging and the current environment."
        aside={<Tag tone="dim">rev {data.revision}</Tag>}
      >
        <div className="setting-rows">
          {['log_level', 'debug'].map(row)}
        </div>
        <dl className="facts-grid">
          <div><dt>HTTP health</dt><dd><code>{apiUrl('/api/health')}</code></dd></div>
          <div><dt>Settings API</dt><dd><code>{apiUrl('/api/settings')}</code></dd></div>
          <div><dt>WebSocket</dt><dd><code>{api.wsUrl}</code></dd></div>
          <div><dt>Env file</dt><dd><code>{data.env_file}</code></dd></div>
          <div><dt>Active brain</dt><dd>{activeProvider ? `${activeProvider.label} · ${activeProvider.model}` : 'None'}</dd></div>
          <div><dt>Fallback chain</dt><dd>{providerChain}</dd></div>
          <div><dt>STT primary</dt><dd>{health?.provider === 'cloudflare' ? 'Cloudflare STT' : 'Groq'} · {health?.model || 'unknown'}</dd></div>
          <div><dt>TTS voice</dt><dd>{health?.tts_voice || draft.tts_voice}</dd></div>
          <div><dt>Sample rate</dt><dd>{health?.sample_rate ? `${health.sample_rate / 1000} kHz` : 'unknown'}</dd></div>
          <div><dt>Last saved</dt><dd>{lastSaved ? lastSaved.toLocaleTimeString() : 'No changes this session'}</dd></div>
        </dl>
        <div className="diagnostic-actions">
          <button type="button" className="ghost-button" onClick={copyHealth}>
            <Icon name="copy" size={14} /> {copied ? 'Copied' : 'Copy health JSON'}
          </button>
          <button type="button" className="ghost-button" onClick={settings.refresh}>
            <Icon name="refresh" size={14} /> Reload settings
          </button>
        </div>
        <div className="inline-note">
          <Icon name="info" size={14} />
          Host and port are launch-time arguments. Change them in <code>run-all.py</code> or the start script.
        </div>
      </SectionCard>

      <SectionCard
        icon={<Icon name="alert" size={17} />}
        title="Recent failures"
        description="STT and brain errors recorded since the server started."
        aside={<Tag tone={snapshot?.errors?.length ? 'warn' : 'dim'}>{snapshot?.errors?.length || 0}</Tag>}
      >
        {snapshot?.errors?.length ? (
          <ul className="error-list">
            {snapshot.errors.map((error, index) => (
              <li key={`${error.t}-${index}`}>
                <span className="error-source">{error.source}</span>
                <span className="error-message">{error.message}</span>
                <time>{formatWhen(error.t)}</time>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState icon="check" title="No failures recorded">The backend has not logged a speech or brain error since it started.</EmptyState>
        )}
      </SectionCard>
    </div>
  );
}
