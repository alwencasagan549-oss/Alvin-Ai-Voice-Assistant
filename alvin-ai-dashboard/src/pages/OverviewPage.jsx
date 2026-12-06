import Icon from '../components/Icon.jsx';
import LatencyChart from '../components/LatencyChart.jsx';
import { SectionCard, StatTile, StatusPill, Tag } from '../components/ui.jsx';

function formatMs(value) {
  if (!Number.isFinite(value)) return '—';
  return value >= 1000 ? `${(value / 1000).toFixed(1)}s` : `${Math.round(value)}ms`;
}

function formatUptime(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (hours >= 24) return `${Math.floor(hours / 24)}d ${hours % 24}h`;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${total % 60}s`;
  return `${total}s`;
}

function formatClock(epochSeconds) {
  if (!Number.isFinite(epochSeconds)) return '';
  return new Date(epochSeconds * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function PipelineRow({ number, title, description, state, tone = 'dim' }) {
  return (
    <div className="pipeline-row">
      <span className="pipeline-number">{number}</span>
      <div className="pipeline-copy">
        <strong>{title}</strong>
        <span>{description}</span>
      </div>
      <Tag tone={tone}>{state}</Tag>
    </div>
  );
}

export default function OverviewPage({ api, metrics, settings, navigate }) {
  const snapshot = metrics.snapshot;
  const counters = snapshot?.counters || {};
  const health = api.serverHealth;
  const providers = settings.data?.providers;
  const activeProvider = providers?.providers?.find((provider) => provider.id === providers.active);
  const okSamples = (snapshot?.llm?.samples || []).filter((sample) => sample.ok);
  const avgFirst = okSamples.length
    ? okSamples.reduce((sum, sample) => sum + sample.ms, 0) / okSamples.length
    : null;
  const lastLlm = snapshot?.llm?.last;
  const lastStt = snapshot?.stt?.last;
  const llmTurns = counters.llm_turns || 0;
  const llmErrors = counters.llm_errors || 0;
  const successRate = llmTurns + llmErrors ? (llmTurns / (llmTurns + llmErrors)) * 100 : null;
  const sttTurns = counters.stt_turns || 0;
  const sttErrors = counters.stt_errors || 0;
  const connections = snapshot?.connections ?? health?.active_connections;
  const maxConnections = snapshot?.max_connections ?? health?.max_connections;
  const errors = snapshot?.errors || [];
  const test = settings.testResult;

  return (
    <div className="page-stack">
      <header className="page-head">
        <div>
          <p className="eyebrow">SYSTEM SETTINGS / OVERVIEW</p>
          <h1>Alvin <span>control plane</span></h1>
          <p className="page-subtitle">Switch the brain, tune the voice, and watch every turn from one place.</p>
        </div>
        <div className="page-actions">
          <StatusPill tone={api.serverStatus === 'online' ? 'online' : api.serverStatus === 'checking' ? 'checking' : 'offline'}>
            {api.serverStatus === 'online' ? 'API ONLINE' : api.serverStatus === 'checking' ? 'CHECKING API' : 'API OFFLINE'}
          </StatusPill>
        </div>
      </header>

      <section className="overview-hero">
        <div className="overview-hero-copy">
          <span className="live-eyebrow"><span className="pulse-dot" /> LIVE CONFIGURATION</span>
          <h2>{activeProvider ? `${activeProvider.label} is thinking.` : 'Choose a brain to get started.'}</h2>
          <p>
            Every control below applies on the next turn and is written back to <code>.env</code>,
            so the assistant comes back the same way after a restart.
          </p>
          <div className="chip-row">
            <span className="chip"><Icon name="brain" size={13} /> {activeProvider?.label || 'No brain'}</span>
            <span className="chip"><Icon name="cpu" size={13} /> {activeProvider?.model || health?.llm?.model || 'model not set'}</span>
            <span className="chip"><Icon name="volume" size={13} /> {health?.tts_voice || settings.data?.fields?.tts_voice?.value || 'voice'}</span>
            <span className="chip"><Icon name="mic" size={13} /> wake: {health?.intents?.wake_words?.join(', ') || settings.data?.fields?.wake_words?.value || '—'}</span>
          </div>
          <div className="hero-actions">
            <button type="button" className="primary-button" onClick={() => navigate('brain')}>
              <Icon name="brain" size={15} /> Configure brain
            </button>
            <button type="button" className="ghost-button" onClick={() => settings.testBrain()} disabled={settings.testing}>
              <Icon name="test" size={14} /> {settings.testing ? 'Testing…' : 'Test brain'}
            </button>
            <button type="button" className="ghost-button" onClick={() => navigate('system')}>
              <Icon name="shield" size={14} /> System
            </button>
          </div>
          {test && (
            <div className={`test-result ${test.ok ? 'ok' : 'bad'}`}>
              <Icon name={test.ok ? 'check' : 'alert'} size={15} />
              <div>
                <strong>{test.ok ? `Replied via ${test.provider}` : 'Brain test failed'}</strong>
                <span>{test.ok ? `“${test.reply}” · ${formatMs(test.latency_ms)} · ${test.model || 'model'}` : test.error}</span>
              </div>
            </div>
          )}
        </div>
        <div className="overview-hero-panel">
          <div className="hero-panel-label">ACTIVE ROUTE</div>
          <div className="route-line">
            <span className="route-node">VAD</span>
            <span className="route-arrow">›</span>
            <span className="route-node">{health?.provider === 'cloudflare' ? 'CF STT' : 'GROQ'}</span>
            <span className="route-arrow">›</span>
            <span className="route-node strong">{activeProvider?.id?.toUpperCase() || 'LLM'}</span>
            <span className="route-arrow">›</span>
            <span className="route-node">TTS</span>
          </div>
          <dl className="hero-facts">
            <div><dt>Fallback chain</dt><dd>{providers?.providers?.filter((provider) => provider.enabled && provider.configured).map((provider) => provider.label).join(' → ') || 'None configured'}</dd></div>
            <div><dt>Wake word</dt><dd>{health?.intents?.wake_word_required ? 'Required' : 'Optional'}</dd></div>
            <div><dt>History</dt><dd>{health?.max_llm_history ?? '—'} messages</dd></div>
            <div><dt>Uptime</dt><dd>{formatUptime(snapshot?.uptime_sec)}</dd></div>
          </dl>
        </div>
      </section>

      <div className="stat-grid">
        <StatTile
          label="Brain turns"
          value={llmTurns.toLocaleString()}
          detail={`${llmErrors} failed · ${counters.llm_fallbacks || 0} fallback${(counters.llm_fallbacks || 0) === 1 ? '' : 's'}`}
          tone={llmErrors ? 'warn' : 'default'}
        />
        <StatTile
          label="First sentence"
          value={avgFirst != null ? formatMs(avgFirst) : '—'}
          detail={lastLlm ? `latest ${formatMs(lastLlm.ms)} · total ${formatMs(lastLlm.total_ms)}` : 'Waiting for a turn'}
        />
        <StatTile
          label="Hearing"
          value={lastStt ? formatMs(lastStt.ms) : '—'}
          detail={lastStt ? `${lastStt.model}${lastStt.audio_sec ? ` · ${lastStt.audio_sec}s audio` : ''}` : `${sttTurns} transcript${sttTurns === 1 ? '' : 's'} · ${sttErrors} failed`}
        />
        <StatTile
          label="Live sessions"
          value={Number.isFinite(connections) ? String(connections).padStart(2, '0') : '—'}
          detail={`of ${maxConnections ?? '—'} allowed · ${successRate != null ? `${Math.round(successRate)}% brain success` : 'no turns yet'}`}
        />
      </div>

      <div className="overview-grid wide-left">
        <LatencyChart samples={snapshot?.llm?.samples || []} />

        <SectionCard
          icon={<Icon name="activity" size={17} />}
          title="Pipeline"
          description="The four stages that answer every request."
          aside={<Tag tone="dim">4 stages</Tag>}
          className="pipeline-card"
        >
          <div className="pipeline-rows">
            <PipelineRow number="01" title="Voice activity" description="Silero VAD · 32 ms frames" state="ready" tone="dim" />
            <PipelineRow number="02" title="Speech to text" description={`${health?.provider === 'cloudflare' ? 'Cloudflare STT' : 'Groq'} · ${health?.model || 'awaiting /health'}`} state="online" tone="good" />
            <PipelineRow number="03" title="Brain" description={activeProvider ? `${activeProvider.label} · ${activeProvider.model}` : 'No provider configured'} state={activeProvider ? 'active' : 'none'} tone={activeProvider ? 'good' : 'warn'} />
            <PipelineRow number="04" title="Voice out" description={`edge-tts · ${health?.tts_voice || 'voice'}`} state="ready" tone="dim" />
          </div>
          <div className="pipeline-foot">
            <span><Icon name="clock" size={13} /> {formatClock(lastLlm?.t) || 'No turns yet'}</span>
            <button type="button" className="link-button" onClick={() => navigate('voice')}>Tune voice <Icon name="arrow" size={13} /></button>
          </div>
        </SectionCard>
      </div>

      {errors.length > 0 && (
        <SectionCard
          icon={<Icon name="alert" size={17} />}
          title="Recent failures"
          description="Newest first, bounded to the last 30 events."
          aside={<Tag tone="warn">{errors.length}</Tag>}
        >
          <ul className="error-list">
            {errors.slice(0, 6).map((error, index) => (
              <li key={`${error.t}-${index}`}>
                <span className="error-source">{error.source}</span>
                <span className="error-message">{error.message}</span>
                <time>{formatClock(error.t)}</time>
              </li>
            ))}
          </ul>
          {errors.length > 6 && <button type="button" className="link-button" onClick={() => navigate('system')}>View all in System</button>}
        </SectionCard>
      )}
    </div>
  );
}
