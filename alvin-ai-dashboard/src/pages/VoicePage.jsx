import Icon from '../components/Icon.jsx';
import {
  Collapsible,
  SectionCard,
  SettingRow,
  StatusPill,
  Tag,
  Toggle,
} from '../components/ui.jsx';

function RouteCard({ id, label, icon, model, description, primary, enabled, onPrimary, onEnable }) {
  return (
    <article className={`route-card ${primary ? 'selected' : ''}`}>
      <header className="route-card-head">
        <span className="provider-glyph"><Icon name={icon} size={18} /></span>
        <div className="provider-title">
          <strong>{label}</strong>
          <span>{description}</span>
        </div>
        {enabled != null && <Toggle checked={enabled} onChange={onEnable} label={`Enable ${label}`} />}
      </header>
      <code className="provider-model">{model || 'model not set'}</code>
      <footer className="route-card-foot">
        <StatusPill tone={primary ? 'online' : 'dim'}>{primary ? 'PRIMARY' : enabled === false ? 'DISABLED' : 'FALLBACK'}</StatusPill>
        <button type="button" className={`provider-select ${primary ? 'chosen' : ''}`} onClick={onPrimary} aria-pressed={primary}>
          {primary ? 'Primary' : 'Use as primary'}
        </button>
      </footer>
    </article>
  );
}

export default function VoicePage({ settings }) {
  const { data, draft, errors } = settings;
  if (!data) return null;
  const cfPrimary = Boolean(draft.cf_stt_use_as_primary);
  const cfEnabled = Boolean(draft.cf_stt_enabled);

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

  return (
    <div className="page-stack">
      <header className="page-head">
        <div>
          <p className="eyebrow">SYSTEM SETTINGS / VOICE</p>
          <h1>Hearing <span>&amp; speech</span></h1>
          <p className="page-subtitle">Tune how Alvin listens, where speech is transcribed, and how it speaks back.</p>
        </div>
        <div className="page-actions">
          <StatusPill tone="online">{cfPrimary ? 'CLOUDFLARE PRIMARY' : 'GROQ PRIMARY'}</StatusPill>
          <StatusPill tone={draft.tts_auto_speak ? 'online' : 'dim'}>{draft.tts_auto_speak ? 'SPOKEN REPLIES' : 'SILENT REPLIES'}</StatusPill>
        </div>
      </header>

      <SectionCard
        icon={<Icon name="mic" size={17} />}
        title="Speech-to-text route"
        description="The first provider answers; the other takes over on a timeout or error."
        aside={<Tag tone="dim">fallback chain</Tag>}
      >
        <div className="route-grid">
          <RouteCard
            id="groq"
            label="Groq Whisper"
            icon="bolt"
            model={draft.groq_model}
            description="Low-latency hosted Whisper."
            primary={!cfPrimary}
            onPrimary={() => settings.setValue('cf_stt_use_as_primary', false)}
          />
          <div className="route-connector" aria-hidden="true"><span /><Icon name="arrow" size={14} /></div>
          <RouteCard
            id="cf"
            label="Cloudflare STT"
            icon="cloud"
            model={draft.cf_stt_model}
            description="Workers AI Whisper fallback."
            primary={cfPrimary}
            enabled={cfEnabled}
            onEnable={() => settings.setValue('cf_stt_enabled', !cfEnabled)}
            onPrimary={() => {
              settings.setValue('cf_stt_enabled', true);
              settings.setValue('cf_stt_use_as_primary', true);
            }}
          />
        </div>
        <div className="inline-note">
          <Icon name="info" size={14} />
          The silence gate runs before either provider, so quiet buffers never cost a request.
        </div>
      </SectionCard>

      <div className="settings-grid">
        <SectionCard
          icon={<Icon name="sliders" size={17} />}
          title="Listening"
          description="Voice activity detection and end-of-turn timing."
        >
          <div className="setting-rows">
            {['silence_threshold_dbfs', 'vad_threshold', 'min_silence_duration_ms', 'partial_interval_ms', 'min_segment_seconds', 'max_segment_seconds'].map(row)}
          </div>
        </SectionCard>

        <SectionCard
          icon={<Icon name="voice" size={17} />}
          title="Speaking"
          description="Voice choice and sentence streaming."
        >
          <div className="setting-rows">
            {['tts_voice', 'tts_auto_speak', 'tts_prefetch', 'tts_retries'].map(row)}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        icon={<Icon name="key" size={17} />}
        title="Recognition models & credentials"
        description="Model ids for each side of the fallback chain."
      >
        <div className="setting-rows">
          {['cf_stt_model', 'groq_model', 'groq_api_key'].map(row)}
        </div>
      </SectionCard>

      <Collapsible title="Advanced voice tuning" description="Padding, prompts, Piper fallback, timeouts" count={9}>
        <div className="setting-rows">
          {['speech_pad_ms', 'whisper_language', 'groq_initial_prompt', 'tts_timeout_sec', 'piper_tts_enabled', 'piper_tts_voice', 'piper_tts_length_scale', 'piper_tts_noise_scale', 'piper_tts_noise_w'].map(row)}
        </div>
      </Collapsible>
    </div>
  );
}
