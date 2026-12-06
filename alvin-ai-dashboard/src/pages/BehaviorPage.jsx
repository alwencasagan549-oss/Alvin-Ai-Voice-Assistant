import Icon from '../components/Icon.jsx';
import {
  Collapsible,
  SectionCard,
  SettingRow,
  StatusPill,
  Tag,
} from '../components/ui.jsx';

const FALLBACK_INTENTS = ['wake', 'query_time', 'volume_up', 'mute_mic'];

export default function BehaviorPage({ settings, api }) {
  const { data, draft, errors } = settings;
  if (!data) return null;
  const commands = api.serverHealth?.intents?.commands?.length
    ? api.serverHealth.intents.commands
    : FALLBACK_INTENTS;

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
          <p className="eyebrow">SYSTEM SETTINGS / BEHAVIOR</p>
          <h1>Wake word <span>&amp; routines</span></h1>
          <p className="page-subtitle">Decide when Alvin listens, which commands bypass the brain, and what greets you in the morning.</p>
        </div>
        <div className="page-actions">
          <StatusPill tone={draft.intent_enabled ? 'online' : 'dim'}>{draft.intent_enabled ? 'ROUTER ON' : 'ROUTER OFF'}</StatusPill>
          <StatusPill tone={draft.wake_word_required ? 'online' : 'dim'}>{draft.wake_word_required ? 'WAKE REQUIRED' : 'OPEN MIC'}</StatusPill>
        </div>
      </header>

      <div className="settings-grid">
        <SectionCard
          icon={<Icon name="spark" size={17} />}
          title="Wake word"
          description="Arm Alvin with a phrase, or leave the microphone always responsive."
          aside={<Tag tone="dim">{String(draft.wake_words || '').split(',').filter(Boolean).length} phrase(s)</Tag>}
        >
          <div className="setting-rows">
            {['wake_words', 'wake_word_required', 'wake_word_window_sec', 'wake_speak_ack'].map(row)}
          </div>
        </SectionCard>

        <SectionCard
          icon={<Icon name="volume" size={17} />}
          title="Echo guard"
          description="Keep Alvin from transcribing its own speaker output."
          aside={<Tag tone="dim">{draft.echo_mode}</Tag>}
        >
          <div className="setting-rows">
            {['echo_mode', 'echo_similarity_threshold', 'echo_cooldown_ms'].map(row)}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        icon={<Icon name="command" size={17} />}
        title="Command routing"
        description="Deterministic device commands never pay an LLM round-trip."
        aside={<Tag tone={draft.intent_enabled ? 'good' : 'dim'}>{commands.length} registered</Tag>}
      >
        <div className="setting-rows">
          {['intent_enabled', 'intent_min_confidence', 'intent_speak_confirmation'].map(row)}
        </div>
        <div className="intent-chips" aria-label="Registered deterministic commands">
          {commands.map((command) => <span key={command} className="intent-chip">{command}</span>)}
        </div>
      </SectionCard>

      <SectionCard
        icon={<Icon name="clock" size={17} />}
        title="Wake-up briefing"
        description="Time, weather, tasks and mail when the morning starts."
        aside={<Tag tone={draft.briefing_enabled ? 'good' : 'dim'}>{draft.briefing_enabled ? 'armed' : 'off'}</Tag>}
      >
        <div className="setting-rows">
          {['briefing_enabled', 'briefing_on_wake_up', 'briefing_weather_enabled', 'briefing_weather_location', 'briefing_tasks_enabled', 'briefing_email_enabled'].map(row)}
        </div>
      </SectionCard>

      <Collapsible title="Advanced behavior" description="Push-to-talk, email credentials, media, shutdown" count={9}>
        <div className="setting-rows">
          {[
            'push_to_talk',
            'push_to_talk_timeout_ms',
            'push_to_talk_echo_gate',
            'briefing_email_imap_user',
            'briefing_email_imap_password',
            'briefing_llm_polish',
            'youtube_adfree',
            'youtube_audio_only',
            'shutdown_response_text',
          ].map(row)}
        </div>
      </Collapsible>
    </div>
  );
}
