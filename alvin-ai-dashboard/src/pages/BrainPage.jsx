import Icon from '../components/Icon.jsx';
import {
  Collapsible,
  SectionCard,
  SettingRow,
  StatusPill,
  Tag,
  Toggle,
} from '../components/ui.jsx';

const PROVIDER_ICONS = { cf: 'cloud', nvidia: 'spark', kilo: 'globe' };
const PROVIDER_ENABLE = { cf: 'cf_enabled', nvidia: 'nvidia_enabled', kilo: 'llm_enabled' };

function ProviderCard({ provider, selected, active, enabled, onSelect, onToggle }) {
  const isActive = active === provider.id;
  return (
    <article className={`provider-card ${selected === provider.id ? 'selected' : ''} ${isActive ? 'active' : ''}`}>
      <header className="provider-head">
        <span className="provider-glyph"><Icon name={PROVIDER_ICONS[provider.id] || 'cloud'} size={18} /></span>
        <div className="provider-title">
          <strong>{provider.label}</strong>
          <span>{provider.note}</span>
        </div>
        <Toggle checked={enabled} onChange={onToggle} label={`Enable ${provider.label}`} />
      </header>
      <code className="provider-model">{provider.model || 'model not set'}</code>
      <div className="provider-badges">
        {isActive && <Tag tone="good">active now</Tag>}
        {selected === provider.id && <Tag tone="accent">primary</Tag>}
        {!provider.configured && <Tag tone="warn">needs credentials</Tag>}
        {!enabled && <Tag tone="dim">disabled</Tag>}
        {provider.vision && <Tag tone="dim">vision</Tag>}
      </div>
      <footer className="provider-foot">
        <span className={`provider-led ${isActive ? 'on' : provider.configured ? 'ready' : ''}`} />
        <span>{provider.configured ? 'Credentials stored' : 'No credentials'}</span>
        <button
          type="button"
          className={`provider-select ${selected === provider.id ? 'chosen' : ''}`}
          onClick={onSelect}
          aria-pressed={selected === provider.id}
        >
          {selected === provider.id ? 'Primary' : 'Use as primary'}
        </button>
      </footer>
    </article>
  );
}

export default function BrainPage({ settings }) {
  const { data, draft, errors } = settings;
  if (!data) return null;
  const providers = data.providers;
  const selected = draft.llm_primary_provider;
  const active = providers.active;
  const activeProvider = providers.providers.find((provider) => provider.id === active);
  const test = settings.testResult;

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
          <p className="eyebrow">SYSTEM SETTINGS / BRAIN</p>
          <h1>Provider <span>&amp; model</span></h1>
          <p className="page-subtitle">Choose what thinks, how long it may take, and how it sounds when it answers.</p>
        </div>
        <div className="page-actions">
          <StatusPill tone={active === 'none' ? 'offline' : 'online'}>
            {active === 'none' ? 'NO BRAIN' : `${activeProvider?.label || active} ACTIVE`}
          </StatusPill>
          <button type="button" className="ghost-button" onClick={() => settings.testBrain()} disabled={settings.testing}>
            <Icon name="test" size={14} /> {settings.testing ? 'Testing…' : 'Test brain'}
          </button>
        </div>
      </header>

      <div className="provider-grid">
        {providers.providers.map((provider) => (
          <ProviderCard
            key={provider.id}
            provider={provider}
            selected={selected}
            active={active}
            enabled={Boolean(draft[PROVIDER_ENABLE[provider.id]])}
            onSelect={() => settings.setValue('llm_primary_provider', provider.id)}
            onToggle={() => settings.setValue(PROVIDER_ENABLE[provider.id], !draft[PROVIDER_ENABLE[provider.id]])}
          />
        ))}
      </div>

      {test && (
        <div className={`test-result wide ${test.ok ? 'ok' : 'bad'}`}>
          <Icon name={test.ok ? 'check' : 'alert'} size={16} />
          <div>
            <strong>{test.ok ? `Brain online — ${test.provider}` : 'Brain test failed'}</strong>
            <span>{test.ok ? `“${test.reply}” · ${Math.round(test.latency_ms)} ms · ${test.model}` : test.error}</span>
          </div>
        </div>
      )}

      <div className="settings-grid">
        <SectionCard
          icon={<Icon name="sliders" size={17} />}
          title="Generation"
          description="Applied to the next turn without restarting."
          aside={<Tag tone="dim">live</Tag>}
        >
          <div className="setting-rows">
            {['llm_temperature', 'llm_max_tokens', 'llm_timeout_sec'].map(row)}
          </div>
        </SectionCard>

        <SectionCard
          icon={<Icon name="memory" size={17} />}
          title="Conversation memory"
          description="How much of the session the brain carries forward."
        >
          <div className="setting-rows">
            {['max_llm_history', 'llm_max_history_tokens', 'llm_system_prompt'].map(row)}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        icon={<Icon name="key" size={17} />}
        title="Credentials & models"
        description="Each provider keeps its own model and token. Stored secrets are never sent back to this page."
        aside={<Tag tone="dim">{providers.providers.filter((provider) => provider.configured).length}/3 ready</Tag>}
      >
        <div className="credential-grid">
          <div className="credential-group">
            <h3><Icon name="cloud" size={14} /> Cloudflare Workers AI</h3>
            <div className="setting-rows">{['cf_model', 'cf_account_id', 'cf_api_key'].map(row)}</div>
          </div>
          <div className="credential-group">
            <h3><Icon name="spark" size={14} /> NVIDIA NIM</h3>
            <div className="setting-rows">{['nvidia_model', 'nvidia_api_key'].map(row)}</div>
          </div>
          <div className="credential-group">
            <h3><Icon name="globe" size={14} /> Kilo AI Gateway</h3>
            <div className="setting-rows">{['llm_model', 'llm_api_key'].map(row)}</div>
          </div>
        </div>
      </SectionCard>

      <Collapsible
        title="Advanced brain tuning"
        description="Vision turns, gateway URLs"
        count={6}
      >
        <div className="setting-rows">
          {[
            'llm_base_url',
            'nvidia_base_url',
            'llm_vision_model',
            'llm_vision_temperature',
            'llm_vision_max_tokens',
            'llm_vision_timeout_sec',
          ].map(row)}
        </div>
      </Collapsible>
    </div>
  );
}
