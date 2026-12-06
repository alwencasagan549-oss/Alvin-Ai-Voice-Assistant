import { useEffect, useId, useState } from 'react';
import Icon from './Icon.jsx';

export function StatusPill({ tone = 'online', children, dot = true }) {
  return (
    <span className={`status-pill status-${tone}`}>
      {dot && <span className="status-led" />}
      {children}
    </span>
  );
}

export function Tag({ tone = 'dim', children }) {
  return <span className={`tag tag-${tone}`}>{children}</span>;
}

export function Toggle({ checked, onChange, disabled = false, label }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      className={`toggle ${checked ? 'on' : ''}`}
      onClick={() => onChange(!checked)}
      disabled={disabled}
    >
      <span className="toggle-knob" />
    </button>
  );
}

export function Segmented({ options, value, onChange, ariaLabel }) {
  return (
    <div className="segmented" role="radiogroup" aria-label={ariaLabel}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={value === option.value}
          className={value === option.value ? 'active' : ''}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

function SecretInput({ field, value, onChange, onClear }) {
  const dirty = value !== null && value !== '';
  return (
    <div className="secret-control">
      <div className="secret-input-wrap">
        <Icon name="key" size={14} />
        <input
          type="password"
          autoComplete="new-password"
          spellCheck={false}
          value={value === null ? '' : value}
          placeholder={field.configured ? '•••••••• saved — type to replace' : 'Not configured'}
          onChange={(event) => onChange(event.target.value)}
          aria-label={field.label}
        />
      </div>
      <div className="secret-meta">
        {field.configured ? <Tag tone="good">stored</Tag> : <Tag tone="dim">empty</Tag>}
        {dirty && <Tag tone="warn">replacement</Tag>}
        {value === null && <Tag tone="bad">clears on save</Tag>}
        {field.configured && value === null && (
          <button type="button" className="link-button" onClick={() => onChange('')}>
            Undo
          </button>
        )}
        {field.configured && value !== null && (
          <button type="button" className="link-button danger" onClick={onClear}>
            Clear
          </button>
        )}
      </div>
    </div>
  );
}

export function Control({ field, value, onChange, onClear }) {
  const listId = useId();

  if (field.kind === 'bool') {
    return <Toggle checked={Boolean(value)} onChange={onChange} label={field.label} />;
  }

  if (field.kind === 'select') {
    if (field.options.length <= 3) {
      return <Segmented options={field.options} value={value} onChange={onChange} ariaLabel={field.label} />;
    }
    return (
      <select className="select-input" value={value} onChange={(event) => onChange(event.target.value)} aria-label={field.label}>
        {field.options.map((option) => (
          <option key={option.value} value={option.value}>{option.label}</option>
        ))}
      </select>
    );
  }

  if (field.kind === 'secret') {
    return <SecretInput field={field} value={value} onChange={onChange} onClear={onClear} />;
  }

  if (field.kind === 'textarea') {
    return (
      <textarea
        className="text-input textarea"
        rows={5}
        value={value ?? ''}
        onChange={(event) => onChange(event.target.value)}
        placeholder={field.placeholder}
        aria-label={field.label}
        spellCheck={false}
      />
    );
  }

  if (field.kind === 'int' || field.kind === 'float') {
    const step = field.step ?? (field.kind === 'int' ? 1 : 0.01);
    const hasRange = field.min != null && field.max != null;
    const numeric = Number(value);
    return (
      <div className={`number-control ${hasRange ? 'with-range' : ''}`}>
        {hasRange && (
          <input
            type="range"
            min={field.min}
            max={field.max}
            step="any"
            value={Number.isFinite(numeric) ? numeric : field.min}
            onChange={(event) => {
              const raw = Number(event.target.value);
              onChange(field.kind === 'int' ? Math.round(raw) : Math.round(raw * 100) / 100);
            }}
            aria-label={`${field.label} slider`}
          />
        )}
        <div className="number-input-wrap">
          <input
            type="number"
            min={field.min ?? undefined}
            max={field.max ?? undefined}
            step="any"
            value={value ?? ''}
            onChange={(event) => onChange(event.target.value === '' ? '' : Number(event.target.value))}
            aria-label={field.label}
          />
          {field.unit && <span>{field.unit}</span>}
        </div>
      </div>
    );
  }

  return (
    <div className="text-control">
      <input
        className="text-input"
        type="text"
        value={value ?? ''}
        list={field.suggestions?.length ? listId : undefined}
        onChange={(event) => onChange(event.target.value)}
        placeholder={field.placeholder}
        aria-label={field.label}
        spellCheck={false}
      />
      {field.unit && <span className="input-unit">{field.unit}</span>}
      {field.suggestions?.length > 0 && (
        <datalist id={listId}>
          {field.suggestions.map((suggestion) => <option key={suggestion} value={suggestion} />)}
        </datalist>
      )}
    </div>
  );
}

export function SettingRow({ field, value, onChange, onClear, error }) {
  if (!field) return null;
  const wide = field.kind === 'textarea';
  return (
    <div className={`setting-row ${wide ? 'wide' : ''} ${error ? 'has-error' : ''}`}>
      <div className="setting-copy">
        <div className="setting-label">
          <span>{field.label}</span>
          {field.restart && <Tag tone="warn">restart</Tag>}
        </div>
        {field.description && <p>{field.description}</p>}
        <code className="setting-env">{field.env}</code>
        {error && <span className="field-error" role="alert">{error}</span>}
      </div>
      <div className="setting-control">
        <Control field={field} value={value} onChange={onChange} onClear={onClear} />
      </div>
    </div>
  );
}

export function SectionCard({ icon, title, description, aside, children, className = '', id }) {
  return (
    <section className={`settings-card ${className}`} id={id}>
      <header className="card-head">
        {icon && <span className="card-icon">{icon}</span>}
        <div className="card-head-copy">
          <h2>{title}</h2>
          {description && <p>{description}</p>}
        </div>
        {aside && <div className="card-head-aside">{aside}</div>}
      </header>
      <div className="card-body">{children}</div>
    </section>
  );
}

export function Collapsible({ title, description, children, defaultOpen = false, count }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`collapsible ${open ? 'open' : ''}`}>
      <button type="button" className="collapsible-head" aria-expanded={open} onClick={() => setOpen((value) => !value)}>
        <Icon name="chevron" size={15} className="collapsible-chevron" />
        <span>{title}</span>
        {Number.isFinite(count) && <Tag tone="dim">{count}</Tag>}
        {description && <small>{description}</small>}
      </button>
      {open && <div className="collapsible-body">{children}</div>}
    </div>
  );
}

export function StatTile({ label, value, detail, tone = 'default' }) {
  return (
    <article className={`stat-tile stat-${tone}`}>
      <span className="stat-label">{label}</span>
      <strong>{value}</strong>
      {detail && <span className="stat-detail">{detail}</span>}
    </article>
  );
}

export function SaveBar({ dirtyCount, errorCount, saving, onSave, onDiscard }) {
  return (
    <div className="save-bar" role="region" aria-label="Unsaved settings">
      <span className="save-bar-copy">
        <strong>{dirtyCount} unsaved change{dirtyCount === 1 ? '' : 's'}</strong>
        <small>{errorCount ? `${errorCount} field${errorCount === 1 ? '' : 's'} need attention` : 'Applied live · written to .env'}</small>
      </span>
      <button type="button" className="ghost-button" onClick={onDiscard} disabled={saving}>
        <Icon name="undo" size={14} /> Discard
      </button>
      <button type="button" className="primary-button" onClick={onSave} disabled={saving || errorCount > 0}>
        <Icon name="save" size={14} /> {saving ? 'Saving…' : 'Save changes'}
      </button>
    </div>
  );
}

export function Toast({ toast, onDismiss }) {
  useEffect(() => {
    if (!toast) return undefined;
    const timer = window.setTimeout(onDismiss, 5200);
    return () => window.clearTimeout(timer);
  }, [toast, onDismiss]);

  if (!toast) return null;
  return (
    <div className={`toast toast-${toast.tone || 'success'}`} role="status">
      <Icon name={toast.tone === 'error' ? 'alert' : toast.tone === 'warn' ? 'info' : 'check'} size={16} />
      <span>{toast.message}</span>
      <button type="button" onClick={onDismiss} aria-label="Dismiss notification"><Icon name="close" size={14} /></button>
    </div>
  );
}

export function EmptyState({ icon = 'info', title, children }) {
  return (
    <div className="empty-state">
      <Icon name={icon} size={20} />
      <strong>{title}</strong>
      {children && <span>{children}</span>}
    </div>
  );
}
