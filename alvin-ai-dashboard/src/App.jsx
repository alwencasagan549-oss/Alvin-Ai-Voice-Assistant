import { useEffect, useState } from 'react';
import Icon from './components/Icon.jsx';
import { SaveBar, StatusPill, Toast } from './components/ui.jsx';
import useHealth from './hooks/useHealth.js';
import useMetrics from './hooks/useMetrics.js';
import useSettings from './hooks/useSettings.js';
import BehaviorPage from './pages/BehaviorPage.jsx';
import BrainPage from './pages/BrainPage.jsx';
import OverviewPage from './pages/OverviewPage.jsx';
import SystemPage from './pages/SystemPage.jsx';
import VoicePage from './pages/VoicePage.jsx';

const PAGES = [
  { id: 'overview', label: 'Overview', icon: 'overview', blurb: 'Status, telemetry and route' },
  { id: 'brain', label: 'Brain', icon: 'brain', blurb: 'Provider, models, generation' },
  { id: 'voice', label: 'Voice', icon: 'voice', blurb: 'Hearing and speech' },
  { id: 'behavior', label: 'Behavior', icon: 'sliders', blurb: 'Wake word and routines' },
  { id: 'system', label: 'System', icon: 'shield', blurb: 'Limits, security, logs' },
];

const PAGE_IDS = new Set(PAGES.map((page) => page.id));

function pageFromHash() {
  const raw = window.location.hash.replace(/^#/, '').toLowerCase();
  // The HUD opens the dashboard at #settings; that is the overview page now.
  if (!raw || raw === 'settings') return 'overview';
  return PAGE_IDS.has(raw) ? raw : 'overview';
}

function formatGreeting(date) {
  const hour = date.getHours();
  if (hour < 12) return 'Good morning';
  if (hour < 18) return 'Good afternoon';
  return 'Good evening';
}

function NavItem({ page, active, dirty, onClick }) {
  return (
    <button
      type="button"
      className={`nav-item ${active ? 'active' : ''}`}
      onClick={onClick}
      aria-current={active ? 'page' : undefined}
    >
      <Icon name={page.icon} size={18} />
      <span className="nav-copy">
        <strong>{page.label}</strong>
        <small>{page.blurb}</small>
      </span>
      {dirty > 0 && <span className="nav-dirty" aria-label={`${dirty} unsaved changes`}>{dirty}</span>}
      {active && <span className="nav-active-line" />}
    </button>
  );
}

function LockPanel({ onUnlock }) {
  const [token, setToken] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError('');
    const result = await onUnlock(token.trim());
    if (!result) setError('That token was rejected. Check API_KEY on the backend and try again.');
    setBusy(false);
  }

  return (
    <div className="state-panel lock-panel">
      <span className="state-icon"><Icon name="lock" size={26} /></span>
      <p className="eyebrow">SETTINGS API</p>
      <h1>Unlock the control plane</h1>
      <p>
        The backend requires an API key. Enter the same value as <code>API_KEY</code> in the
        server&apos;s <code>.env</code>. It is stored in this browser only.
      </p>
      <form onSubmit={submit} className="lock-form">
        <div className="secret-input-wrap">
          <Icon name="key" size={15} />
          <input
            type="password"
            autoFocus
            value={token}
            onChange={(event) => setToken(event.target.value)}
            placeholder="Paste the API key"
            aria-label="API key"
          />
        </div>
        <button type="submit" className="primary-button" disabled={busy || !token.trim()}>
          <Icon name="lock" size={14} /> {busy ? 'Unlocking…' : 'Unlock settings'}
        </button>
      </form>
      {error && <div className="test-result bad"><Icon name="alert" size={15} /><span>{error}</span></div>}
    </div>
  );
}

function LoadingPanel() {
  return (
    <div className="state-panel">
      <span className="state-spinner" />
      <p className="eyebrow">SYSTEM SETTINGS</p>
      <h1>Reading configuration…</h1>
      <p>The dashboard is loading the schema and current values from the backend.</p>
    </div>
  );
}

function ErrorPanel({ message, onRetry }) {
  return (
    <div className="state-panel">
      <span className="state-icon bad"><Icon name="alert" size={26} /></span>
      <p className="eyebrow">SETTINGS API</p>
      <h1>Configuration unavailable</h1>
      <p>{message}</p>
      <button type="button" className="primary-button" onClick={onRetry}>
        <Icon name="refresh" size={14} /> Retry
      </button>
      <span className="state-hint">Start the backend with <code>python run-all.py</code>, then retry.</span>
    </div>
  );
}

export default function App() {
  const api = useHealth();
  const settings = useSettings();
  const metrics = useMetrics();

  const [page, setPage] = useState(pageFromHash);
  const [now, setNow] = useState(new Date());

  useEffect(() => {
    const onHashChange = () => setPage(pageFromHash());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  function navigate(id) {
    if (window.location.hash === `#${id}`) setPage(id);
    else window.location.hash = id;
  }

  const activePage = PAGES.find((item) => item.id === page) || PAGES[0];
  const serverOnline = api.serverStatus === 'online';
  const dirtyByGroup = {};
  if (settings.data) {
    for (const key of settings.dirtyKeys) {
      const group = settings.data.fields[key]?.group;
      if (group) dirtyByGroup[group] = (dirtyByGroup[group] || 0) + 1;
    }
  }
  const errorCount = Object.keys(settings.errors || {}).length;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <button
            type="button"
            className="brand-orb"
            aria-label="Alvin control plane overview"
            title="Overview · refresh health"
            onClick={() => {
              api.fetchHealth();
              settings.refresh();
              navigate('overview');
            }}
          >
            <span /><i />
          </button>
          <div className="brand-wordmark">
            <strong>ALVIN<span>AI</span></strong>
            <small>CONTROL PLANE</small>
          </div>
        </div>

        <div className="topbar-page">
          <strong>{activePage.label}</strong>
          <span>{activePage.blurb}</span>
        </div>

        <div className="topbar-spacer" />

        <div className="topbar-status">
          <StatusPill tone={serverOnline ? 'online' : api.serverStatus === 'checking' ? 'checking' : 'offline'}>
            API
          </StatusPill>
        </div>

        <div className="clock-block">
          <strong>{now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</strong>
          <span>{now.toLocaleDateString([], { weekday: 'short', month: 'short', day: '2-digit' }).toUpperCase()}</span>
        </div>

        <div className="topbar-actions">
          <button
            type="button"
            className="icon-button"
            aria-label="Refresh health and settings"
            title="Refresh health and settings"
            onClick={() => {
              api.fetchHealth();
              settings.refresh();
            }}
          >
            <Icon name="refresh" />
          </button>
        </div>
      </header>

      <aside className="sidebar">
        <div className="sidebar-kicker">SYSTEM SETTINGS</div>
        <nav className="nav-list" aria-label="Settings pages">
          {PAGES.map((item) => (
            <NavItem
              key={item.id}
              page={item}
              active={page === item.id}
              dirty={dirtyByGroup[item.id] || 0}
              onClick={() => navigate(item.id)}
            />
          ))}
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-footer">
          <span><i className="footer-dot" /> {settings.data?.env_file || '.env'}</span>
          <span>rev {settings.data?.revision ?? '—'}</span>
        </div>
      </aside>

      <main className="main-content">
        {settings.warnings.length > 0 && (
          <div className="warning-banner" role="status">
            <Icon name="alert" size={16} />
            <div>
              <strong>Applied with notes</strong>
              <ul>{settings.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
            </div>
            <button type="button" onClick={settings.clearWarnings} aria-label="Dismiss warnings"><Icon name="close" size={14} /></button>
          </div>
        )}

        {settings.status === 'locked' && <LockPanel onUnlock={settings.unlock} />}
        {settings.status === 'loading' && <LoadingPanel />}
        {settings.status === 'error' && <ErrorPanel message={settings.error} onRetry={() => settings.load()} />}

        {settings.status === 'ready' && settings.data && (
          <div className="page-transition" key={page}>
            {page === 'overview' && (
              <OverviewPage api={api} metrics={metrics} settings={settings} navigate={navigate} />
            )}
            {page === 'brain' && <BrainPage settings={settings} />}
            {page === 'voice' && <VoicePage settings={settings} />}
            {page === 'behavior' && <BehaviorPage settings={settings} api={api} />}
            {page === 'system' && <SystemPage settings={settings} api={api} metrics={metrics} />}

            <footer className="app-footer">
              <span><i className="footer-signal" /> ALVIN AI · {formatGreeting(now)}</span>
              <span>FASTAPI <b>·</b> WEBSOCKET <b>·</b> {settings.data.fields.api_key.configured ? 'AUTH ON' : 'AUTH OFF'}</span>
              <span>CONFIG PLANE</span>
            </footer>
          </div>
        )}
      </main>

      {settings.hasDirty && settings.status === 'ready' && (
        <SaveBar
          dirtyCount={settings.dirtyCount}
          errorCount={errorCount}
          saving={settings.saving}
          onSave={settings.save}
          onDiscard={settings.discard}
        />
      )}

      <Toast toast={settings.toast} onDismiss={settings.dismissToast} />
    </div>
  );
}
