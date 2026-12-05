import { useMemo, useRef, useState } from 'react';
import Icon from './Icon.jsx';
import { EmptyState, Tag } from './ui.jsx';

const WIDTH = 640;
const HEIGHT = 210;
const PAD = { top: 18, right: 58, bottom: 30, left: 46 };

function niceCeil(value) {
  if (!Number.isFinite(value) || value <= 0) return 100;
  const power = 10 ** Math.floor(Math.log10(value));
  const normalized = value / power;
  const step = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return step * power;
}

function formatMs(value) {
  if (!Number.isFinite(value)) return '—';
  if (value >= 1000) return `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}s`;
  return `${Math.round(value)}ms`;
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return '';
  return new Date(seconds * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

/**
 * One-series area chart of brain time-to-first-sentence.
 *
 * A single series carries no legend: the card title names it. Only successful
 * turns are plotted; failures are counted in the footnote. Hover is per-sample
 * with a crosshair and tooltip, and a table view exposes every plotted value.
 */
export default function LatencyChart({ samples = [], maxPoints = 40 }) {
  const [hover, setHover] = useState(null);
  const [showTable, setShowTable] = useState(false);
  const containerRef = useRef(null);

  const { points, failed, niceMax, baseline } = useMemo(() => {
    const all = Array.isArray(samples) ? samples : [];
    const ok = all.filter((sample) => sample.ok).slice(-maxPoints);
    const failedCount = all.filter((sample) => !sample.ok).length;
    const values = ok.map((sample) => Number(sample.ms) || 0);
    const peak = Math.max(50, ...values);
    const top = niceCeil(peak * 1.12);
    const innerW = WIDTH - PAD.left - PAD.right;
    const innerH = HEIGHT - PAD.top - PAD.bottom;
    const bottom = PAD.top + innerH;
    const plotted = ok.map((sample, index) => {
      const x = PAD.left + (ok.length === 1 ? innerW : (index / (ok.length - 1)) * innerW);
      const y = bottom - ((Number(sample.ms) || 0) / top) * innerH;
      return { ...sample, x, y, index };
    });
    return { points: plotted, failed: failedCount, niceMax: top, baseline: bottom };
  }, [samples, maxPoints]);

  const last = points.length ? points[points.length - 1] : null;
  const linePath = points.map((point, index) => `${index === 0 ? 'M' : 'L'}${point.x.toFixed(1)} ${point.y.toFixed(1)}`).join(' ');
  const areaPath = points.length
    ? `${linePath} L${points[points.length - 1].x.toFixed(1)} ${baseline} L${points[0].x.toFixed(1)} ${baseline} Z`
    : '';
  const gridValues = [0, niceMax / 2, niceMax];
  const tooltip = hover != null ? points[hover] : null;
  const bandWidth = points.length > 1 ? (WIDTH - PAD.left - PAD.right) / (points.length - 1) : WIDTH - PAD.left - PAD.right;
  const description = last
    ? `Brain time to first sentence: latest ${formatMs(last.ms)}, peak ${formatMs(Math.max(...points.map((point) => point.ms)))} over ${points.length} turns.`
    : 'No completed brain turns yet.';

  return (
    <section className="settings-card chart-card">
      <header className="card-head">
        <span className="card-icon"><Icon name="activity" size={17} /></span>
        <div className="card-head-copy">
          <h2>Brain latency</h2>
          <p>Time to first spoken sentence, per completed turn.</p>
        </div>
        <div className="card-head-aside">
          <button
            type="button"
            className={`table-toggle ${showTable ? 'active' : ''}`}
            aria-pressed={showTable}
            onClick={() => setShowTable((value) => !value)}
          >
            {showTable ? 'Chart' : 'Table'}
          </button>
        </div>
      </header>
      <div className="card-body chart-body">
        {points.length === 0 ? (
          <EmptyState icon="activity" title="Waiting for the first turn">
            Say something to Alvin and the first latency sample lands here.
          </EmptyState>
        ) : showTable ? (
          <div className="chart-table-wrap">
            <table className="chart-table">
              <thead>
                <tr><th>Time</th><th>Provider</th><th>Model</th><th className="num">First sentence</th><th className="num">Total</th></tr>
              </thead>
              <tbody>
                {[...points].reverse().slice(0, 12).map((point, index) => (
                  <tr key={`${point.t}-${index}`}>
                    <td>{formatTime(point.t)}</td>
                    <td>{point.provider}</td>
                    <td className="model-cell" title={point.model}>{point.model || '—'}</td>
                    <td className="num">{formatMs(point.ms)}</td>
                    <td className="num">{formatMs(point.total_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="latency-chart" ref={containerRef}>
            <svg
              viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
              role="img"
              aria-label={description}
              onMouseLeave={() => setHover(null)}
            >
              <title>{description}</title>
              {gridValues.map((value) => {
                const y = baseline - (value / niceMax) * (baseline - PAD.top);
                return (
                  <g key={value}>
                    <line x1={PAD.left} x2={WIDTH - PAD.right} y1={y} y2={y} className="chart-grid" />
                    <text x={PAD.left - 8} y={y + 3.5} textAnchor="end" className="chart-axis">{formatMs(value)}</text>
                  </g>
                );
              })}
              <text x={PAD.left} y={HEIGHT - 8} className="chart-axis">{formatTime(points[0].t)}</text>
              <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="chart-axis">{formatTime(last.t)}</text>

              <path d={areaPath} className="chart-area" />
              <path d={linePath} className="chart-line" />

              <circle cx={last.x} cy={last.y} r="5" className="chart-end-dot" />
              <text
                x={last.x + 10}
                y={last.y + 4}
                className="chart-end-label"
                textAnchor={last.x > WIDTH - PAD.right - 34 ? 'end' : 'start'}
                dx={last.x > WIDTH - PAD.right - 34 ? -18 : 0}
              >
                {formatMs(last.ms)}
              </text>

              {points.map((point, index) => (
                <rect
                  key={`hit-${point.t}-${index}`}
                  x={point.x - bandWidth / 2}
                  y={PAD.top}
                  width={Math.max(8, bandWidth)}
                  height={HEIGHT - PAD.top - PAD.bottom}
                  className="chart-hit"
                  tabIndex={0}
                  role="button"
                  aria-label={`${formatTime(point.t)}: ${formatMs(point.ms)} to first sentence`}
                  onMouseEnter={() => setHover(index)}
                  onFocus={() => setHover(index)}
                  onBlur={() => setHover(null)}
                />
              ))}

              {tooltip && (
                <g pointerEvents="none">
                  <line x1={tooltip.x} x2={tooltip.x} y1={PAD.top} y2={baseline} className="chart-crosshair" />
                  <circle cx={tooltip.x} cy={tooltip.y} r="5" className="chart-hover-dot" />
                </g>
              )}
            </svg>

            {tooltip && (
              <div
                className="chart-tooltip"
                style={{
                  left: `${(tooltip.x / WIDTH) * 100}%`,
                  top: `${(tooltip.y / HEIGHT) * 100}%`,
                }}
              >
                <strong>{formatMs(tooltip.ms)} to first sentence</strong>
                <span>{formatTime(tooltip.t)} · total {formatMs(tooltip.total_ms)}</span>
                <span>{tooltip.provider} · {tooltip.model || 'model not reported'}</span>
              </div>
            )}

            <div className="chart-foot">
              <span>{points.length} plotted turn{points.length === 1 ? '' : 's'}</span>
              <span>{failed ? <Tag tone="warn">{failed} failed turn{failed === 1 ? '' : 's'} excluded</Tag> : 'No failed turns in the window'}</span>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
