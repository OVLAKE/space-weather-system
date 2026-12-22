import { useState } from 'react';

interface RiskAssessment {
  level: string;
  action: string;
}

interface KpHistoryItem {
  timestamp: string;
  kp: number;
}

interface ForecastItem {
  forecast_time: string;
  forecasted_kp: number;
  risk_assessment: RiskAssessment;
  is_past?: boolean;
}

interface UnifiedKpChartProps {
  history: KpHistoryItem[];
  forecasts: ForecastItem[];
  scenarioActive: boolean;
  simKp: number;
  simBz: number;
}

interface PlotPoint {
  x: number;
  y: number;
  kp: number;
  time: string;
  kind: 'observed' | 'forecast';
  label: string;
  riskLevel: string;
}

function getRiskLevel(kpVal: number): string {
  if (kpVal >= 7) return 'CRITICAL';
  if (kpVal >= 5) return 'WARNING';
  if (kpVal >= 4) return 'UNSETTLED';
  return 'NORMAL';
}

function getRiskColor(level: string): string {
  switch (level) {
    case 'CRITICAL':
      return '#ef4444';
    case 'WARNING':
      return '#f59e0b';
    case 'UNSETTLED':
      return '#eab308';
    default:
      return '#10b981';
  }
}

export default function UnifiedKpChart({
  history,
  forecasts,
  scenarioActive,
  simKp,
  simBz,
}: UnifiedKpChartProps) {
  const [hovered, setHovered] = useState<PlotPoint | null>(null);

  if (!history || history.length === 0) {
    return <div className="text-center font-mono">No data</div>;
  }

  const width = 320;
  const height = 105;
  const padLeft = 18;
  const padRight = 10;
  const padTop = 14;
  const padBottom = 16;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  // Build observed series (last 10)
  const obsData = scenarioActive
    ? history.map((h, i) => ({
        timestamp: h.timestamp,
        kp:
          i === history.length - 1
            ? simKp
            : Math.max(0, Math.min(9, h.kp + (simKp - h.kp) * ((i + 1) / history.length))),
      }))
    : history;

  // Build forecast series (+3h, +6h, +9h)
  const fcData = (forecasts || []).slice(0, 3).map((f, idx) => {
    const kpVal = scenarioActive
      ? Math.max(0, Math.min(9, simKp + (idx + 1) * (simBz < -10 ? 0.35 : -0.1)))
      : f.forecasted_kp;
    return {
      timestamp: f.forecast_time,
      kp: kpVal,
      stepLabel: `+${(idx + 1) * 3}h`,
    };
  });

  const totalCount = obsData.length + fcData.length;
  const toX = (idx: number) => padLeft + (idx * plotW) / Math.max(1, totalCount - 1);
  const toY = (kpVal: number) => padTop + plotH - (kpVal * plotH) / 9;

  const obsPoints: PlotPoint[] = obsData.map((item, i) => ({
    x: toX(i),
    y: toY(item.kp),
    kp: item.kp,
    time: new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    kind: 'observed',
    label: 'OBSERVED',
    riskLevel: getRiskLevel(item.kp),
  }));

  const fcPoints: PlotPoint[] = fcData.map((item, i) => ({
    x: toX(obsData.length + i),
    y: toY(item.kp),
    kp: item.kp,
    time: new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    kind: 'forecast',
    label: `FORECAST (${item.stepLabel})`,
    riskLevel: getRiskLevel(item.kp),
  }));

  const allPoints = [...obsPoints, ...fcPoints];
  const obsLine = obsPoints.map((p) => `${p.x},${p.y}`).join(' ');
  const fcLine =
    obsPoints.length > 0 && fcPoints.length > 0
      ? [obsPoints[obsPoints.length - 1], ...fcPoints].map((p) => `${p.x},${p.y}`).join(' ')
      : '';

  const nowX = obsPoints.length > 0 ? obsPoints[obsPoints.length - 1].x : padLeft;

  return (
    <div style={{ position: 'relative', width: '100%' }}>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" style={{ overflow: 'visible' }}>
        {/* Horizontal Kp reference grids */}
        {[0, 4, 7].map((level) => {
          const y = toY(level);
          const stroke =
            level === 7
              ? 'rgba(239, 68, 68, 0.35)'
              : level === 4
              ? 'rgba(245, 158, 11, 0.35)'
              : 'var(--border)';
          return (
            <g key={level}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke={stroke}
                strokeWidth="0.6"
                strokeDasharray={level > 0 ? '3 3' : undefined}
              />
              <text
                x={padLeft - 4}
                y={y + 3}
                textAnchor="end"
                fontSize="8"
                fill="var(--text)"
                style={{ fontFamily: 'var(--mono)', opacity: 0.7 }}
              >
                {level}
              </text>
            </g>
          );
        })}

        {/* Subtle vertical divider marking current observation */}
        {fcPoints.length > 0 && (
          <g>
            <line
              x1={nowX}
              y1={padTop}
              x2={nowX}
              y2={padTop + plotH}
              stroke="rgba(148, 163, 184, 0.28)"
              strokeWidth="0.8"
              strokeDasharray="2 2"
            />
            <text
              x={nowX}
              y={padTop - 4}
              textAnchor="middle"
              fontSize="7"
              fill="var(--text)"
              style={{ fontFamily: 'var(--mono)', opacity: 0.75 }}
            >
              NOW
            </text>
          </g>
        )}

        {/* Solid observed line */}
        <polyline
          points={obsLine}
          fill="none"
          stroke="#38bdf8"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />

        {/* Dashed ML forecast line */}
        {fcLine && (
          <polyline
            points={fcLine}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="1.8"
            strokeDasharray="4 3"
            strokeLinejoin="round"
          />
        )}

        {/* Data points + generous hover targets */}
        {allPoints.map((p, idx) => {
          const isHovered = hovered === p;
          const color = p.kind === 'forecast' ? 'var(--accent)' : '#38bdf8';
          return (
            <g key={idx}>
              {isHovered && (
                <circle
                  cx={p.x}
                  cy={p.y}
                  r="6"
                  fill="none"
                  stroke={color}
                  strokeWidth="1.2"
                  opacity="0.7"
                />
              )}
              <circle
                cx={p.x}
                cy={p.y}
                r={isHovered ? 3.8 : 2.8}
                fill={p.kind === 'forecast' ? '#0f172a' : color}
                stroke={color}
                strokeWidth="1.5"
              />
              <circle
                cx={p.x}
                cy={p.y}
                r="10"
                fill="transparent"
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHovered(p)}
                onMouseLeave={() => setHovered(null)}
              />
            </g>
          );
        })}

        {/* Compact legend */}
        <text
          x={padLeft}
          y={height - 3}
          fontSize="7.5"
          fill="#38bdf8"
          style={{ fontFamily: 'var(--mono)' }}
        >
          — Observed
        </text>
        <text
          x={padLeft + 62}
          y={height - 3}
          fontSize="7.5"
          fill="var(--accent)"
          style={{ fontFamily: 'var(--mono)' }}
        >
          -- Forecast (+9h)
        </text>
      </svg>

      {/* Interactive hover tooltip */}
      {hovered && (
        <div
          style={{
            position: 'absolute',
            left: `${Math.min(72, Math.max(4, (hovered.x / width) * 100 - 14))}%`,
            top: '-48px',
            background: '#0f172a',
            border: '1px solid var(--border)',
            borderRadius: '6px',
            padding: '5px 8px',
            fontSize: '10px',
            fontFamily: 'var(--mono)',
            pointerEvents: 'none',
            whiteSpace: 'nowrap',
            zIndex: 10,
            boxShadow: '0 4px 12px rgba(0, 0, 0, 0.4)',
          }}
        >
          <div style={{ color: 'var(--text)', fontSize: '9px' }}>
            {hovered.label} • {hovered.time}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '2px' }}>
            <strong style={{ color: 'var(--text-h)' }}>Kp {hovered.kp.toFixed(2)}</strong>
            <span style={{ color: getRiskColor(hovered.riskLevel), fontWeight: 700 }}>
              {hovered.riskLevel}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}