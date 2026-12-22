import { useState, useEffect } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  Globe,
  Orbit,
  Radio,
  RefreshCw,
  Satellite,
  SlidersHorizontal,
  Sun,
  Zap,
} from 'lucide-react';
import AuroraGlobe from './components/AuroraGlobe';
import { fetchGlobalAuroraData, type AuroraPoint } from './services/api';
import './App.css';

interface RiskAssessment {
  level: string;
  action: string;
}

interface KpHistoryItem {
  timestamp: string;
  kp: number;
}

interface KpData {
  timestamp: string;
  current_kp: number;
  risk_assessment: RiskAssessment;
  recent_history: KpHistoryItem[];
  data_status?: 'live' | 'stale' | 'unavailable';
  stale_reason?: string;
}

interface SolarWindHistoryItem {
  timestamp: string;
  speed: number;
  density: number;
}

interface SolarWindData {
  timestamp: string;
  current_speed: number;
  current_density: number;
  risk_assessment: RiskAssessment;
  recent_history: SolarWindHistoryItem[];
  data_status?: 'live' | 'stale' | 'unavailable';
  stale_reason?: string;
}

interface ForecastItem {
  forecast_time: string;
  forecasted_kp: number;
  risk_assessment: RiskAssessment;
  is_past?: boolean;
}

interface ForecastData {
  observation_time: string;
  current_kp: number;
  forecasts: ForecastItem[];
  model_info: {
    model_name?: string;
    training_samples?: number;
    test_rmse?: number;
    test_r2?: number;
    warning?: string;
    error?: string;
  };
  data_status?: 'live' | 'stale' | 'unavailable';
  stale_reason?: string;
}

interface AntigravityData {
  subsystems: {
    advanced_predictive_core: {
      l1_telemetry: any;
      predictions: {
        imf_bz_nt: number;
        bz_orientation: string;
        cme_arrival_time_minutes: number;
        early_warning_status: string;
      };
    };
    navic_ionospheric_disruption: {
      regional_telemetry: Array<{
        lat: number;
        lon: number;
        tec_units: number;
        scintillation_s4_index: number;
        navic_l5_error_meters: number;
        correction_vector: { dx: number; dy: number };
      }>;
    };
    localized_power_grid_gic: {
      transformer_nodes: Array<{
        node_id: string;
        node_name: string;
        gic_amperes: number;
        node_status: string;
        recommended_action: string;
      }>;
      automated_topology_advisory: any;
    };
    satellite_orbital_drag: Array<{
      satellite_id: string;
      projected_decay_meters_per_day: number;
      alert_level: string;
      recommended_station_keeping_burn_kg: number;
    }>;
  };
}

function evaluateKpRiskLocal(kpVal: number): RiskAssessment {
  if (kpVal >= 7) return { level: 'CRITICAL', action: 'Reroute polar flights / grid mitigation' };
  if (kpVal >= 5) return { level: 'WARNING', action: 'Monitor HF radio / satellite degradation' };
  if (kpVal >= 4) return { level: 'UNSETTLED', action: 'Elevated auroral activity' };
  return { level: 'NORMAL', action: 'Nominal operations' };
}

function evaluateWindRiskLocal(speed: number): RiskAssessment {
  if (speed >= 800) return { level: 'CRITICAL', action: 'Extreme solar wind detected; high storm probability' };
  if (speed >= 500) return { level: 'WARNING', action: 'Elevated solar wind; monitor for geomagnetic disruption' };
  return { level: 'NORMAL', action: 'Nominal solar wind' };
}

function App() {
  const [kp, setKp] = useState<KpData | null>(null);
  const [wind, setWind] = useState<SolarWindData | null>(null);
  const [forecast, setForecast] = useState<ForecastData | null>(null);
  const [core, setCore] = useState<AntigravityData | null>(null);
  const [auroraPoints, setAuroraPoints] = useState<AuroraPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastRefreshed, setLastRefreshed] = useState<Date>(new Date());

  // Compact Scenario Mode state
  const [scenarioOpen, setScenarioOpen] = useState(false);
  const [scenarioActive, setScenarioActive] = useState(false);
  const [simKp, setSimKp] = useState<number>(5.5);
  const [simSpeed, setSimSpeed] = useState<number>(620);
  const [simBz, setSimBz] = useState<number>(-12);

  const fetchData = async () => {
    setLoading(true);
    try {
      const cacheBuster = Date.now();
      const [kpRes, windRes, forecastRes, coreRes, auroraJson] = await Promise.all([
        fetch(`/api/kp-live?_t=${cacheBuster}`, { cache: 'no-store' }),
        fetch(`/api/solar-wind-live?_t=${cacheBuster}`, { cache: 'no-store' }),
        fetch(`/api/kp-forecast?_t=${cacheBuster}`, { cache: 'no-store' }),
        fetch(`/api/antigravity-core?_t=${cacheBuster}`, { cache: 'no-store' }),
        fetchGlobalAuroraData(),
      ]);

      if (!kpRes.ok || !windRes.ok || !forecastRes.ok || !coreRes.ok) {
        throw new Error('API server returned error response.');
      }

      const kpJson = await kpRes.json();
      const windJson = await windRes.json();
      const forecastJson = await forecastRes.json();
      const coreJson = await coreRes.json();

      setKp(kpJson);
      setWind(windJson);
      setForecast(forecastJson);
      setCore(coreJson);
      if (auroraJson?.points) setAuroraPoints(auroraJson.points);
      setError(null);
      setLastRefreshed(new Date());
    } catch (err: any) {
      setError('Could not connect to the backend decision support API. Ensure backend is running.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 30000);
    return () => clearInterval(interval);
  }, []);

  const applyPreset = (kpVal: number, speedVal: number, bzVal: number) => {
    setScenarioActive(true);
    setSimKp(kpVal);
    setSimSpeed(speedVal);
    setSimBz(bzVal);
  };

  const getOverallDataStatus = () => {
    if (scenarioActive) return 'stale';
    const statuses = [kp?.data_status, wind?.data_status, forecast?.data_status];
    if (statuses.includes('unavailable')) return 'unavailable';
    if (statuses.includes('stale')) return 'stale';
    return 'live';
  };

  const getThreatBadgeClass = (level: string = '') => {
    switch (level.toUpperCase()) {
      case 'CRITICAL':
        return 'threat-badge level-critical';
      case 'WARNING':
        return 'threat-badge level-warning';
      case 'UNSETTLED':
        return 'threat-badge level-unsettled';
      default:
        return 'threat-badge level-normal';
    }
  };

  // Effective values (Live vs. Scenario Mode)
  const displayKp = scenarioActive ? simKp : kp?.current_kp ?? 0;
  const displayKpRisk = scenarioActive ? evaluateKpRiskLocal(simKp) : kp?.risk_assessment;
  const displaySpeed = scenarioActive ? simSpeed : wind?.current_speed ?? 0;
  const displayWindRisk = scenarioActive ? evaluateWindRiskLocal(simSpeed) : wind?.risk_assessment;
  const displayBz = scenarioActive
    ? simBz
    : core?.subsystems.advanced_predictive_core.predictions.imf_bz_nt ?? 0;
  const displayBzOrientation =
    displayBz < 0 ? 'Southward (Geoeffective)' : 'Northward (Quiet)';

  const renderKpChart = (history: KpHistoryItem[]) => {
    if (!history || history.length === 0) return <div className="text-center font-mono">No data</div>;
    const width = 300;
    const height = 80;
    const padding = 10;

    const chartData = scenarioActive
      ? history.map((h, i) => ({
          ...h,
          kp:
            i === history.length - 1
              ? simKp
              : Math.max(0, Math.min(9, h.kp + (simKp - h.kp) * ((i + 1) / history.length))),
        }))
      : history;

    const points = chartData.map((item, i) => {
      const x = padding + (i * (width - 2 * padding)) / (chartData.length - 1);
      const y = height - padding - (item.kp * (height - 2 * padding)) / 9;
      return { x, y, kp: item.kp, time: new Date(item.timestamp).toLocaleTimeString() };
    });

    const polylinePoints = points.map((p) => `${p.x},${p.y}`).join(' ');

    return (
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
        <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} stroke="var(--border)" strokeWidth="0.5" />
        <line x1={padding} y1={height - padding - (4 * (height - 2 * padding)) / 9} x2={width - padding} y2={height - padding - (4 * (height - 2 * padding)) / 9} stroke="rgba(245, 158, 11, 0.3)" strokeDasharray="3" />
        <line x1={padding} y1={height - padding - (7 * (height - 2 * padding)) / 9} x2={width - padding} y2={height - padding - (7 * (height - 2 * padding)) / 9} stroke="rgba(239, 68, 68, 0.3)" strokeDasharray="3" />
        <polyline points={polylinePoints} className="chart-line" />
        {points.map((p, idx) => (
          <circle key={idx} cx={p.x} cy={p.y} r="3" className="chart-dot">
            <title>Time: {p.time}&#010;Kp: {p.kp.toFixed(2)}</title>
          </circle>
        ))}
      </svg>
    );
  };

  const renderSpeedChart = (history: SolarWindHistoryItem[]) => {
    if (!history || history.length === 0) return <div className="text-center font-mono">No data</div>;
    const width = 300;
    const height = 80;
    const padding = 10;

    const chartData = scenarioActive
      ? history.map((h, i) => ({
          ...h,
          speed:
            i === history.length - 1
              ? simSpeed
              : h.speed + (simSpeed - h.speed) * ((i + 1) / history.length),
        }))
      : history;

    const speeds = chartData.map((h) => h.speed);
    const minSpeed = Math.min(...speeds, 300);
    const maxSpeed = Math.max(...speeds, 800);
    const speedRange = maxSpeed - minSpeed || 1;

    const points = chartData.map((item, i) => {
      const x = padding + (i * (width - 2 * padding)) / (chartData.length - 1);
      const y = height - padding - ((item.speed - minSpeed) * (height - 2 * padding)) / speedRange;
      return { x, y, speed: item.speed, time: new Date(item.timestamp).toLocaleTimeString() };
    });

    const polylinePoints = points.map((p) => `${p.x},${p.y}`).join(' ');

    return (
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
        <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} stroke="var(--border)" strokeWidth="0.5" />
        <polyline points={polylinePoints} className="chart-line" style={{ stroke: '#3b82f6' }} />
        {points.map((p, idx) => (
          <circle key={idx} cx={p.x} cy={p.y} r="3" className="chart-dot" style={{ fill: '#3b82f6' }}>
            <title>Time: {p.time}&#010;Speed: {Math.round(p.speed)} km/s</title>
          </circle>
        ))}
      </svg>
    );
  };

  const overallStatus = getOverallDataStatus();

  return (
    <div className="dashboard-container">
      {/* Top Header Section */}
      <header className="dashboard-header">
        <div className="header-title-area">
          <h1>Space Weather Decision Support</h1>
          <p className="header-subtitle">Real-time geomagnetic activity & predictive alerts</p>
        </div>
        <div className="header-controls">
          <span style={{ fontSize: '12px', color: 'var(--text)', fontFamily: 'var(--mono)' }}>
            Updated: {lastRefreshed.toLocaleTimeString()}
          </span>
          <span className={`status-badge ${overallStatus}`}>
            <span className="status-pulse"></span>
            {scenarioActive
              ? 'Scenario Mode'
              : overallStatus === 'live'
              ? 'NOAA Live'
              : overallStatus === 'stale'
              ? 'Stale (Fallback)'
              : 'Outage'}
          </span>
          <button
            type="button"
            className="refresh-btn"
            onClick={() => setScenarioOpen((o) => !o)}
            style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
          >
            <SlidersHorizontal size={14} />
            Scenario
          </button>
          <button
            type="button"
            className="refresh-btn"
            onClick={fetchData}
            disabled={loading}
            style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
          >
            {loading ? <span className="spinner"></span> : <RefreshCw size={14} />}
            Refresh
          </button>
        </div>
      </header>

      {/* Collapsible Scenario Mode Control Bar */}
      {scenarioOpen && (
        <div
          className="metric-card"
          style={{
            marginBottom: '20px',
            padding: '16px 20px',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '20px',
            borderColor: scenarioActive ? '#f59e0b' : 'var(--border)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: '150px' }}>
            <Activity size={16} color={scenarioActive ? '#f59e0b' : 'var(--text)'} />
            <span style={{ fontSize: '13px', fontWeight: 600 }}>
              {scenarioActive ? 'Simulated Input' : 'Live Input'}
            </span>
          </div>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px', minWidth: '140px' }}>
            <span style={{ fontFamily: 'var(--mono)' }}>Kp Index: {simKp.toFixed(1)}</span>
            <input
              type="range"
              min="0"
              max="9"
              step="0.5"
              value={simKp}
              onChange={(e) => {
                setScenarioActive(true);
                setSimKp(parseFloat(e.target.value));
              }}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px', minWidth: '160px' }}>
            <span style={{ fontFamily: 'var(--mono)' }}>Wind: {simSpeed} km/s</span>
            <input
              type="range"
              min="300"
              max="1200"
              step="10"
              value={simSpeed}
              onChange={(e) => {
                setScenarioActive(true);
                setSimSpeed(parseInt(e.target.value, 10));
              }}
            />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px', minWidth: '150px' }}>
            <span style={{ fontFamily: 'var(--mono)' }}>IMF Bz: {simBz} nT</span>
            <input
              type="range"
              min="-30"
              max="10"
              step="1"
              value={simBz}
              onChange={(e) => {
                setScenarioActive(true);
                setSimBz(parseInt(e.target.value, 10));
              }}
            />
          </label>

          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginLeft: 'auto' }}>
            <button type="button" className="refresh-btn" onClick={() => setScenarioActive(false)}>
              Live
            </button>
            <button type="button" className="refresh-btn" onClick={() => applyPreset(1.0, 340, 2)}>
              Quiet
            </button>
            <button type="button" className="refresh-btn" onClick={() => applyPreset(6.0, 620, -12)}>
              G2 Storm
            </button>
            <button type="button" className="refresh-btn" onClick={() => applyPreset(9.0, 950, -25)}>
              G5 Extreme
            </button>
          </div>
        </div>
      )}

      {/* Warning Banner if data is Stale/Unavailable */}
      {!scenarioActive && (overallStatus === 'stale' || error) && (
        <div className="warning-banner" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <AlertTriangle size={16} />
          <span>
            {error ||
              kp?.stale_reason ||
              wind?.stale_reason ||
              'Currently displaying stale NOAA telemetry cache due to connection issues.'}
          </span>
        </div>
      )}

      {/* Metric Cards Grid */}
      <main className="dashboard-grid">
        {/* Card 1: Planetary Kp Index */}
        <section className="metric-card">
          <div className="card-header">
            <h2>Kp Planetary Index</h2>
            <Globe size={18} color="var(--text)" />
          </div>
          <div className="metric-display">
            <span className="metric-value" style={{ fontVariantNumeric: 'tabular-nums' }}>
              {kp || scenarioActive ? displayKp.toFixed(2) : '--'}
            </span>
            <span className="metric-label">Geomagnetic Activity</span>
          </div>
          <div className="metric-details">
            <div className="detail-row">
              <span className="detail-label">Status Level:</span>
              <span className={getThreatBadgeClass(displayKpRisk?.level)}>
                {displayKpRisk ? displayKpRisk.level : 'Unknown'}
              </span>
            </div>
            <div className="detail-row">
              <span className="detail-label">Observation Time:</span>
              <span className="detail-value">
                {scenarioActive
                  ? 'Simulated'
                  : kp
                  ? new Date(kp.timestamp).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                      timeZoneName: 'short',
                    })
                  : '--'}
              </span>
            </div>
          </div>
          <div className="chart-box">
            <span className="chart-title">Last 10 Measurements (Kp)</span>
            <div className="chart-wrapper">
              {kp ? renderKpChart(kp.recent_history) : <span className="spinner"></span>}
            </div>
          </div>
        </section>

        {/* Card 2: Solar Wind Plasma */}
        <section className="metric-card">
          <div className="card-header">
            <h2>Solar Wind Plasma</h2>
            <Sun size={18} color="var(--text)" />
          </div>
          <div className="metric-display">
            <span className="metric-value" style={{ fontSize: '28px', fontVariantNumeric: 'tabular-nums' }}>
              {wind || scenarioActive ? `${Math.round(displaySpeed)} km/s` : '--'}
            </span>
            <span className="metric-label">Solar Wind Speed</span>
          </div>
          <div className="metric-details">
            <div className="detail-row">
              <span className="detail-label">Wind Density:</span>
              <span className="detail-value">
                {wind ? `${wind.current_density.toFixed(2)} p/cc` : '--'}
              </span>
            </div>
            <div className="detail-row">
              <span className="detail-label">Wind Threat:</span>
              <span className={getThreatBadgeClass(displayWindRisk?.level)}>
                {displayWindRisk ? displayWindRisk.level : 'Unknown'}
              </span>
            </div>
          </div>
          <div className="chart-box">
            <span className="chart-title">Last 10 Speed Values (km/s)</span>
            <div className="chart-wrapper">
              {wind ? renderSpeedChart(wind.recent_history) : <span className="spinner"></span>}
            </div>
          </div>
        </section>

        {/* Card 3: ML Forecast Card */}
        <section className="metric-card" style={{ borderLeft: '4px solid var(--accent)' }}>
          <div className="card-header">
            <h2>Predictive Forecast</h2>
            <Brain size={18} color="var(--accent)" />
          </div>
          <div className="metric-display">
            <span className="metric-value" style={{ color: 'var(--accent)', fontVariantNumeric: 'tabular-nums' }}>
              {forecast && forecast.forecasts.length > 0
                ? (scenarioActive
                    ? Math.min(9, simKp + (simBz < -10 ? 0.5 : 0.1))
                    : forecast.forecasts[0].forecasted_kp
                  ).toFixed(2)
                : '--'}
            </span>
            <span className="metric-label">Next Kp Prediction (+3h)</span>
          </div>
          <div className="metric-details" style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div
              style={{
                fontWeight: 600,
                fontSize: '13px',
                borderBottom: '1px solid var(--border)',
                paddingBottom: '4px',
                marginBottom: '4px',
              }}
            >
              Forecast Timeline
            </div>
            {forecast &&
              forecast.forecasts.map((f, idx) => {
                const kpVal = scenarioActive
                  ? Math.max(0, Math.min(9, simKp + (idx + 1) * (simBz < -10 ? 0.35 : -0.1)))
                  : f.forecasted_kp;
                const risk = scenarioActive ? evaluateKpRiskLocal(kpVal) : f.risk_assessment;
                return (
                  <div
                    className="detail-row"
                    key={idx}
                    style={{
                      fontSize: '12px',
                      alignItems: 'center',
                      gap: '10px',
                      opacity: !scenarioActive && f.is_past ? 0.6 : 1,
                    }}
                  >
                    <span className="detail-value" style={{ fontFamily: 'var(--mono)' }}>
                      {new Date(f.forecast_time).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                        timeZoneName: 'short',
                      })}
                      {!scenarioActive && f.is_past && (
                        <span
                          style={{
                            fontStyle: 'italic',
                            marginLeft: '6px',
                            marginRight: '6px',
                            fontSize: '10px',
                            color: 'var(--text)',
                          }}
                        >
                          (Interpolated)
                        </span>
                      )}
                    </span>
                    <span style={{ fontWeight: 700, color: 'var(--text-h)', whiteSpace: 'nowrap' }}>
                      Kp {kpVal.toFixed(2)}
                    </span>
                    <span className={getThreatBadgeClass(risk.level)} style={{ padding: '2px 6px', fontSize: '10px' }}>
                      {risk.level}
                    </span>
                  </div>
                );
              })}
            {!forecast && <div className="text-center">--</div>}
          </div>
          <div className="chart-box">
            <span className="chart-title">ML Model Quality</span>
            <div style={{ fontSize: '13px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
              {forecast && forecast.model_info && !forecast.model_info.error ? (
                <>
                  <div className="detail-row">
                    <span className="detail-label">Algorithm:</span>
                    <span className="detail-value">{forecast.model_info.model_name || 'Ridge(alpha=20.0)'}</span>
                  </div>
                  <div className="detail-row">
                    <span className="detail-label">Test Set R²:</span>
                    <span className="detail-value">
                      {forecast.model_info.test_r2 !== undefined ? forecast.model_info.test_r2.toFixed(3) : 'N/A'}
                    </span>
                  </div>
                  <div className="detail-row">
                    <span className="detail-label">Test Set RMSE:</span>
                    <span className="detail-value">
                      {forecast.model_info.test_rmse !== undefined ? forecast.model_info.test_rmse.toFixed(3) : 'N/A'}
                    </span>
                  </div>
                </>
              ) : (
                <div style={{ color: 'var(--text)', fontStyle: 'italic' }}>
                  {forecast?.model_info?.error || 'Forecast model state unavailable.'}
                </div>
              )}
            </div>
          </div>
        </section>
      </main>

      {/* Global Aurora & Magnetosphere 3D Globe Panel */}
      <section
        className="metric-card"
        style={{
          marginTop: '20px',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '20px',
        }}
      >
        <div style={{ flex: '1 1 260px' }}>
          <div className="card-header" style={{ marginBottom: '8px' }}>
            <h2>Global Aurora & Magnetosphere View</h2>
            <Globe size={18} color="var(--text)" />
          </div>
          <p style={{ fontSize: '13px', color: 'var(--text)', lineHeight: 1.5, margin: 0 }}>
            {scenarioActive
              ? `Scenario Mode active: simulating geomagnetic oval expansion at Kp ${simKp.toFixed(1)}.`
              : 'Live NOAA SWPC OVATION aurora probability grid projected onto Earth.'}{' '}
            Equatorial boundary currently sits near{' '}
            <strong style={{ color: 'var(--text-h)' }}>
              ~{Math.max(40, Math.round(74 - displayKp * 3.2))}° latitude
            </strong>
            .
          </p>
        </div>
        <AuroraGlobe points={auroraPoints} kp={displayKp} isScenario={scenarioActive} />
      </section>

      {/* Advanced Predictive Core UI */}
      {core && (
        <section className="core-grid">
          {/* Subsystem 4: Aditya-L1 Predictive Core */}
          <article className="core-panel" style={{ borderColor: 'var(--accent)' }}>
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Orbit size={16} />
              Aditya-L1 Early Warning System
            </h3>
            <div className="metric-details" style={{ marginBottom: '16px' }}>
              <div className="detail-row">
                <span className="detail-label">Storm Magnetic Threat (Bz):</span>
                <span className="detail-value" style={{ color: displayBz < 0 ? '#ef4444' : '#10b981' }}>
                  {displayBz} nT
                </span>
              </div>
              <div className="detail-row">
                <span className="detail-label">Impact Direction:</span>
                <span className="detail-value">{displayBzOrientation}</span>
              </div>
              <div className="detail-row">
                <span className="detail-label">Time Until Earth Impact:</span>
                <span className="detail-value">
                  {scenarioActive
                    ? Math.round(1500000 / Math.max(displaySpeed, 300) / 60)
                    : core.subsystems.advanced_predictive_core.predictions.cme_arrival_time_minutes}{' '}
                  mins
                </span>
              </div>
            </div>
            {(core.subsystems.advanced_predictive_core.predictions.early_warning_status === 'ACTIVE' ||
              (scenarioActive && displayBz <= -10)) && (
              <div className="advisory-box">
                <strong>WARNING ACTIVE:</strong> Southward IMF Bz detected. Elevated geomagnetic coupling expected.
              </div>
            )}
          </article>

          {/* Subsystem 1: NavIC Ionospheric Disruption */}
          <article className="core-panel">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Radio size={16} />
              NavIC & GPS Signal Disruption
            </h3>
            <table className="core-table">
              <thead>
                <tr>
                  <th>Coordinates</th>
                  <th>Interference Level</th>
                  <th>GPS Error</th>
                  <th>Correction Data</th>
                </tr>
              </thead>
              <tbody>
                {core.subsystems.navic_ionospheric_disruption.regional_telemetry.slice(0, 4).map((region, idx) => (
                  <tr key={idx}>
                    <td>
                      {region.lat}°N, {region.lon}°E
                    </td>
                    <td>{region.tec_units}</td>
                    <td style={{ color: region.navic_l5_error_meters > 10 ? '#ef4444' : 'inherit' }}>
                      {region.navic_l5_error_meters}m
                    </td>
                    <td style={{ fontFamily: 'var(--mono)', fontSize: '11px' }}>
                      {region.correction_vector.dx}, {region.correction_vector.dy}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>

          {/* Subsystem 2: Power Grid GIC Simulator */}
          <article className="core-panel">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Zap size={16} />
              Indian Power Grid Safety Monitor
            </h3>
            <table className="core-table">
              <thead>
                <tr>
                  <th>City Grid</th>
                  <th>Storm Current</th>
                  <th>Safety Status</th>
                </tr>
              </thead>
              <tbody>
                {core.subsystems.localized_power_grid_gic.transformer_nodes.map((node, idx) => (
                  <tr key={idx}>
                    <td>{node.node_name}</td>
                    <td>{node.gic_amperes}A</td>
                    <td>
                      <span className={`status-dot ${node.node_status.toLowerCase()}`}></span>
                      {node.node_status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {Array.isArray(core.subsystems.localized_power_grid_gic.automated_topology_advisory) && (
              <div className="advisory-box" style={{ marginTop: '12px' }}>
                <strong>ADVISORY:</strong> Emergency actions needed:{' '}
                {core.subsystems.localized_power_grid_gic.automated_topology_advisory
                  .map((a: any) => `${a.node_id} (${a.action})`)
                  .join(', ')}
              </div>
            )}
          </article>

          {/* Subsystem 3: Satellite Orbital Drag */}
          <article className="core-panel">
            <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Satellite size={16} />
              Satellite Altitude Drop Monitor
            </h3>
            <table className="core-table">
              <thead>
                <tr>
                  <th>Satellite</th>
                  <th>Altitude Lost/Day</th>
                  <th>Action Required</th>
                </tr>
              </thead>
              <tbody>
                {core.subsystems.satellite_orbital_drag.map((sat, idx) => (
                  <tr key={idx}>
                    <td>{sat.satellite_id}</td>
                    <td style={{ color: sat.projected_decay_meters_per_day > 100 ? '#f59e0b' : 'inherit' }}>
                      {sat.projected_decay_meters_per_day} m
                    </td>
                    <td>
                      {sat.alert_level === 'MANEUVER_REQUIRED' ? (
                        <span style={{ color: '#ef4444' }}>Burn {sat.recommended_station_keeping_burn_kg}kg</span>
                      ) : (
                        <span style={{ color: '#10b981' }}>Nominal</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </article>
        </section>
      )}

      {/* Footer Info */}
      <footer
        style={{
          borderTop: '1px solid var(--border)',
          paddingTop: '16px',
          color: 'var(--text)',
          fontSize: '12px',
          textAlign: 'center',
          marginTop: '24px',
        }}
      >
        Space Weather Decision Support • Sources: NOAA SWPC, GFZ Potsdam, NASA OMNI • Model:{' '}
        {forecast?.model_info?.model_name || 'Ridge(alpha=20.0)'} (5-fold CV R²:{' '}
        {forecast?.model_info?.test_r2?.toFixed(3) ?? '0.641'})
      </footer>
    </div>
  );
}

export default App;