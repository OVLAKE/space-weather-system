// Uses relative /api paths so Vite's dev proxy (port 8000) handles routing cleanly
const BASE_URL = '';

export interface SpaceWeatherData {
  timestamp: string;
  risk_assessment: {
    level: string;
    action: string;
  };
  current_kp?: number;
  current_speed?: number;
  current_density?: number;
  recent_history?: Array<{ timestamp: string; kp?: number; speed?: number; density?: number }>;
  data_status?: 'live' | 'stale' | 'unavailable';
  stale_reason?: string;
  [key: string]: any;
}

export interface AuroraPoint {
  lon: number;
  lat: number;
  prob: number;
}

export interface GlobalAuroraData {
  observation_time: string;
  forecast_time: string;
  point_count: number;
  points: AuroraPoint[];
  data_status?: 'live' | 'stale' | 'unavailable';
  stale_reason?: string;
}

export const fetchKpData = async (): Promise<SpaceWeatherData | null> => {
  try {
    const response = await fetch(`${BASE_URL}/api/kp-live?_t=${Date.now()}`, { cache: 'no-store' });
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error('Could not fetch Kp-index data:', error);
    return null;
  }
};

export const fetchSolarWindData = async (): Promise<SpaceWeatherData | null> => {
  try {
    const response = await fetch(`${BASE_URL}/api/solar-wind-live?_t=${Date.now()}`, { cache: 'no-store' });
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error('Could not fetch Solar Wind data:', error);
    return null;
  }
};

export const fetchGlobalAuroraData = async (): Promise<GlobalAuroraData | null> => {
  try {
    const response = await fetch(`${BASE_URL}/api/global-aurora?_t=${Date.now()}`, { cache: 'no-store' });
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error('Could not fetch global aurora data:', error);
    return null;
  }
};