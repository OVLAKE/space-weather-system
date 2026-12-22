from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any, Optional
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import requests
import logging
import joblib
import os
from antigravity_core import AntigravitySuite

logger = logging.getLogger("space-weather")

app = FastAPI(
    title="Space Weather Decision Support API",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


NOAA_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
NOAA_PLASMA_URL = "https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind-1-hour.json"

# ---------------------------------------------------------------------------
# In-memory cache: stores the last successful response for each endpoint.
# ---------------------------------------------------------------------------
_cache: Dict[str, Dict[str, Any]] = {}


def _cache_set(key: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Store a successful response in cache and mark it as live."""
    data["data_status"] = "live"
    data["fetched_at"] = datetime.now(timezone.utc).isoformat()
    _cache[key] = data
    return data


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    """Return the last cached response marked as stale, or None."""
    if key not in _cache:
        return None
    stale = dict(_cache[key])
    stale["data_status"] = "stale"
    stale["stale_reason"] = "NOAA data source temporarily unavailable; showing last known data."
    return stale


def safe_float(value, default=None) -> float | None:
    """Safely convert a value to float, returning default on failure."""
    try:
        if value is None:
            return default
        result = float(value)
        if pd.isna(result):
            return default
        return result
    except (ValueError, TypeError):
        return default


def format_utc_timestamp(ts_str: str) -> str:
    """Ensure the timestamp string is parsed and returned with a UTC timezone suffix."""
    try:
        dt = pd.to_datetime(ts_str)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.isoformat()
    except Exception:
        if not ts_str.endswith("Z") and "+" not in ts_str:
            return ts_str + "Z"
        return ts_str


def evaluate_kp_risk(kp_value: float) -> Dict[str, str]:
    """Calculates operational impact level based on Kp index."""
    if kp_value >= 7:
        return {"level": "CRITICAL", "action": "Reroute polar flights / grid mitigation"}
    elif kp_value >= 5:
        return {"level": "WARNING", "action": "Monitor HF radio / satellite degradation"}
    elif kp_value >= 4:
        return {"level": "UNSETTLED", "action": "Elevated auroral activity"}
    else:
        return {"level": "NORMAL", "action": "Nominal operations"}


def evaluate_wind_risk(speed: float) -> Dict[str, str]:
    """Calculates operational risk based on Solar Wind speed (km/s)."""
    if speed >= 800:
        return {"level": "CRITICAL", "action": "Extreme solar wind detected; high storm probability"}
    elif speed >= 500:
        return {"level": "WARNING", "action": "Elevated solar wind; monitor for geomagnetic disruption"}
    else:
        return {"level": "NORMAL", "action": "Nominal solar wind"}


@app.get("/")
def root():
    return {"status": "online", "message": "Space Weather API is operational"}


@app.get("/api/kp-live")
def get_live_kp_data() -> Dict[str, Any]:
    """Fetches real-time Kp-index data directly from NOAA SWPC."""
    try:
        response = requests.get(NOAA_KP_URL, timeout=15)
        response.raise_for_status()
        raw_data = response.json()

        if not raw_data or len(raw_data) < 2:
            raise ValueError("NOAA returned insufficient data.")

        header = raw_data[0]
        if isinstance(header, dict):
            df = pd.DataFrame(raw_data)
        else:
            df = pd.DataFrame(raw_data[1:], columns=header)

        if "time_tag" not in df.columns or "Kp" not in df.columns:
            raise ValueError(f"Expected 'time_tag' and 'Kp' columns, got: {list(df.columns)}")

        df["Kp_parsed"] = df["Kp"].apply(safe_float)
        df = df.dropna(subset=["Kp_parsed"])

        if df.empty:
            raise ValueError("No valid Kp data rows after filtering.")

        latest_entry = df.iloc[-1]
        time_tag = format_utc_timestamp(str(latest_entry["time_tag"]))
        kp_val = latest_entry["Kp_parsed"]

        risk_info = evaluate_kp_risk(kp_val)

        recent_history = []
        for _, row in df.tail(10).iterrows():
            recent_history.append({
                "timestamp": format_utc_timestamp(str(row["time_tag"])),
                "kp": row["Kp_parsed"],
            })

        result = {
            "timestamp": time_tag,
            "current_kp": kp_val,
            "risk_assessment": risk_info,
            "recent_history": recent_history,
        }
        return _cache_set("kp", result)

    except Exception as exc:
        logger.warning("Kp fetch failed (%s), falling back to cache.", exc)
        cached = _cache_get("kp")
        if cached is not None:
            return cached
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "current_kp": 0.0,
            "risk_assessment": evaluate_kp_risk(0.0),
            "recent_history": [],
            "data_status": "unavailable",
            "stale_reason": "NOAA data source unreachable and no cached data available yet.",
        }


@app.get("/api/solar-wind-live")
def get_live_solar_wind() -> Dict[str, Any]:
    """Fetches real-time Solar Wind plasma data directly from NOAA SWPC."""
    try:
        response = requests.get(NOAA_PLASMA_URL, timeout=15)
        response.raise_for_status()
        raw_data = response.json()

        if not raw_data or len(raw_data) < 2:
            raise ValueError("NOAA returned insufficient data.")

        header = raw_data[0]
        if isinstance(header, dict):
            df = pd.DataFrame(raw_data)
        else:
            df = pd.DataFrame(raw_data[1:], columns=header)

        for col in ["time_tag", "speed", "density"]:
            if col not in df.columns:
                raise ValueError(f"Missing expected column '{col}'. Got: {list(df.columns)}")

        df["speed_parsed"] = df["speed"].apply(safe_float)
        df["density_parsed"] = df["density"].apply(safe_float)
        df = df.dropna(subset=["speed_parsed", "density_parsed"])

        if df.empty:
            raise ValueError("No valid solar wind data rows after filtering.")

        latest_entry = df.iloc[-1]
        time_tag = str(latest_entry["time_tag"])
        wind_speed = latest_entry["speed_parsed"]
        wind_density = latest_entry["density_parsed"]

        risk_info = evaluate_wind_risk(wind_speed)

        recent_history = []
        for _, row in df.tail(10).iterrows():
            recent_history.append({
                "timestamp": str(row["time_tag"]),
                "speed": row["speed_parsed"],
                "density": row["density_parsed"],
            })

        result = {
            "timestamp": time_tag,
            "current_speed": wind_speed,
            "current_density": wind_density,
            "risk_assessment": risk_info,
            "recent_history": recent_history,
        }
        return _cache_set("solar_wind", result)

    except Exception as exc:
        logger.warning("Solar wind fetch failed (%s), falling back to cache.", exc)
        cached = _cache_get("solar_wind")
        if cached is not None:
            return cached
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "current_speed": 0.0,
            "current_density": 0.0,
            "risk_assessment": evaluate_wind_risk(0.0),
            "recent_history": [],
            "data_status": "unavailable",
            "stale_reason": "NOAA data source unreachable and no cached data available yet.",
        }


# --- ML FORECAST ENDPOINT ---

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "kp_forecast_model.joblib")
_model_artifact = None


def get_model():
    global _model_artifact
    if _model_artifact is None:
        if os.path.exists(MODEL_PATH):
            try:
                _model_artifact = joblib.load(MODEL_PATH)
            except Exception as e:
                logger.error("Failed to load ML model: %s", e)
        else:
            logger.warning("Model file not found at %s. Predictions will use fallback.", MODEL_PATH)
    return _model_artifact


@app.get("/api/kp-forecast")
def get_kp_forecast() -> Dict[str, Any]:
    """Forecasts the next 3-hour Kp index steps using the trained ML model."""
    try:
        response = requests.get(NOAA_KP_URL, timeout=15)
        response.raise_for_status()
        raw_data = response.json()

        if not raw_data or len(raw_data) < 2:
            raise ValueError("NOAA returned insufficient data.")

        header = raw_data[0]
        if isinstance(header, dict):
            df = pd.DataFrame(raw_data)
        else:
            df = pd.DataFrame(raw_data[1:], columns=header)

        if "time_tag" not in df.columns or "Kp" not in df.columns:
            raise ValueError(f"Expected 'time_tag' and 'Kp' columns, got: {list(df.columns)}")

        df["Kp_parsed"] = df["Kp"].apply(safe_float)
        df = df.dropna(subset=["Kp_parsed"])

        df = df.sort_values("time_tag").reset_index(drop=True)
        latest_5 = df.tail(5).reset_index(drop=True)

        if len(latest_5) < 5:
            raise ValueError("Insufficient data history (need at least 5 readings) to construct lag features.")

        curr_kp = latest_5.loc[4, "Kp_parsed"]
        curr_kp_1 = latest_5.loc[3, "Kp_parsed"]
        curr_kp_2 = latest_5.loc[2, "Kp_parsed"]
        curr_kp_3 = latest_5.loc[1, "Kp_parsed"]
        curr_kp_4 = latest_5.loc[0, "Kp_parsed"]

        time_tag_t = pd.to_datetime(latest_5.loc[4, "time_tag"])
        if time_tag_t.tzinfo is None:
            time_tag_t = time_tag_t.tz_localize("UTC")

        kp_t = curr_kp

        forecast_list = []
        # Fetch latest live solar wind inputs for the 20-feature model
        artifact = get_model()
        medians = artifact.get("feature_medians", {}) if artifact else {}
        try:
            sw_res = get_live_solar_wind()
            live_speed = float(sw_res.get("current_speed", medians.get("speed", 400.0)))
            live_density = float(sw_res.get("current_density", medians.get("density", 5.0)))
        except Exception:
            live_speed = float(medians.get("speed", 400.0))
            live_density = float(medians.get("density", 5.0))

        live_bz_gsm = float(medians.get("bz_gsm", 0.0))
        live_bz_south = float(max(0.0, -live_bz_gsm))
        dynamic_pressure = float(1.6726e-6 * live_density * (live_speed ** 2))
        electric_field_ey = float((live_speed * live_bz_south) / 1000.0)

        forecast_list = []
        current_time = time_tag_t
        now_utc = pd.Timestamp.now(tz="UTC")

        while len(forecast_list) < 3:
            roll_mean = (curr_kp + curr_kp_1 + curr_kp_2) / 3.0
            roll_max = max(curr_kp, curr_kp_1, curr_kp_2)
            roll_std = float(np.std([curr_kp, curr_kp_1, curr_kp_2], ddof=1))
            kp_trend = curr_kp - curr_kp_2
            kp_diff_1 = curr_kp - curr_kp_1
            step_hour = current_time.hour

            features = {
                "kp_current": curr_kp,
                "kp_lag_1": curr_kp_1,
                "kp_lag_2": curr_kp_2,
                "kp_lag_3": curr_kp_3,
                "kp_lag_4": curr_kp_4,
                "kp_rolling_mean_3": roll_mean,
                "kp_rolling_max_3": roll_max,
                "kp_rolling_std_3": roll_std,
                "kp_trend": kp_trend,
                "kp_diff_1": kp_diff_1,
                "speed": live_speed,
                "density": live_density,
                "bz_gsm": live_bz_gsm,
                "bz_south": live_bz_south,
                "dynamic_pressure": dynamic_pressure,
                "electric_field_ey": electric_field_ey,
                "speed_lag_1": live_speed,
                "bz_south_lag_1": live_bz_south,
                "hour_sin": float(np.sin(2 * np.pi * step_hour / 24.0)),
                "hour_cos": float(np.cos(2 * np.pi * step_hour / 24.0)),
            }

            if artifact is not None:
                model = artifact["model"]
                feature_cols = artifact["feature_columns"]
                X_pred = pd.DataFrame([features])[feature_cols]
                pred_val = float(model.predict(X_pred)[0])
            else:
                pred_val = curr_kp

            pred_val = max(0.0, min(9.0, round(pred_val, 2)))

            current_time = current_time + pd.Timedelta(hours=3)

            risk = evaluate_kp_risk(pred_val)
            is_past = current_time < now_utc - pd.Timedelta(minutes=15)

            forecast_list.append({
                "forecast_time": current_time.isoformat(),
                "forecasted_kp": pred_val,
                "risk_assessment": risk,
                "is_past": is_past,
            })

            curr_kp_4 = curr_kp_3
            curr_kp_3 = curr_kp_2
            curr_kp_2 = curr_kp_1
            curr_kp_1 = curr_kp
            curr_kp = pred_val

        if artifact is not None:
            model_info = {
                "model_name": artifact.get("model_name", "Ridge(alpha=5.0)"),
                "training_samples": artifact.get("training_samples"),
                "test_rmse": artifact.get("test_rmse"),
                "test_r2": artifact.get("test_r2"),
            }
        else:
            model_info = {"warning": "Model not found; using persistence fallback"}

        result = {
            "observation_time": time_tag_t.isoformat(),
            "current_kp": kp_t,
            "forecasts": forecast_list,
            "model_info": model_info,
        }
        return _cache_set("kp_forecast", result)

    except Exception as exc:
        logger.warning("Kp forecast fetch failed (%s), falling back to cache.", exc)
        cached = _cache_get("kp_forecast")
        if cached is not None:
            return cached
        now = datetime.now(timezone.utc)
        return {
            "observation_time": now.isoformat(),
            "current_kp": 0.0,
            "forecasts": [
                {
                    "forecast_time": (now + pd.Timedelta(hours=3 * i)).isoformat(),
                    "forecasted_kp": 0.0,
                    "risk_assessment": evaluate_kp_risk(0.0),
                }
                for i in range(1, 4)
            ],
            "model_info": {"error": "NOAA unreachable and model/cache unavailable"},
            "data_status": "unavailable",
            "stale_reason": "NOAA data source unreachable and no cached data available yet.",
        }


@app.get("/api/antigravity-core")
def get_antigravity_core():
    """
    Instantiates the AntigravitySuite, fetches the latest live global inputs,
    and returns the simulated physics payload (NavIC, Grid, Aditya-L1, Orbits).
    """
    try:
        kp_res = get_live_kp_data()
        kp = float(kp_res.get("current_kp", 0.0))

        sw_res = get_live_solar_wind()
        speed = float(sw_res.get("current_speed", 400.0))
        density = float(sw_res.get("current_density", 5.0))
    except Exception as e:
        logger.warning(f"Core fallback: {e}")
        kp = 0.0
        speed = 400.0
        density = 5.0

    suite = AntigravitySuite()
    return suite.run_full_diagnostics(kp=kp, speed=speed, density=density)

NOAA_AURORA_URL = "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json"


@app.get("/api/global-aurora")
def get_global_aurora() -> Dict[str, Any]:
    """Fetches NOAA SWPC's live global OVATION aurora probability grid (downsampled)."""
    try:
        response = requests.get(NOAA_AURORA_URL, timeout=15)
        response.raise_for_status()
        payload = response.json()

        coords = payload.get("coordinates", [])
        # Keep only active auroral points (probability >= 15) and downsample for fast rendering
        points = [
            {"lon": lon, "lat": lat, "prob": prob}
            for lon, lat, prob in coords[::2]
            if prob >= 15
        ]

        result = {
            "observation_time": payload.get("Observation Time"),
            "forecast_time": payload.get("Forecast Time"),
            "point_count": len(points),
            "points": points,
        }
        return _cache_set("global_aurora", result)

    except Exception as exc:
        logger.warning("Global aurora fetch failed (%s), falling back to cache.", exc)
        cached = _cache_get("global_aurora")
        if cached is not None:
            return cached
        return {
            "observation_time": datetime.now(timezone.utc).isoformat(),
            "forecast_time": datetime.now(timezone.utc).isoformat(),
            "point_count": 0,
            "points": [],
            "data_status": "unavailable",
            "stale_reason": "NOAA aurora grid temporarily unavailable.",
        }