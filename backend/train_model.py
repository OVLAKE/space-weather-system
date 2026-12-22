"""
Upgraded Kp-index forecasting model training pipeline.
- Fetches multi-year 3-hour Kp history from GFZ Potsdam + latest NOAA SWPC readings.
- Fetches matching multi-year hourly solar wind (speed, density, IMF Bz) from NASA OMNI/CDAWeb
  and resamples to 3-hour windows to compute magnetospheric coupling features.
- Benchmarks a Persistence Baseline alongside Ridge, ElasticNet, RandomForest, and HistGBM
  using 5-fold TimeSeriesSplit CV with pooled out-of-fold R².
"""
import os
from datetime import datetime, timedelta, timezone
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
KP_CACHE_PATH = os.path.join(DATA_DIR, "kp_history.csv")
SW_CACHE_PATH = os.path.join(DATA_DIR, "solar_wind_history.csv")

NOAA_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
GFZ_KP_URL = "https://kp.gfz-potsdam.de/app/json/"
# NASA CDAWeb HAPI endpoint for OMNI2 hourly merged solar wind + IMF Bz
CDAWEB_HAPI_URL = "https://cdaweb.gsfc.nasa.gov/hapi/data"


def fetch_gfz_history(years: int = 2) -> pd.DataFrame:
    """Fetch multi-year 3-hour Kp history from GFZ Potsdam."""
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=365 * years)

    params = {
        "start": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
        "end": end_dt.strftime("%Y-%m-%dT23:59:59Z"),
        "index": "Kp",
    }

    print(f"Fetching {years} years of Kp history from GFZ Potsdam...")
    response = requests.get(GFZ_KP_URL, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()

    df = pd.DataFrame({
        "time_tag": pd.to_datetime(payload["datetime"], utc=True),
        "Kp": pd.to_numeric(payload["Kp"], errors="coerce"),
    })
    df = df.dropna(subset=["Kp"]).sort_values("time_tag").reset_index(drop=True)
    print(f"  Got {len(df)} historical Kp records from GFZ")
    return df


def fetch_noaa_recent() -> pd.DataFrame:
    """Fetch the latest ~7 days of Kp data from NOAA SWPC."""
    print("Fetching recent Kp data from NOAA SWPC...")
    response = requests.get(NOAA_KP_URL, timeout=30)
    response.raise_for_status()
    raw = response.json()

    df = pd.DataFrame(raw) if isinstance(raw[0], dict) else pd.DataFrame(raw[1:], columns=raw[0])
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    df["Kp"] = pd.to_numeric(df["Kp"], errors="coerce")
    df = df[["time_tag", "Kp"]].dropna(subset=["Kp"]).sort_values("time_tag").reset_index(drop=True)
    print(f"  Got {len(df)} recent Kp records from NOAA")
    return df


def fetch_kp_data(years: int = 2) -> pd.DataFrame:
    """Combine cached/GFZ multi-year history with the latest NOAA readings."""
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []

    try:
        gfz_df = fetch_gfz_history(years=years)
        gfz_df.to_csv(KP_CACHE_PATH, index=False)
        frames.append(gfz_df)
    except Exception as exc:
        print(f"  [WARN] GFZ fetch failed ({exc}). Checking local cache...")
        if os.path.exists(KP_CACHE_PATH):
            cached = pd.read_csv(KP_CACHE_PATH)
            cached["time_tag"] = pd.to_datetime(cached["time_tag"], utc=True)
            cached["Kp"] = pd.to_numeric(cached["Kp"], errors="coerce")
            frames.append(cached.dropna(subset=["Kp"]))

    try:
        frames.append(fetch_noaa_recent())
    except Exception as exc:
        print(f"  [WARN] NOAA fetch failed ({exc}).")

    if not frames:
        raise RuntimeError("Could not fetch Kp data from GFZ, local cache, or NOAA.")

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["time_tag"], keep="last")
        .sort_values("time_tag")
        .reset_index(drop=True)
    )
    print(f"  Combined Kp dataset: {len(combined)} unique 3-hour records")
    return combined


def fetch_omni_solar_wind(years: int = 2) -> pd.DataFrame:
    """
    Fetch multi-year hourly solar wind speed (V), proton density (N), and IMF Bz (BZ_GSM)
    from NASA CDAWeb HAPI (OMNI2_H0_MRG1HR), then resample into 3-hour bins.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=365 * years)

    params = {
        "id": "OMNI2_H0_MRG1HR",
        "parameters": "BZ_GSM,N,V",
        "time.min": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
        "time.max": end_dt.strftime("%Y-%m-%dT23:59:59Z"),
        "format": "csv",
    }

    try:
        print(f"Fetching {years} years of hourly solar wind + IMF Bz from NASA OMNI...")
        response = requests.get(CDAWEB_HAPI_URL, params=params, timeout=60)
        response.raise_for_status()

        from io import StringIO
        sw_df = pd.read_csv(
            StringIO(response.text),
            header=None,
            names=["time_tag", "bz_gsm", "density", "speed"],
        )
        sw_df["time_tag"] = pd.to_datetime(sw_df["time_tag"], utc=True, errors="coerce")
        for col in ["bz_gsm", "density", "speed"]:
            sw_df[col] = pd.to_numeric(sw_df[col], errors="coerce")

        # OMNI fill values: Bz=999.9, Density=999.9, Speed=9999
        sw_df.loc[sw_df["bz_gsm"].abs() > 200, "bz_gsm"] = np.nan
        sw_df.loc[(sw_df["density"] <= 0) | (sw_df["density"] > 200), "density"] = np.nan
        sw_df.loc[(sw_df["speed"] <= 150) | (sw_df["speed"] > 2000), "speed"] = np.nan

        sw_df = sw_df.dropna(subset=["time_tag"]).sort_values("time_tag")
        sw_df.to_csv(SW_CACHE_PATH, index=False)
        print(f"  Got {len(sw_df)} hourly solar wind records (cached to {SW_CACHE_PATH})")
    except Exception as exc:
        print(f"  [WARN] NASA OMNI fetch failed ({exc}). Checking local cache...")
        if os.path.exists(SW_CACHE_PATH):
            sw_df = pd.read_csv(SW_CACHE_PATH)
            sw_df["time_tag"] = pd.to_datetime(sw_df["time_tag"], utc=True, errors="coerce")
            print(f"  Loaded {len(sw_df)} records from local solar wind cache")
        else:
            return pd.DataFrame(columns=["time_tag", "speed", "density", "bz_gsm", "bz_south"])

    # Compute southward IMF Bz component before resampling
    sw_df["bz_south"] = np.maximum(0.0, -sw_df["bz_gsm"].fillna(0.0))

    # Resample to 3-hour windows matching GFZ/NOAA Kp timestamps (00, 03, 06, ...)
    sw_3h = (
        sw_df.set_index("time_tag")
        .resample("3h")
        .agg(
            speed=("speed", "mean"),
            density=("density", "mean"),
            bz_gsm=("bz_gsm", "mean"),
            bz_south=("bz_south", "mean"),
        )
        .reset_index()
    )
    return sw_3h


def build_features(kp_df: pd.DataFrame, sw_3h: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Merge Kp with 3-hour solar wind + Bz and engineer coupling features."""
    df = kp_df.copy().sort_values("time_tag").reset_index(drop=True)
    # Align Kp timestamps to exact 3-hour floor for clean merge
    df["time_tag"] = df["time_tag"].dt.floor("3h")

    if not sw_3h.empty:
        df = pd.merge(df, sw_3h, on="time_tag", how="left")
    else:
        df["speed"] = np.nan
        df["density"] = np.nan
        df["bz_gsm"] = np.nan
        df["bz_south"] = np.nan

    # Store medians for graceful fallback at live inference if a sensor drops out
    medians = {
        "speed": float(df["speed"].median()) if df["speed"].notna().any() else 400.0,
        "density": float(df["density"].median()) if df["density"].notna().any() else 5.0,
        "bz_gsm": float(df["bz_gsm"].median()) if df["bz_gsm"].notna().any() else 0.0,
        "bz_south": float(df["bz_south"].median()) if df["bz_south"].notna().any() else 0.0,
    }

    # Forward-fill short gaps, then fill any remaining NaNs with medians
    for col in ["speed", "density", "bz_gsm", "bz_south"]:
        df[col] = df[col].ffill(limit=4).fillna(medians[col])

    # Kp lag & rolling features
    df["kp_current"] = df["Kp"]
    for lag in range(1, 5):
        df[f"kp_lag_{lag}"] = df["Kp"].shift(lag)

    df["kp_rolling_mean_3"] = df["Kp"].rolling(3).mean()
    df["kp_rolling_max_3"] = df["Kp"].rolling(3).max()
    df["kp_rolling_std_3"] = df["Kp"].rolling(3).std().fillna(0.0)
    df["kp_trend"] = df["Kp"] - df["Kp"].shift(2)
    df["kp_diff_1"] = df["Kp"] - df["Kp"].shift(1)

    # Physics-informed solar wind – magnetosphere coupling features
    df["dynamic_pressure"] = 1.6726e-6 * df["density"] * (df["speed"] ** 2)  # nPa proxy
    df["electric_field_ey"] = (df["speed"] * df["bz_south"]) / 1000.0        # mV/m proxy
    df["speed_lag_1"] = df["speed"].shift(1)
    df["bz_south_lag_1"] = df["bz_south"].shift(1)

    # Cyclical UTC hour encoding
    hour = df["time_tag"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # Target: Kp at t+1 (+3h)
    df["target"] = df["Kp"].shift(-1)
    df = df.dropna()

    feature_cols = [
        "kp_current",
        "kp_lag_1", "kp_lag_2", "kp_lag_3", "kp_lag_4",
        "kp_rolling_mean_3", "kp_rolling_max_3", "kp_rolling_std_3",
        "kp_trend", "kp_diff_1",
        "speed", "density", "bz_gsm", "bz_south",
        "dynamic_pressure", "electric_field_ey",
        "speed_lag_1", "bz_south_lag_1",
        "hour_sin", "hour_cos",
    ]

    return df[feature_cols], df["target"], medians


def train_and_save():
    print("=" * 64)
    print("  Kp Forecast Model Pipeline (Kp + Solar Wind + IMF Bz)")
    print("=" * 64)

    kp_df = fetch_kp_data(years=2)
    sw_3h = fetch_omni_solar_wind(years=2)
    X, y, medians = build_features(kp_df, sw_3h)

    print(f"\nBuilt features: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target Kp range: {y.min():.2f} to {y.max():.2f} | "
          f"Storm samples (Kp>=5): {(y >= 5).sum()}")

    candidates = {
        "Ridge(alpha=1.0)": Ridge(alpha=1.0),
        "Ridge(alpha=5.0)": Ridge(alpha=5.0),
        "Ridge(alpha=20.0)": Ridge(alpha=20.0),
        "ElasticNet(alpha=0.1)": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        "RandomForest(shallow)": RandomForestRegressor(
            n_estimators=120, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "HistGBM(shallow)": HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=180, random_state=42
        ),
    }

    tscv = TimeSeriesSplit(n_splits=5)

    # Naive Persistence Baseline (predict next Kp = kp_current)
    base_rmses, base_y, base_preds = [], [], []
    for _, val_idx in tscv.split(X):
        y_val = y.iloc[val_idx]
        p_val = X["kp_current"].iloc[val_idx]
        base_rmses.append(np.sqrt(mean_squared_error(y_val, p_val)))
        base_y.extend(y_val.values)
        base_preds.extend(p_val.values)
    print(
        f"\n  {'Persistence(baseline)':24s} | CV RMSE: {np.mean(base_rmses):.4f} "
        f"| Pooled CV R²: {r2_score(base_y, base_preds):.4f}"
    )

    print("\nRunning 5-Fold Time-Series Cross-Validation...")
    best_name, best_model = None, None
    best_rmse, best_mae, best_r2 = float("inf"), float("inf"), float("-inf")

    for name, model in candidates.items():
        rmses, maes, all_y_val, all_preds = [], [], [], []
        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model.fit(X_tr, y_tr)
            preds = np.clip(model.predict(X_val), 0.0, 9.0)

            rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
            maes.append(mean_absolute_error(y_val, preds))
            all_y_val.extend(y_val.values)
            all_preds.extend(preds)

        mean_rmse, std_rmse = np.mean(rmses), np.std(rmses)
        mean_mae = np.mean(maes)
        pooled_r2 = r2_score(all_y_val, all_preds)

        print(
            f"  {name:24s} | CV RMSE: {mean_rmse:.4f} (±{std_rmse:.4f}) "
            f"| MAE: {mean_mae:.4f} | Pooled CV R²: {pooled_r2:.4f}"
        )

        if mean_rmse < best_rmse:
            best_rmse, best_mae, best_r2 = mean_rmse, mean_mae, pooled_r2
            best_name, best_model = name, model

    print(f"\n[WINNER] {best_name} | CV RMSE: {best_rmse:.4f} | Pooled CV R²: {best_r2:.4f}")

    best_model.fit(X, y)

    model_dir = os.path.join(os.path.dirname(__file__), "model")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "kp_forecast_model.joblib")

    artifact = {
        "model": best_model,
        "feature_columns": list(X.columns),
        "feature_medians": medians,
        "training_samples": len(X),
        "test_rmse": float(best_rmse),
        "test_mae": float(best_mae),
        "test_r2": float(best_r2),
        "model_name": best_name,
    }
    joblib.dump(artifact, model_path)
    print(f"\n[OK] Saved upgraded model to: {model_path}")
    return artifact


if __name__ == "__main__":
    train_and_save()