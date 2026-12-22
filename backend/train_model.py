"""
Upgraded Kp-index forecasting model training pipeline.
- Fetches multi-year historical 3-hour Kp data from GFZ Potsdam and caches it to data/kp_history.csv.
- Appends the latest NOAA SWPC readings so the series is current.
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
HISTORY_CACHE_PATH = os.path.join(DATA_DIR, "kp_history.csv")
NOAA_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
GFZ_KP_URL = "https://kp.gfz-potsdam.de/app/json/"


def fetch_gfz_history(years: int = 2) -> pd.DataFrame:
    """Fetch multi-year 3-hour Kp history from GFZ Potsdam (official Kp source)."""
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

    if isinstance(raw[0], dict):
        df = pd.DataFrame(raw)
    else:
        df = pd.DataFrame(raw[1:], columns=raw[0])

    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True)
    df["Kp"] = pd.to_numeric(df["Kp"], errors="coerce")
    df = df[["time_tag", "Kp"]].dropna(subset=["Kp"]).sort_values("time_tag").reset_index(drop=True)
    print(f"  Got {len(df)} recent Kp records from NOAA")
    return df


def fetch_kp_data(years: int = 2) -> pd.DataFrame:
    """Combine cached/GFZ multi-year history with the latest NOAA readings."""
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []

    # 1. Load historical cache or fetch from GFZ Potsdam
    try:
        gfz_df = fetch_gfz_history(years=years)
        gfz_df.to_csv(HISTORY_CACHE_PATH, index=False)
        frames.append(gfz_df)
        print(f"  Cached historical data to {HISTORY_CACHE_PATH}")
    except Exception as exc:
        print(f"  [WARN] GFZ fetch failed ({exc}). Checking local cache...")
        if os.path.exists(HISTORY_CACHE_PATH):
            cached = pd.read_csv(HISTORY_CACHE_PATH)
            cached["time_tag"] = pd.to_datetime(cached["time_tag"], utc=True)
            cached["Kp"] = pd.to_numeric(cached["Kp"], errors="coerce")
            cached = cached.dropna(subset=["Kp"])
            frames.append(cached)
            print(f"  Loaded {len(cached)} records from local cache")

    # 2. Always blend in the latest NOAA readings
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
    print(f"  Combined dataset: {len(combined)} unique 3-hour records "
          f"({combined['time_tag'].min().date()} to {combined['time_tag'].max().date()})")
    return combined


def build_features(kp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build time-series feature matrix for predicting Kp at t+1 (+3h)."""
    df = kp_df.copy().sort_values("time_tag").reset_index(drop=True)

    # Current and lag features
    df["kp_current"] = df["Kp"]
    for lag in range(1, 5):
        df[f"kp_lag_{lag}"] = df["Kp"].shift(lag)

    # Rolling statistics (window ending at t)
    df["kp_rolling_mean_3"] = df["Kp"].rolling(3).mean()
    df["kp_rolling_max_3"] = df["Kp"].rolling(3).max()
    df["kp_rolling_std_3"] = df["Kp"].rolling(3).std().fillna(0.0)

    # Short-term and medium-term momentum
    df["kp_trend"] = df["Kp"] - df["Kp"].shift(2)
    df["kp_diff_1"] = df["Kp"] - df["Kp"].shift(1)

    # Cyclical UTC hour encoding
    hour = df["time_tag"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # Target: Kp value at t+1 (next 3h)
    df["target"] = df["Kp"].shift(-1)

    df = df.dropna()

    feature_cols = [
        "kp_current",
        "kp_lag_1", "kp_lag_2", "kp_lag_3", "kp_lag_4",
        "kp_rolling_mean_3", "kp_rolling_max_3", "kp_rolling_std_3",
        "kp_trend", "kp_diff_1",
        "hour_sin", "hour_cos",
    ]

    return df[feature_cols], df["target"]


def train_and_save():
    print("=" * 60)
    print("  Kp Forecast Model Pipeline (Historical + Live Blend)")
    print("=" * 60)

    kp_df = fetch_kp_data(years=2)
    X, y = build_features(kp_df)
    print(f"\nBuilt features: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target Kp range: {y.min():.2f} to {y.max():.2f} | "
          f"Storm samples (Kp>=5): {(y >= 5).sum()}")

    candidates = {
        "Ridge(alpha=1.0)": Ridge(alpha=1.0),
        "Ridge(alpha=5.0)": Ridge(alpha=5.0),
        "Ridge(alpha=20.0)": Ridge(alpha=20.0),
        "ElasticNet(alpha=0.1)": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        "RandomForest(shallow)": RandomForestRegressor(
            n_estimators=100, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "HistGBM(shallow)": HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=150, random_state=42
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
    best_name = None
    best_rmse = float("inf")
    best_mae = float("inf")
    best_r2 = float("-inf")
    best_model = None

    for name, model in candidates.items():
        rmses, maes = [], []
        all_y_val, all_preds = [], []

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
            best_rmse = mean_rmse
            best_mae = mean_mae
            best_r2 = pooled_r2
            best_name = name
            best_model = model

    print(f"\n[WINNER] {best_name} | CV RMSE: {best_rmse:.4f} | Pooled CV R²: {best_r2:.4f}")

    # Final fit on 100% of historical + recent data
    best_model.fit(X, y)

    model_dir = os.path.join(os.path.dirname(__file__), "model")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "kp_forecast_model.joblib")

    artifact = {
        "model": best_model,
        "feature_columns": list(X.columns),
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