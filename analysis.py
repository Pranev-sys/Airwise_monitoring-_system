from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Environmental Parameter Definitions & Demonstration Thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    short_label: str
    unit: str
    decimals: int
    caution_high: float
    warning_high: float
    caution_low: Optional[float] = None
    warning_low: Optional[float] = None
    min_bound: float = 0.0
    max_bound: float = 100.0
    step: float = 1.0
    description: str = ""


PARAM_SPECS: Dict[str, ParamSpec] = {
    "temperature_c": ParamSpec(
        key="temperature_c",
        label="Temperature",
        short_label="Temp",
        unit="°C",
        decimals=1,
        caution_high=27.0,
        warning_high=31.0,
        caution_low=18.0,
        warning_low=14.0,
        min_bound=0.0,
        max_bound=55.0,
        step=0.5,
        description="Indoor ambient air temperature in degrees Celsius.",
    ),
    "humidity_pct": ParamSpec(
        key="humidity_pct",
        label="Relative Humidity",
        short_label="Humidity",
        unit="%",
        decimals=1,
        caution_high=60.0,
        warning_high=75.0,
        caution_low=30.0,
        warning_low=20.0,
        min_bound=0.0,
        max_bound=100.0,
        step=1.0,
        description="Percentage of moisture in indoor air relative to saturation.",
    ),
    "pm25_ugm3": ParamSpec(
        key="pm25_ugm3",
        label="PM2.5",
        short_label="PM2.5",
        unit="µg/m³",
        decimals=1,
        caution_high=25.0,
        warning_high=55.0,
        min_bound=0.0,
        max_bound=300.0,
        step=1.0,
        description="Fine inhalable particulate matter (<= 2.5 micrometers).",
    ),
    "pm10_ugm3": ParamSpec(
        key="pm10_ugm3",
        label="PM10",
        short_label="PM10",
        unit="µg/m³",
        decimals=1,
        caution_high=50.0,
        warning_high=100.0,
        min_bound=0.0,
        max_bound=500.0,
        step=2.0,
        description="Coarse inhalable particulate matter (<= 10 micrometers).",
    ),
    "gas_sensor_au": ParamSpec(
        key="gas_sensor_au",
        label="General Gas Sensor Response",
        short_label="Gas Response",
        unit="AU",
        decimals=0,
        caution_high=220.0,
        warning_high=350.0,
        min_bound=0.0,
        max_bound=1000.0,
        step=10.0,
        description=(
            "Un-calibrated general MOX/air-quality gas sensor index in Arbitrary Units (AU). "
            "Responds broadly to VOCs, cooking fumes, and stale indoor air."
        ),
    ),
}

PARAM_KEYS: List[str] = list(PARAM_SPECS.keys())

STATUS_RANK = {"Normal": 0, "Caution": 1, "Warning": 2}
STATUS_COLORS = {"Normal": "#10b981", "Caution": "#f59e0b", "Warning": "#ef4444"}

COLUMN_ALIASES: Dict[str, List[str]] = {
    "timestamp": ["timestamp", "time", "datetime", "date_time", "date", "recorded_at"],
    "temperature_c": ["temperature_c", "temperature", "temp_c", "temp", "t_c"],
    "humidity_pct": ["humidity_pct", "humidity", "relative_humidity", "rh", "rh_pct"],
    "pm25_ugm3": ["pm25_ugm3", "pm25", "pm2.5", "pm_2_5", "pm2_5"],
    "pm10_ugm3": ["pm10_ugm3", "pm10", "pm_10"],
    "gas_sensor_au": [
        "gas_sensor_au",
        "gas_response",
        "gas",
        "gas_index",
        "voc",
        "mq135",
        "air_quality_index",
    ],
}

SAMPLE_DATA_PATH = Path(__file__).parent / "sample_data.csv"

PROTOTYPE_DISCLAIMER = (
    "Software analysis of uploaded/simulated data — not a live sensor reading. "
    "Built-in thresholds are demonstration defaults only, not medical or regulatory certification."
)

ANOMALY_METHODS = (
    "Auto (Isolation Forest with Rule Fallback)",
    "Isolation Forest (ML)",
    "Rule-Based Fallback (Z-Score & Spike)",
)


def get_default_thresholds() -> Dict[str, Dict[str, Optional[float]]]:
    return {
        key: {
            "caution_high": float(spec.caution_high),
            "warning_high": float(spec.warning_high),
            "caution_low": float(spec.caution_low) if spec.caution_low is not None else None,
            "warning_low": float(spec.warning_low) if spec.warning_low is not None else None,
        }
        for key, spec in PARAM_SPECS.items()
    }


def merge_thresholds(
    overrides: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    merged = get_default_thresholds()
    if not overrides:
        return merged

    for key, custom_cfg in overrides.items():
        if key not in merged:
            raise ValueError(f"Unknown parameter '{key}' in thresholds. Expected one of: {PARAM_KEYS}")
        if not isinstance(custom_cfg, dict):
            raise ValueError(f"Threshold configuration for '{key}' must be an object.")
        for field_name in ("caution_high", "warning_high", "caution_low", "warning_low"):
            if field_name in custom_cfg:
                val = custom_cfg[field_name]
                merged[key][field_name] = float(val) if val is not None else None

        ch = merged[key]["caution_high"]
        wh = merged[key]["warning_high"]
        cl = merged[key]["caution_low"]
        wl = merged[key]["warning_low"]
        if ch is not None and wh is not None and wh < ch:
            raise ValueError(f"For '{key}', warning_high ({wh}) cannot be less than caution_high ({ch}).")
        if cl is not None and wl is not None and cl < wl:
            raise ValueError(f"For '{key}', caution_low ({cl}) cannot be less than warning_low ({wl}).")
        if cl is not None and ch is not None and cl > ch:
            raise ValueError(f"For '{key}', caution_low ({cl}) cannot exceed caution_high ({ch}).")

    return merged


# ---------------------------------------------------------------------------
# Data Loading & Validation Utilities
# ---------------------------------------------------------------------------
def auto_detect_columns(columns: List[str]) -> Dict[str, Optional[str]]:
    lowered = {col.strip().lower(): col for col in columns}
    mapping: Dict[str, Optional[str]] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        matched = None
        for alias in aliases:
            if alias in lowered:
                matched = lowered[alias]
                break
        if matched is None:
            for col in columns:
                norm = col.strip().lower().replace(" ", "_")
                if any(alias in norm for alias in aliases):
                    matched = col
                    break
        mapping[canonical] = matched
    return mapping


def prepare_environmental_dataframe(
    raw_df: pd.DataFrame, col_mapping: Dict[str, Optional[str]]
) -> Tuple[pd.DataFrame, List[str]]:
    """Standardize column names, parse timestamps, coerce numeric types, and report issues."""
    if raw_df.empty:
        raise ValueError("Dataset contains no rows.")

    warnings_list: List[str] = []
    df = pd.DataFrame()

    ts_col = col_mapping.get("timestamp")
    if ts_col and ts_col in raw_df.columns:
        parsed_ts = pd.to_datetime(raw_df[ts_col], errors="coerce")
        invalid_ts = int(parsed_ts.isna().sum())
        if invalid_ts == len(raw_df):
            warnings_list.append(
                f"Could not parse timestamps in '{ts_col}'; generated sequential 30-minute intervals instead."
            )
            df["timestamp"] = pd.date_range(
                end=pd.Timestamp.now().floor("min"), periods=len(raw_df), freq="30min"
            )
        else:
            df["timestamp"] = parsed_ts
            if invalid_ts > 0:
                warnings_list.append(f"Dropped {invalid_ts} row(s) with invalid timestamps.")
    else:
        warnings_list.append("No timestamp column selected; generated synthetic 30-minute intervals.")
        df["timestamp"] = pd.date_range(
            end=pd.Timestamp.now().floor("min"), periods=len(raw_df), freq="30min"
        )

    for key in PARAM_KEYS:
        src_col = col_mapping.get(key)
        if not src_col or src_col not in raw_df.columns:
            raise ValueError(f"Missing required column mapping for {PARAM_SPECS[key].label}.")
        df[key] = pd.to_numeric(raw_df[src_col], errors="coerce")

    if "notes" in raw_df.columns:
        df["notes"] = raw_df["notes"].fillna("").astype(str)
    else:
        df["notes"] = ""

    before_len = len(df)
    df = df.dropna(subset=["timestamp"] + PARAM_KEYS).copy()
    for key in PARAM_KEYS:
        df = df[np.isfinite(df[key])]
    dropped = before_len - len(df)
    if dropped > 0:
        warnings_list.append(f"Removed {dropped} row(s) containing missing or non-numeric sensor readings.")

    if df.empty:
        raise ValueError("No valid numeric rows remain after cleaning the dataset.")

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df, warnings_list


# ---------------------------------------------------------------------------
# Rule-Based Condition Evaluation
# ---------------------------------------------------------------------------
def evaluate_parameter(
    value: float, param_key: str, thresholds: Dict[str, Dict[str, Optional[float]]]
) -> Tuple[str, str]:
    cfg = thresholds[param_key]
    caution_high = cfg["caution_high"]
    warning_high = cfg["warning_high"]
    caution_low = cfg.get("caution_low")
    warning_low = cfg.get("warning_low")

    if warning_high is not None and value > warning_high:
        return "Warning", "High"
    if warning_low is not None and value < warning_low:
        return "Warning", "Low"
    if caution_high is not None and value > caution_high:
        return "Caution", "Elevated"
    if caution_low is not None and value < caution_low:
        return "Caution", "Low"
    return "Normal", "Optimal"


def evaluate_dataframe_conditions(
    df: pd.DataFrame, thresholds: Dict[str, Dict[str, Optional[float]]]
) -> pd.DataFrame:
    out = df.copy()
    for key in PARAM_KEYS:
        results = out[key].apply(lambda v: evaluate_parameter(float(v), key, thresholds))
        out[f"{key}_status"] = results.apply(lambda r: r[0])
        out[f"{key}_direction"] = results.apply(lambda r: r[1])

    def _row_overall(row: pd.Series) -> Tuple[str, str]:
        worst_rank = 0
        worst_status = "Normal"
        triggers: List[str] = []
        for key in PARAM_KEYS:
            st_val = row[f"{key}_status"]
            dir_val = row[f"{key}_direction"]
            rank = STATUS_RANK[st_val]
            if rank > worst_rank:
                worst_rank = rank
                worst_status = st_val
            if rank > 0:
                triggers.append(f"{PARAM_SPECS[key].short_label} ({dir_val} - {st_val})")
        return worst_status, ", ".join(triggers) if triggers else "All parameters within demo range"

    overall_res = out.apply(_row_overall, axis=1)
    out["overall_status"] = overall_res.apply(lambda r: r[0])
    out["triggered_by"] = overall_res.apply(lambda r: r[1])
    return out


# ---------------------------------------------------------------------------
# Anomaly Detection (Isolation Forest + Rule-Based Fallback)
# ---------------------------------------------------------------------------
def detect_anomalies(
    df: pd.DataFrame,
    method_choice: str = "Auto (Isolation Forest with Rule Fallback)",
    contamination: float = 0.05,
    zscore_threshold: float = 2.5,
) -> Tuple[pd.DataFrame, str, Optional[str]]:
    """
    Detect multivariate anomalies using Isolation Forest with an automatic or
    explicit rule-based Z-score + sudden step-spike fallback.
    """
    out = df.copy()
    features = out[PARAM_KEYS].astype(float)
    stds = features.std(ddof=0).replace(0, np.nan)
    z_scores = ((features - features.mean()) / stds).fillna(0.0).abs()
    diffs = features.diff().abs().fillna(0.0)
    diff_stds = diffs.std(ddof=0).replace(0, np.nan)
    diff_z = (diffs / diff_stds).fillna(0.0)

    fallback_reason: Optional[str] = None
    use_isolation_forest = method_choice != "Rule-Based Fallback (Z-Score & Spike)"

    if use_isolation_forest:
        if not SKLEARN_AVAILABLE:
            use_isolation_forest = False
            fallback_reason = "scikit-learn is not installed; automatically switched to rule-based fallback."
        elif len(out) < 15:
            use_isolation_forest = False
            fallback_reason = (
                f"Dataset has only {len(out)} rows (< 15 minimum for stable Isolation Forest); "
                "automatically switched to rule-based fallback."
            )
        elif float(stds.fillna(0.0).sum()) == 0.0:
            use_isolation_forest = False
            fallback_reason = "Sensor readings have zero variance; switched to rule-based fallback."

    if use_isolation_forest:
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(features.values)
        model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
        )
        preds = model.fit_predict(x_scaled)
        scores = -model.decision_function(x_scaled)  # Higher = more anomalous
        out["is_anomaly"] = preds == -1
        out["anomaly_score"] = np.round(scores, 4)
        engine_used = "Isolation Forest (Scikit-learn)"
    else:
        max_val_z = z_scores.max(axis=1)
        max_step_z = diff_z.max(axis=1)
        combined_score = np.maximum(max_val_z, max_step_z * 0.9)
        out["is_anomaly"] = (max_val_z >= zscore_threshold) | (max_step_z >= (zscore_threshold + 0.6))
        out["anomaly_score"] = np.round(combined_score, 3)
        engine_used = "Rule-Based Fallback (Z-Score & Step-Spike)"

    def _explain_anomaly(idx: int) -> str:
        if not bool(out.loc[idx, "is_anomaly"]):
            return ""
        row_z = z_scores.loc[idx].sort_values(ascending=False)
        top_params = [
            f"{PARAM_SPECS[k].short_label} (z={row_z[k]:.1f})"
            for k in row_z.index[:2]
            if row_z[k] >= 1.2
        ]
        if not top_params:
            top_params = [f"{PARAM_SPECS[row_z.index[0]].short_label} multivariate shift"]
        return ", ".join(top_params)

    out["anomaly_reason"] = [_explain_anomaly(i) for i in out.index]
    return out, engine_used, fallback_reason


# ---------------------------------------------------------------------------
# Recommendation Engine
# ---------------------------------------------------------------------------
def generate_recommendations(
    row: pd.Series,
    thresholds: Dict[str, Dict[str, Optional[float]]],
    environment_mode: str = "Indoor",
) -> List[Dict[str, str]]:
    recs: List[Dict[str, str]] = []
    is_outdoor = environment_mode == "Outdoor"

    temp_val = float(row["temperature_c"])
    hum_val = float(row["humidity_pct"])
    pm25_val = float(row["pm25_ugm3"])
    pm10_val = float(row["pm10_ugm3"])
    gas_val = float(row["gas_sensor_au"])

    temp_st, temp_dir = evaluate_parameter(temp_val, "temperature_c", thresholds)
    hum_st, hum_dir = evaluate_parameter(hum_val, "humidity_pct", thresholds)
    pm25_st, _ = evaluate_parameter(pm25_val, "pm25_ugm3", thresholds)
    pm10_st, _ = evaluate_parameter(pm10_val, "pm10_ugm3", thresholds)
    gas_st, _ = evaluate_parameter(gas_val, "gas_sensor_au", thresholds)

    # 1. High / Low Temperature
    if temp_st != "Normal" and temp_dir in ("High", "Elevated"):
        action_txt = (
            "Outdoor heat stress risk: schedule vigorous outdoor activities for cooler early-morning "
            "or evening hours, stay well hydrated, take shaded breaks, and wear breathable light clothing."
            if is_outdoor
            else "Reduce internal heat sources (turn off idle appliances, computers, or lighting; "
            "draw blinds on sunlit windows) and improve cross-ventilation or fan circulation "
            "when outdoor air is cooler."
        )
        recs.append(
            {
                "severity": temp_st,
                "title": f"High Temperature ({temp_val:.1f} °C)",
                "action": action_txt,
            }
        )
    elif temp_st != "Normal" and temp_dir == "Low":
        action_txt = (
            "Cold outdoor conditions: wear layered insulated clothing, protect against wind chill, "
            "and limit prolonged stationary outdoor exposure."
            if is_outdoor
            else "Check for cold drafts around windows/doors and adjust indoor heating or thermal "
            "insulation to restore comfort."
        )
        recs.append(
            {
                "severity": temp_st,
                "title": f"Low Temperature ({temp_val:.1f} °C)",
                "action": action_txt,
            }
        )

    # 2. High / Low Humidity
    if hum_st != "Normal" and hum_dir in ("High", "Elevated"):
        action_txt = (
            "High outdoor humidity slows sweat evaporation: reduce intense outdoor exertion, pace "
            "physical activity, wear moisture-wicking attire, and hydrate frequently in shaded areas."
            if is_outdoor
            else "Increase ventilation with exhaust fans (especially near kitchens/bathrooms), "
            "use a dehumidifier or air-conditioning dry mode, and check for indoor moisture "
            "sources such as drying clothes indoors or water leaks."
        )
        recs.append(
            {
                "severity": hum_st,
                "title": f"High Relative Humidity ({hum_val:.1f}%)",
                "action": action_txt,
            }
        )
    elif hum_st != "Normal" and hum_dir == "Low":
        action_txt = (
            "Dry outdoor air: carry drinking water during outdoor walks or workouts and protect "
            "skin and airways if windy or dusty."
            if is_outdoor
            else "Air is relatively dry; consider reducing excessive continuous heating and using "
            "passive or controlled humidification if occupant discomfort occurs."
        )
        recs.append(
            {
                "severity": hum_st,
                "title": f"Low Relative Humidity ({hum_val:.1f}%)",
                "action": action_txt,
            }
        )

    # 3. High PM2.5 / PM10
    if pm25_st != "Normal" or pm10_st != "Normal":
        worst_pm = "Warning" if ("Warning" in (pm25_st, pm10_st)) else "Caution"
        action_txt = (
            "Outdoor particulate pollution alert: limit prolonged or strenuous outdoor exercise, "
            "avoid high-traffic roads and dusty construction areas, consider wearing a well-fitting "
            "particulate mask (N95/KN95) outdoors, and keep building windows closed to limit infiltration."
            if is_outdoor
            else "Reduce indoor dust and aerosol sources (avoid smoke, incense, candles, or dry "
            "sweeping; use damp wiping or a HEPA air purifier/vacuum). Improve ventilation "
            "by opening windows ONLY when outdoor air quality is suitable (not dusty or smoky)."
        )
        recs.append(
            {
                "severity": worst_pm,
                "title": f"Elevated Particulate Matter (PM2.5: {pm25_val:.1f} µg/m³, PM10: {pm10_val:.1f} µg/m³)",
                "action": action_txt,
            }
        )

    # 4. Unusual / High Gas Sensor Response
    if gas_st != "Normal":
        action_txt = (
            "Possible localized outdoor exhaust, smoke, or VOC plume: move away from idling vehicles, "
            "open burning, or industrial fumes, avoid strenuous outdoor breathing near the source, "
            "and keep nearby building intakes/windows closed until air clears."
            if is_outdoor
            else "Inspect potential indoor sources such as cooking fumes, cleaning solvents, sprays, "
            "paints, adhesives, or stale crowded air, and ventilate safely via cross-ventilation "
            "or kitchen/bathroom exhaust. If any fuel, gas, or burning odor is suspected, check "
            "appliances immediately and step outside."
        )
        recs.append(
            {
                "severity": gas_st,
                "title": f"Unusual Gas Sensor Response ({gas_val:.0f} AU)",
                "action": action_txt,
            }
        )

    # 5. Anomaly flag
    if bool(row.get("is_anomaly", False)):
        reason = row.get("anomaly_reason", "")
        action_txt = (
            f"This reading deviates significantly from the dataset baseline ({reason}). "
            "Check for a sudden localized outdoor pollution event (traffic burst, smoke plume, or dust gust) "
            "before vigorous outdoor activity, or verify sensor stability."
            if is_outdoor
            else f"This reading deviates significantly from the dataset baseline ({reason}). "
            "Verify whether a sudden indoor activity (e.g., aerosol spray, cooking surge, "
            "soldering) occurred, or inspect the simulated/hardware sensor for drift or wiring noise."
        )
        recs.append(
            {
                "severity": "Caution",
                "title": "Statistical / ML Anomaly Flagged",
                "action": action_txt,
            }
        )

    if not recs:
        action_txt = (
            "All monitored parameters are within the demonstration range — favorable conditions for "
            "normal outdoor activities, exercise, and natural cross-ventilation."
            if is_outdoor
            else "All monitored parameters are currently in the Normal demonstration range. "
            "Maintain periodic fresh-air exchange and routine dust control to sustain indoor air quality."
        )
        recs.append(
            {
                "severity": "Normal",
                "title": f"{environment_mode} Conditions Within Demonstration Range",
                "action": action_txt,
            }
        )

    recs.sort(key=lambda r: STATUS_RANK.get(r["severity"], 0), reverse=True)
    return recs


# ---------------------------------------------------------------------------
# Summary Statistics & End-to-End Pipeline Helpers
# ---------------------------------------------------------------------------
def compute_summary_statistics(df_eval: pd.DataFrame) -> Dict[str, Any]:
    status_counts = (
        df_eval["overall_status"]
        .value_counts()
        .reindex(["Normal", "Caution", "Warning"], fill_value=0)
        .to_dict()
    )
    param_stats: List[Dict[str, Any]] = []
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        s = df_eval[key]
        st_series = df_eval[f"{key}_status"]
        std_val = float(s.std()) if len(s) > 1 else 0.0
        param_stats.append(
            {
                "key": key,
                "parameter": f"{spec.label} ({spec.unit})",
                "label": spec.label,
                "unit": spec.unit,
                "min": round(float(s.min()), spec.decimals),
                "mean": round(float(s.mean()), spec.decimals),
                "median": round(float(s.median()), spec.decimals),
                "p95": round(float(s.quantile(0.95)), spec.decimals),
                "max": round(float(s.max()), spec.decimals),
                "std_dev": round(std_val, 2),
                "caution_pct": round(float((st_series == "Caution").mean() * 100.0), 1),
                "warning_pct": round(float((st_series == "Warning").mean() * 100.0), 1),
            }
        )

    return {
        "total_readings": int(len(df_eval)),
        "status_distribution": {k: int(v) for k, v in status_counts.items()},
        "parameters": param_stats,
    }


def serialize_evaluated_row(row: pd.Series) -> Dict[str, Any]:
    ts = row["timestamp"]
    ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
    record: Dict[str, Any] = {
        "timestamp": ts_str,
        "overall_status": str(row["overall_status"]),
        "triggered_by": str(row["triggered_by"]),
        "is_anomaly": bool(row["is_anomaly"]),
        "anomaly_score": float(row["anomaly_score"]),
        "anomaly_reason": str(row.get("anomaly_reason", "")),
        "notes": str(row.get("notes", "")),
    }
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        record[key] = round(float(row[key]), max(spec.decimals, 2))
        record[f"{key}_status"] = str(row[f"{key}_status"])
        record[f"{key}_direction"] = str(row[f"{key}_direction"])
    return record


def run_environmental_analysis(
    raw_df: pd.DataFrame,
    col_mapping: Optional[Dict[str, Optional[str]]] = None,
    thresholds: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
    environment_mode: str = "Indoor",
    anomaly_method: str = "Auto (Isolation Forest with Rule Fallback)",
    contamination: float = 0.05,
    zscore_threshold: float = 2.5,
    include_readings: bool = True,
) -> Dict[str, Any]:
    """Run the full analysis pipeline and return a JSON-serializable response payload."""
    if environment_mode not in ("Indoor", "Outdoor"):
        raise ValueError("environment_mode must be 'Indoor' or 'Outdoor'.")
    if anomaly_method not in ANOMALY_METHODS:
        raise ValueError(f"anomaly_method must be one of {ANOMALY_METHODS}.")

    active_thresholds = merge_thresholds(thresholds)
    detected_map = col_mapping if col_mapping is not None else auto_detect_columns(list(raw_df.columns))
    df_clean, prep_warnings = prepare_environmental_dataframe(raw_df, detected_map)
    df_eval = evaluate_dataframe_conditions(df_clean, active_thresholds)
    df_eval, engine_used, fallback_note = detect_anomalies(
        df_eval,
        method_choice=anomaly_method,
        contamination=contamination,
        zscore_threshold=zscore_threshold,
    )

    active_row = df_eval.iloc[-1]
    prev_row = df_eval.iloc[-2] if len(df_eval) > 1 else active_row
    recommendations = generate_recommendations(
        active_row,
        active_thresholds,
        environment_mode=environment_mode,
    )
    summary_stats = compute_summary_statistics(df_eval)

    parameter_statuses: Dict[str, Dict[str, Any]] = {}
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        val = float(active_row[key])
        prev_val = float(prev_row[key])
        parameter_statuses[key] = {
            "label": spec.label,
            "short_label": spec.short_label,
            "unit": spec.unit,
            "value": round(val, max(spec.decimals, 2)),
            "delta_vs_previous": round(val - prev_val, max(spec.decimals, 2)),
            "status": str(active_row[f"{key}_status"]),
            "direction": str(active_row[f"{key}_direction"]),
            "thresholds": active_thresholds[key],
        }

    anom_df = df_eval[df_eval["is_anomaly"]]
    anomaly_total = int(len(anom_df))
    anomaly_pct = round((anomaly_total / len(df_eval)) * 100.0, 1)

    active_ts = active_row["timestamp"]
    active_reading = {
        "timestamp": active_ts.isoformat() if hasattr(active_ts, "isoformat") else str(active_ts),
        "notes": str(active_row.get("notes", "")),
        **{key: round(float(active_row[key]), max(PARAM_SPECS[key].decimals, 2)) for key in PARAM_KEYS},
    }

    return {
        "disclaimer": PROTOTYPE_DISCLAIMER,
        "environment_mode": environment_mode,
        "overall_status": str(active_row["overall_status"]),
        "triggered_by": str(active_row["triggered_by"]),
        "active_reading": active_reading,
        "parameter_statuses": parameter_statuses,
        "anomaly": {
            "engine_used": engine_used,
            "fallback_reason": fallback_note,
            "active_is_anomaly": bool(active_row["is_anomaly"]),
            "active_anomaly_score": float(active_row["anomaly_score"]),
            "active_anomaly_reason": str(active_row.get("anomaly_reason", "")),
            "total_anomalies": anomaly_total,
            "anomaly_percentage": anomaly_pct,
            "anomalies": [serialize_evaluated_row(r) for _, r in anom_df.iterrows()],
        },
        "recommendations": recommendations,
        "summary_statistics": summary_stats,
        "readings": [serialize_evaluated_row(r) for _, r in df_eval.iterrows()] if include_readings else [],
        "column_mapping": detected_map,
        "warnings": prep_warnings,
    }
