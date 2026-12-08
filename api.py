from __future__ import annotations

import io
import json
import logging
import math
import os
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from analysis import (
    ANOMALY_METHODS,
    COLUMN_ALIASES,
    PARAM_KEYS,
    PARAM_SPECS,
    PROTOTYPE_DISCLAIMER,
    SAMPLE_DATA_PATH,
    SKLEARN_AVAILABLE,
    auto_detect_columns,
    get_default_thresholds,
    prepare_environmental_dataframe,
    run_environmental_analysis,
)

logger = logging.getLogger("smart_env_api")

# ---------------------------------------------------------------------------
# CORS Configuration (Dev localhost + Configurable Production Origins)
# ---------------------------------------------------------------------------
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
RAW_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "")

DEV_LOCAL_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8080",
]


def resolve_cors_settings() -> Dict[str, Any]:
    configured = [
        origin.strip().rstrip("/")
        for origin in RAW_ALLOWED_ORIGINS.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    if APP_ENV == "production":
        if not configured:
            logger.warning(
                "APP_ENV=production with no valid ALLOWED_ORIGINS configured; "
                "cross-origin requests are disabled until ALLOWED_ORIGINS is set."
            )
        return {"allow_origins": configured, "allow_origin_regex": None}

    combined = list(dict.fromkeys(DEV_LOCAL_ORIGINS + configured))
    return {
        "allow_origins": combined,
        "allow_origin_regex": r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    }


cors_cfg = resolve_cors_settings()

app = FastAPI(
    title="Smart Environment Monitoring System API",
    description=(
        "REST API exposing software-based indoor/outdoor environmental analysis, "
        "rule-based condition classification, Isolation Forest anomaly detection "
        "(with Z-score/step-spike fallback), and dynamic recommendations."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_cfg["allow_origins"],
    allow_origin_regex=cors_cfg["allow_origin_regex"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ParameterThresholdOverride(BaseModel):
    caution_high: Optional[float] = None
    warning_high: Optional[float] = None
    caution_low: Optional[float] = None
    warning_low: Optional[float] = None


class EnvironmentalReadingInput(BaseModel):
    timestamp: Optional[str] = Field(
        default=None,
        description="ISO-8601 timestamp string (auto-generated if omitted).",
    )
    temperature_c: Optional[float] = Field(default=None, description="Temperature in °C")
    humidity_pct: Optional[float] = Field(default=None, description="Relative humidity in %")
    pm25_ugm3: Optional[float] = Field(default=None, description="PM2.5 in µg/m³")
    pm10_ugm3: Optional[float] = Field(default=None, description="PM10 in µg/m³")
    gas_sensor_au: Optional[float] = Field(default=None, description="General gas sensor response in AU")
    notes: Optional[str] = Field(default="", description="Optional event note")

    # Optional common aliases for convenience
    temperature: Optional[float] = Field(default=None, exclude=True)
    humidity: Optional[float] = Field(default=None, exclude=True)
    pm25: Optional[float] = Field(default=None, exclude=True)
    pm10: Optional[float] = Field(default=None, exclude=True)
    gas_response: Optional[float] = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def resolve_aliases_and_validate(self) -> "EnvironmentalReadingInput":
        if self.temperature_c is None and self.temperature is not None:
            self.temperature_c = self.temperature
        if self.humidity_pct is None and self.humidity is not None:
            self.humidity_pct = self.humidity
        if self.pm25_ugm3 is None and self.pm25 is not None:
            self.pm25_ugm3 = self.pm25
        if self.pm10_ugm3 is None and self.pm10 is not None:
            self.pm10_ugm3 = self.pm10
        if self.gas_sensor_au is None and self.gas_response is not None:
            self.gas_sensor_au = self.gas_response

        missing = [k for k in PARAM_KEYS if getattr(self, k) is None]
        if missing:
            raise ValueError(
                f"Missing required environmental reading field(s): {', '.join(missing)}"
            )
        for key in PARAM_KEYS:
            value = getattr(self, key)
            spec = PARAM_SPECS[key]
            if value is not None and not (spec.min_bound <= value <= spec.max_bound):
                raise ValueError(
                    f"{key} must be between {spec.min_bound:g} and {spec.max_bound:g}."
                )
        return self

    def to_row_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "temperature_c": self.temperature_c,
            "humidity_pct": self.humidity_pct,
            "pm25_ugm3": self.pm25_ugm3,
            "pm10_ugm3": self.pm10_ugm3,
            "gas_sensor_au": self.gas_sensor_au,
            "notes": self.notes or "",
        }

    @field_validator(
        "temperature_c", "humidity_pct", "pm25_ugm3", "pm10_ugm3", "gas_sensor_au",
        "temperature", "humidity", "pm25", "pm10", "gas_response",
    )
    @classmethod
    def require_finite_numbers(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("Sensor readings must be finite numbers.")
        return value


class AnalyzeRequest(BaseModel):
    reading: Optional[EnvironmentalReadingInput] = Field(
        default=None,
        description="Single reading object (alternative to top-level parameter fields or 'readings').",
    )
    readings: Optional[List[EnvironmentalReadingInput]] = Field(
        default=None,
        description="List of chronological readings for time-series analysis and ML anomaly detection.",
    )
    # Direct single-reading fields for flat JSON convenience
    timestamp: Optional[str] = None
    temperature_c: Optional[float] = None
    humidity_pct: Optional[float] = None
    pm25_ugm3: Optional[float] = None
    pm10_ugm3: Optional[float] = None
    gas_sensor_au: Optional[float] = None
    notes: Optional[str] = ""
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    pm25: Optional[float] = None
    pm10: Optional[float] = None
    gas_response: Optional[float] = None

    environment_mode: Literal["Indoor", "Outdoor"] = Field(
        default="Indoor",
        description="Context used by the dynamic recommendation engine.",
    )
    thresholds: Optional[Dict[str, ParameterThresholdOverride]] = Field(
        default=None,
        description="Optional demonstration threshold overrides keyed by parameter name.",
    )
    anomaly_method: Literal[
        "Auto (Isolation Forest with Rule Fallback)",
        "Isolation Forest (ML)",
        "Rule-Based Fallback (Z-Score & Spike)",
    ] = "Auto (Isolation Forest with Rule Fallback)"
    contamination: float = Field(default=0.05, ge=0.01, le=0.5)
    zscore_threshold: float = Field(default=2.5, ge=1.0, le=5.0)
    include_readings: bool = Field(
        default=True,
        description="Whether to include the evaluated time-series array in the response.",
    )

    @model_validator(mode="after")
    def validate_payload_shape(self) -> "AnalyzeRequest":
        if self.readings is not None:
            if len(self.readings) == 0:
                raise ValueError("'readings' list cannot be empty.")
            return self
        if self.reading is not None:
            return self

        flat_payload = {
            "timestamp": self.timestamp,
            "temperature_c": self.temperature_c,
            "humidity_pct": self.humidity_pct,
            "pm25_ugm3": self.pm25_ugm3,
            "pm10_ugm3": self.pm10_ugm3,
            "gas_sensor_au": self.gas_sensor_au,
            "notes": self.notes,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "pm25": self.pm25,
            "pm10": self.pm10,
            "gas_response": self.gas_response,
        }
        self.reading = EnvironmentalReadingInput(**flat_payload)
        return self

    @field_validator(
        "temperature_c", "humidity_pct", "pm25_ugm3", "pm10_ugm3", "gas_sensor_au",
        "temperature", "humidity", "pm25", "pm10", "gas_response",
    )
    @classmethod
    def require_finite_numbers(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("Sensor readings must be finite numbers.")
        return value


def _thresholds_to_dict(
    overrides: Optional[Dict[str, ParameterThresholdOverride]],
) -> Optional[Dict[str, Dict[str, Optional[float]]]]:
    if not overrides:
        return None
    return {k: v.model_dump(exclude_unset=True) for k, v in overrides.items()}


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Smart Environment Monitoring System API",
        "version": "1.0.0",
        "environment": APP_ENV,
        "sklearn_available": SKLEARN_AVAILABLE,
        "sample_data_available": SAMPLE_DATA_PATH.exists(),
    }


@app.get("/sample-data", tags=["Data"])
def get_sample_data(
    include_analysis: bool = Query(
        default=False,
        description="When true, also runs and returns full environmental analysis on sample_data.csv.",
    ),
    environment_mode: Literal["Indoor", "Outdoor"] = Query(default="Indoor"),
) -> Dict[str, Any]:
    if not SAMPLE_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="sample_data.csv not found on server.")

    raw_df = pd.read_csv(SAMPLE_DATA_PATH)
    col_map = auto_detect_columns(list(raw_df.columns))
    clean_df, warnings_list = prepare_environmental_dataframe(raw_df, col_map)

    records: List[Dict[str, Any]] = []
    for _, row in clean_df.iterrows():
        records.append(
            {
                "timestamp": row["timestamp"].isoformat(),
                "temperature_c": float(row["temperature_c"]),
                "humidity_pct": float(row["humidity_pct"]),
                "pm25_ugm3": float(row["pm25_ugm3"]),
                "pm10_ugm3": float(row["pm10_ugm3"]),
                "gas_sensor_au": float(row["gas_sensor_au"]),
                "notes": str(row.get("notes", "")),
            }
        )

    payload: Dict[str, Any] = {
        "source": "sample_data.csv",
        "is_demo_data": True,
        "disclaimer": PROTOTYPE_DISCLAIMER,
        "count": len(records),
        "columns": list(raw_df.columns),
        "default_thresholds": get_default_thresholds(),
        "records": records,
        "warnings": warnings_list,
    }
    if include_analysis:
        payload["analysis"] = run_environmental_analysis(
            raw_df,
            col_mapping=col_map,
            environment_mode=environment_mode,
        )
    return payload


@app.post("/analyze", tags=["Analysis"])
def analyze_environmental_data(request: AnalyzeRequest) -> Dict[str, Any]:
    rows = (
        [item.to_row_dict() for item in request.readings]
        if request.readings is not None
        else [request.reading.to_row_dict()]  # type: ignore[union-attr]
    )
    raw_df = pd.DataFrame(rows)
    if raw_df["timestamp"].isna().all():
        col_map = {
            "timestamp": None,
            **{k: k for k in PARAM_KEYS},
        }
    else:
        col_map = {"timestamp": "timestamp", **{k: k for k in PARAM_KEYS}}

    try:
        return run_environmental_analysis(
            raw_df=raw_df,
            col_mapping=col_map,
            thresholds=_thresholds_to_dict(request.thresholds),
            environment_mode=request.environment_mode,
            anomaly_method=request.anomaly_method,
            contamination=request.contamination,
            zscore_threshold=request.zscore_threshold,
            include_readings=request.include_readings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analyze-csv", tags=["Analysis"])
async def analyze_uploaded_csv(
    file: UploadFile = File(..., description="CSV file containing indoor/outdoor environmental readings."),
    environment_mode: Literal["Indoor", "Outdoor"] = Form("Indoor"),
    anomaly_method: str = Form("Auto (Isolation Forest with Rule Fallback)"),
    contamination: float = Form(0.05),
    zscore_threshold: float = Form(2.5),
    thresholds_json: Optional[str] = Form(None),
    column_mapping_json: Optional[str] = Form(None),
    include_readings: bool = Form(True),
) -> Dict[str, Any]:
    if anomaly_method not in ANOMALY_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid anomaly_method '{anomaly_method}'. Must be one of: {list(ANOMALY_METHODS)}",
        )
    if not (0.01 <= contamination <= 0.5):
        raise HTTPException(status_code=400, detail="contamination must be between 0.01 and 0.5.")
    if not (1.0 <= zscore_threshold <= 5.0):
        raise HTTPException(status_code=400, detail="zscore_threshold must be between 1.0 and 5.0.")

    filename = (file.filename or "").lower()
    if filename and not filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Uploaded file must have a .csv extension.")

    # Read at most one byte over the limit so oversized uploads do not need
    # to be buffered entirely in memory before they are rejected.
    raw_bytes = await file.read(10 * 1024 * 1024 + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded CSV exceeds the 10 MB size limit.")

    decoded_text: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded_text is None:
        raise HTTPException(status_code=400, detail="Could not decode CSV file as UTF-8 or Latin-1 text.")

    try:
        raw_df = pd.read_csv(io.StringIO(decoded_text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV syntax: {exc}") from exc

    if raw_df.empty or len(raw_df.columns) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no columns or data rows.")

    col_map = auto_detect_columns(list(raw_df.columns))
    if column_mapping_json:
        try:
            custom_map = json.loads(column_mapping_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid column_mapping_json: {exc}") from exc
        if not isinstance(custom_map, dict):
            raise HTTPException(status_code=400, detail="column_mapping_json must be a JSON object.")
        for canonical, col_name in custom_map.items():
            if canonical in col_map:
                col_map[canonical] = col_name

    missing_params = [
        f"{PARAM_SPECS[k].label} ({k})"
        for k in PARAM_KEYS
        if not col_map.get(k) or col_map[k] not in raw_df.columns
    ]
    if missing_params:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Could not detect all required environmental columns in the uploaded CSV.",
                "missing_parameters": missing_params,
                "detected_columns": list(raw_df.columns),
                "supported_aliases": {k: COLUMN_ALIASES[k] for k in PARAM_KEYS},
            },
        )

    try:
        cleaned_df, _ = prepare_environmental_dataframe(raw_df, col_map)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for key in PARAM_KEYS:
        spec = PARAM_SPECS[key]
        invalid = cleaned_df.loc[
            (cleaned_df[key] < spec.min_bound) | (cleaned_df[key] > spec.max_bound), key
        ]
        if not invalid.empty:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{key} values must be between {spec.min_bound:g} and "
                    f"{spec.max_bound:g}; found {invalid.iloc[0]:g}."
                ),
            )

    parsed_thresholds: Optional[Dict[str, Dict[str, Optional[float]]]] = None
    if thresholds_json:
        try:
            raw_th = json.loads(thresholds_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid thresholds_json: {exc}") from exc
        if not isinstance(raw_th, dict):
            raise HTTPException(status_code=400, detail="thresholds_json must be a JSON object.")
        parsed_thresholds = raw_th

    try:
        result = run_environmental_analysis(
            raw_df=raw_df,
            col_mapping=col_map,
            thresholds=parsed_thresholds,
            environment_mode=environment_mode,
            anomaly_method=anomaly_method,
            contamination=contamination,
            zscore_threshold=zscore_threshold,
            include_readings=include_readings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["filename"] = file.filename
    return result


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
