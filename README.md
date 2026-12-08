# Smart Environment Monitoring System Using Software-Based Environmental Data Analysis

A software-only Electronics and Communication Engineering (ECE) project that analyses indoor and outdoor environmental datasets, detects potentially unhealthy or abnormal conditions, and provides practical, actionable recommendations. The repository includes both the **Streamlit dashboard (`app.py`)** and a **FastAPI REST backend (`api.py`)** ready to connect to a **Lovable** frontend.

> **Prototype Disclaimer:** Software analysis of uploaded/simulated data — not a live sensor reading. Built-in thresholds are demonstration defaults only, not medical, safety, or regulatory certification.

---

## Project Structure

```text
Smart Environment Monitoring System/
├── analysis.py          # Shared environmental analysis, classification, anomaly & recommendation logic
├── api.py               # FastAPI REST API backend (for Lovable frontend & cloud deployment)
├── app.py               # Existing Soft Eco-Futuristic Streamlit dashboard
├── requirements.txt     # Python dependencies for both Streamlit & FastAPI
├── sample_data.csv      # Realistic demonstration dataset (92 rows, 30-min intervals)
└── README.md            # Setup, API reference, Lovable integration & Render deployment guide
```

---

## Running Locally on Windows

### 1. Setup Virtual Environment & Dependencies

```powershell
cd "path\to\Smart Environment Monitoring System"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the FastAPI Backend (`api.py`)

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

- **API Base URL:** `http://localhost:8000`
- **Interactive Swagger Docs:** `http://localhost:8000/docs`

### 3. Run the Existing Streamlit Dashboard (`app.py`)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

- **Dashboard URL:** `http://localhost:8501`

---

## Input Validation and Error Responses

- JSON readings must include all five sensor measurements. Each value must be finite and within the supported input range declared in `analysis.py` (`ParamSpec.min_bound` through `ParamSpec.max_bound`). Common aliases are accepted for single readings.
- CSV uploads must be non-empty `.csv` files no larger than 10 MB. The API detects supported column aliases, drops invalid rows using the shared analysis preparation function, and returns an HTTP 400 response with a descriptive `detail` when required data cannot be analyzed.
- `contamination` must be between `0.01` and `0.5`; `zscore_threshold` must be between `1.0` and `5.0`. Threshold overrides use the same validation as the shared analysis pipeline.
- FastAPI validation failures use its standard JSON error shape (`detail`); successful responses are JSON objects. CSV requests use `multipart/form-data` with a `file` field.

## Local Checks

With dependencies installed, run the following from the project directory:

```powershell
python -c "from fastapi.testclient import TestClient; from api import app; c=TestClient(app); print(c.get('/health').status_code); print(c.get('/sample-data').json()['count'])"
```

For a fuller interactive check, start Uvicorn as shown above and open `http://127.0.0.1:8000/docs`. The Streamlit dashboard remains available independently with `streamlit run app.py`.

---

## FastAPI Endpoints & Examples

### 1. `GET /health`
Returns backend health and environment status.

**Response:**
```json
{
  "status": "ok",
  "service": "Smart Environment Monitoring System API",
  "version": "1.0.0",
  "environment": "development",
  "sklearn_available": true,
  "sample_data_available": true
}
```

### 2. `GET /sample-data`
Returns `sample_data.csv` as JSON records. Pass `?include_analysis=true&environment_mode=Indoor` to also include full analysis.

**Response (abbreviated):**
```json
{
  "source": "sample_data.csv",
  "is_demo_data": true,
  "disclaimer": "Software analysis of uploaded/simulated data — not a live sensor reading. Built-in thresholds are demonstration defaults only, not medical or regulatory certification.",
  "count": 92,
  "columns": ["timestamp", "temperature_c", "humidity_pct", "pm25_ugm3", "pm10_ugm3", "gas_sensor_au", "notes"],
  "records": [
    {
      "timestamp": "2026-12-04T00:00:00",
      "temperature_c": 22.4,
      "humidity_pct": 48.2,
      "pm25_ugm3": 11.2,
      "pm10_ugm3": 21.5,
      "gas_sensor_au": 124.0,
      "notes": "Overnight baseline"
    }
  ]
}
```

### 3. `POST /analyze`
Analyses either a single environmental reading or a chronological `readings` array, with optional `environment_mode` (`"Indoor"` or `"Outdoor"`), `thresholds`, and anomaly detector settings.

**Example Request (Single Reading — Outdoor Mode):**
```json
{
  "temperature_c": 32.4,
  "humidity_pct": 66.0,
  "pm25_ugm3": 62.5,
  "pm10_ugm3": 112.0,
  "gas_sensor_au": 365,
  "environment_mode": "Outdoor"
}
```

**Example Request (Time-Series + Custom Thresholds):**
```json
{
  "environment_mode": "Indoor",
  "anomaly_method": "Auto (Isolation Forest with Rule Fallback)",
  "contamination": 0.05,
  "thresholds": {
    "temperature_c": { "caution_high": 26.5, "warning_high": 30.0 }
  },
  "readings": [
    { "timestamp": "2026-12-06T10:00:00", "temperature_c": 23.0, "humidity_pct": 49.0, "pm25_ugm3": 12.0, "pm10_ugm3": 22.0, "gas_sensor_au": 130 },
    { "timestamp": "2026-12-06T10:30:00", "temperature_c": 28.5, "humidity_pct": 63.0, "pm25_ugm3": 36.0, "pm10_ugm3": 68.0, "gas_sensor_au": 265 }
  ]
}
```

**Example Response:**
```json
{
  "disclaimer": "Software analysis of uploaded/simulated data — not a live sensor reading. Built-in thresholds are demonstration defaults only, not medical or regulatory certification.",
  "environment_mode": "Outdoor",
  "overall_status": "Warning",
  "triggered_by": "Temp (High - Warning), Humidity (Elevated - Caution), PM2.5 (High - Warning), PM10 (High - Warning), Gas Response (High - Warning)",
  "active_reading": {
    "timestamp": "2026-12-07T18:50:00",
    "notes": "",
    "temperature_c": 32.4,
    "humidity_pct": 66.0,
    "pm25_ugm3": 62.5,
    "pm10_ugm3": 112.0,
    "gas_sensor_au": 365.0
  },
  "parameter_statuses": {
    "temperature_c": { "label": "Temperature", "unit": "°C", "value": 32.4, "status": "Warning", "direction": "High" },
    "humidity_pct": { "label": "Relative Humidity", "unit": "%", "value": 66.0, "status": "Caution", "direction": "Elevated" }
  },
  "anomaly": {
    "engine_used": "Rule-Based Fallback (Z-Score & Step-Spike)",
    "fallback_reason": "Dataset has only 1 rows (< 15 minimum for stable Isolation Forest); automatically switched to rule-based fallback.",
    "active_is_anomaly": false,
    "total_anomalies": 0,
    "anomaly_percentage": 0.0,
    "anomalies": []
  },
  "recommendations": [
    {
      "severity": "Warning",
      "title": "High Temperature (32.4 °C)",
      "action": "Outdoor heat stress risk: schedule vigorous outdoor activities for cooler early-morning or evening hours..."
    }
  ],
  "summary_statistics": {
    "total_readings": 1,
    "status_distribution": { "Normal": 0, "Caution": 0, "Warning": 1 },
    "parameters": []
  }
}
```

### 4. `POST /analyze-csv`
Accepts a `multipart/form-data` CSV upload (`file`), automatically detects column aliases (`temp`, `RH`, `PM2.5`, `PM10`, `MQ135`, etc.), validates data, and returns the exact same structured JSON response as `POST /analyze`.

**Example `curl` Request:**
```bash
curl -X POST "http://localhost:8000/analyze-csv" \
  -F "file=@sample_data.csv" \
  -F "environment_mode=Indoor" \
  -F "anomaly_method=Auto (Isolation Forest with Rule Fallback)"
```

---

## CORS & Connecting to Lovable

### CORS Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | Set to `production` when deployed. |
| `ALLOWED_ORIGINS` | `""` | Comma-separated frontend URLs allowed in production (e.g. `https://your-app.lovable.app,https://yourdomain.com`). Wildcard `*` is ignored so production origins stay restricted. |

- **Development mode (`APP_ENV=development`)**: Allows `localhost` and `127.0.0.1` origins automatically.
- **Production mode (`APP_ENV=production`)**: Only allows the exact origins specified in `ALLOWED_ORIGINS`.

### Connecting from Lovable Frontend

In your Lovable React/TypeScript app, set an API base URL (e.g., `VITE_API_BASE_URL=https://your-render-service.onrender.com` or `http://localhost:8000` locally):

```typescript
const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

// 1. Load sample dataset + analysis
export async function fetchSampleWithAnalysis(mode: "Indoor" | "Outdoor" = "Indoor") {
  const res = await fetch(`${API_BASE}/sample-data?include_analysis=true&environment_mode=${mode}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// 2. Analyze JSON readings
export async function analyzeReading(payload: {
  temperature_c: number;
  humidity_pct: number;
  pm25_ugm3: number;
  pm10_ugm3: number;
  gas_sensor_au: number;
  environment_mode: "Indoor" | "Outdoor";
}) {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

// 3. Upload and analyze CSV
export async function analyzeCsvFile(file: File, mode: "Indoor" | "Outdoor" = "Indoor") {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("environment_mode", mode);

  const res = await fetch(`${API_BASE}/analyze-csv`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
```

---

## Cloud Deployment Guide (e.g., Render)

1. Push this repository to GitHub/GitLab.
2. Create a new **Web Service** on Render pointing to the repository:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
3. Configure **Environment Variables** on Render:
   - `APP_ENV` = `production`
   - `ALLOWED_ORIGINS` = `https://your-lovable-project.lovable.app`
4. Verify deployment by opening `https://<your-render-service>.onrender.com/health` and `https://<your-render-service>.onrender.com/docs`.
