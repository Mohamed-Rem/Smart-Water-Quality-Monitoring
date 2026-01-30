#!/usr/bin/env python3
"""
Water Quality Monitoring System - Model Training Script
This script fetches historical water quality data from InfluxDB and trains
two machine learning models:
1. Fish Type Classifier: Predicts fish type based on water parameters
2. Environment Regressor: Predicts temperature and humidity based on other parameters
"""

from pathlib import Path
import os
import numpy as np
import joblib

from influxdb_client import InfluxDBClient
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor


# ============================================================================
# CONFIGURATION SECTION - Environment Variables and Constants
# ============================================================================

# Base directory for model storage
BASE_DIR = Path(__file__).resolve().parent

# ---------- InfluxDB Configuration ----------
INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "Hp6SrkZN-1n3d6CLRAHTol-tXyfyqx7Q4L40zPHIV_-V4cpFCguKa8CQR9HQUugw5Zl0nds8QNmf8vMYZ-KhJw==")
INFLUX_ORG = os.getenv("INFLUX_ORG", "IDO")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "WQMS")
MEASUREMENT = os.getenv("INFLUX_MEASUREMENT", "measurement")

# Historical data window for training (default: 168 hours = 7 days)
LOOKBACK_HOURS = int(os.getenv("LOOKBACK_HOURS", "168"))

# ---------- Field Name Configuration ----------
# Water quality parameters (fields in InfluxDB)
FIELD_PH = os.getenv("FIELD_PH", "ph")
FIELD_TEMP = os.getenv("FIELD_TEMP", "temperature")
FIELD_HUM = os.getenv("FIELD_HUM", "humidity")
FIELD_TDS = os.getenv("FIELD_TDS", "tds")
FIELD_TURB = os.getenv("FIELD_TURB", "turbidity")

# Fish type identifier (can be stored as TAG or FIELD)
TYPE_FISH_TAG = os.getenv("TYPE_FISH_TAG", "type_fish")  # Recommended as tag
TYPE_FISH_FIELD = os.getenv("TYPE_FISH_FIELD", "type_fish")  # Alternative as field


# ============================================================================
# INFLUXDB DATA FETCHING FUNCTIONS
# ============================================================================

def _query_flux():
    """
    Builds Flux query to retrieve water quality data from InfluxDB.
    Returns: Flux query string that pivots time-series data into tabular format.
    """
    return f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: -{LOOKBACK_HOURS}h)
  |> filter(fn: (r) => r._measurement == "{MEASUREMENT}")
  |> filter(fn: (r) =>
      r._field == "{FIELD_PH}" or
      r._field == "{FIELD_TEMP}" or
      r._field == "{FIELD_HUM}" or
      r._field == "{FIELD_TDS}" or
      r._field == "{FIELD_TURB}" or
      r._field == "{TYPE_FISH_FIELD}"
  )
  |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
  |> keep(columns: ["_time", "{FIELD_PH}", "{FIELD_TEMP}", "{FIELD_HUM}", "{FIELD_TDS}", "{FIELD_TURB}", "{TYPE_FISH_FIELD}", "{TYPE_FISH_TAG}"])
'''


def fetch_rows():
    """
    Executes Flux query to fetch historical water quality data from InfluxDB.
    Returns: List of record values (dictionaries) containing water quality measurements.
    Raises: ValueError if InfluxDB configuration is missing.
    """
    # Validate configuration
    if not INFLUX_TOKEN or not INFLUX_ORG or not INFLUX_BUCKET:
        raise ValueError("Missing InfluxDB configuration: INFLUX_TOKEN, INFLUX_ORG, INFLUX_BUCKET")
    
    flux = _query_flux()
    
    # Execute query using InfluxDB client
    with InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG) as client:
        tables = client.query_api().query(flux)
    
    # Extract record values from query results
    rows = []
    for table in tables:
        for rec in table.records:
            rows.append(rec.values)
    
    return rows


# ============================================================================
# MACHINE LEARNING MODEL TRAINING FUNCTIONS
# ============================================================================

def train_classifier(rows, min_rows=50):
    """
    Trains a fish type classification model.
    Features (X): pH, temperature, TDS, turbidity
    Target (y): Fish type (species)
    
    Args:
        rows: List of water quality data records
        min_rows: Minimum samples required for training
    Returns:
        Saved model file: fish_classifier.pkl
    Raises:
        ValueError if insufficient data or only one fish type
    """
    # ---------- Data Preparation ----------
    data = []
    for record in rows:
        try:
            # Extract and convert feature values
            ph = float(record.get(FIELD_PH))
            temp = float(record.get(FIELD_TEMP))
            tds = float(record.get(FIELD_TDS))
            turb = float(record.get(FIELD_TURB))
        except (TypeError, ValueError):
            # Skip records with invalid/missing numerical values
            continue

        # Extract fish type label (try tag first, then field)
        label = record.get(TYPE_FISH_TAG)
        if label is None or str(label).strip() == "":
            label = record.get(TYPE_FISH_FIELD)
        if label is None or str(label).strip() == "":
            # Skip records without fish type label
            continue

        data.append([ph, temp, tds, turb, str(label)])

    # ---------- Data Validation ----------
    if len(data) < min_rows:
        raise ValueError(f"Classifier: Insufficient data: {len(data)} rows (minimum required: {min_rows})")
    
    # Split features and target
    arr = np.array(data, dtype=object)
    X = arr[:, :4].astype(float)  # Features: pH, temp, TDS, turbidity
    y = arr[:, 4].astype(str)      # Target: Fish type
    
    # Validate class diversity
    classes = sorted({str(c) for c in set(y)})
    if len(classes) < 2:
        raise ValueError(f"Classifier: Only one fish type found: {classes}. At least two types required for classification.")

    # ---------- Model Training ----------
    # Pipeline: Standardization + Logistic Regression
    model = Pipeline([
        ("scaler", StandardScaler()),  # Normalize features
        ("clf", LogisticRegression(max_iter=1000))  # Classification model
    ])
    model.fit(X, y)

    # ---------- Model Persistence ----------
    output_path = BASE_DIR / "fish_classifier.pkl"
    joblib.dump(model, output_path)
    print("Model saved:", output_path)
    print(f"Classifier training summary:")
    print(f"  - Samples: {len(y)}")
    print(f"  - Classes: {classes}")


def train_regressor(rows, min_rows=100):
    """
    Trains a multi-output regression model for environmental parameter prediction.
    Features (X): pH, TDS, turbidity
    Targets (Y): Temperature, humidity
    
    Args:
        rows: List of water quality data records
        min_rows: Minimum samples required for training
    Returns:
        Saved model file: env_regressor.pkl
    Raises:
        ValueError if insufficient data
    """
    # ---------- Data Preparation ----------
    data = []
    for record in rows:
        try:
            # Extract all required parameters
            ph = float(record.get(FIELD_PH))
            tds = float(record.get(FIELD_TDS))
            turb = float(record.get(FIELD_TURB))
            temp = float(record.get(FIELD_TEMP))
            hum = float(record.get(FIELD_HUM))
        except (TypeError, ValueError):
            # Skip records with invalid/missing values
            continue

        data.append([ph, tds, turb, temp, hum])

    # ---------- Data Validation ----------
    if len(data) < min_rows:
        raise ValueError(
            f"Regressor: Insufficient data: {len(data)} rows "
            f"(minimum required: {min_rows})"
        )

    # ---------- Model Training ----------
    # Prepare feature matrix (X) and target matrix (Y)
    arr = np.array(data, dtype=float)
    X = arr[:, 0:3]   # Features: pH, TDS, turbidity
    Y = arr[:, 3:5]   # Targets: Temperature, humidity
    
    # Pipeline: Standardization + Multi-output Ridge Regression
    model = Pipeline([
        ("scaler", StandardScaler()),  # Normalize features
        ("reg", MultiOutputRegressor(Ridge(alpha=1.0)))  # Regularized regression
    ])
    model.fit(X, Y)

    # ---------- Model Persistence ----------
    output_path = BASE_DIR / "env_regressor.pkl"
    joblib.dump(model, output_path)
    print("Model saved:", output_path)
    print(f"Regressor training summary:")
    print(f"  - Samples: {len(Y)}")
    print(f"  - Features (X): {[FIELD_PH, FIELD_TDS, FIELD_TURB]}")
    print(f"  - Targets (Y): {[FIELD_TEMP, FIELD_HUM]}")


# ============================================================================
# MAIN EXECUTION BLOCK
# ============================================================================

if __name__ == "__main__":
    """
    Main execution flow:
    1. Fetch historical water quality data from InfluxDB
    2. Train fish type classification model
    3. Train environmental parameter regression model
    """
    
    # Step 1: Fetch training data
    rows = fetch_rows()
    print(f"Data retrieval complete: {len(rows)} records fetched")
    
    # Step 2: Train classification model
    print("\n" + "="*60)
    print("Training Fish Type Classifier...")
    print("="*60)
    train_classifier(rows)
    
    # Step 3: Train regression model
    print("\n" + "="*60)
    print("Training Environment Regressor...")
    print("="*60)
    train_regressor(rows)
    
    print("\n" + "="*60)
    print("Model training completed successfully!")
    print("="*60)