#!/usr/bin/env python3
"""
Water Quality Monitoring System - Model Inference Script
This script loads trained ML models and makes predictions for Node-RED integration.
It supports two prediction modes: fish classification and environmental parameter regression.
"""

import sys
import json
from pathlib import Path

import joblib
import numpy as np


# ============================================================================
# CONFIGURATION SECTION - Model Paths
# ============================================================================

# Base directory for model storage
BASE_DIR = Path(__file__).resolve().parent

# Paths to trained model files
CLF_PATH = BASE_DIR / "fish_classifier.pkl"  # Classification model
REG_PATH = BASE_DIR / "env_regressor.pkl"    # Regression model


# ============================================================================
# INPUT HANDLING FUNCTIONS
# ============================================================================

def read_input_json() -> dict:
    """
    Reads input JSON data from multiple sources with priority order.
    This function handles input from both Node-RED command line arguments and stdin.
    
    Priority order:
    1. Command line argument (from Node-RED exec node with msg.payload)
    2. Standard input (for manual testing or alternative integration)
    
    Returns:
        dict: Parsed JSON data or error dictionary
    """
    # ---------- Method 1: Command Line Argument ----------
    # Node-RED exec node typically passes JSON as the last argument
    # sys.argv format: [script_name, "predict", json_string]
    if len(sys.argv) >= 3:
        raw = sys.argv[-1].strip()
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                return {"error": f"Invalid JSON in command line: {e}", "raw": raw}

    # ---------- Method 2: Standard Input (Non-blocking) ----------
    # Fallback for manual testing or alternative integration methods
    try:
        import select
        # Check if stdin has data (non-blocking with 50ms timeout)
        r, _, _ = select.select([sys.stdin], [], [], 0.05)
        if r:
            raw = sys.stdin.read().strip()
            if raw:
                return json.loads(raw)
    except Exception:
        pass  # Silently continue if stdin reading fails

    # ---------- No Input Found ----------
    return {"error": "No input JSON received (command line empty, stdin empty)."}


# ============================================================================
# MODEL INFERENCE FUNCTIONS
# ============================================================================

def classify(inp: dict) -> dict:
    """
    Classifies fish type based on water quality parameters.
    
    Input Features Required:
        - ph (float): pH value
        - temperature (float): Water temperature in °C
        - tds (float): Total Dissolved Solids in ppm
        - turbidity (float): Turbidity in NTU
    
    Returns:
        dict: Prediction results including predicted fish type
    
    Note: If model file is missing, uses fallback heuristic based on pH ranges
    """
    # ---------- Feature Extraction ----------
    # Extract and validate input features with default fallback values
    x = np.array([[
        float(inp.get("ph", 0)),
        float(inp.get("temperature", 0)),
        float(inp.get("tds", 0)),
        float(inp.get("turbidity", 0)),
    ]], dtype=float)

    # ---------- Model Inference ----------
    if CLF_PATH.exists():
        # Load trained classification model
        clf = joblib.load(CLF_PATH)
        pred = clf.predict(x)[0]  # Get first prediction
        
        # Safely convert prediction to string (handles numeric class labels)
        predicted_fish = str(pred)
    else:
        # ---------- Fallback Heuristic ----------
        # Used when model file is not found
        ph = x[0, 0]  # Extract pH value from features
        if 6.5 <= ph <= 8.5:
            predicted_fish = "Tilapia"  # Optimal pH range for Tilapia
        elif ph < 6.5:
            predicted_fish = "Trout"    # Acidic water preference
        else:
            predicted_fish = "Catfish"  # Alkaline water tolerance

    # ---------- Response Format ----------
    return {
        "mode": "classification",
        "input": inp,  # Echo back original input for verification
        "predicted_fish": predicted_fish,
    }


def regress(inp: dict) -> dict:
    """
    Predicts temperature and humidity based on other water quality parameters.
    
    Input Features Required:
        - ph (float): pH value
        - tds (float): Total Dissolved Solids in ppm
        - turbidity (float): Turbidity in NTU
    
    Returns:
        dict: Prediction results including estimated temperature and humidity
    
    Raises:
        ValueError: If required input features are missing
    """
    # ---------- Model Existence Check ----------
    if not REG_PATH.exists():
        # Fallback values when model is not available
        return {
            "mode": "regression",
            "input": inp,
            "predicted_temperature": 25.0,  # Default temperature
            "predicted_humidity": 50.0,     # Default humidity
            "note": "Model not found; returned defaults."
        }

    # ---------- Feature Validation ----------
    # Verify all required features are present
    required_features = ("ph", "tds", "turbidity")
    missing = [k for k in required_features if k not in inp]
    
    if missing:
        raise ValueError(
            f"Regression input missing required features: {missing}. "
            f"Expected: {required_features}"
        )

    # ---------- Feature Preparation ----------
    # Convert input values to float and create feature array
    ph = float(inp["ph"])
    tds = float(inp["tds"])
    turb = float(inp["turbidity"])

    # Shape: (1, 3) - one sample with three features
    feat = np.array([[ph, tds, turb]], dtype=float)

    # ---------- Model Inference ----------
    # Load trained regression model and make prediction
    reg = joblib.load(REG_PATH)
    y = reg.predict(feat)[0]  # Get predictions for first sample

    # Extract individual predictions
    # y[0] = predicted temperature, y[1] = predicted humidity
    temp = float(y[0])
    hum = float(y[1])

    # ---------- Response Format ----------
    return {
        "mode": "regression",
        "input": {"ph": ph, "tds": tds, "turbidity": turb},  # Echo validated features
        "predicted_temperature": temp,
        "predicted_humidity": hum,
    }


# ============================================================================
# MAIN EXECUTION BLOCK
# ============================================================================

def main():
    """
    Main execution flow:
    1. Parse command line arguments
    2. Read input JSON data
    3. Route to appropriate prediction function based on mode
    4. Output prediction results as JSON for Node-RED
    """
    # ---------- Command Parsing ----------
    # Expected usage: script_name predict <json_data>
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    
    # ---------- Input Reading ----------
    data = read_input_json()
    
    # Check for errors in input reading
    if "error" in data:
        # Output error as JSON for Node-RED error handling
        print(json.dumps(data))
        return

    # ---------- Mode Extraction ----------
    # Determine prediction mode from input data
    mode = data.get("mode")
    inp = data.get("input", {})

    # ---------- Command Validation ----------
    if cmd != "predict":
        print(json.dumps({"error": "Usage: nodered_ai_models.py predict"}))
        return

    # ---------- Prediction Routing ----------
    # Route to appropriate prediction function based on mode
    if mode == "classification":
        out = classify(inp)
    elif mode == "regression":
        try:
            out = regress(inp)
        except ValueError as e:
            out = {"error": str(e), "mode": "regression", "input": inp}
    else:
        # Handle unknown prediction mode
        out = {
            "error": f"Unknown prediction mode '{mode}'",
            "received": data,
            "supported_modes": ["classification", "regression"]
        }

    # ---------- Output Results ----------
    # Print JSON output for Node-RED to capture
    print(json.dumps(out))


if __name__ == "__main__":
    # Entry point for script execution
    main()