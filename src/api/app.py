from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import logging
import time
from contextlib import asynccontextmanager

from config import (
    FEATURE_ORDER,
    TEMP_THRESHOLD,
    PERCENT_LIFE_USED_THRESHOLD,
    ERROR_DENSITY_THRESHOLD,
    UNSAFE_SHUTDOWN_THRESHOLD
)
from src.models.predict import InferenceEngine

# =========================================================
# LOGGING
# =========================================================
logging.basicConfig(level=logging.INFO)

app_state = {"engine": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app_state["engine"] = InferenceEngine()
        logging.info("Model loaded successfully into InferenceEngine")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
    yield
    app_state["engine"] = None

# =========================================================
# FASTAPI INIT
# =========================================================
app = FastAPI(title="NVMe Failure Prediction API", lifespan=lifespan)

# =========================================================
# INPUT SCHEMA WITH VALIDATION
# =========================================================
class DriveInput(BaseModel):
    Temperature: float = Field(..., ge=0, le=120)
    Percent_Life_Used: float = Field(..., ge=0, le=100)
    Power_On_Hours: float = Field(..., ge=0)
    Media_Errors: float = Field(..., ge=0)
    CRC_Errors: float = Field(..., ge=0)
    Read_Error_Rate: float = Field(..., ge=0)
    Write_Error_Rate: float = Field(..., ge=0)
    Total_Bytes_Written: float = Field(..., ge=0)
    Total_Bytes_Read: float = Field(..., ge=0)
    Unsafe_Shutdown_Count: float = Field(..., ge=0)

# =========================================================
# ROOT
# =========================================================
@app.get("/")
def home():
    return {"status": "API is running", "model_loaded": app_state["engine"] is not None}

from config import TEMP_THRESHOLD, PERCENT_LIFE_USED_THRESHOLD, UNSAFE_SHUTDOWN_THRESHOLD

def detect_failure_patterns(input_dict):
    scores = {}

    # 🔹 Safe fetch (avoid KeyError)
    temp = input_dict.get("Temperature", 0)
    life = input_dict.get("Percent_Life_Used", 0)
    power_hours = input_dict.get("Power_On_Hours", 0)
    media_err = input_dict.get("Media_Errors", 0)
    crc_err = input_dict.get("CRC_Errors", 0)
    unsafe_shutdowns = input_dict.get("Unsafe_Shutdown_Count", 0)
    read_err = input_dict.get("Read_Error_Rate", 0)
    write_err = input_dict.get("Write_Error_Rate", 0)

    # 🔹 Wear-Out
    scores["Wear-Out Failure"] = min(1.0, life / PERCENT_LIFE_USED_THRESHOLD)

    # 🔹 Thermal
    if temp > TEMP_THRESHOLD:
        # Scale remaining temp limit linearly over 40C span just as an example scaling structure
        scores["Thermal Failure"] = min(1.0, (temp - TEMP_THRESHOLD) / 40)
    else:
        scores["Thermal Failure"] = 0

    # 🔹 Power
    if unsafe_shutdowns > 10:
        scores["Power-Related Failure"] = min(1.0, unsafe_shutdowns / UNSAFE_SHUTDOWN_THRESHOLD)
    else:
        scores["Power-Related Failure"] = 0

    # 🔹 Early-Life (CRITICAL)
    if power_hours < 3000:
        error_sum = media_err + crc_err
        if error_sum > 5:
            scores["Early-Life Failure"] = min(1.0, error_sum / 50)
        else:
            scores["Early-Life Failure"] = 0
    else:
        scores["Early-Life Failure"] = 0

    # 🔹 Firmware / Controller
    error_rate = read_err + write_err
    if error_rate > 0.01:
        scores["Firmware/Controller Failure"] = min(1.0, error_rate / 0.1)
    else:
        scores["Firmware/Controller Failure"] = 0

    # 🔹 Active patterns
    patterns = [k for k, v in scores.items() if v > 0.3]

    # 🔹 Top pattern
    top_pattern = max(scores, key=scores.get) if any(scores.values()) else "None"

    return patterns, top_pattern, scores

# =========================================================
# PREDICTION
# =========================================================
@app.post("/predict")
def predict(data: DriveInput, explain: bool = False):
    engine = app_state["engine"]
    if engine is None:
        raise HTTPException(status_code=503, detail="Model engine unavailable (ensure model is trained)")
    
    try:
        input_dict = data.model_dump()
        
        for col in DriveInput.model_fields.keys():
            if col not in input_dict:
                raise HTTPException(status_code=400, detail=f"Missing feature: {col}")

        logging.info(f"Prediction request received: {input_dict}")
        start = time.time()

        input_df = pd.DataFrame([input_dict])
        predictions, probs, risk_levels, shap_impacts = engine.predict_and_explain(input_df, explain=explain)
        
        logging.info(f"Inference time: {time.time() - start:.4f}s")
        
        patterns, top_pattern, scores = detect_failure_patterns(input_dict)

        shap_impact = shap_impacts[0]

        return {
            "failure_prediction": predictions[0],
            "failure_probability": round(probs[0], 4),
            "risk_level": risk_levels[0],
            "failure_patterns": patterns,
            "top_pattern": top_pattern,
            "pattern_scores": scores,
            "shap_values": shap_impact
        }

    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

from typing import List

@app.post("/predict_batch")
def predict_batch(data: List[DriveInput], explain: bool = False):
    engine = app_state["engine"]
    if engine is None:
        raise HTTPException(status_code=503, detail="Model engine unavailable")
    
    try:
        input_dicts = [d.model_dump() for d in data]
        input_df = pd.DataFrame(input_dicts)
        
        start = time.time()
        predictions, probs, risk_levels, shap_impacts = engine.predict_and_explain(input_df, explain=explain)
        logging.info(f"Batch inference time ({len(data)} items): {time.time() - start:.4f}s")
        
        results = []
        for i in range(len(data)):
            d_dict = input_dicts[i]
            patterns, top_pattern, scores = detect_failure_patterns(d_dict)
            results.append({
                "failure_prediction": predictions[i],
                "failure_probability": round(probs[i], 4),
                "risk_level": risk_levels[i],
                "failure_patterns": patterns,
                "top_pattern": top_pattern,
                "pattern_scores": scores,
                "shap_values": shap_impacts[i]
            })
        return {"results": results}
        
    except Exception as e:
        logging.error(f"Batch Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")