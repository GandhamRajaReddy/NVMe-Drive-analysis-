import pandas as pd
import os
from datetime import datetime

LOG_FILE = "analytics/prediction_logs.csv"

def log_prediction(input_data, result):
    record = {
        **input_data,
        "prediction": result["failure_prediction"],
        "probability": result["failure_probability"],
        "risk_level": result["risk_level"],
        "top_pattern": result.get("top_pattern", "None"),
        "timestamp": datetime.now()
    }

    df = pd.DataFrame([record])

    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode='a', header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)