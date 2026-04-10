import pandas as pd
import requests
import time
import os
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
API_URL = "http://127.0.0.1:8000/predict_batch"
DATA_PATH = "data/processed/cleaned_data.csv"
OUTPUT_PATH = "analytics/prediction_logs.csv"
BATCH_SIZE = 500

REQUIRED_FEATURES = [
    "Temperature", "Percent_Life_Used", "Power_On_Hours", 
    "Media_Errors", "CRC_Errors", "Unsafe_Shutdown_Count", 
    "write_intensity", "read_intensity", "error_density", 
    "total_error_rate", "thermal_flag"
]

def run_analytics_pipeline():
    print(f"[INFO] Initializing Parallel Analytics Pipeline...")
    
    # 1. Load Original Data
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Cleaned dataset not found at {DATA_PATH}")
        return
        
    df = pd.read_csv(DATA_PATH)
    
    # Generate thermal flag if not present (although it should be)
    if "thermal_flag" not in df.columns:
        df["thermal_flag"] = (df["Temperature"] > 70).astype(int)

    total_rows = len(df)
    print(f"[INFO] Loaded {total_rows} drives for simulation.")

    logs = []
    
    # 2. Batch Inference Loop
    for i in range(0, total_rows, BATCH_SIZE):
        batch_df = df.iloc[i : i + BATCH_SIZE]
        payload = batch_df[REQUIRED_FEATURES].to_dict(orient="records")
        
        try:
            response = requests.post(API_URL, json=payload, timeout=30)
            response.raise_for_status()
            results = response.json()["results"]
            
            # Map predictions back to the batch
            for idx, res in enumerate(results):
                row = batch_df.iloc[idx]
                log_entry = {
                    "Drive_ID": row.get("Drive_ID", f"DRIVE_{i+idx}"),
                    "Temperature": row["Temperature"],
                    "Percent_Life_Used": row["Percent_Life_Used"],
                    "Power_On_Hours": row["Power_On_Hours"],
                    "Media_Errors": row["Media_Errors"],
                    "CRC_Errors": row["CRC_Errors"],
                    "Unsafe_Shutdown_Count": row["Unsafe_Shutdown_Count"],
                    "write_intensity": row["write_intensity"],
                    "read_intensity": row["read_intensity"],
                    "error_density": row["error_density"],
                    "total_error_rate": row["total_error_rate"],
                    "thermal_flag": row["thermal_flag"],
                    "probability": res["failure_probability"],
                    "risk_level": res["risk_level"],
                    "top_pattern": res.get("top_pattern", "None"),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                logs.append(log_entry)
                
            print(f"Processed batch {i // BATCH_SIZE + 1} / {(total_rows // BATCH_SIZE) + 1}")
            
        except Exception as e:
            print(f"[ERROR] API Request failed for batch {i}: {e}")
    
    # 3. Save Analytical Logs
    if logs:
        log_df = pd.DataFrame(logs)
        log_df.to_csv(OUTPUT_PATH, index=False)
        print(f"\n[SUCCESS] Exported {len(log_df)} records to {OUTPUT_PATH}")
        print(f"[INFO] Dataset ready for Power BI / Tableau Import.")

if __name__ == "__main__":
    run_analytics_pipeline()
