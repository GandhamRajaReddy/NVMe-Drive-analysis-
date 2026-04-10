FEATURES = [
    "Temperature",
    "Percent_Life_Used",
    "Power_On_Hours",
    "Media_Errors",
    "CRC_Errors",
    "Unsafe_Shutdown_Count",
    "write_intensity",
    "read_intensity",
    "error_density",
    "total_error_rate",
    "thermal_flag",
]

FEATURE_ORDER = FEATURES


FAILURE_THRESHOLD = 0.3
HIGH_RISK = 0.7
MEDIUM_RISK = 0.4

PREDICTION_BACKEND_URL = "http://127.0.0.1:8000/predict"

DATASET_PATH = "data/raw/NVMe_Drive_Failure_Dataset.csv"
MODEL_PATH = "models/xgb_model.json"
RANDOM_SEED = 42

TEMP_THRESHOLD = 70
PERCENT_LIFE_USED_THRESHOLD = 80
ERROR_DENSITY_THRESHOLD = 0.01
UNSAFE_SHUTDOWN_THRESHOLD = 50

FAILURE_MODE_MAPPING = {
    0: "Healthy",
    1: "Wear-Out Failure",
    2: "Thermal Failure",
    3: "Power-Related Failure",
    4: "Controller/Firmware Failure",
    5: "Rapid Error Accumulation (Early-Life Failure)"
}
