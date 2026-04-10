import pandas as pd

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from config import TEMP_THRESHOLD as THERMAL_THRESHOLD

REQUIRED_COLUMNS = [
    "Total_Bytes_Written",
    "Total_Bytes_Read",
    "Power_On_Hours",
    "Media_Errors",
    "CRC_Errors",
    "Read_Error_Rate",
    "Write_Error_Rate",
    "Temperature",
    "Percent_Life_Used"
]

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 🔍 Validate columns
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    import numpy as np
    # 🔹 Safe division (do NOT overwrite original column)
    hours = df["Power_On_Hours"].replace(0, np.nan)

    # 🔹 Derived features
    df["write_intensity"] = df["Total_Bytes_Written"] / hours
    df["read_intensity"] = df["Total_Bytes_Read"] / hours

    df["error_density"] = (
        df["Media_Errors"] + df["CRC_Errors"]
    ) / hours

    df["total_error_rate"] = (
        df["Read_Error_Rate"] + df["Write_Error_Rate"]
    )

    # 🔹 Handle NaN
    df[["write_intensity", "read_intensity", "error_density"]] = \
        df[["write_intensity", "read_intensity", "error_density"]].fillna(0)

    # 🔹 Clip extreme values
    df["write_intensity"] = df["write_intensity"].clip(0, 1e6)
    df["read_intensity"] = df["read_intensity"].clip(0, 1e6)
    df["error_density"] = df["error_density"].clip(0, 1)

    # 🔹 Thermal flag
    df["thermal_flag"] = (df["Temperature"] > THERMAL_THRESHOLD).astype(int)

    # 🔹 Log transform for robust ML metrics natively in pipeline
    df["write_intensity"] = np.log1p(df["write_intensity"])

    return df