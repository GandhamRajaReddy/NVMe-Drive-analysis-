import pandas as pd
import logging

RENAME_MAP = {
    "Temperature_C": "Temperature",
    "Total_TBW_TB": "Total_Bytes_Written",
    "Total_TBR_TB": "Total_Bytes_Read",
    "Unsafe_Shutdowns": "Unsafe_Shutdown_Count",
}

REQUIRED_COLUMNS = [
    "Temperature",
    "Total_Bytes_Written",
    "Total_Bytes_Read",
    "Power_On_Hours",
    "Percent_Life_Used",
    "Media_Errors",
    "CRC_Errors",
    "Read_Error_Rate",
    "Write_Error_Rate",
]

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 🔹 Rename FIRST
    df = df.rename(columns=RENAME_MAP)

    # 🔍 Validate columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # 🔹 Remove duplicates
    df = df.drop_duplicates()

    # 🔹 Type conversion
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 🔹 Handle missing values
    df["Temperature"] = df["Temperature"].fillna(df["Temperature"].median())
    df["Percent_Life_Used"] = df["Percent_Life_Used"].fillna(df["Percent_Life_Used"].median())
    df["Power_On_Hours"] = df["Power_On_Hours"].fillna(df["Power_On_Hours"].median())

    df["Media_Errors"] = df["Media_Errors"].fillna(0)
    df["CRC_Errors"] = df["CRC_Errors"].fillna(0)
    df["Read_Error_Rate"] = df["Read_Error_Rate"].fillna(0)
    df["Write_Error_Rate"] = df["Write_Error_Rate"].fillna(0)

    # 🔹 Logical constraints
    df["Power_On_Hours"] = df["Power_On_Hours"].clip(lower=0)
    df["Media_Errors"] = df["Media_Errors"].clip(lower=0)
    df["CRC_Errors"] = df["CRC_Errors"].clip(lower=0)

    # 🔹 Outlier clipping
    df["Temperature"] = df["Temperature"].clip(0, 120)
    df["Percent_Life_Used"] = df["Percent_Life_Used"].clip(0, 100)

    logging.info("Preprocessing completed successfully")

    return df