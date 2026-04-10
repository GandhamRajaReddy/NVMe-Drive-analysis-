import pandas as pd

# Load dataset
df = pd.read_csv("data/processed/cleaned_data.csv")

print("\n===== BASIC INFO =====")
print(df.info())

print("\n===== FAILURE DISTRIBUTION =====")
print(df["Failure_Flag"].value_counts())

# =========================================
# 🔥 1. FAILURE RATE BY VENDOR
# =========================================
print("\n===== FAILURE RATE BY VENDOR =====")

vendor_analysis = df.groupby("Vendor")["Failure_Flag"].mean().sort_values(ascending=False)
print(vendor_analysis)

# =========================================
# 🔥 2. FAILURE RATE BY MODEL
# =========================================
print("\n===== FAILURE RATE BY MODEL =====")

model_analysis = df.groupby("Model")["Failure_Flag"].mean().sort_values(ascending=False)
print(model_analysis.head(10))  # top risky models

# =========================================
# 🔥 3. TEMPERATURE ANALYSIS
# =========================================
print("\n===== TEMPERATURE ANALYSIS =====")

temp_analysis = df.groupby(pd.cut(df["Temperature"], bins=5))["Failure_Flag"].mean()
print(temp_analysis)

# =========================================
# 🔥 4. LIFE USED ANALYSIS
# =========================================
print("\n===== LIFE USED ANALYSIS =====")

life_analysis = df.groupby(pd.cut(df["Percent_Life_Used"], bins=5))["Failure_Flag"].mean()
print(life_analysis)

# =========================================
# 🔥 5. ERROR ANALYSIS
# =========================================
print("\n===== ERROR ANALYSIS =====")

error_analysis = df[["Media_Errors", "CRC_Errors", "Failure_Flag"]].groupby("Failure_Flag").mean()
print(error_analysis)

# =========================================
# 🔥 6. FAILURE MODE DISTRIBUTION
# =========================================
print("\n===== FAILURE MODE DISTRIBUTION =====")

print(df["Failure_Mode"].value_counts())

# =========================================
# 🔥 7. CORRELATION (IMPORTANT)
# =========================================
print("\n===== CORRELATION =====")

correlation = df.corr(numeric_only=True)["Failure_Flag"].sort_values(ascending=False)
print(correlation)