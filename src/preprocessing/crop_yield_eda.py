from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
DATA_PATH = Path("data/raw/crop_yield/yield_df.csv")
REPORT_DIR = Path("reports/ml_evaluation")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AGROVISION AI - CROP YIELD DATASET EDA")
print("=" * 60)

# Basic information
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. DATA TYPES")
print(df.dtypes)

print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\n5. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n6. STATISTICAL SUMMARY")
print(df.describe())

print("\n7. UNIQUE COUNTRIES")
print(df["Area"].nunique())

print("\n8. UNIQUE CROPS")
print(df["Item"].nunique())
print(df["Item"].value_counts())

print("\n9. YEAR RANGE")
print(df["Year"].min(), "-", df["Year"].max())

print("\n10. TARGET VARIABLE SUMMARY")
print(df["hg/ha_yield"].describe())

# Prepare visualization settings
sns.set_theme(style="whitegrid")

# Target distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["hg/ha_yield"], bins=50, kde=True)
plt.title("Crop Yield Distribution")
plt.xlabel("Yield (hg/ha)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(REPORT_DIR / "yield_distribution.png", dpi=150)
plt.close()

# Yield by crop
plt.figure(figsize=(12, 7))
sns.boxplot(data=df, x="Item", y="hg/ha_yield")
plt.title("Crop Yield Distribution by Crop")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(REPORT_DIR / "yield_by_crop.png", dpi=150)
plt.close()

# Correlation heatmap for numerical variables
numeric_df = df.select_dtypes(include="number").drop(
    columns=["Unnamed: 0"], errors="ignore"
)

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(REPORT_DIR / "feature_correlation.png", dpi=150)
plt.close()

# Save crop distribution
df["Item"].value_counts().to_csv(
    REPORT_DIR / "crop_distribution.csv"
)

print("\nEDA completed successfully!")
print(f"Reports saved in: {REPORT_DIR.resolve()}")
