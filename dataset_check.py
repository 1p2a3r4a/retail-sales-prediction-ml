
# ============================================================
# RETAIL SALES PREDICTION USING MACHINE LEARNING
# PHASE 2: DATASET UNDERSTANDING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------
# 1. DEFINE PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "superstore_sales.csv"

REPORT_DIR = BASE_DIR / "reports" / "dataset_understanding"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("       RETAIL SALES PREDICTION - DATASET INSPECTION")
print("=" * 65)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

print("\n[STEP 1] LOADING DATASET")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Please place superstore_sales.csv inside the dataset folder."
    )

# Load CSV with encoding detection fallback

try:
    df = pd.read_csv(DATASET_PATH, encoding="utf-8")
    print("Dataset loaded using UTF-8 encoding.")

except UnicodeDecodeError:
    try:
        df = pd.read_csv(DATASET_PATH, encoding="cp1252")
        print("Dataset loaded using CP1252 encoding.")

    except UnicodeDecodeError:
        df = pd.read_csv(DATASET_PATH, encoding="latin1")
        print("Dataset loaded using Latin1 encoding.")

print("\nDataset loaded successfully!")

# ------------------------------------------------------------
# 3. CHECK DATASET SHAPE
# ------------------------------------------------------------

print("\n[STEP 2] DATASET DIMENSIONS")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nExpected dimensions: 9994 rows x 21 columns")

if df.shape == (9994, 21):
    print("Dataset dimensions match the expected dimensions.")
else:
    print("WARNING: Dataset dimensions differ from expectations.")
    print("We will use the actual dataset dimensions.")

# ------------------------------------------------------------
# 4. DISPLAY COLUMN NAMES
# ------------------------------------------------------------

print("\n[STEP 3] COLUMN NAMES")

for index, column in enumerate(df.columns, start=1):
    print(f"{index}. {column}")

# ------------------------------------------------------------
# 5. CHECK DATA TYPES
# ------------------------------------------------------------

print("\n[STEP 4] DATA TYPES")

print(df.dtypes)

# Save column information
column_info = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Non_Null_Count": df.notna().sum().values,
    "Missing_Count": df.isnull().sum().values
})

column_info.to_csv(
    REPORT_DIR / "column_information.csv",
    index=False
)

# ------------------------------------------------------------
# 6. CHECK MISSING VALUES
# ------------------------------------------------------------

print("\n[STEP 5] MISSING VALUE ANALYSIS")

missing_values = df.isnull().sum()

missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": missing_values.values,
    "Missing_Percentage": (
        missing_values.values / len(df) * 100
    ).round(2)
})

print(missing_report.to_string(index=False))

missing_report.to_csv(
    REPORT_DIR / "missing_values_report.csv",
    index=False
)

total_missing = int(missing_values.sum())

print("\nTotal missing values:", total_missing)

# ------------------------------------------------------------
# 7. CHECK DUPLICATE RECORDS
# ------------------------------------------------------------

print("\n[STEP 6] DUPLICATE RECORD ANALYSIS")

duplicate_count = df.duplicated().sum()

print("Total duplicate rows:", duplicate_count)

print(
    "Percentage of duplicates:",
    round((duplicate_count / len(df)) * 100, 2),
    "%"
)

# We only inspect duplicates in this phase.
# We will decide how to handle them during preprocessing.

# ------------------------------------------------------------
# 8. NUMERICAL AND CATEGORICAL COLUMNS
# ------------------------------------------------------------

print("\n[STEP 7] COLUMN CLASSIFICATION")

numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical columns:")
for column in numerical_columns:
    print("-", column)

print("\nCategorical columns:")
for column in categorical_columns:
    print("-", column)

print("\nNumerical column count:", len(numerical_columns))
print("Categorical column count:", len(categorical_columns))

# ------------------------------------------------------------
# 9. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\n[STEP 8] DESCRIPTIVE STATISTICS")

print(df.describe().T)

descriptive_statistics = df.describe().T

descriptive_statistics.to_csv(
    REPORT_DIR / "descriptive_statistics.csv"
)

# ------------------------------------------------------------
# 10. SALES COLUMN ANALYSIS
# ------------------------------------------------------------

print("\n[STEP 9] SALES ANALYSIS")

if "Sales" not in df.columns:
    raise ValueError(
        "The required target column 'Sales' was not found. "
        "Check your dataset column names."
    )

sales = pd.to_numeric(df["Sales"], errors="coerce")

sales_mean = sales.mean()
sales_median = sales.median()
sales_std = sales.std()
sales_min = sales.min()
sales_max = sales.max()
sales_skewness = sales.skew()

sales_summary = pd.DataFrame({
    "Metric": [
        "Count",
        "Mean",
        "Median",
        "Standard Deviation",
        "Minimum",
        "Maximum",
        "Skewness"
    ],
    "Value": [
        sales.count(),
        sales_mean,
        sales_median,
        sales_std,
        sales_min,
        sales_max,
        sales_skewness
    ]
})

print(sales_summary.to_string(index=False))

sales_summary.to_csv(
    REPORT_DIR / "sales_summary.csv",
    index=False
)

if sales_skewness > 0:
    print("\nSales distribution: Positively skewed (right-skewed)")
elif sales_skewness < 0:
    print("\nSales distribution: Negatively skewed (left-skewed)")
else:
    print("\nSales distribution: Approximately symmetric")

# ------------------------------------------------------------
# 11. SALES QUARTILES
# ------------------------------------------------------------

print("\n[STEP 10] SALES QUARTILE ANALYSIS")

print("25th Percentile:", sales.quantile(0.25))
print("50th Percentile:", sales.quantile(0.50))
print("75th Percentile:", sales.quantile(0.75))
print("90th Percentile:", sales.quantile(0.90))
print("95th Percentile:", sales.quantile(0.95))
print("99th Percentile:", sales.quantile(0.99))

# ------------------------------------------------------------
# 12. DATE COLUMN INSPECTION
# ------------------------------------------------------------

print("\n[STEP 11] DATE COLUMN INSPECTION")

date_columns = ["Order Date", "Ship Date"]

for column in date_columns:
    if column in df.columns:
        print(f"\n{column}")

        print("Data type:", df[column].dtype)

        print("First 5 values:")
        print(df[column].head().to_list())

        print("Number of unique dates:", df[column].nunique())

    else:
        print(f"WARNING: {column} not found!")

# ------------------------------------------------------------
# 13. CATEGORICAL VALUE INSPECTION
# ------------------------------------------------------------

print("\n[STEP 12] CATEGORICAL VALUE INSPECTION")

for column in categorical_columns:
    print(f"\nColumn: {column}")
    print("Unique values:", df[column].nunique())
    print("Top 5 values:")
    print(df[column].value_counts().head(5).to_string())

# ------------------------------------------------------------
# 14. NUMERICAL VALUE RANGE CHECK
# ------------------------------------------------------------

print("\n[STEP 13] IMPORTANT NUMERICAL RANGES")

important_columns = [
    "Sales",
    "Discount",
    "Quantity",
    "Profit"
]

for column in important_columns:
    if column in df.columns:
        print(f"\n{column}")
        print("Minimum:", df[column].min())
        print("Maximum:", df[column].max())
        print("Mean:", round(df[column].mean(), 2))

# ------------------------------------------------------------
# 15. SAVE INSPECTION SUMMARY
# ------------------------------------------------------------

print("\n[STEP 14] SAVING INSPECTION RESULTS")

summary_text = f"""
RETAIL SALES PREDICTION
DATASET UNDERSTANDING REPORT

1. DATASET INFORMATION
Rows: {df.shape[0]}
Columns: {df.shape[1]}

2. DATA QUALITY
Missing Values: {total_missing}
Duplicate Rows: {duplicate_count}

3. COLUMN INFORMATION
Numerical Columns: {len(numerical_columns)}
Categorical Columns: {len(categorical_columns)}

4. SALES STATISTICS
Mean: {sales_mean:.2f}
Median: {sales_median:.2f}
Standard Deviation: {sales_std:.2f}
Minimum: {sales_min:.2f}
Maximum: {sales_max:.2f}
Skewness: {sales_skewness:.4f}

5. SALES DISTRIBUTION
{"Right-skewed" if sales_skewness > 0 else "Left-skewed" if sales_skewness < 0 else "Approximately symmetric"}

6. NEXT PHASE
Data Preprocessing and Data Cleaning
"""

with open(
    REPORT_DIR / "dataset_inspection_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary_text)

print("Inspection results saved successfully!")

print("\nSaved files:")
for file_path in sorted(REPORT_DIR.iterdir()):
    print("-", file_path.name)

# ------------------------------------------------------------
# 16. FINAL STATUS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DATASET UNDERSTANDING COMPLETED")
print("=" * 65)

print("Dataset shape:", df.shape)
print("Missing values:", total_missing)
print("Duplicate rows:", duplicate_count)
print("Sales mean:", round(sales_mean, 2))
print("Sales median:", round(sales_median, 2))
print("\nNext: PHASE 3 - DATA PREPROCESSING")
