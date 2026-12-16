
# ============================================================
# RETAIL SALES PREDICTION USING MACHINE LEARNING
# PHASE 3: DATA PREPROCESSING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "superstore_sales.csv"

OUTPUT_PATH = BASE_DIR / "dataset" / "processed_superstore_sales.csv"

REPORT_DIR = BASE_DIR / "reports" / "preprocessing"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("       RETAIL SALES PREDICTION - DATA PREPROCESSING")
print("=" * 65)


# ------------------------------------------------------------
# 2. LOAD ORIGINAL DATASET
# ------------------------------------------------------------

print("\n[STEP 1] LOADING ORIGINAL DATASET")

try:
    df = pd.read_csv(DATASET_PATH, encoding="utf-8")

except UnicodeDecodeError:
    df = pd.read_csv(DATASET_PATH, encoding="cp1252")

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

original_rows = len(df)


# ------------------------------------------------------------
# 3. REMOVE EXACT DUPLICATE ROWS
# ------------------------------------------------------------

print("\n[STEP 2] DUPLICATE HANDLING")

duplicate_count = df.duplicated().sum()

print("Duplicate rows found:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates().copy()
    print("Exact duplicate rows removed.")
else:
    print("No duplicate rows found.")

print("Shape after duplicate handling:", df.shape)


# ------------------------------------------------------------
# 4. REMOVE UNNECESSARY COLUMNS
# ------------------------------------------------------------

print("\n[STEP 3] IDENTIFYING UNNECESSARY COLUMNS")

# These columns are identifiers or constant metadata.
# They are not used as model predictors.

columns_to_drop = [
    "Row ID",
    "Order ID",
    "Customer ID",
    "Customer Name",
    "Country",
    "Postal Code",
    "Product ID",
    "Product Name"
]

existing_drop_columns = [
    col for col in columns_to_drop if col in df.columns
]

print("Columns excluded from modeling:")
for column in existing_drop_columns:
    print("-", column)

# Keep original information for the cleaned dataset.
cleaned_df = df.copy()

# ------------------------------------------------------------
# 5. CONVERT DATE COLUMNS
# ------------------------------------------------------------

print("\n[STEP 4] DATE CONVERSION")

date_columns = ["Order Date", "Ship Date"]

for column in date_columns:

    if column not in df.columns:
        raise ValueError(f"Missing required date column: {column}")

    df[column] = pd.to_datetime(
        df[column],
        format="%m/%d/%Y",
        errors="coerce"
    )

    invalid_dates = df[column].isna().sum()

    print(f"\n{column}")
    print("Data type:", df[column].dtype)
    print("Invalid or missing dates:", invalid_dates)

    if invalid_dates > 0:
        raise ValueError(
            f"{column} contains {invalid_dates} invalid dates. "
            "Inspect the original dataset before proceeding."
        )

print("\nDate conversion completed.")


# ------------------------------------------------------------
# 6. VALIDATE DATE LOGIC
# ------------------------------------------------------------

print("\n[STEP 5] DATE VALIDATION")

invalid_date_order = (
    df["Ship Date"] < df["Order Date"]
).sum()

print("Ship dates before order dates:", invalid_date_order)

if invalid_date_order > 0:
    raise ValueError(
        "Invalid shipping dates detected. "
        "Please investigate before continuing."
    )

print("Date validation passed.")


# ------------------------------------------------------------
# 7. FEATURE ENGINEERING
# ------------------------------------------------------------

print("\n[STEP 6] TEMPORAL FEATURE ENGINEERING")

df["Order Year"] = df["Order Date"].dt.year

df["Order Month"] = df["Order Date"].dt.month

df["Order Quarter"] = df["Order Date"].dt.quarter

df["Order Day"] = df["Order Date"].dt.day

df["Order DayOfWeek"] = df["Order Date"].dt.day_of_week

# Monday = 0, Sunday = 6

df["Shipping Duration"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

temporal_features = [
    "Order Year",
    "Order Month",
    "Order Quarter",
    "Order Day",
    "Order DayOfWeek",
    "Shipping Duration"
]

print("\nGenerated temporal features:")

for column in temporal_features:
    print(
        f"{column}: "
        f"Min={df[column].min()}, "
        f"Max={df[column].max()}"
    )


# ------------------------------------------------------------
# 8. SELECT MODEL FEATURES
# ------------------------------------------------------------

print("\n[STEP 7] SELECTING MODEL FEATURES")

categorical_features = [
    "Ship Mode",
    "Segment",
    "Category",
    "Sub-Category",
    "Region",
    "State",
    "City"
]

numeric_features = [
    "Order Year",
    "Order Month",
    "Order Quarter",
    "Order Day",
    "Order DayOfWeek",
    "Shipping Duration",
    "Discount",
    "Quantity"
]

target_column = "Sales"

required_columns = (
    categorical_features
    + numeric_features
    + [target_column]
)

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

model_df = df[required_columns].copy()

print("Categorical features:", len(categorical_features))
print("Numerical features:", len(numeric_features))
print("Target variable:", target_column)

print("Selected dataset shape:", model_df.shape)


# ------------------------------------------------------------
# 9. MISSING VALUE IMPUTATION
# ------------------------------------------------------------

print("\n[STEP 8] MISSING VALUE HANDLING")

# Numeric features: median imputation
for column in numeric_features:

    model_df[column] = pd.to_numeric(
        model_df[column],
        errors="coerce"
    )

    missing_count = model_df[column].isna().sum()

    if missing_count > 0:

        median_value = model_df[column].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Cannot calculate median for {column}"
            )

        model_df[column] = model_df[column].fillna(
            median_value
        )

        print(
            f"{column}: {missing_count} values "
            f"filled with median {median_value}"
        )


# Categorical features: mode imputation
for column in categorical_features:

    model_df[column] = (
        model_df[column]
        .astype("str")
        .str.strip()
    )

    missing_mask = (
        model_df[column].isna()
        | model_df[column].isin(["", "nan", "None"])
    )

    missing_count = missing_mask.sum()

    if missing_count > 0:

        mode_values = model_df.loc[
            ~missing_mask, column
        ].mode()

        if mode_values.empty:
            raise ValueError(
                f"Cannot calculate mode for {column}"
            )

        mode_value = mode_values.iloc[0]

        model_df.loc[
            missing_mask, column
        ] = mode_value

        print(
            f"{column}: {missing_count} values "
            f"filled with mode {mode_value}"
        )

# Sales is the target and must not be imputed.
model_df[target_column] = pd.to_numeric(
    model_df[target_column],
    errors="coerce"
)

if model_df[target_column].isna().any():
    raise ValueError(
        "Sales target contains missing or invalid values."
    )

print("Missing value handling completed.")


# ------------------------------------------------------------
# 10. DATA RANGE VALIDATION
# ------------------------------------------------------------

print("\n[STEP 9] NUMERICAL RANGE VALIDATION")

# Discount must be between 0 and 1.
invalid_discount = (
    (model_df["Discount"] < 0)
    | (model_df["Discount"] > 1)
).sum()

# Quantity must be positive.
invalid_quantity = (
    model_df["Quantity"] <= 0
).sum()

# Sales must be non-negative.
invalid_sales = (
    model_df["Sales"] < 0
).sum()

print("Invalid Discount values:", invalid_discount)
print("Invalid Quantity values:", invalid_quantity)
print("Negative Sales values:", invalid_sales)

if invalid_discount > 0:
    raise ValueError("Invalid Discount values detected.")

if invalid_quantity > 0:
    raise ValueError("Invalid Quantity values detected.")

if invalid_sales > 0:
    raise ValueError("Negative Sales values detected.")

print("Numerical validation passed.")

print("\nProfit is not a model input.")
print("Negative Profit observations are retained in the original data.")


# ------------------------------------------------------------
# 11. OUTLIER ANALYSIS USING IQR
# ------------------------------------------------------------

print("\n[STEP 10] OUTLIER ANALYSIS")

outlier_columns = [
    "Sales",
    "Discount",
    "Quantity",
    "Shipping Duration"
]

outlier_results = []

for column in outlier_columns:

    Q1 = model_df[column].quantile(0.25)

    Q3 = model_df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    outlier_mask = (
        (model_df[column] < lower_bound)
        | (model_df[column] > upper_bound)
    )

    outlier_count = int(outlier_mask.sum())

    outlier_percentage = (
        outlier_count / len(model_df)
    ) * 100

    print(f"\nColumn: {column}")
    print("Q1:", round(Q1, 3))
    print("Q3:", round(Q3, 3))
    print("IQR:", round(IQR, 3))
    print("Lower Bound:", round(lower_bound, 3))
    print("Upper Bound:", round(upper_bound, 3))
    print("Outliers:", outlier_count)
    print("Outlier Percentage:", round(outlier_percentage, 2))

    outlier_results.append({
        "Feature": column,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": outlier_percentage
    })

outlier_report = pd.DataFrame(outlier_results)

outlier_report.to_csv(
    REPORT_DIR / "outlier_analysis.csv",
    index=False
)

# We do not cap Sales because Sales is the prediction target.
# We also retain all valid observations at this stage.


# ------------------------------------------------------------
# 12. CHECK FINAL MISSING VALUES
# ------------------------------------------------------------

print("\n[STEP 11] FINAL DATA QUALITY CHECK")

final_missing = model_df.isnull().sum().sum()

print("Total remaining missing values:", final_missing)

if final_missing > 0:
    raise ValueError(
        "Missing values remain in the modeling dataset."
    )

print("No missing values remain.")


# ------------------------------------------------------------
# 13. SAVE CLEANED FULL DATASET
# ------------------------------------------------------------

print("\n[STEP 12] SAVING CLEANED FULL DATASET")

# Keep all original columns and add engineered features.
cleaned_df = df.copy()

cleaned_df.to_csv(
    REPORT_DIR / "cleaned_superstore_sales.csv",
    index=False
)

print("Cleaned full dataset saved.")


# ------------------------------------------------------------
# 14. SAVE MODELING DATASET
# ------------------------------------------------------------

print("\n[STEP 13] SAVING MODELING DATASET")

model_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("Modeling dataset saved to:", OUTPUT_PATH)


# ------------------------------------------------------------
# 15. SAVE FEATURE INFORMATION
# ------------------------------------------------------------

feature_information = pd.DataFrame({
    "Feature": categorical_features + numeric_features,
    "Feature_Type": (
        ["Categorical"] * len(categorical_features)
        + ["Numerical"] * len(numeric_features)
    )
})

feature_information.loc[
    len(feature_information)
] = ["Sales", "Target"]

feature_information.to_csv(
    REPORT_DIR / "feature_information.csv",
    index=False
)


# ------------------------------------------------------------
# 16. SAVE PREPROCESSING SUMMARY
# ------------------------------------------------------------

summary = f"""
RETAIL SALES PREDICTION
PHASE 3: PREPROCESSING SUMMARY

Original Rows: {original_rows}
Final Rows: {len(model_df)}

Original Columns: {df.shape[1]}
Modeling Columns: {model_df.shape[1]}

Duplicate Rows Found: {duplicate_count}

Missing Values Remaining: {final_missing}

Categorical Features: {len(categorical_features)}
Numerical Features: {len(numeric_features)}

Target Variable: Sales

Date Format: MM/DD/YYYY

Temporal Features:
- Order Year
- Order Month
- Order Quarter
- Order Day
- Order DayOfWeek
- Shipping Duration

Missing Value Strategy:
- Numerical: Median
- Categorical: Mode
- Target: No imputation

Outlier Strategy:
- IQR-based detection
- No automatic capping of target Sales

Output File:
dataset/processed_superstore_sales.csv
"""

with open(
    REPORT_DIR / "preprocessing_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)


# ------------------------------------------------------------
# 17. FINAL RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("       PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nFinal modeling dataset shape:", model_df.shape)

print("\nFinal feature columns:")
for column in model_df.columns:
    print("-", column)

print("\nOutput files:")
print("- dataset/processed_superstore_sales.csv")
print("- reports/preprocessing/cleaned_superstore_sales.csv")
print("- reports/preprocessing/outlier_analysis.csv")
print("- reports/preprocessing/feature_information.csv")
print("- reports/preprocessing/preprocessing_summary.txt")

print("\nNEXT: PHASE 4 - EXPLORATORY DATA ANALYSIS")
print("=" * 65)
