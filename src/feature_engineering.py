
# ============================================================
# RETAIL SALES PREDICTION
# PHASE 5: FEATURE ENGINEERING AND DATA SPLITTING
# ============================================================

import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed_superstore_sales.csv"
)

SPLIT_DIR = os.path.join(BASE_DIR, "dataset", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "feature_engineering")

os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TARGET = "Sales"

CATEGORICAL_FEATURES = [
    "Ship Mode",
    "Segment",
    "Category",
    "Sub-Category",
    "Region",
    "State",
    "City"
]

NUMERICAL_FEATURES = [
    "Order Year",
    "Order Month",
    "Order Quarter",
    "Order Day",
    "Order DayOfWeek",
    "Shipping Duration",
    "Discount",
    "Quantity"
]

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

print("=" * 65)
print(" RETAIL SALES PREDICTION - PHASE 5")
print(" FEATURE ENGINEERING AND DATA SPLITTING")
print("=" * 65)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n[STEP 1] LOADING PROCESSED DATASET")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ============================================================
# 3. VALIDATE COLUMNS
# ============================================================

print("\n[STEP 2] VALIDATING FEATURES")

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[TARGET].isna().any():
    raise ValueError("Target column Sales contains missing values.")

print("All required columns are available.")

X = df[FEATURES].copy()
y = df[TARGET].copy()

print("Input features:", X.shape[1])
print("Target variable:", TARGET)

# ============================================================
# 4. TRAIN-TEST SPLIT
# ============================================================

print("\n[STEP 3] SPLITTING DATASET")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print(
    "Training percentage:",
    round(len(X_train) / len(df) * 100, 2), "%"
)

print(
    "Testing percentage:",
    round(len(X_test) / len(df) * 100, 2), "%"
)

# ============================================================
# 5. BUILD PREPROCESSING PIPELINE
# ============================================================

print("\n[STEP 4] BUILDING PREPROCESSING PIPELINE")

# Numerical preprocessing
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

print("Numerical pipeline created.")
print("Categorical pipeline created.")
print("Combined preprocessing pipeline created.")

# ============================================================
# 6. FIT ON TRAINING DATA ONLY
# ============================================================

print("\n[STEP 5] FITTING PREPROCESSOR")

# Fit only on training data to prevent data leakage
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the already-fitted preprocessor to test data
X_test_processed = preprocessor.transform(X_test)

print("Training transformation completed.")
print("Testing transformation completed.")

# ============================================================
# 7. GET FEATURE NAMES
# ============================================================

print("\n[STEP 6] EXTRACTING FEATURE NAMES")

feature_names = preprocessor.get_feature_names_out().tolist()

print("Total features after encoding:", len(feature_names))

# ============================================================
# 8. CREATE PROCESSED DATAFRAMES
# ============================================================

print("\n[STEP 7] CREATING PROCESSED DATAFRAMES")

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

train_processed_df = X_train_df.copy()
train_processed_df[TARGET] = y_train

test_processed_df = X_test_df.copy()
test_processed_df[TARGET] = y_test

# ============================================================
# 9. SAVE RAW TRAIN AND TEST DATA
# ============================================================

print("\n[STEP 8] SAVING RAW TRAIN AND TEST DATA")

train_raw = X_train.copy()
train_raw[TARGET] = y_train

test_raw = X_test.copy()
test_raw[TARGET] = y_test

train_raw.to_csv(
    os.path.join(SPLIT_DIR, "train_raw.csv"),
    index=False
)

test_raw.to_csv(
    os.path.join(SPLIT_DIR, "test_raw.csv"),
    index=False
)

print("Raw training data saved.")
print("Raw testing data saved.")

# ============================================================
# 10. SAVE TRANSFORMED DATA
# ============================================================

print("\n[STEP 9] SAVING TRANSFORMED DATA")

train_processed_df.to_csv(
    os.path.join(SPLIT_DIR, "train_processed.csv"),
    index=False
)

test_processed_df.to_csv(
    os.path.join(SPLIT_DIR, "test_processed.csv"),
    index=False
)

print("Transformed training data saved.")
print("Transformed testing data saved.")

# ============================================================
# 11. SAVE PREPROCESSOR
# ============================================================

print("\n[STEP 10] SAVING PREPROCESSOR")

preprocessor_path = os.path.join(
    MODEL_DIR, "preprocessor.joblib"
)

joblib.dump(preprocessor, preprocessor_path)

print("Preprocessor saved:", preprocessor_path)

# Save feature names
feature_names_path = os.path.join(
    MODEL_DIR, "feature_names.json"
)

with open(feature_names_path, "w", encoding="utf-8") as file:
    json.dump(feature_names, file, indent=4)

print("Feature names saved.")

# ============================================================
# 12. SAVE FEATURE INFORMATION
# ============================================================

feature_information = pd.DataFrame({
    "Feature": feature_names
})

feature_information.to_csv(
    os.path.join(REPORT_DIR, "feature_information.csv"),
    index=False
)

# ============================================================
# 13. SAVE SUMMARY REPORT
# ============================================================

summary_path = os.path.join(
    REPORT_DIR, "feature_engineering_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("RETAIL SALES PREDICTION - PHASE 5 SUMMARY\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Original dataset shape: {df.shape}\n")
    file.write(f"Training samples: {len(X_train)}\n")
    file.write(f"Testing samples: {len(X_test)}\n")
    file.write(f"Original input features: {len(FEATURES)}\n")
    file.write(f"Encoded features: {len(feature_names)}\n")
    file.write("Train-test ratio: 80:20\n")
    file.write("Random state: 42\n")
    file.write("Categorical encoding: OneHotEncoder\n")
    file.write("Numerical scaling: StandardScaler\n")
    file.write("Missing value handling: Median / Most frequent\n")
    file.write("Data leakage prevention: Fit on training data only\n")

print("Summary report saved.")

# ============================================================
# 14. FINAL VALIDATION
# ============================================================

print("\n[STEP 11] FINAL VALIDATION")

print("Training data shape:", train_processed_df.shape)
print("Testing data shape:", test_processed_df.shape)

print(
    "Missing values in training data:",
    int(train_processed_df.isna().sum().sum())
)

print(
    "Missing values in testing data:",
    int(test_processed_df.isna().sum().sum())
)

print("Preprocessor file exists:", os.path.exists(preprocessor_path))

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 5 COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated files:")
print("1. dataset/splits/train_raw.csv")
print("2. dataset/splits/test_raw.csv")
print("3. dataset/splits/train_processed.csv")
print("4. dataset/splits/test_processed.csv")
print("5. models/preprocessor.joblib")
print("6. models/feature_names.json")
print("7. reports/feature_engineering/feature_information.csv")
print("8. reports/feature_engineering/feature_engineering_summary.txt")
