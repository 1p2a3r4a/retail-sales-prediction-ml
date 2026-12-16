
# ============================================================
# RETAIL SALES PREDICTION
# PHASE 6: MODEL BUILDING AND TRAINING
# RANDOM FOREST VS XGBOOST
# ============================================================

import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from xgboost import XGBRegressor

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_DIR = os.path.join(BASE_DIR, "dataset", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "model_training")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(SPLIT_DIR, "train_raw.csv")
TEST_PATH = os.path.join(SPLIT_DIR, "test_raw.csv")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")

TARGET = "Sales"

print("=" * 70)
print("RETAIL SALES PREDICTION - MODEL TRAINING")
print("RANDOM FOREST VS XGBOOST")
print("=" * 70)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[STEP 1] LOADING TRAINING AND TESTING DATA")

for path in [TRAIN_PATH, TEST_PATH, PREPROCESSOR_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Training data shape:", train_df.shape)
print("Testing data shape:", test_df.shape)

# ============================================================
# 3. CROSS-VALIDATION SETUP
# ============================================================

print("\n[STEP 2] PREPARING 5-FOLD CROSS-VALIDATION")

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error"
}

print("Cross-validation folds: 5")

# ============================================================
# 4. DEFINE MODELS
# ============================================================

print("\n[STEP 3] DEFINING MODELS")

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        objective="reg:squarederror",
        eval_metric="rmse"
    )
}

# ============================================================
# 5. TRAIN AND EVALUATE
# ============================================================

print("\n[STEP 4] TRAINING AND EVALUATING MODELS")

results = []
trained_pipelines = {}

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("preprocessor", joblib.load(PREPROCESSOR_PATH)),
        ("model", model)
    ])

    print("\nRunning 5-fold cross-validation...")

    start_time = time.time()

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    cv_time = time.time() - start_time

    cv_r2_mean = cv_results["test_r2"].mean()
    cv_r2_std = cv_results["test_r2"].std()
    cv_mae_mean = -cv_results["test_mae"].mean()
    cv_rmse_mean = -cv_results["test_rmse"].mean()

    print("\nCROSS-VALIDATION RESULTS")
    print(f"Mean R2:   {cv_r2_mean:.4f}")
    print(f"Std R2:    {cv_r2_std:.4f}")
    print(f"Mean MAE:  {cv_mae_mean:.4f}")
    print(f"Mean RMSE: {cv_rmse_mean:.4f}")
    print(f"CV time:   {cv_time:.2f} seconds")

    print("\nTraining final model...")

    start_time = time.time()
    pipeline.fit(X_train, y_train)
    training_time = time.time() - start_time

    print(f"Training time: {training_time:.2f} seconds")

    print("\nEvaluating on test data...")

    predictions = pipeline.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_mse = mean_squared_error(y_test, predictions)
    test_rmse = np.sqrt(test_mse)

    print("\nTEST RESULTS")
    print(f"R2 Score: {test_r2:.4f}")
    print(f"MAE:      {test_mae:.4f}")
    print(f"MSE:      {test_mse:.4f}")
    print(f"RMSE:     {test_rmse:.4f}")

    safe_name = model_name.lower().replace(" ", "_")

    model_path = os.path.join(
        MODEL_DIR,
        f"{safe_name}_pipeline.joblib"
    )

    joblib.dump(pipeline, model_path)

    print("\nModel saved:", model_path)

    trained_pipelines[model_name] = pipeline

    results.append({
        "Model": model_name,
        "CV_R2_Mean": cv_r2_mean,
        "CV_R2_Std": cv_r2_std,
        "CV_MAE_Mean": cv_mae_mean,
        "CV_RMSE_Mean": cv_rmse_mean,
        "Test_R2": test_r2,
        "Test_MAE": test_mae,
        "Test_MSE": test_mse,
        "Test_RMSE": test_rmse,
        "Training_Time_Seconds": training_time
    })

    print("\nExtracting feature importance...")

    feature_names = (
        pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_values = (
        pipeline.named_steps["model"]
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance_path = os.path.join(
        REPORT_DIR,
        f"{safe_name}_feature_importance.csv"
    )

    importance_df.to_csv(importance_path, index=False)

    print("\nTOP 10 IMPORTANT FEATURES")
    print(importance_df.head(10).to_string(index=False))

# ============================================================
# 6. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("[STEP 5] MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV_R2_Mean",
    ascending=False
)

comparison_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(comparison_path, index=False)

print(results_df.to_string(index=False))

# ============================================================
# 7. SELECT BEST MODEL
# ============================================================

print("\n[STEP 6] SELECTING BEST MODEL")

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_pipelines[best_model_name]

best_model_path = os.path.join(
    MODEL_DIR,
    "best_model_pipeline.joblib"
)

joblib.dump(best_model, best_model_path)

print("Best model:", best_model_name)
print("Saved:", best_model_path)

# ============================================================
# 8. SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    REPORT_DIR,
    "model_training_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("RETAIL SALES PREDICTION - MODEL TRAINING SUMMARY\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n")
    file.write("Cross-validation: 5-fold KFold\n\n")

    file.write(results_df.to_string(index=False))
    file.write(f"\n\nBest model: {best_model_name}\n")

print("\nTraining summary saved.")

# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nGenerated files:")
print("1. random_forest_pipeline.joblib")
print("2. xgboost_pipeline.joblib")
print("3. best_model_pipeline.joblib")
print("4. model_comparison.csv")
print("5. model_training_summary.txt")
print("6. Feature importance CSV files")

print("\nBest model:", best_model_name)
