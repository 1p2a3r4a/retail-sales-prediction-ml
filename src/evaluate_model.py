
# ============================================================
# RETAIL SALES PREDICTION
# PHASE 7: MODEL EVALUATION AND VISUALIZATION
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
SPLIT_DIR = os.path.join(BASE_DIR, "dataset", "splits")

TRAINING_REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "model_training"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "reports", "model_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "best_model_pipeline.joblib"
)

TEST_PATH = os.path.join(
    SPLIT_DIR, "test_raw.csv"
)

COMPARISON_PATH = os.path.join(
    TRAINING_REPORT_DIR, "model_comparison.csv"
)

TARGET = "Sales"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

print("=" * 65)
print(" RETAIL SALES PREDICTION - MODEL EVALUATION")
print("=" * 65)

# ============================================================
# 2. LOAD MODEL AND TEST DATA
# ============================================================

print("\n[STEP 1] LOADING BEST MODEL AND TEST DATA")

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError("Best model pipeline not found.")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError("Test dataset not found.")

if not os.path.exists(COMPARISON_PATH):
    raise FileNotFoundError("Model comparison report not found.")

best_model = joblib.load(BEST_MODEL_PATH)

test_df = pd.read_csv(TEST_PATH)
comparison_df = pd.read_csv(COMPARISON_PATH)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Best model loaded successfully.")
print("Test dataset shape:", test_df.shape)

# ============================================================
# 3. GENERATE PREDICTIONS
# ============================================================

print("\n[STEP 2] GENERATING PREDICTIONS")

y_pred = best_model.predict(X_test)

print("Predictions generated successfully.")
print("Number of predictions:", len(y_pred))

# ============================================================
# 4. CALCULATE PERFORMANCE METRICS
# ============================================================

print("\n[STEP 3] CALCULATING PERFORMANCE METRICS")

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\nBEST MODEL PERFORMANCE")
print("-" * 40)
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f}")

# ============================================================
# 5. SAVE PREDICTION RESULTS
# ============================================================

print("\n[STEP 4] SAVING PREDICTION RESULTS")

prediction_df = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": y_pred,
    "Residual": y_test.values - y_pred,
    "Absolute_Error": np.abs(y_test.values - y_pred)
})

prediction_path = os.path.join(
    OUTPUT_DIR,
    "best_model_test_predictions.csv"
)

prediction_df.to_csv(prediction_path, index=False)

print("Prediction results saved:", prediction_path)

# ============================================================
# 6. ACTUAL VS PREDICTED SALES
# ============================================================

print("\n[STEP 5] ACTUAL VS PREDICTED SALES")

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.title("Actual Sales vs Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "01_actual_vs_predicted.png")
)

plt.close()

# ============================================================
# 7. RESIDUAL DISTRIBUTION
# ============================================================

print("\n[STEP 6] RESIDUAL DISTRIBUTION")

residuals = y_test.values - y_pred

plt.figure(figsize=(9, 6))

sns.histplot(
    residuals,
    bins=40,
    kde=True
)

plt.axvline(
    0,
    linestyle="--"
)

plt.title("Residual Distribution")
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "02_residual_distribution.png")
)

plt.close()

# ============================================================
# 8. RESIDUALS VS PREDICTED SALES
# ============================================================

print("\n[STEP 7] RESIDUALS VS PREDICTED SALES")

plt.figure(figsize=(9, 6))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.5
)

plt.axhline(
    0,
    linestyle="--"
)

plt.title("Residuals vs Predicted Sales")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "03_residuals_vs_predicted.png")
)

plt.close()

# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

print("\n[STEP 8] FEATURE IMPORTANCE")

model = best_model.named_steps["model"]

feature_names = (
    best_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

top_20 = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    top_20["Feature"],
    top_20["Importance"]
)

plt.title("Top 20 Important Features - Random Forest")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "04_top_20_feature_importance.png")
)

plt.close()

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance.csv"),
    index=False
)

print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))

# ============================================================
# 10. MODEL R2 COMPARISON
# ============================================================

print("\n[STEP 9] MODEL R2 COMPARISON")

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Test_R2"]
)

plt.title("Random Forest vs XGBoost - Test R2 Score")
plt.xlabel("Model")
plt.ylabel("R2 Score")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "05_model_r2_comparison.png")
)

plt.close()

# ============================================================
# 11. MODEL MAE COMPARISON
# ============================================================

print("\n[STEP 10] MODEL MAE COMPARISON")

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Test_MAE"]
)

plt.title("Random Forest vs XGBoost - Test MAE")
plt.xlabel("Model")
plt.ylabel("Mean Absolute Error")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "06_model_mae_comparison.png")
)

plt.close()

# ============================================================
# 12. SAVE EVALUATION REPORT
# ============================================================

print("\n[STEP 11] SAVING EVALUATION REPORT")

report_path = os.path.join(
    OUTPUT_DIR,
    "model_evaluation_summary.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("RETAIL SALES PREDICTION - MODEL EVALUATION\n")
    file.write("=" * 55 + "\n\n")

    file.write("BEST MODEL: RANDOM FOREST\n\n")

    file.write(f"Test R2 Score: {r2:.4f}\n")
    file.write(f"Test MAE: {mae:.4f}\n")
    file.write(f"Test MSE: {mse:.4f}\n")
    file.write(f"Test RMSE: {rmse:.4f}\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(comparison_df.to_string(index=False))

    file.write("\n\nTOP 10 IMPORTANT FEATURES\n")
    file.write(importance_df.head(10).to_string(index=False))

print("Evaluation report saved.")

# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nEvaluation output folder:", OUTPUT_DIR)
