
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

print("=" * 65)
print(" RETAIL SALES PREDICTION - MODEL COMPARISON")
print("=" * 65)

# STEP 1: LOAD DATA
print("\n[STEP 1] LOADING TEST DATA AND MODELS")

test_data = pd.read_csv("dataset/splits/test_raw.csv")

X_test = test_data.drop(columns=["Sales"])
y_test = test_data["Sales"]

original_model = joblib.load(
    "models/best_model_pipeline.joblib"
)

tuned_model = joblib.load(
    "models/tuned_random_forest_pipeline.joblib"
)

print("Test data:", X_test.shape)
print("Both models loaded successfully.")

# STEP 2: GENERATE PREDICTIONS
print("\n[STEP 2] GENERATING PREDICTIONS")

original_predictions = original_model.predict(X_test)
tuned_predictions = tuned_model.predict(X_test)

# STEP 3: CALCULATE METRICS
print("\n[STEP 3] CALCULATING PERFORMANCE METRICS")


def evaluate_model(name, actual, predicted):

    return {
        "Model": name,
        "R2": r2_score(actual, predicted),
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "RMSE": mean_squared_error(
            actual, predicted
        ) ** 0.5
    }


original_results = evaluate_model(
    "Original Random Forest",
    y_test,
    original_predictions
)

tuned_results = evaluate_model(
    "Tuned Random Forest",
    y_test,
    tuned_predictions
)

comparison = pd.DataFrame([
    original_results,
    tuned_results
])

print("\nMODEL PERFORMANCE COMPARISON")
print("-" * 65)
print(comparison.to_string(index=False))

# STEP 4: SAVE RESULTS
print("\n[STEP 4] SAVING COMPARISON RESULTS")

output_folder = "reports/model_comparison"
os.makedirs(output_folder, exist_ok=True)

comparison.to_csv(
    os.path.join(output_folder, "random_forest_comparison.csv"),
    index=False
)

predictions_df = pd.DataFrame({
    "Actual_Sales": y_test,
    "Original_Predicted_Sales": original_predictions,
    "Tuned_Predicted_Sales": tuned_predictions
})

predictions_df.to_csv(
    os.path.join(output_folder, "prediction_comparison.csv"),
    index=False
)

# STEP 5: DISPLAY IMPROVEMENT
print("\n[STEP 5] PERFORMANCE DIFFERENCE")

r2_difference = (
    tuned_results["R2"] - original_results["R2"]
)

mae_difference = (
    original_results["MAE"] - tuned_results["MAE"]
)

rmse_difference = (
    original_results["RMSE"] - tuned_results["RMSE"]
)

print(f"R2 difference (tuned - original): {r2_difference:.4f}")
print(f"MAE improvement (positive is better): {mae_difference:.4f}")
print(f"RMSE improvement (positive is better): {rmse_difference:.4f}")

print("\nNote: Positive R2, MAE and RMSE differences")
print("indicate improvement according to the definitions above.")

print("\nComparison files saved successfully.")

print("\n" + "=" * 65)
print(" MODEL COMPARISON COMPLETED!")
print("=" * 65)

