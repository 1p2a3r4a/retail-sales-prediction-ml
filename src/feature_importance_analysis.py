
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 65)
print(" RETAIL SALES PREDICTION - FEATURE IMPORTANCE ANALYSIS")
print("=" * 65)

# STEP 1: LOAD MODEL
print("\n[STEP 1] LOADING FINAL MODEL")

model = joblib.load("models/best_model_pipeline.joblib")

print("Final Random Forest model loaded.")

# STEP 2: EXTRACT FEATURE IMPORTANCE
print("\n[STEP 2] EXTRACTING FEATURE IMPORTANCE")

rf_model = model.named_steps["model"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
importance_values = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

# STEP 3: SAVE CSV
print("\n[STEP 3] SAVING FEATURE IMPORTANCE")

output_folder = "reports/feature_importance"
os.makedirs(output_folder, exist_ok=True)

importance_df.to_csv(
    os.path.join(output_folder, "complete_feature_importance.csv"),
    index=False
)

# STEP 4: TOP 20 FEATURES CHART
print("\n[STEP 4] CREATING FEATURE IMPORTANCE CHART")

top_20 = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

sns.barplot(
    data=top_20,
    x="Importance",
    y="Feature"
)

plt.title("Top 20 Features Influencing Retail Sales Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    os.path.join(output_folder, "top_20_feature_importance.png"),
    dpi=300
)

plt.close()

# STEP 5: TOP 10 FEATURES CHART
top_10 = importance_df.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_10,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    os.path.join(output_folder, "top_10_feature_importance.png"),
    dpi=300
)

plt.close()

# STEP 6: SAVE SUMMARY
summary = f"""
RETAIL SALES PREDICTION
FEATURE IMPORTANCE ANALYSIS
========================================

Selected Model: Original Random Forest

Total Encoded Features: {len(importance_df)}

Top 15 Important Features:
{importance_df.head(15).to_string(index=False)}

Note:
Feature importance represents the model's relative
contribution of features to its tree-based predictions.
It does not prove causation.
"""

with open(
    os.path.join(output_folder, "feature_importance_summary.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\n[STEP 5] OUTPUT FILES SAVED")
print(" - complete_feature_importance.csv")
print(" - top_20_feature_importance.png")
print(" - top_10_feature_importance.png")
print(" - feature_importance_summary.txt")

print("\n" + "=" * 65)
print(" FEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("=" * 65)
