
import os
import time
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline

print("=" * 65)
print(" RETAIL SALES PREDICTION - HYPERPARAMETER TUNING")
print("=" * 65)

# ---------------------------------------------------------
# STEP 1: LOAD TRAINING DATA AND PREPROCESSOR
# ---------------------------------------------------------
print("\n[STEP 1] LOADING TRAINING DATA")

train_path = "dataset/splits/train_raw.csv"
preprocessor_path = "models/preprocessor.joblib"

if not os.path.exists(train_path):
    raise FileNotFoundError(f"Training data not found: {train_path}")

if not os.path.exists(preprocessor_path):
    raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")

train_data = pd.read_csv(train_path)

X_train = train_data.drop(columns=["Sales"])
y_train = train_data["Sales"]

preprocessor = joblib.load(preprocessor_path)

print("Training data loaded:", X_train.shape)
print("Target variable: Sales")

# ---------------------------------------------------------
# STEP 2: CREATE RANDOM FOREST PIPELINE
# ---------------------------------------------------------
print("\n[STEP 2] CREATING RANDOM FOREST PIPELINE")

pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])

# ---------------------------------------------------------
# STEP 3: DEFINE HYPERPARAMETER SEARCH SPACE
# ---------------------------------------------------------
print("\n[STEP 3] DEFINING HYPERPARAMETERS")

parameter_grid = {
    "model__n_estimators": [100, 150, 200, 250],
    "model__max_depth": [10, 15, 20, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.7, 1.0]
}

# ---------------------------------------------------------
# STEP 4: RANDOMIZED SEARCH WITH CROSS VALIDATION
# ---------------------------------------------------------
print("\n[STEP 4] STARTING RANDOMIZED SEARCH")

cv = KFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=8,
    scoring="r2",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=1,
    return_train_score=True
)

start_time = time.time()

random_search.fit(X_train, y_train)

training_time = time.time() - start_time

# ---------------------------------------------------------
# STEP 5: DISPLAY BEST PARAMETERS
# ---------------------------------------------------------
print("\n[STEP 5] BEST HYPERPARAMETERS")

print("\nBest Parameters:")
for parameter, value in random_search.best_params_.items():
    print(f"{parameter}: {value}")

print("\nBest Cross Validation R2:", round(random_search.best_score_, 4))
print("Tuning Time:", round(training_time, 2), "seconds")

# ---------------------------------------------------------
# STEP 6: SAVE TUNED MODEL
# ---------------------------------------------------------
print("\n[STEP 6] SAVING TUNED MODEL")

os.makedirs("models", exist_ok=True)
os.makedirs("reports/hyperparameter_tuning", exist_ok=True)

tuned_model = random_search.best_estimator_

joblib.dump(
    tuned_model,
    "models/tuned_random_forest_pipeline.joblib"
)

# ---------------------------------------------------------
# STEP 7: SAVE SEARCH RESULTS
# ---------------------------------------------------------
results = pd.DataFrame(random_search.cv_results_)

results = results.sort_values(
    by="rank_test_score"
)

results.to_csv(
    "reports/hyperparameter_tuning/randomized_search_results.csv",
    index=False
)

best_parameters = pd.DataFrame([
    {
        "Parameter": key,
        "Best_Value": str(value)
    }
    for key, value in random_search.best_params_.items()
])

best_parameters.to_csv(
    "reports/hyperparameter_tuning/best_parameters.csv",
    index=False
)

# ---------------------------------------------------------
# STEP 8: SAVE SUMMARY
# ---------------------------------------------------------
summary = f"""
RETAIL SALES PREDICTION
HYPERPARAMETER TUNING SUMMARY
========================================

Model: Random Forest Regressor

Training Records: {len(X_train)}

Search Method: RandomizedSearchCV
Cross Validation: 3-Fold
Number of Combinations Tested: {len(results)}

Best Cross Validation R2:
{random_search.best_score_:.4f}

Best Hyperparameters:
{random_search.best_params_}

Training Time:
{training_time:.2f} seconds

Saved Model:
models/tuned_random_forest_pipeline.joblib
"""

with open(
    "reports/hyperparameter_tuning/tuning_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print("\n[STEP 7] OUTPUT FILES SAVED")

print(" - models/tuned_random_forest_pipeline.joblib")
print(" - reports/hyperparameter_tuning/randomized_search_results.csv")
print(" - reports/hyperparameter_tuning/best_parameters.csv")
print(" - reports/hyperparameter_tuning/tuning_summary.txt")

print("\n" + "=" * 65)
print(" HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY!")
print("=" * 65)
