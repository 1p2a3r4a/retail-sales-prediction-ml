
# Retail Sales Prediction Using Machine Learning

## Project Overview

Retail Sales Prediction Using Machine Learning is a regression-based project that predicts sales values for retail orders using historical sales data.

The project compares Random Forest Regressor and XGBoost Regressor algorithms and deploys the selected model through a Flask web application.

The application supports individual sales prediction, CSV batch prediction, downloadable results, and a sales analytics dashboard.

## Objectives

- Analyze historical retail sales data.
- Perform data cleaning and preprocessing.
- Explore sales trends and patterns.
- Engineer useful features for machine learning.
- Train and compare regression models.
- Evaluate model performance.
- Deploy the selected model using Flask.
- Support single and batch sales prediction.

## Dataset

**Dataset:** Superstore Sales Dataset

**Source:** [Kaggle – Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)

- Original records: 9,994
- Original columns: 21
- Prediction target: Sales
- Data type: Structured tabular data

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Flask
- HTML
- CSS
- JavaScript
- Chart.js
- Joblib

## Machine Learning Workflow

1. Dataset collection and understanding
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Training and testing split
6. Random Forest model training
7. XGBoost model training
8. Model evaluation
9. Hyperparameter tuning
10. Feature importance analysis
11. Model comparison
12. Flask application development

## Models Implemented

### 1. Random Forest Regressor
An ensemble learning algorithm that combines multiple decision trees to predict continuous sales values.

### 2. XGBoost Regressor
A gradient boosting algorithm that builds decision trees sequentially to improve prediction performance.

## Model Performance

The following results were obtained on the held-out test dataset containing 1,999 records.

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| R² Score | 0.2231 | 0.1551 |
| MAE | 199.73 | 205.59 |
| RMSE | 677.45 | 706.46 |

**Selected Model:** Random Forest Regressor

Random Forest achieved the better test R² score and lower MAE and RMSE among the two original models.

Note: The model has modest predictive performance. The R² score indicates that it explains approximately 22.31% of the variation in the test sales values. It should not be interpreted as 22.31% prediction accuracy.

## Flask Web Application Features

- Individual retail sales prediction
- CSV file upload
- Batch sales prediction
- Downloadable prediction results
- Model performance dashboard
- Feature importance visualization
- Actual vs predicted sales visualization
- Project information page

## Project Structure

```text
Retail_Sales_Prediction/
│
├── dataset/
│   ├── superstore_sales.csv
│   ├── processed_superstore_sales.csv
│   └── splits/
│
├── models/
│   ├── best_model_pipeline.joblib
│   ├── random_forest_pipeline.joblib
│   ├── xgboost_pipeline.joblib
│   └── tuned_random_forest_pipeline.joblib
│
├── reports/
│   ├── dataset_understanding/
│   ├── preprocessing/
│   ├── eda/
│   ├── feature_engineering/
│   ├── model_training/
│   ├── model_evaluation/
│   ├── model_comparison/
│   ├── hyperparameter_tuning/
│   └── feature_importance/
│
├── src/
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── evaluate_model.py
│   ├── hyperparameter_tuning.py
│   ├── compare_models.py
│   └── feature_importance_analysis.py
│
├── templates/
│   ├── index.html
│   ├── result.html
│   ├── batch.html
│   ├── batch_result.html
│   ├── dashboard.html
│   └── about.html
│
├── static/
│   └── css/
│       └── style.css
│
├── app.py
├── dataset_check.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Retail_Sales_Prediction
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Flask application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## Project Limitations

- Sales values are highly skewed, with some unusually large transactions.
- The current model has modest test-set R² performance.
- Unseen categorical values may reduce prediction quality.
- Shipping Duration uses shipping information, so predictions are conditional on the supplied order and shipping details.

## Future Enhancements

- Improve model performance through additional feature engineering.
- Experiment with additional regression algorithms.
- Add more interactive sales analytics.
- Improve batch prediction reporting.
- Explore time-series forecasting for future retail sales.

## Author

**BCA Data Science Student**

## Project Type

Machine Learning | Regression | Data Science | Flask Web Application

## Application Screenshots

### 1. Home Page
![Home Page](reports/screenshots/01_home_page.png)

### 2. Single Sales Prediction
![Single Prediction](reports/screenshots/02_single_prediction.png)

### 3. Batch CSV Upload
![Batch Upload](reports/screenshots/03_batch_upload.png)

### 4. Batch Prediction Results
![Batch Results](reports/screenshots/04_batch_results.png)

### 5. Sales Prediction Dashboard
![Dashboard](reports/screenshots/05_dashboard.png)

### 6. Additional Batch Prediction Results
![Additional Batch Results](reports/screenshots/06_batch_results_extra.png)

### 7. About This Project
![About Project](reports/screenshots/07_about.png)