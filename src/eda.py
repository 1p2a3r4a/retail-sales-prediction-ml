
# ============================================================
# RETAIL SALES PREDICTION
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed_superstore_sales.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "reports", "eda"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

print("=" * 65)
print("       RETAIL SALES PREDICTION - EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

print("\n[STEP 1] LOADING DATASET")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ============================================================
# STEP 2: PREPARE DATA
# ============================================================

print("\n[STEP 2] PREPARING DATA")

required_columns = [
    "Sales", "Order Year", "Order Month",
    "Order Quarter", "Order Day", "Order DayOfWeek",
    "Shipping Duration", "Category", "Sub-Category",
    "Region", "Discount", "Quantity"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Reconstruct date from temporal features
df["Order Date"] = pd.to_datetime(
    df["Order Year"].astype(int).astype(str)
    + "-"
    + df["Order Month"].astype(int).astype(str)
    + "-"
    + df["Order Day"].astype(int).astype(str),
    errors="coerce"
)

df["Month Name"] = df["Order Date"].dt.month_name()

print("Date information prepared successfully!")

# ============================================================
# STEP 3: SALES DISTRIBUTION
# ============================================================

print("\n[STEP 3] SALES DISTRIBUTION")

plt.figure()
sns.histplot(df["Sales"], bins=50, kde=True)
plt.title("Distribution of Retail Sales")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_sales_distribution.png"))
plt.close()

# ============================================================
# STEP 4: SALES BOXPLOT
# ============================================================

print("\n[STEP 4] SALES BOXPLOT")

plt.figure()
sns.boxplot(x=df["Sales"])
plt.title("Sales Outlier Analysis")
plt.xlabel("Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_sales_boxplot.png"))
plt.close()

# ============================================================
# STEP 5: YEAR-WISE SALES
# ============================================================

print("\n[STEP 5] YEAR-WISE SALES")

year_sales = df.groupby("Order Year")["Sales"].sum()

plt.figure()
year_sales.plot(kind="bar")
plt.title("Year-wise Total Sales")
plt.xlabel("Year")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_year_wise_sales.png"))
plt.close()

# ============================================================
# STEP 6: MONTH-WISE SALES
# ============================================================

print("\n[STEP 6] MONTH-WISE SALES")

month_sales = (
    df.groupby("Order Month")["Sales"]
    .mean()
    .reindex(range(1, 13))
)

plt.figure()
month_sales.plot(kind="line", marker="o")
plt.title("Average Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Sales")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_month_wise_sales.png"))
plt.close()

# ============================================================
# STEP 7: QUARTER-WISE SALES
# ============================================================

print("\n[STEP 7] QUARTER-WISE SALES")

quarter_sales = df.groupby("Order Quarter")["Sales"].sum()

plt.figure()
quarter_sales.plot(kind="bar")
plt.title("Quarter-wise Total Sales")
plt.xlabel("Quarter")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_quarter_wise_sales.png"))
plt.close()

# ============================================================
# STEP 8: CATEGORY-WISE SALES
# ============================================================

print("\n[STEP 8] CATEGORY-WISE SALES")

category_sales = (
    df.groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure()
category_sales.plot(kind="bar")
plt.title("Category-wise Total Sales")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_category_wise_sales.png"))
plt.close()

# ============================================================
# STEP 9: SUB-CATEGORY SALES
# ============================================================

print("\n[STEP 9] SUB-CATEGORY SALES")

subcategory_sales = (
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=True)
)

plt.figure(figsize=(11, 8))
subcategory_sales.plot(kind="barh")
plt.title("Sub-category-wise Total Sales")
plt.xlabel("Total Sales")
plt.ylabel("Sub-Category")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_subcategory_sales.png"))
plt.close()

# ============================================================
# STEP 10: REGION-WISE SALES
# ============================================================

print("\n[STEP 10] REGION-WISE SALES")

region_sales = (
    df.groupby("Region")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure()
region_sales.plot(kind="bar")
plt.title("Region-wise Total Sales")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "08_region_wise_sales.png"))
plt.close()

# ============================================================
# STEP 11: SHIPPING DURATION
# ============================================================

print("\n[STEP 11] SHIPPING DURATION")

shipping_sales = df.groupby("Shipping Duration")["Sales"].mean()

plt.figure()
shipping_sales.plot(kind="bar")
plt.title("Average Sales by Shipping Duration")
plt.xlabel("Shipping Duration (Days)")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "09_shipping_duration.png"))
plt.close()

# ============================================================
# STEP 12: WEEKDAY SALES
# ============================================================

print("\n[STEP 12] WEEKDAY SALES")

weekday_sales = (
    df.groupby("Order DayOfWeek")["Sales"]
    .mean()
    .reindex(range(7))
)

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

plt.figure()
plt.plot(weekday_names, weekday_sales.values, marker="o")
plt.title("Average Sales by Day of the Week")
plt.xlabel("Day")
plt.ylabel("Average Sales")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "10_weekday_sales.png"))
plt.close()

# ============================================================
# STEP 13: DISCOUNT VS SALES
# ============================================================

print("\n[STEP 13] DISCOUNT VS SALES")

plt.figure()
sns.scatterplot(
    data=df,
    x="Discount",
    y="Sales",
    alpha=0.4
)
plt.title("Discount vs Sales")
plt.xlabel("Discount")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "11_discount_vs_sales.png"))
plt.close()

# ============================================================
# STEP 14: CORRELATION HEATMAP
# ============================================================

print("\n[STEP 14] CORRELATION HEATMAP")

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "12_correlation_heatmap.png"))
plt.close()

# ============================================================
# STEP 15: SAVE EDA SUMMARY
# ============================================================

print("\n[STEP 15] SAVING EDA SUMMARY")

summary_path = os.path.join(OUTPUT_DIR, "eda_summary.txt")

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("RETAIL SALES PREDICTION - EDA SUMMARY\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Dataset shape: {df.shape}\n")
    file.write(f"Total sales: {df['Sales'].sum():.2f}\n")
    file.write(f"Average sales: {df['Sales'].mean():.2f}\n")
    file.write(f"Median sales: {df['Sales'].median():.2f}\n")
    file.write(f"Minimum sales: {df['Sales'].min():.2f}\n")
    file.write(f"Maximum sales: {df['Sales'].max():.2f}\n\n")

    file.write("YEAR-WISE SALES\n")
    file.write(str(year_sales))
    file.write("\n\nCATEGORY-WISE SALES\n")
    file.write(str(category_sales))
    file.write("\n\nREGION-WISE SALES\n")
    file.write(str(region_sales))
    file.write("\n\nSUB-CATEGORY-WISE SALES\n")
    file.write(str(subcategory_sales))

print("EDA summary saved successfully!")

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nTotal charts generated: 12")
print("Output folder:", OUTPUT_DIR)
print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nNext: Review the generated charts.")
