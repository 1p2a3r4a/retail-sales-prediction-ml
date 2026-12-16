
import os
import io
import joblib
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    send_file
)

app = Flask(__name__)

MODEL_PATH = "models/best_model_pipeline.joblib"

model = joblib.load(MODEL_PATH)

# Store the latest batch result for downloading
batch_output = None

REQUIRED_COLUMNS = [
    "Ship Mode",
    "Segment",
    "Category",
    "Sub-Category",
    "Region",
    "State",
    "City",
    "Order Year",
    "Order Month",
    "Order Day",
    "Order DayOfWeek",
    "Shipping Duration",
    "Discount",
    "Quantity"
]

MODEL_COLUMNS = REQUIRED_COLUMNS.copy()
MODEL_COLUMNS.insert(9, "Order Quarter")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# SINGLE SALES PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        month = int(request.form["order_month"])

        input_data = {
            "Ship Mode": request.form["ship_mode"],
            "Segment": request.form["segment"],
            "Category": request.form["category"],
            "Sub-Category": request.form["sub_category"],
            "Region": request.form["region"],
            "State": request.form["state"].strip(),
            "City": request.form["city"].strip(),
            "Order Year": int(request.form["order_year"]),
            "Order Month": month,
            "Order Quarter": ((month - 1) // 3) + 1,
            "Order Day": int(request.form["order_day"]),
            "Order DayOfWeek": int(request.form["day_of_week"]),
            "Shipping Duration": int(request.form["shipping_duration"]),
            "Discount": float(request.form["discount"]),
            "Quantity": int(request.form["quantity"])
        }

        if not 1 <= month <= 12:
            raise ValueError("Month must be between 1 and 12.")

        if not 1 <= input_data["Order Day"] <= 31:
            raise ValueError("Day must be between 1 and 31.")

        if not 0 <= input_data["Order DayOfWeek"] <= 6:
            raise ValueError("Day of week must be between 0 and 6.")

        if not 0 <= input_data["Shipping Duration"] <= 7:
            raise ValueError("Shipping duration must be between 0 and 7.")

        if not 0 <= input_data["Discount"] <= 1:
            raise ValueError("Discount must be between 0 and 1.")

        if input_data["Quantity"] <= 0:
            raise ValueError("Quantity must be greater than zero.")

        input_df = pd.DataFrame([input_data])

        prediction = float(model.predict(input_df)[0])

        return render_template(
            "result.html",
            prediction=round(prediction, 2),
            input_data=input_data
        )

    except (ValueError, KeyError) as error:
        return render_template("index.html", error=str(error)), 400

    except Exception:
        app.logger.exception("Single prediction failed")
        return render_template(
            "index.html",
            error="Prediction failed. Please check your input values."
        ), 500


# --------------------------------------------------
# BATCH UPLOAD PAGE
# --------------------------------------------------

@app.route("/batch")
def batch():
    return render_template("batch.html")


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

@app.route("/batch_predict", methods=["POST"])
def batch_predict():

    global batch_output

    try:
        if "file" not in request.files:
            raise ValueError("Please select a CSV file.")

        file = request.files["file"]

        if file.filename == "":
            raise ValueError("No file selected.")

        if not file.filename.lower().endswith(".csv"):
            raise ValueError("Please upload a CSV file.")

        data = pd.read_csv(file)

        if data.empty:
            raise ValueError("The uploaded CSV file is empty.")

        missing_columns = [
            column for column in REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        if data[REQUIRED_COLUMNS].isnull().any().any():
            raise ValueError(
                "The input CSV contains missing values. "
                "Please fill them before uploading."
            )

        # Convert input columns to the expected data types
        numeric_columns = [
            "Order Year",
            "Order Month",
            "Order Day",
            "Order DayOfWeek",
            "Shipping Duration",
            "Discount",
            "Quantity"
        ]

        for column in numeric_columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="raise"
            )

        # Validate input ranges
        if not data["Order Month"].between(1, 12).all():
            raise ValueError("Order Month must be between 1 and 12.")

        if not data["Order Day"].between(1, 31).all():
            raise ValueError("Order Day must be between 1 and 31.")

        if not data["Order DayOfWeek"].between(0, 6).all():
            raise ValueError("Order DayOfWeek must be between 0 and 6.")

        if not data["Shipping Duration"].between(0, 7).all():
            raise ValueError("Shipping Duration must be between 0 and 7.")

        if not data["Discount"].between(0, 1).all():
            raise ValueError("Discount must be between 0 and 1.")

        if not (data["Quantity"] > 0).all():
            raise ValueError("Quantity must be greater than zero.")

        # Derive Order Quarter
        data["Order Quarter"] = (
            (data["Order Month"] - 1) // 3
        ) + 1

        # Prepare model input in the exact training column order
        X_batch = data[MODEL_COLUMNS]

        # Generate predictions
        predictions = model.predict(X_batch)

        # Prepare output
        output = data.copy()

        output["Predicted Sales"] = predictions.round(2)

        if "Sales" in output.columns:
            output = output.rename(
                columns={"Sales": "Actual Sales"}
            )
        else:
            output["Actual Sales"] = None

        # Store CSV output for download
        batch_output = output.to_csv(index=False).encode("utf-8")

        # Prepare table data
        result_records = []

        for _, row in output.head(100).iterrows():

            actual = row["Actual Sales"]

            if pd.isna(actual):
                actual = None
            else:
                actual = float(actual)

            result_records.append({
                "actual_sales": actual,
                "predicted_sales": float(row["Predicted Sales"])
            })

        return render_template(
            "batch_result.html",
            total_records=len(output),
            predictions=result_records
        )

    except (ValueError, KeyError) as error:
        return render_template(
            "batch.html",
            error=str(error)
        ), 400

    except Exception:
        app.logger.exception("Batch prediction failed")
        return render_template(
            "batch.html",
            error="Batch prediction failed. Please check your CSV file."
        ), 500


# --------------------------------------------------
# DOWNLOAD BATCH RESULTS
# --------------------------------------------------

@app.route("/download_batch")
def download_batch():

    if batch_output is None:
        return "No batch prediction results available. Upload a CSV first.", 404

    return send_file(
        io.BytesIO(batch_output),
        mimetype="text/csv",
        as_attachment=True,
        download_name="retail_sales_predictions.csv"
    )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------
# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
