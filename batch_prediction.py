
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Batch Fraud Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection")
st.subheader("Batch Transaction Prediction System")

st.write(
    "Upload a CSV file and use a trained Machine Learning "
    "model to detect fraudulent transactions."
)

# =====================================
# MODEL SELECTION
# =====================================

model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

selected_model = st.selectbox(
    "Select Machine Learning Model",
    list(model_files.keys())
)

model_path = model_files[selected_model]

# =====================================
# CHECK MODEL FILE
# =====================================

if not os.path.exists(model_path):
    st.error(
        f"Model file not found: {model_path}. "
        "Please run train_model.py first."
    )
    st.stop()

# =====================================
# LOAD TRAINING DATASET FOR FEATURES
# =====================================

dataset_path = "dataset/creditcard.csv"

if not os.path.exists(dataset_path):
    st.error("Dataset file not found in the dataset folder.")
    st.stop()

@st.cache_data
def load_dataset(path):
    data = pd.read_csv(path)
    return data

df = load_dataset(dataset_path)

if "Class" not in df.columns:
    st.error("The training dataset must contain a Class column.")
    st.stop()

expected_columns = [
    column for column in df.columns
    if column != "Class"
]

# =====================================
# CSV FILE UPLOAD
# =====================================

st.divider()

st.header("📂 Upload Transaction CSV")

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        uploaded_df = pd.read_csv(uploaded_file)

        if uploaded_df.empty:
            st.error("The uploaded CSV is empty.")
            st.stop()

        st.subheader("Uploaded Dataset Preview")

        st.dataframe(
            uploaded_df.head(),
            use_container_width=True
        )

        # =====================================
        # VALIDATE COLUMNS
        # =====================================

        missing_columns = [
            col for col in expected_columns
            if col not in uploaded_df.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

            st.stop()

        # =====================================
        # PREPARE FEATURES
        # =====================================

        X_upload = uploaded_df[expected_columns].copy()

        for col in expected_columns:

            X_upload[col] = pd.to_numeric(
                X_upload[col],
                errors="coerce"
            )

        if X_upload.isnull().any().any():

            st.error(
                "Missing or non-numeric values found. "
                "Please clean your CSV file."
            )

            st.stop()

        if not np.isfinite(X_upload.to_numpy()).all():

            st.error(
                "Infinite or invalid numeric values found."
            )

            st.stop()

        st.success(
            f"{len(X_upload)} transactions uploaded successfully."
        )

        # =====================================
        # BATCH PREDICTION
        # =====================================

        if st.button("🚀 Predict All Transactions"):

            model = joblib.load(model_path)

            predictions = model.predict(X_upload)

            results_df = uploaded_df.copy()

            results_df["Prediction"] = predictions

            results_df["Prediction_Label"] = [
                "Fraudulent" if value == 1 else "Legitimate"
                for value in predictions
            ]

            # =====================================
            # FRAUD PROBABILITY
            # =====================================

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(X_upload)

                classes = list(model.classes_)

                if 1 in classes:

                    fraud_index = classes.index(1)

                    results_df["Fraud_Probability"] = (
                        probabilities[:, fraud_index] * 100
                    ).round(2)

            # =====================================
            # DISPLAY SUMMARY
            # =====================================

            fraud_count = int(np.sum(predictions == 1))

            legitimate_count = int(np.sum(predictions == 0))

            st.divider()

            st.header("📊 Prediction Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                len(predictions)
            )

            col2.metric(
                "Fraudulent Transactions",
                fraud_count
            )

            col3.metric(
                "Legitimate Transactions",
                legitimate_count
            )

            # =====================================
            # DISPLAY RESULTS
            # =====================================

            st.subheader("Prediction Results")

            st.dataframe(
                results_df,
                use_container_width=True
            )

            # =====================================
            # CHART
            # =====================================

            st.subheader("Transaction Prediction Chart")

            chart_df = pd.DataFrame({
                "Transaction Type": [
                    "Legitimate",
                    "Fraudulent"
                ],
                "Count": [
                    legitimate_count,
                    fraud_count
                ]
            })

            st.bar_chart(
                chart_df.set_index("Transaction Type")
            )

            # =====================================
            # EVALUATION IF CLASS EXISTS
            # =====================================

            if "Class" in uploaded_df.columns:

                actual = pd.to_numeric(
                    uploaded_df["Class"],
                    errors="coerce"
                )

                if (
                    actual.isna().any()
                    or not actual.isin([0, 1]).all()
                ):

                    st.warning(
                        "The Class column contains invalid labels. "
                        "Evaluation cannot be performed."
                    )

                else:

                    st.subheader("📈 Prediction Evaluation")

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Accuracy",
                        f"{accuracy_score(actual, predictions):.2%}"
                    )

                    c2.metric(
                        "Precision",
                        f"{precision_score(actual, predictions, zero_division=0):.2%}"
                    )

                    c3.metric(
                        "Recall",
                        f"{recall_score(actual, predictions, zero_division=0):.2%}"
                    )

                    c4.metric(
                        "F1 Score",
                        f"{f1_score(actual, predictions, zero_division=0):.2%}"
                    )

                    st.write("Confusion Matrix")

                    cm = confusion_matrix(
                        actual,
                        predictions,
                        labels=[0, 1]
                    )

                    cm_df = pd.DataFrame(
                        cm,
                        index=["Actual Legitimate", "Actual Fraud"],
                        columns=["Predicted Legitimate", "Predicted Fraud"]
                    )

                    st.dataframe(cm_df)

            # =====================================
            # DOWNLOAD RESULTS
            # =====================================

            st.subheader("⬇️ Download Prediction Report")

            csv_output = results_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Results CSV",
                data=csv_output,
                file_name="fraud_detection_results.csv",
                mime="text/csv"
            )

    except Exception as error:

        st.error(
            f"Something went wrong: {error}"
        )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Credit Card Fraud Detection Using Machine Learning | Internship Project"
)