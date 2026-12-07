
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

st.set_page_config(
    page_title="Model Evaluation Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Credit Card Fraud Detection")
st.subheader("Machine Learning Model Evaluation Dashboard")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    X = df.drop(columns=["Class"])
    y = df["Class"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

try:
    X_train, X_test, y_train, y_test = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl"
}

models = {}

for name, filename in model_files.items():
    path = MODEL_DIR / filename
    if path.exists():
        try:
            models[name] = joblib.load(path)
        except Exception as e:
            st.warning(f"Could not load {name}: {e}")
    else:
        st.warning(f"Model file not found: {filename}")

if not models:
    st.error("No trained models found. Run train_model.py first.")
    st.stop()

st.header("1. Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Testing Transactions", f"{len(X_test):,}")
col2.metric("Actual Fraud Cases", f"{int(y_test.sum()):,}")
col3.metric("Models Available", len(models))

st.header("2. Model Performance Comparison")

results = []
predictions = {}
probabilities = {}

for name, model in models.items():
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    predictions[name] = y_pred
    probabilities[name] = y_prob

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": (
            roc_auc_score(y_test, y_prob)
            if y_prob is not None else None
        ),
        "PR-AUC": (
            average_precision_score(y_test, y_prob)
            if y_prob is not None else None
        )
    }

    results.append(result)

results_df = pd.DataFrame(results).set_index("Model")

st.dataframe(
    results_df.style.format("{:.4f}"),
    use_container_width=True
)

st.header("3. Performance Chart")

chart_df = results_df[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]

st.bar_chart(chart_df)

st.caption(
    "For imbalanced fraud data, pay special attention to precision, "
    "recall, F1 score and PR-AUC, not accuracy alone."
)

st.header("4. Confusion Matrix")

selected_model = st.selectbox(
    "Choose a model",
    list(models.keys())
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions[selected_model],
    display_labels=["Legitimate", "Fraud"],
    cmap="Blues",
    ax=ax
)

ax.set_title(f"{selected_model} - Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

st.header("5. ROC Curve Comparison")

fig, ax = plt.subplots(figsize=(8, 6))

for name, y_prob in probabilities.items():
    if y_prob is not None:
        RocCurveDisplay.from_predictions(
            y_test,
            y_prob,
            name=name,
            ax=ax
        )

ax.set_title("ROC Curve Comparison")
st.pyplot(fig)
plt.close(fig)

st.header("6. Precision-Recall Curve")

fig, ax = plt.subplots(figsize=(8, 6))

for name, y_prob in probabilities.items():
    if y_prob is not None:
        PrecisionRecallDisplay.from_predictions(
            y_test,
            y_prob,
            name=name,
            ax=ax
        )

ax.set_title("Precision-Recall Curve Comparison")
st.pyplot(fig)
plt.close(fig)

st.header("7. Classification Report")

report = classification_report(
    y_test,
    predictions[selected_model],
    target_names=["Legitimate", "Fraud"],
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).transpose(),
    use_container_width=True
)

st.header("8. Download Results")

csv_data = results_df.to_csv().encode("utf-8")

st.download_button(
    "Download Model Comparison CSV",
    data=csv_data,
    file_name="model_evaluation_results.csv",
    mime="text/csv"
)

st.success("Model Evaluation Dashboard Loaded Successfully!")