
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection - Visualization",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Credit Card Fraud Detection")
st.subheader("Exploratory Data Analysis Dashboard")

# Load dataset
DATA_PATH = Path(__file__).parent / "dataset" / "creditcard.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found! Check dataset/creditcard.csv")
    st.stop()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# Check required columns
required_columns = ["Class", "Amount", "Time"]

if not all(col in df.columns for col in required_columns):
    st.error("Dataset is missing required columns.")
    st.stop()

# Sidebar
st.sidebar.title("Dashboard Menu")
st.sidebar.write("Credit Card Fraud Analysis")

# Dataset overview
st.header("1. Dataset Overview")

total = len(df)
fraud = int((df["Class"] == 1).sum())
legitimate = int((df["Class"] == 0).sum())
fraud_percentage = (fraud / total) * 100 if total else 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total:,}")
col2.metric("Legitimate Transactions", f"{legitimate:,}")
col3.metric("Fraudulent Transactions", f"{fraud:,}")
col4.metric("Fraud Percentage", f"{fraud_percentage:.3f}%")

st.write("### Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

# Dataset information
st.header("2. Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Number of Rows", f"{df.shape[0]:,}")
col2.metric("Number of Columns", df.shape[1])
col3.metric("Missing Values", int(df.isnull().sum().sum()))

st.write("### Missing Values")
missing = df.isnull().sum()
st.dataframe(
    missing[missing > 0].rename("Missing Count").to_frame(),
    use_container_width=True
)

st.write("### Duplicate Records")
st.write(f"Number of duplicate rows: {df.duplicated().sum():,}")

# Fraud vs legitimate transactions
st.header("3. Fraud vs Legitimate Transactions")

fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x="Class", ax=ax)
ax.set_title("Fraud vs Legitimate Transactions")
ax.set_xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
ax.set_ylabel("Number of Transactions")
st.pyplot(fig)
plt.close(fig)

# Pie chart
st.write("### Transaction Distribution")

fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(
    [legitimate, fraud],
    labels=["Legitimate", "Fraud"],
    autopct="%1.2f%%",
    startangle=90
)
ax.set_title("Transaction Distribution")
st.pyplot(fig)
plt.close(fig)

# Transaction amount analysis
st.header("4. Transaction Amount Analysis")

col1, col2, col3 = st.columns(3)

col1.metric("Average Amount", f"{df['Amount'].mean():.2f}")
col2.metric("Maximum Amount", f"{df['Amount'].max():.2f}")
col3.metric("Minimum Amount", f"{df['Amount'].min():.2f}")

fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(data=df, x="Amount", bins=50, ax=ax)
ax.set_title("Distribution of Transaction Amounts")
ax.set_xlabel("Transaction Amount")
ax.set_ylabel("Frequency")
st.pyplot(fig)
plt.close(fig)

# Log amount distribution
st.write("### Log-Scaled Transaction Amount")

fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(x=df["Amount"].clip(lower=0) + 1, bins=50, ax=ax)
ax.set_xscale("log")
ax.set_title("Transaction Amount Distribution (Log Scale)")
ax.set_xlabel("Amount + 1 (log scale)")
st.pyplot(fig)
plt.close(fig)

# Amount by class
st.write("### Transaction Amount by Class")

fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount", ax=ax)
ax.set_title("Transaction Amount: Fraud vs Legitimate")
ax.set_xlabel("Class (0 = Legitimate, 1 = Fraud)")
st.pyplot(fig)
plt.close(fig)

# Time analysis
st.header("5. Transaction Time Analysis")

df["Time_Hours"] = df["Time"] / 3600

fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(
    data=df,
    x="Time_Hours",
    hue="Class",
    bins=48,
    element="step",
    stat="density",
    common_norm=False,
    ax=ax
)
ax.set_title("Transaction Distribution Over Time")
ax.set_xlabel("Elapsed Time (Hours)")
ax.set_ylabel("Density")
st.pyplot(fig)
plt.close(fig)

# Correlation analysis
st.header("6. Feature Correlation Analysis")

numeric_df = df.select_dtypes(include="number")
correlations = numeric_df.corr()["Class"].drop("Class")
top_features = correlations.abs().sort_values(ascending=False).head(12).index
selected_features = list(top_features) + ["Class"]

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(
    numeric_df[selected_features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)
ax.set_title("Correlation Heatmap of Top Features")
st.pyplot(fig)
plt.close(fig)

# Statistical analysis
st.header("7. Statistical Summary")

st.dataframe(df.describe(), use_container_width=True)

# Download report
st.header("8. Download Analysis Report")

report = pd.DataFrame({
    "Metric": [
        "Total Transactions",
        "Legitimate Transactions",
        "Fraudulent Transactions",
        "Fraud Percentage",
        "Duplicate Records",
        "Missing Values"
    ],
    "Value": [
        total,
        legitimate,
        fraud,
        round(fraud_percentage, 4),
        int(df.duplicated().sum()),
        int(df.isnull().sum().sum())
    ]
})

csv_data = report.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Analysis Report",
    data=csv_data,
    file_name="fraud_analysis_report.csv",
    mime="text/csv"
)

st.success("Visualization Dashboard Loaded Successfully!")
