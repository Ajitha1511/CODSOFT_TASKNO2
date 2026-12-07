
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")
data = data.drop_duplicates()

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

results = []

for name, path in models.items():

    model = joblib.load(path)
    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, prediction),
        "Precision": precision_score(
            y_test, prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_test, prediction, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, prediction, zero_division=0
        ),
        "PR-AUC": average_precision_score(
            y_test, probability
        )
    })

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

results_df.to_csv("results/model_comparison.csv", index=False)

# Visualize comparison
results_df.set_index("Model")[
    ["Precision", "Recall", "F1 Score", "PR-AUC"]
].plot(kind="bar", figsize=(11, 6))

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("results/model_comparison.png")
plt.show()
