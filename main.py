import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display dataset
print("First five records:")
print(data.head())

# Dataset information
print("\nDataset Information:")
print(data.info())

# Dataset shape
print("\nDataset Shape:")
print(data.shape)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum().sum())

# Check fraud transactions
print("\nTransaction Distribution:")
print(data["Class"].value_counts())

# Visualize transactions
sns.countplot(x="Class", data=data)
plt.title("Credit Card Fraud Detection")
plt.xlabel("Transaction Class")
plt.ylabel("Count")
plt.show()