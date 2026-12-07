
# Credit Card Fraud Detection Using Machine Learning

## 1. Introduction

Credit Card Fraud Detection is a machine learning-based project designed to identify fraudulent credit card transactions.

With the increasing use of online payments and digital banking, credit card fraud has become a major financial concern. This project uses machine learning classification algorithms to analyze transaction data and distinguish between legitimate and fraudulent transactions.

The system provides data visualization, model training, performance evaluation, individual transaction prediction, and batch prediction through an interactive Streamlit web application.

## 2. Project Objectives

- To analyze credit card transaction data.
- To identify fraudulent and legitimate transactions.
- To perform Exploratory Data Analysis (EDA).
- To train machine learning classification models.
- To compare the performance of different algorithms.
- To predict fraudulent transactions.
- To provide an interactive dashboard for users.
- To support batch prediction using CSV files.

## 3. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning algorithms |
| Imbalanced-learn | Imbalanced dataset utilities |
| Joblib | Saving and loading trained models |
| Streamlit | Web application development |
| VS Code | Development environment |

## 4. Dataset Description

Dataset: Credit Card Fraud Detection Dataset.

Source: Kaggle.

Dataset link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Dataset information:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Total features: 30
- Target column: Class

### Target Variable

- 0 – Legitimate transaction
- 1 – Fraudulent transaction

### Dataset Features

The dataset contains:
- Time: Time elapsed between transactions.
- V1 to V28: Anonymized numerical transaction features.
- Amount: Transaction amount.
- Class: Transaction classification label.

## 5. Machine Learning Algorithms

This project uses three classification algorithms.

### 5.1 Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for binary classification. It estimates the probability that a transaction belongs to the fraudulent class.

### 5.2 Decision Tree

Decision Tree is a supervised learning algorithm that makes predictions using a tree-like structure of decision rules.

### 5.3 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting.

## 6. Project Modules

### Module 1: Data Preprocessing
- Load the credit card transaction dataset.
- Check missing values.
- Remove duplicate records.
- Separate input features and target variable.
- Split data into training and testing sets.

### Module 2: Model Training
- Train Logistic Regression.
- Train Decision Tree.
- Train Random Forest.
- Save trained models using Joblib.

### Module 3: Data Visualization
- Display dataset information.
- Analyze fraud and legitimate transactions.
- Visualize transaction amounts.
- Analyze transaction time.
- Display feature correlation heatmaps.

### Module 4: Model Evaluation
- Calculate accuracy.
- Calculate precision.
- Calculate recall.
- Calculate F1-score.
- Calculate ROC-AUC and PR-AUC.
- Display confusion matrices and performance curves.

### Module 5: Individual Fraud Prediction
- Select a trained machine learning model.
- Provide transaction features.
- Predict whether the transaction is fraudulent or legitimate.
- Display prediction results.

### Module 6: Batch Fraud Prediction
- Upload transaction data in CSV format.
- Validate input columns.
- Predict multiple transactions.
- Display fraud prediction results.
- Download prediction results.

## 7. Project Folder Structure

```text
Credit_Card_Fraud_Detection/
│
├── dataset/
│   └── creditcard.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   └── random_forest.pkl
│
├── results/
│   ├── model_comparison.csv
│   └── model_comparison.png
│
├── train_model.py
├── evaluate_models.py
├── model_evaluation.py
├── visualization.py
├── app.py
├── batch_prediction.py
│
├── requirements.txt
└── README.md
```

## 8. Installation and Setup

### Step 1: Install Python

Install Python 3.10 or later and Visual Studio Code.

### Step 2: Clone or Download the Project

Download the project and open the project folder in VS Code.

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside the `dataset` folder.

## 9. How to Execute the Project

### Train Machine Learning Models

```bash
python train_model.py
```

### Evaluate Models

```bash
python evaluate_models.py
```

### Run Data Visualization Dashboard

```bash
python -m streamlit run visualization.py
```

### Run Model Evaluation Dashboard

```bash
python -m streamlit run model_evaluation.py
```

### Run Individual Prediction Application

```bash
python -m streamlit run app.py
```

### Run Batch Prediction Application

```bash
python -m streamlit run batch_prediction.py
```

## 10. Evaluation Metrics

The project evaluates model performance using:

- Accuracy: Overall proportion of correct predictions.
- Precision: Proportion of predicted fraud cases that are actually fraud.
- Recall: Proportion of actual fraud cases correctly detected.
- F1-score: Harmonic mean of precision and recall.
- ROC-AUC: Measures how well a model separates the two classes.
- PR-AUC: Measures precision-recall performance, particularly useful for imbalanced datasets.

Because fraudulent transactions are very rare, accuracy alone is not sufficient to judge model performance.

## 11. Expected Results

The system is designed to:
- Identify suspicious credit card transactions.
- Classify transactions as legitimate or fraudulent.
- Compare multiple machine learning models.
- Display model performance through charts.
- Support single and multiple transaction predictions.

Actual model performance values should be obtained by running the evaluation scripts.

## 12. Advantages

- Automated fraud detection.
- Uses multiple machine learning algorithms.
- Interactive Streamlit dashboards.
- Supports CSV-based batch predictions.
- Provides model performance analysis.
- Helps understand transaction patterns.

## 13. Limitations

- Model performance depends on the quality of the training dataset.
- The dataset contains anonymized features.
- Fraud patterns can change over time.
- Predictions are not guaranteed to be correct.
- The project is an educational prototype and is not a production banking security system.

## 14. Future Enhancements

- Integrate real-time transaction monitoring.
- Explore advanced anomaly detection techniques.
- Improve model performance using hyperparameter tuning.
- Develop a database integration.
- Deploy the application to a cloud platform.
- Add user authentication and transaction history.

## 15. Conclusion

The Credit Card Fraud Detection project demonstrates the application of machine learning in identifying potentially fraudulent credit card transactions.

By using Logistic Regression, Decision Tree, and Random Forest algorithms, the project compares different classification approaches. Data visualization and evaluation dashboards provide insights into transaction patterns and model performance.

The Streamlit interface makes the project interactive and easy to use. This project provides practical experience in Python programming, data analysis, machine learning, model evaluation, and application development.