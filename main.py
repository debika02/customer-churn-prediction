# PROJECT: CUSTOMER CHURN PREDICTION
# AUTHOR: Debika
# DESCRIPTION:
# This project predicts whether a telecom customer is likely
# to leave the company's services using Machine Learning.
#
# ALGORITHM: Logistic Regression
# TYPE: Supervised Learning - Binary Classification

# 1. IMPORTING REQUIRED LIBRARIES

# Pandas is used for loading, manipulating and analyzing data.
import pandas as pd

# NumPy provides numerical operations.
import numpy as np

# Matplotlib is used for creating visualizations.
import matplotlib.pyplot as plt

# Seaborn helps create statistical visualizations.
import seaborn as sns

# Joblib is used to save our trained machine learning model.
import joblib

# Path helps us manage file and folder paths.
from pathlib import Path


# Import functions and classes from Scikit-learn.

# Splits the dataset into training and testing subsets.
from sklearn.model_selection import train_test_split

# ColumnTransformer applies different preprocessing
# techniques to different groups of columns.
from sklearn.compose import ColumnTransformer

# OneHotEncoder converts categorical values into numbers.
# StandardScaler standardizes numerical features.
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# SimpleImputer handles missing values.
from sklearn.impute import SimpleImputer

# Pipeline combines multiple processing steps.
from sklearn.pipeline import Pipeline

# Logistic Regression is our classification algorithm.
from sklearn.linear_model import LogisticRegression

# Evaluation metrics used to measure model performance.
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ------------------------------------------------------------
# 2. PROJECT CONFIGURATION
# ------------------------------------------------------------

# Define the location of our dataset.
DATA_PATH = Path("data/Telco-Customer-Churn.csv")

# Define the folder where the trained model will be stored.
MODEL_DIR = Path("models")

# Create the models folder if it does not already exist.
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 3. LOAD THE DATASET
# ------------------------------------------------------------

# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(DATA_PATH)

# Display the first five rows to understand the dataset.
print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# Display the number of rows and columns.
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# Display the names of all columns.
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# Display data types and non-null counts.
print("\n========== DATASET INFORMATION ==========")
df.info()

# Display statistical information about numerical columns.
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Count missing values in every column.
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# ------------------------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------------------------

# customerID is only an identification number.
# It does not provide useful information for predicting churn.
# Therefore, we remove it from the dataset.
df.drop(columns=["customerID"], inplace=True)

# TotalCharges should be numerical, but some records contain
# blank strings. We convert them into numeric values.
# errors="coerce" converts invalid values into NaN.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Convert the target variable into numerical values.
# Yes = 1 means customer churned.
# No = 0 means customer did not churn.
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Display missing values after cleaning.
print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())


# ------------------------------------------------------------
# 5. SEPARATE FEATURES AND TARGET VARIABLE
# ------------------------------------------------------------

# Features are the input variables used by the model.
# Examples: tenure, MonthlyCharges, Contract, InternetService.
X = df.drop(columns=["Churn"])

# Target is the output that we want to predict.
# 1 = Churn, 0 = No Churn.
y = df["Churn"]

print("\nNumber of input features:", X.shape[1])
print("Number of target records:", y.shape[0])


# ------------------------------------------------------------
# 6. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

# Numerical columns contain values such as:
# tenure, MonthlyCharges and TotalCharges.
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Categorical columns contain text-based values such as:
# Contract, PaymentMethod and InternetService.
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


# ------------------------------------------------------------
# 7. DATA PREPROCESSING
# ------------------------------------------------------------

# Numerical preprocessing:
# Step 1: Replace missing numerical values with the median.
# Step 2: Standardize numerical features using StandardScaler.
#
# Standardization transforms values to approximately:
# Mean = 0
# Standard Deviation = 1

numeric_pipeline = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])


# Categorical preprocessing:
# Step 1: Replace missing categorical values with the
# most frequently occurring category.
# Step 2: Convert text categories into numerical columns
# using One-Hot Encoding.
#
# Example:
# Contract = Monthly, Yearly
# becomes two binary columns.

categorical_pipeline = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])


# ColumnTransformer applies the correct pipeline
# to the corresponding columns.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ------------------------------------------------------------
# 8. CREATE THE MACHINE LEARNING PIPELINE
# ------------------------------------------------------------

# The complete pipeline has two major stages:
#
# 1. Preprocessing:
#    Cleans, scales and encodes the input data.
#
# 2. Classification:
#    Uses Logistic Regression to predict customer churn.
#
# class_weight="balanced" gives more importance to the
# minority class, which is useful when churn classes
# are imbalanced.

model = Pipeline(steps=[
    (
        "preprocessing",
        preprocessor
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])


# ------------------------------------------------------------
# 9. SPLIT DATA INTO TRAINING AND TESTING SETS
# ------------------------------------------------------------

# Training data is used to teach the model.
# Testing data is used to evaluate its performance
# on previously unseen records.
#
# test_size=0.2 means:
# 80% of the records are used for training.
# 20% of the records are used for testing.
#
# random_state=42 ensures reproducible splitting.
#
# stratify=y maintains approximately the same
# churn-class proportions in both subsets.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ------------------------------------------------------------
# 10. TRAIN THE MACHINE LEARNING MODEL
# ------------------------------------------------------------

# fit() trains the entire pipeline.
# First, preprocessing transformations are learned
# from training data. Then Logistic Regression is trained.
#
# The test dataset is not used during model training.

model.fit(X_train, y_train)

print("\nModel training completed successfully!")


# ------------------------------------------------------------
# 11. MAKE PREDICTIONS
# ------------------------------------------------------------

# predict() returns the predicted class:
# 0 = No Churn
# 1 = Churn

y_pred = model.predict(X_test)

# predict_proba() returns the probability of each class.
# [:, 1] selects the probability of the churn class.
y_prob = model.predict_proba(X_test)[:, 1]


# ------------------------------------------------------------
# 12. EVALUATE MODEL PERFORMANCE
# ------------------------------------------------------------

# Accuracy measures the overall proportion of
# correctly classified customer records.
accuracy = accuracy_score(y_test, y_pred)

# Precision measures how many predicted churners
# actually churned.
precision = precision_score(y_test, y_pred, zero_division=0)

# Recall measures how many actual churners
# were correctly identified.
recall = recall_score(y_test, y_pred, zero_division=0)

# F1-score is the harmonic mean of precision and recall.
f1 = f1_score(y_test, y_pred, zero_division=0)

# ROC-AUC measures how well the model distinguishes
# churners from non-churners across probability thresholds.
roc_auc = roc_auc_score(y_test, y_prob)


# Display all evaluation metrics.
print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")


# Display detailed classification performance.
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)


# ------------------------------------------------------------
# 13. CONFUSION MATRIX VISUALIZATION
# ------------------------------------------------------------

# A confusion matrix shows:
#
# True Negative (TN): Correctly predicted No Churn.
# False Positive (FP): Predicted Churn, actually No Churn.
# False Negative (FN): Predicted No Churn, actually Churn.
# True Positive (TP): Correctly predicted Churn.

cm = confusion_matrix(y_test, y_pred)

# Create a heatmap to visualize the confusion matrix.
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Customer Churn Prediction - Confusion Matrix")

plt.tight_layout()

# Save the visualization in the project folder.
plt.savefig("confusion_matrix.png")

# Display the visualization.
plt.show()


# ------------------------------------------------------------
# 14. SAVE THE TRAINED MODEL
# ------------------------------------------------------------

# Save the complete pipeline, including preprocessing
# and Logistic Regression, using Joblib.
#
# This allows us to load the model later without
# training it again.

model_path = MODEL_DIR / "churn_model.pkl"

joblib.dump(model, model_path)

print("\nTrained model saved at:", model_path)


# ------------------------------------------------------------
# 15. PROJECT COMPLETION
# ------------------------------------------------------------

print("\n==========================================")
print("CUSTOMER CHURN PREDICTION COMPLETED!")
print("==========================================")
