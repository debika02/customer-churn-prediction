# ============================================================
# CUSTOMER CHURN PREDICTION
# MODEL TRAINING AND COMPARISON
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ------------------------------------------------------------
# 1. CREATE REQUIRED FOLDERS
# ------------------------------------------------------------

Path("models").mkdir(exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Remove customer ID because it is not useful for prediction
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert target column into binary values
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# ------------------------------------------------------------
# 3. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ------------------------------------------------------------

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# ------------------------------------------------------------
# 4. PREPROCESSING PIPELINES
# ------------------------------------------------------------

# Numerical data:
# Fill missing values and scale the features
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical data:
# Fill missing values and convert categories into numbers
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Apply preprocessing to the appropriate columns
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ------------------------------------------------------------
# 5. TRAIN-TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------------------------
# 6. DEFINE MODELS
# ------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "SVM": SVC(
        class_weight="balanced",
        probability=True,
        random_state=42
    )
}

# Store model performance
results = []

best_f1 = -1
best_model = None
best_model_name = ""

# ------------------------------------------------------------
# 7. TRAIN AND EVALUATE EACH MODEL
# ------------------------------------------------------------

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Combine preprocessing and model into one pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Make predictions
    predictions = pipeline.predict(X_test)

    # Get probability predictions for ROC-AUC
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    # Save results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    # Select the best model based on F1 score
    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = model_name

# ------------------------------------------------------------
# 8. DISPLAY MODEL COMPARISON
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save comparison table
results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# ------------------------------------------------------------
# 9. SAVE BEST MODEL
# ------------------------------------------------------------

joblib.dump(
    best_model,
    "models/best_churn_model.pkl"
)

print("\nBest Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))

# ------------------------------------------------------------
# 10. CREATE MODEL COMPARISON GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

results_melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score"
)

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("ML Model Performance Comparison")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    "reports/figures/model_comparison.png",
    dpi=300
)

plt.show()

print("\nModel training and comparison completed!")