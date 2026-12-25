
# ============================================================
# CUSTOMER CHURN PREDICTION
# MODEL EVALUATION
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

# ------------------------------------------------------------
# 1. CREATE OUTPUT FOLDER
# ------------------------------------------------------------

Path("reports/figures").mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Remove customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert target into binary format
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Separate input features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# ------------------------------------------------------------
# 3. CREATE THE SAME TEST SPLIT USED DURING TRAINING
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------------------------
# 4. LOAD BEST TRAINED MODEL
# ------------------------------------------------------------

model = joblib.load("models/best_churn_model.pkl")

# ------------------------------------------------------------
# 5. MAKE PREDICTIONS
# ------------------------------------------------------------

predictions = model.predict(X_test)

# Probability of class 1 (customer churn)
probabilities = model.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------
# 6. CALCULATE PERFORMANCE METRICS
# ------------------------------------------------------------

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

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# ------------------------------------------------------------
# 7. GENERATE CLASSIFICATION REPORT
# ------------------------------------------------------------

report = classification_report(
    y_test,
    predictions,
    target_names=["No Churn", "Churn"],
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

# Save classification report
with open("reports/classification_report.txt", "w") as file:
    file.write(report)

# ------------------------------------------------------------
# 8. CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    "reports/figures/confusion_matrix.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 9. ROC CURVE
# ------------------------------------------------------------

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/figures/roc_curve.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 10. SAVE METRICS
# ------------------------------------------------------------

metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc
}])

metrics.to_csv(
    "reports/evaluation_metrics.csv",
    index=False
)

print("\nEvaluation completed successfully!")
print("Results saved inside the reports folder.")
