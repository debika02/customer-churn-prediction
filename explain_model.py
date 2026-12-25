
# ============================================================
# CUSTOMER CHURN PREDICTION
# FEATURE IMPORTANCE AND EXPLAINABLE AI
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

from pathlib import Path

# ------------------------------------------------------------
# 1. CREATE OUTPUT FOLDER
# ------------------------------------------------------------

Path("reports/figures").mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("data/Telco-Customer-Churn.csv")

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Separate input features
X = df.drop("Churn", axis=1)

# ------------------------------------------------------------
# 3. LOAD TRAINED MODEL
# ------------------------------------------------------------

model = joblib.load("models/best_churn_model.pkl")

# ------------------------------------------------------------
# 4. EXTRACT PREPROCESSOR AND CLASSIFIER
# ------------------------------------------------------------

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform original dataset into numerical features
X_transformed = preprocessor.transform(X)

# Convert sparse matrix into dense format if necessary
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# ------------------------------------------------------------
# 5. FEATURE IMPORTANCE
# ------------------------------------------------------------

# Tree-based models provide feature_importances_
if hasattr(classifier, "feature_importances_"):

    importance_values = classifier.feature_importances_

# Linear models provide coefficients
elif hasattr(classifier, "coef_"):

    importance_values = np.abs(
        classifier.coef_[0]
    )

else:
    importance_values = None

if importance_values is not None:

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Save feature importance table
    importance_df.to_csv(
        "reports/feature_importance.csv",
        index=False
    )

    # Plot top 15 features
    top_features = importance_df.head(15)

    plt.figure(figsize=(10, 7))

    plt.barh(
        top_features["Feature"][::-1],
        top_features["Importance"][::-1]
    )

    plt.title("Top 15 Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        "reports/figures/feature_importance.png",
        dpi=300
    )

    plt.close()

    print("Feature importance generated successfully.")

else:
    print(
        "The selected model does not provide built-in "
        "feature importance or coefficients."
    )


# ------------------------------------------------------------
# 6. SHAP EXPLAINABILITY
# ------------------------------------------------------------

print("\nStarting SHAP explainability...")

# Use the already-preprocessed dataset.
# This avoids passing mixed numerical and categorical
# columns directly into the SHAP explainer.

# Select a small background dataset
background_size = min(50, len(X_transformed))

background_data = X_transformed[:background_size]

# Select a small sample for explanation
sample_size = min(50, len(X_transformed))

sample_data = X_transformed[:sample_size]

# Create SHAP explainer using the trained classifier.
# The classifier receives preprocessed numerical features.
explainer = shap.Explainer(
    classifier.predict_proba,
    background_data,
    feature_names=feature_names
)

# Calculate SHAP values.
# Permutation-based explanations require enough evaluations
# to cover the input features.
shap_values = explainer(
    sample_data,
    max_evals=2 * len(feature_names) + 1
)

# Extract SHAP values for the churn class (class 1).
values = shap_values.values

if values.ndim == 3:
    churn_values = values[:, :, 1]
else:
    churn_values = values

# Generate SHAP summary plot
shap.summary_plot(
    churn_values,
    sample_data,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()

plt.savefig(
    "reports/figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary plot generated successfully!")
print("Explainability analysis completed!")
