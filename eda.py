# PROJECT: CUSTOMER CHURN PREDICTION
# MODULE: EXPLORATORY DATA ANALYSIS (EDA)
#
# DESCRIPTION:
# This script explores the Telco Customer Churn dataset
# using statistical analysis and data visualizations.
#
# OBJECTIVES:
# 1. Understand the dataset.
# 2. Identify customer churn patterns.
# 3. Analyze numerical and categorical features.
# 4. Discover relationships between customer attributes
#    and churn.
# 5. Generate visualizations for further ML development.

# 1. IMPORT REQUIRED LIBRARIES


# Pandas: Loading and manipulating tabular data.
import pandas as pd

# NumPy: Numerical calculations.
import numpy as np

# Matplotlib: Creating graphs and charts.
import matplotlib.pyplot as plt

# Seaborn: Creating statistical visualizations.
import seaborn as sns

# Path: Managing file and folder locations.
from pathlib import Path

# 2. PROJECT CONFIGURATION

# Specify the location of the dataset.
DATA_PATH = Path("data/Telco-Customer-Churn.csv")

# Create a folder to store all EDA graphs.
OUTPUT_DIR = Path("reports/figures")

# Create the output folder automatically if it doesn't exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set a consistent visual style for all graphs.
sns.set_theme(style="whitegrid")

# Set the default figure size.
plt.rcParams["figure.figsize"] = (9, 5)

# 3. LOAD THE DATASET

# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(DATA_PATH)

# Display the first five records.
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# Display the dataset dimensions.
# Shape returns (number of rows, number of columns).
print("\n========== DATASET DIMENSIONS ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Display the data types and non-null values.
print("\n========== DATASET INFORMATION ==========")
df.info()

# Display statistical information.
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all").T)

# 4. DATA CLEANING FOR EXPLORATION

# CustomerID is an identifier, not a useful predictive feature.
# Remove it from the analytical dataset.
df.drop(columns=["customerID"], inplace=True)

# TotalCharges is stored as text in the original dataset.
# Convert it into a numerical column.

# Invalid or blank entries become NaN (missing values).
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Convert churn into numerical values for easier analysis.
#
# Yes = 1 (Customer left)
# No  = 0 (Customer stayed)
df["ChurnValue"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Display the number of missing values in each column.
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. ANALYZE CHURN DISTRIBUTION

# Count the number of customers in each churn category.
churn_counts = df["Churn"].value_counts()

# Calculate the percentage of customers in each category.
churn_percentages = df["Churn"].value_counts(normalize=True) * 100

print("\n========== CHURN DISTRIBUTION ==========")
print(churn_counts)

print("\n========== CHURN PERCENTAGES ==========")
print(churn_percentages.round(2))

# Create a count plot to visualize churn distribution.
plt.figure()

sns.countplot(
    data=df,
    x="Churn",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

plt.tight_layout()

# Save the graph.
plt.savefig(OUTPUT_DIR / "churn_distribution.png")
plt.show()

# 6. ANALYZE CHURN BASED ON CONTRACT TYPE

# Contract describes the type of subscription:
# Month-to-month, One year or Two year.
#
# We want to understand whether contract type is associated
# with different churn patterns.

plt.figure()

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn",
    palette="Set1"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "churn_by_contract.png")
plt.show()


# Calculate churn percentage within each contract group.
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\n========== CHURN RATE BY CONTRACT ==========")
print(contract_churn.round(2))

# 7. ANALYZE CUSTOMER TENURE

# Tenure represents how many months a customer has
# stayed with the telecom company.
# We compare tenure distributions for customers who left
# and customers who stayed.

plt.figure()

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "tenure_distribution.png")
plt.show()


# Boxplot provides a comparison of median, spread and
# potential outliers in customer tenure.
plt.figure()

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Tenure Comparison: Churn vs No Churn")
plt.xlabel("Churn Status")
plt.ylabel("Tenure (Months)")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "tenure_boxplot.png")
plt.show()

# 8. ANALYZE MONTHLY CHARGES

# MonthlyCharges represents the amount charged
# to a customer every month.
#
# We examine whether monthly charges differ between
# customers who churn and customers who stay.

plt.figure()

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    palette="Set3",
    legend=False
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "monthly_charges.png")
plt.show()

# 9. ANALYZE CATEGORICAL FEATURES


# We select a few important categorical features.
# These features describe the services and payment
# arrangements associated with each customer.

categorical_columns = [
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling"
]

# Generate a separate churn comparison graph for each feature.

for column in categorical_columns:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x=column,
        hue="Churn",
        palette="Set2"
    )

    plt.title(f"Customer Churn by {column}")
    plt.xlabel(column)
    plt.ylabel("Number of Customers")

    # Rotate labels where necessary for readability.
    plt.xticks(rotation=20)

    plt.tight_layout()

    # Save each graph using its column name.
    plt.savefig(OUTPUT_DIR / f"churn_by_{column}.png")

    plt.show()


# 10. CORRELATION ANALYSIS

# Correlation measures the strength and direction
# of a linear relationship between numerical variables.
#
# A value close to +1 indicates positive correlation.
# A value close to -1 indicates negative correlation.
# A value close to 0 indicates weak linear correlation.
#
# Note: Correlation does not prove causation.

# Select numerical columns only.
numeric_df = df.select_dtypes(include=["number"])

# Calculate the correlation matrix.
correlation_matrix = numeric_df.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(2))

# Create a heatmap to visualize correlations.
plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
plt.show()

# 11. SUMMARY OF CHURN RATE

# Calculate overall churn rate.
overall_churn_rate = df["ChurnValue"].mean() * 100

print("\n========== FINAL EDA SUMMARY ==========")

print(f"Total Customers: {len(df)}")

print(
    "Customers Who Churned:",
    (df["Churn"] == "Yes").sum()
)

print(
    "Customers Who Stayed:",
    (df["Churn"] == "No").sum()
)

print(
    f"Overall Churn Rate: {overall_churn_rate:.2f}%"
)

print("\nEDA COMPLETED SUCCESSFULLY!")

print("All visualizations saved inside:", OUTPUT_DIR)
