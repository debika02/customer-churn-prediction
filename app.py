
# ============================================================
# CUSTOMER CHURN PREDICTION WEB APPLICATION
# Built using Streamlit and Scikit-learn
# ============================================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)



# ==============================
# DASHBOARD CUSTOM STYLING
# ==============================

st.markdown("""
<style>

/* Main dashboard background */
.stApp {
    background-color: #F5F7FB;
}

/* Main content text */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp h1,
.stApp h2,
.stApp h3 {
    color: #172554;
}

/* Main headings */
h1 {
    color: #172554 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #1E3A8A !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #172554 !important;
}

/* Input fields */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border-radius: 8px;
}

/* Input text */
input, textarea {
    color: #172554 !important;
    background-color: #FFFFFF !important;
}

/* Buttons */
.stButton > button {
    background-color: #2563EB;
    color: #FFFFFF !important;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #172554;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Divider */
hr {
    border-color: #CBD5E1;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.title("📊 ChurnAI")

    st.caption("Customer Intelligence Platform")

    st.divider()

    st.subheader("Project Information")

    st.write("**Project:** Customer Churn Prediction")

    st.write("**Model:** Machine Learning")

    st.write("**Dataset:** IBM Telco Customer Churn")

    st.divider()

    st.subheader("Available Features")

    st.write("👤 Individual Prediction")

    st.write("📂 Batch Prediction")

    st.write("📈 Churn Risk Analysis")

    st.write("🧠 Model Explainability")

    st.divider()

    st.caption("Developed as an AI/ML portfolio project.")


# ==========================================
# CHURN RISK ANALYSIS
# ==========================================

st.markdown("---")
st.header("📊 Churn Risk Analysis")

# Load original dataset for analysis
@st.cache_data
def load_analysis_data():
    return pd.read_csv("data/Telco-Customer-Churn.csv")

analysis_df = load_analysis_data()

# Convert TotalCharges into numeric format
analysis_df["TotalCharges"] = pd.to_numeric(
    analysis_df["TotalCharges"], errors="coerce"
)

# Overall churn statistics
total_customers = len(analysis_df)
churned_customers = (analysis_df["Churn"] == "Yes").sum()
retained_customers = (analysis_df["Churn"] == "No").sum()
churn_rate = (churned_customers / total_customers) * 100

st.subheader("Overall Customer Statistics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Customers Churned", f"{churned_customers:,}")
col3.metric("Churn Rate", f"{churn_rate:.2f}%")

st.markdown("---")

# Churn distribution
st.subheader("1. Overall Churn Distribution")

fig, ax = plt.subplots()
analysis_df["Churn"].value_counts().reindex(
    ["No", "Yes"], fill_value=0
).plot(kind="bar", ax=ax)

ax.set_xlabel("Customer Churn")
ax.set_ylabel("Number of Customers")
ax.set_title("Customer Churn Distribution")
ax.tick_params(axis="x", rotation=0)

st.pyplot(fig)
plt.close(fig)

# Churn by contract
st.subheader("2. Churn by Contract Type")

contract_data = pd.crosstab(
    analysis_df["Contract"],
    analysis_df["Churn"]
)

fig, ax = plt.subplots()
contract_data.plot(kind="bar", ax=ax)

ax.set_xlabel("Contract Type")
ax.set_ylabel("Number of Customers")
ax.set_title("Churn by Contract Type")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Churn")

st.pyplot(fig)
plt.close(fig)

# Churn by tenure
st.subheader("3. Churn by Customer Tenure")

fig, ax = plt.subplots()

analysis_df.boxplot(
    column="tenure",
    by="Churn",
    ax=ax
)

ax.set_title("Customer Tenure vs Churn")
ax.set_xlabel("Churn")
ax.set_ylabel("Tenure (Months)")
fig.suptitle("")

st.pyplot(fig)
plt.close(fig)

# Churn by payment method
st.subheader("4. Churn by Payment Method")

payment_data = pd.crosstab(
    analysis_df["PaymentMethod"],
    analysis_df["Churn"]
)

fig, ax = plt.subplots()
payment_data.plot(kind="bar", ax=ax)

ax.set_xlabel("Payment Method")
ax.set_ylabel("Number of Customers")
ax.set_title("Churn by Payment Method")
ax.tick_params(axis="x", rotation=30)
ax.legend(title="Churn")

st.pyplot(fig)
plt.close(fig)

# Churn by internet service
st.subheader("5. Churn by Internet Service")

internet_data = pd.crosstab(
    analysis_df["InternetService"],
    analysis_df["Churn"]
)

fig, ax = plt.subplots()
internet_data.plot(kind="bar", ax=ax)

ax.set_xlabel("Internet Service")
ax.set_ylabel("Number of Customers")
ax.set_title("Churn by Internet Service")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Churn")

st.pyplot(fig)
plt.close(fig)

# ------------------------------------------------------------
# DASHBOARD OVERVIEW
# ------------------------------------------------------------

st.subheader("Dashboard Overview")

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric(
        label="Prediction Type",
        value="Individual + Batch"
    )

with metric2:
    st.metric(
        label="ML Application",
        value="Classification"
    )

with metric3:
    st.metric(
        label="Output",
        value="Churn Probability"
    )


# ------------------------------------------------------------
# 2. LOAD TRAINED MODEL
# ------------------------------------------------------------

MODEL_PATH = Path("models/best_churn_model.pkl")

@st.cache_resource
def load_model():
    """Load the trained ML model only once."""
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found! "
        "Please run train_models.py first."
    )
    st.stop()

model = load_model()

# ------------------------------------------------------------
# 3. APPLICATION HEADER
# ------------------------------------------------------------

st.title("📊 Customer Churn Prediction System")

st.markdown(
    """
    ### Predict whether a customer is likely to leave.

    Enter the customer's information below and our
    Machine Learning model will estimate their churn risk.
    """
)

st.divider()

# ------------------------------------------------------------
# 4. CUSTOMER INFORMATION INPUT
# ------------------------------------------------------------

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Has Partner?",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

with col2:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No phone service", "No", "Yes"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col3:
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

# ------------------------------------------------------------
# 5. BILLING INFORMATION
# ------------------------------------------------------------

st.divider()
st.subheader("Billing Information")

bill_col1, bill_col2 = st.columns(2)

with bill_col1:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=1000.0,
        value=70.0
    )

with bill_col2:
    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=100000.0,
        value=840.0
    )

# ------------------------------------------------------------
# 6. PREPARE CUSTOMER DATA
# ------------------------------------------------------------

# Column names and categories must match the training dataset.
customer_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}])

# ------------------------------------------------------------
# 7. MAKE PREDICTION
# ------------------------------------------------------------

st.divider()

if st.button(
    "🔍 Predict Churn",
    type="primary",
    use_container_width=True
):

    # Predict class: 0 = No Churn, 1 = Churn
    prediction = model.predict(customer_data)[0]

    # Obtain probability of churn (class 1)
    probabilities = model.predict_proba(customer_data)[0]

    churn_probability = probabilities[
        list(model.classes_).index(1)
    ] * 100

    st.subheader("Prediction Result")

    # Display prediction
    if prediction == 1:

        st.error("⚠️ This customer is predicted to churn.")

        st.markdown(
            "**Recommendation:** Consider contacting this "
            "customer and reviewing their service experience."
        )

    else:

        st.success("✅ This customer is predicted to stay.")

        st.markdown(
            "**Recommendation:** Continue providing "
            "good service and maintaining engagement."
        )

    # Display churn probability
    st.metric(
        label="Churn Probability",
        value=f"{churn_probability:.2f}%"
    )

    # Visual probability indicator
    st.progress(
        min(max(int(churn_probability), 0), 100)
    )

    # Display risk category
    if churn_probability >= 70:
        st.warning("Risk Level: High")

    elif churn_probability >= 40:
        st.info("Risk Level: Medium")

    else:
        st.success("Risk Level: Low")

    st.caption(
        "Risk categories are illustrative thresholds, "
        "not independently validated business cutoffs."
    )

# ------------------------------------------------------------
# 8. FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)


# ============================================================
# 9. BATCH CUSTOMER CHURN PREDICTION
# ============================================================

st.divider()

st.header("📂 Batch Customer Churn Prediction")

st.write(
    "Upload a CSV file containing multiple customer records "
    "to predict churn for all customers at once."
)

# Allow the user to upload a CSV file
uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"],
    key="batch_customer_file"
)

if uploaded_file is not None:

    try:
        # Read uploaded CSV file
        batch_data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Customer Data")

        # Display uploaded data
        st.dataframe(batch_data.head())

        # Remove columns that are not model input features
        # if they are present in the uploaded file.
        batch_input = batch_data.drop(
            columns=["customerID", "Churn"],
            errors="ignore"
        ).copy()

        # Expected input columns from the training dataset
        expected_columns = list(model.feature_names_in_)

        # Check whether required columns are present
        missing_columns = [
            column for column in expected_columns
            if column not in batch_input.columns
        ]

        if missing_columns:

            st.error(
                "Your CSV is missing these required columns: "
                + ", ".join(missing_columns)
            )

        else:

            # Keep only the columns used during model training
            batch_input = batch_input[expected_columns]

            # Convert TotalCharges to numeric
            batch_input["TotalCharges"] = pd.to_numeric(
                batch_input["TotalCharges"],
                errors="coerce"
            )

            # Make predictions for all customers
            batch_predictions = model.predict(batch_input)

            # Get probability of churn
            batch_probabilities = model.predict_proba(
                batch_input
            )

            # Find the probability column corresponding to class 1
            churn_class_index = list(model.classes_).index(1)

            churn_probability = (
                batch_probabilities[:, churn_class_index] * 100
            )

            # Create results dataframe
            results = batch_data.copy()

            results["Predicted_Churn"] = [
                "Yes" if prediction == 1 else "No"
                for prediction in batch_predictions
            ]

            results["Churn_Probability"] = churn_probability.round(2)

            # Assign risk categories based on probability
            results["Risk_Level"] = [
                "High" if probability >= 70
                else "Medium" if probability >= 40
                else "Low"
                for probability in churn_probability
            ]

            # Display prediction results
            st.subheader("Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            # Display summary metrics
            total_customers = len(results)

            predicted_churn = int(
                (batch_predictions == 1).sum()
            )

            predicted_stay = total_customers - predicted_churn

            high_risk = int(
                (results["Risk_Level"] == "High").sum()
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Customers", total_customers)
            col2.metric("Likely to Churn", predicted_churn)
            col3.metric("Likely to Stay", predicted_stay)
            col4.metric("High Risk", high_risk)

            # Prepare downloadable CSV
            csv_output = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction Results",
                data=csv_output,
                file_name="customer_churn_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.success(
                "Batch prediction completed successfully!"
            )

    except Exception as error:

        st.error(
            f"An error occurred while processing the CSV: {error}"
        )
