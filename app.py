
# ============================================================
# CUSTOMER CHURN PREDICTION WEB APPLICATION
# Built using Streamlit and Scikit-learn
# ============================================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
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
