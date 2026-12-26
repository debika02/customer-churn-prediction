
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
