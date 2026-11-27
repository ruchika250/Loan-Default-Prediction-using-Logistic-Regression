import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="🏦",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "loan_default_model.pkl"

# These mappings use alphabetical LabelEncoder-style ordering.
# The supplied pickle stores the LogisticRegression estimator, but not
# the original categorical encoders.
CATEGORY_MAPS = {
    "Education": {
        "Bachelor's": 0, "High School": 1, "Master's": 2, "PhD": 3
    },
    "EmploymentType": {
        "Full-time": 0, "Part-time": 1, "Self-employed": 2, "Unemployed": 3
    },
    "MaritalStatus": {
        "Divorced": 0, "Married": 1, "Single": 2
    },
    "HasMortgage": {"No": 0, "Yes": 1},
    "HasDependents": {"No": 0, "Yes": 1},
    "LoanPurpose": {
        "Auto": 0, "Business": 1, "Education": 2, "Home": 3, "Other": 4
    },
    "HasCoSigner": {"No": 0, "Yes": 1},
}

FEATURE_ORDER = [
    "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
    "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio",
    "Education", "EmploymentType", "MaritalStatus", "HasMortgage",
    "HasDependents", "LoanPurpose", "HasCoSigner"
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🏦 Loan Default Prediction")
st.caption("Logistic Regression • Predict the likelihood of loan default")
st.markdown(
    "Enter the applicant's details below and click **Predict Loan Default** "
    "to get the model's prediction."
)

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.info("Keep loan_default_model.pkl in the same folder as app.py.")
    st.stop()

with st.form("loan_prediction_form"):
    st.subheader("1. Applicant & financial details")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=35, step=1)
        income = st.number_input("Annual income", min_value=0, max_value=10_000_000, value=60000, step=1000)
        credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650, step=1)

    with c2:
        loan_amount = st.number_input("Loan amount", min_value=0, max_value=10_000_000, value=100000, step=1000)
        months_employed = st.number_input("Months employed", min_value=0, max_value=1000, value=48, step=1)
        num_credit_lines = st.number_input("Number of credit lines", min_value=0, max_value=50, value=3, step=1)

    with c3:
        interest_rate = st.number_input("Interest rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
        loan_term = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60], index=2)
        dti_ratio = st.number_input("Debt-to-income ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01, format="%.2f")

    st.divider()
    st.subheader("2. Applicant profile")
    p1, p2, p3 = st.columns(3)

    with p1:
        education = st.selectbox("Education", list(CATEGORY_MAPS["Education"].keys()))
        employment = st.selectbox("Employment type", list(CATEGORY_MAPS["EmploymentType"].keys()))
        marital = st.selectbox("Marital status", list(CATEGORY_MAPS["MaritalStatus"].keys()))

    with p2:
        mortgage = st.selectbox("Has mortgage?", ["No", "Yes"])
        dependents = st.selectbox("Has dependents?", ["No", "Yes"])

    with p3:
        purpose = st.selectbox("Loan purpose", list(CATEGORY_MAPS["LoanPurpose"].keys()))
        cosigner = st.selectbox("Has co-signer?", ["No", "Yes"])

    submitted = st.form_submit_button("🔍 Predict Loan Default", use_container_width=True)

if submitted:
    input_data = {
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": CATEGORY_MAPS["Education"][education],
        "EmploymentType": CATEGORY_MAPS["EmploymentType"][employment],
        "MaritalStatus": CATEGORY_MAPS["MaritalStatus"][marital],
        "HasMortgage": CATEGORY_MAPS["HasMortgage"][mortgage],
        "HasDependents": CATEGORY_MAPS["HasDependents"][dependents],
        "LoanPurpose": CATEGORY_MAPS["LoanPurpose"][purpose],
        "HasCoSigner": CATEGORY_MAPS["HasCoSigner"][cosigner],
    }

    input_df = pd.DataFrame([input_data], columns=FEATURE_ORDER)

    try:
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        default_probability = float(probabilities[classes.index(1)]) if 1 in classes else 0.0
        non_default_probability = float(probabilities[classes.index(0)]) if 0 in classes else 0.0

        st.divider()
        st.subheader("3. Prediction result")
        result_col, probability_col = st.columns([1, 2])

        with result_col:
            if prediction == 1:
                st.error("⚠️ Predicted: Likely to Default")
            else:
                st.success("✅ Predicted: Not Likely to Default")

        with probability_col:
            st.write("**Model probability estimates**")
            st.write(f"Default: **{default_probability:.1%}**")
            st.progress(default_probability)
            st.write(f"Not default: **{non_default_probability:.1%}**")
            st.progress(non_default_probability)

        st.caption(
            "This is a machine-learning estimate, not a lending decision. "
            "Review the model's validation performance and applicable lending "
            "requirements before using it in a real-world decision."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.warning(
            "Check that the model was trained with the same feature order and "
            "categorical encoding used in this app."
        )

with st.expander("About this model and an important encoding note"):
    st.write(
        "This app uses the uploaded LogisticRegression pickle and the 16 input "
        "features found in your dataset. LoanID is not used as a prediction feature."
    )
    st.warning(
        "The pickle contains the LogisticRegression model but does not contain "
        "the categorical encoders. This app assumes the categorical columns were "
        "encoded using alphabetical LabelEncoder-style mappings. Confirm these "
        "mappings against your training notebook before relying on predictions."
    )
