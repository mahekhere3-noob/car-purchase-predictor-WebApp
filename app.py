"""
Car Purchase Predictor — Streamlit Web App
------------------------------------------------
A dashboard UI for the Decision Tree car purchase model.

BEFORE YOU RUN THIS:
  1. Install dependencies:
       pip install streamlit pandas scikit-learn
  2. Make sure "car_data.csv" is in this same folder.
  3. Run with:
       streamlit run app.py
"""

import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Car Purchase Predictor", page_icon="🚗", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #101820; }
    section[data-testid="stSidebar"] { background-color: #17232E; }
    div[data-testid="stMetric"] {
        background-color: #17232E;
        border: 1px solid #2A3B49;
        border-radius: 10px;
        padding: 16px;
    }
    div.stButton > button {
        background-color: #F2A93B;
        color: #101820;
        font-weight: 600;
        border: none;
    }
    div.stButton > button:hover {
        background-color: #F5BD64;
        color: #101820;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    data = pd.read_csv("car_data.csv")

    le_gender = LabelEncoder()
    le_marital = LabelEncoder()
    le_license = LabelEncoder()
    le_house = LabelEncoder()
    le_target = LabelEncoder()

    data["Gender_enc"] = le_gender.fit_transform(data["Gender"])
    data["Marital_Status_enc"] = le_marital.fit_transform(data["Marital_Status"])
    data["Has_Driving_License_enc"] = le_license.fit_transform(data["Has_Driving_License"])
    data["Owns_House_enc"] = le_house.fit_transform(data["Owns_House"])
    data["Buy_Car_enc"] = le_target.fit_transform(data["Buy_Car"])

    X = data[["Age", "Gender_enc", "Annual_Income", "Marital_Status_enc",
              "Has_Driving_License_enc", "Owns_House_enc"]]
    y = data["Buy_Car_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    model = DecisionTreeClassifier(criterion="gini", random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    yes_encoded = le_target.transform(["Yes"])[0]

    return model, acc, len(data), yes_encoded


model, acc, n_rows, yes_encoded = load_model()

with st.sidebar:
    st.markdown("## 🚗 Model Control")
    st.markdown("### Model Info")
    st.markdown("🔹 **Algorithm:** Decision Tree")
    st.markdown(f"🔹 **Dataset:** Car Buyers ({n_rows} rows)")
    st.markdown(f"🔹 **Test Accuracy:** {acc*100:.1f}%")
    st.markdown("---")
    st.markdown("### Settings")
    show_confidence = st.checkbox("Show model confidence", value=True)

st.title("Car Purchase Predictor")
st.caption("Enter a customer's profile below to check car purchase likelihood.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Customer Profile")
    age = st.slider("Age", 18, 70, 33)
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    income = st.number_input("Annual Income (₹)", min_value=50000, max_value=3000000, value=700000, step=10000)

with col2:
    st.markdown("### Household & Status")
    marital_status = st.radio("Marital Status", ["Married", "Single"], horizontal=True)
    driving_license = st.radio("Has Driving License?", ["Yes", "No"], horizontal=True)
    owns_house = st.radio("Owns House?", ["Yes", "No"], horizontal=True)

st.markdown("---")

if st.button("🚗 Predict Purchase", type="primary"):
    gender_enc = 1 if gender == "Male" else 0
    marital_enc = 0 if marital_status == "Married" else 1
    license_enc = 1 if driving_license == "Yes" else 0
    house_enc = 1 if owns_house == "Yes" else 0

    new_data = [[age, gender_enc, income, marital_enc, license_enc, house_enc]]
    prediction = model.predict(new_data)[0]
    will_buy = (prediction == yes_encoded)

    if will_buy:
        st.success("✅ Likely to BUY a Car")
    else:
        st.error("❌ NOT Likely to Buy a Car")

    if show_confidence:
        proba = model.predict_proba(new_data)[0]
        confidence = proba[prediction] * 100
        st.metric("Model Confidence", f"{confidence:.1f}%")
        st.caption(f"Test accuracy on unseen data: {acc*100:.1f}%")
