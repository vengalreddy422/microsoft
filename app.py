from pathlib import Path
import warnings

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Titanic Survival Predictor")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"


@st.cache_resource
def load_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, list(features)


st.title("Titanic Survival Predictor")
st.write("Enter passenger details to estimate the probability of survival.")

try:
    model, feature_names = load_model()
except Exception as exc:
    st.error(f"Could not load the Titanic model: {exc}")
    st.stop()

left, right = st.columns(2)

with left:
    pclass = st.selectbox("Passenger class", options=[1, 2, 3], index=2)
    sex = st.selectbox("Sex", options=["Female", "Male"])
    age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0, step=1.0)

with right:
    sibsp = st.number_input(
        "Siblings / spouses aboard",
        min_value=0,
        max_value=10,
        value=0,
        step=1,
    )
    parch = st.number_input(
        "Parents / children aboard",
        min_value=0,
        max_value=10,
        value=0,
        step=1,
    )
    fare = st.number_input("Fare", min_value=0.0, value=32.0, step=1.0)
    embark_town = st.selectbox(
        "Embarkation town",
        options=["Cherbourg", "Queenstown", "Southampton"],
        index=2,
    )

if st.button("Predict survival", type="primary"):
    input_data = {
        "pclass": pclass,
        "sex": 0 if sex == "Female" else 1,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embark_town_Queenstown": int(embark_town == "Queenstown"),
        "embark_town_Southampton": int(embark_town == "Southampton"),
    }

    missing = [name for name in feature_names if name not in input_data]
    if missing:
        st.error(f"The model requires unsupported features: {', '.join(missing)}")
    else:
        passenger = pd.DataFrame([[input_data[name] for name in feature_names]], columns=feature_names)
        probability = float(model.predict_proba(passenger)[0][1])
        prediction = int(model.predict(passenger)[0])

        if prediction == 1:
            st.success(f"The passenger is predicted to survive ({probability:.1%} probability).")
        else:
            st.error(f"The passenger is predicted not to survive ({probability:.1%} probability).")

        st.progress(probability)
        st.caption("Prediction: 1 = survived, 0 = did not survive")
