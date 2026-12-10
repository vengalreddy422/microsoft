from pathlib import Path
import warnings

import joblib
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_pipeline.pkl"


def train_and_save_model():
    df = sns.load_dataset("titanic")
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embark_town"]
    X = df[features].copy()
    y = df["survived"]

    X["sex"] = X["sex"].str.capitalize()

    numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical_features = ["sex", "embark_town"]

    preprocessor = ColumnTransformer(transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return train_and_save_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


st.title("Titanic Survival Predictor")
st.write("Enter passenger details to estimate the probability of survival.")

try:
    model = load_model()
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
    passenger = pd.DataFrame([{
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embark_town": embark_town,
    }])

    probability = float(model.predict_proba(passenger)[0][1])
    prediction = int(model.predict(passenger)[0])

    if prediction == 1:
        st.success(f"The passenger is predicted to survive ({probability:.1%} probability).")
    else:
        st.error(f"The passenger is predicted not to survive ({probability:.1%} probability).")

    st.progress(probability)
    st.caption("Prediction: 1 = survived, 0 = did not survive")
