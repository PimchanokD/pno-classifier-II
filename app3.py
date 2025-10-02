import json
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from lightgbm import Booster
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack, csr_matrix

BASE = Path(__file__).parent

# -------- Load Assets (Model, TFIDF, LabelEncoder) -------- #
@st.cache_resource
def load_assets():
    # ---- Load LightGBM Booster from JSON ----
    model = Booster(model_file=str(BASE / "lgbm_model_best.json"))

    # ---- Load TF-IDF ----
    with open(BASE / "tfidf_vectorizer_v2.json", "r") as f:
        tfidf_data = json.load(f)

    tfidf = TfidfVectorizer(
        ngram_range=tuple(tfidf_data["ngram_range"]),
        max_features=tfidf_data["max_features"],
        analyzer=tfidf_data["analyzer"],
        vocabulary={str(k): int(v) for k, v in tfidf_data["vocabulary"].items()}
    )
    tfidf.idf_ = np.array(tfidf_data["idf"])

    # ---- Load LabelEncoder ----
    with open(BASE / "label_encoder_v2.json", "r") as f:
        le_data = json.load(f)

    le = LabelEncoder()
    le.classes_ = np.array(le_data["classes"])

    return model, tfidf, le

model, tfidf, le = load_assets()

# -------- Password Guard -------- #
@st.cache_resource
def get_password():
    return st.secrets["general"]["password"]

PASSWORD = get_password()

st.title("🔎 PNO Classifier")

password_input = st.text_input("Enter Password:", type="password")

if password_input != PASSWORD:
    st.warning("⚠️ Please enter the correct password to access the app.")
    st.stop()
# -------- End Password Guard -------- #

# -------- Preprocessing -------- #
def preprocess_pno(pno: str):
    segs = pno.split("-")
    seg_dict = {f"seg{i+1}": seg for i, seg in enumerate(segs)}
    for i, seg in enumerate(segs):
        seg_dict[f"seg{i+1}_len"] = len(seg)
    for i in range(len(segs), 5):
        seg_dict[f"seg{i+1}"] = ""
        seg_dict[f"seg{i+1}_len"] = 0
    return pd.DataFrame([seg_dict])

# -------- Prediction -------- #
def predict_classification(pno: str):
    df = preprocess_pno(pno)

    # TF-IDF
    X_text = tfidf.transform(
        df[['seg1']].astype(str).agg(" ".join, axis=1)
    )

    # Numeric features
    X_nocol = csr_matrix(df[['seg1_len','seg2_len','seg3_len','seg4_len','seg5_len']].values)

    # Combine
    X_new = hstack([X_text, X_nocol])

    # Predict (Booster returns probabilities → take argmax)
    y_proba = model.predict(X_new)
    y_pred = np.argmax(y_proba, axis=1)

    # Decode label
    y_label = le.inverse_transform(y_pred)

    return y_label[0]

# -------- Streamlit UI -------- #
pno_input = st.text_input("Fill Predict PNO:")

if st.button("Predict"):
    if pno_input.strip():
        result = predict_classification(pno_input.strip())
        st.success(f"✅ Result: CLASSIFICATION_1 = **{result}**")
    else:
        st.warning("⚠️ Please fill PNO first")
