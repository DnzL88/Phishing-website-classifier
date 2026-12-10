"""Simple Streamlit interface for checking a URL."""
from pathlib import Path
import joblib
import streamlit as st
from src.models import predict_url

MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_models.joblib"

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️")
st.title("🛡️ Phishing URL Detector")
st.write("Enter a URL to receive predictions from the project's two trained classifiers.")

@st.cache_resource
def load_models():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

models = load_models()
if models is None:
    st.warning("The trained model file is missing. Run `python train.py` first.")
else:
    url = st.text_input("Website URL", placeholder="https://example.com")
    if st.button("Check URL", type="primary"):
        if not url.strip():
            st.error("Please enter a URL.")
        elif not url.strip().lower().startswith(("http://", "https://")):
            st.error("Please include http:// or https:// at the start of the URL.")
        else:
            result = predict_url(url.strip(), models)
            st.subheader("Prediction")
            cols = st.columns(2)
            for col, (model_name, prediction) in zip(cols, [
                ("Naive Bayes", result["naive_bayes"]),
                ("Logistic Regression", result["logistic_regression"]),
            ]):
                with col:
                    if prediction == "phishing":
                        st.error(f"{model_name}: Potentially phishing")
                    else:
                        st.success(f"{model_name}: Likely legitimate")
            st.caption("This is an educational classifier, not a security guarantee. Do not enter passwords or sensitive information on a site based only on this result.")
            with st.expander("Extracted URL features"):
                st.json(result["features"])
