import streamlit as st
import joblib

# Load the saved model and vectorizer
model = joblib.load("sa.pkl")
vectorizer = joblib.load("vectorizer__.pkl")  # same as what you saved

# Streamlit page config
st.set_page_config(page_title="Sentiment Analysis App", page_icon="😊", layout="centered")
st.title("📊 Sentiment Analysis App")
st.write("Enter a sentence below and get its predicted sentiment (Negative, Neutral, Positive).")

# Input text
user_input = st.text_area("Enter your text here:", "")

# Analyze button
if st.button("Analyze Sentiment"):
    if not user_input.strip():
        st.warning("⚠️ Please enter some text.")
    else:
        # Transform input using TF-IDF
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]

        # Map prediction to sentiment label
        sentiment_map = {0: "❌ Negative", 1: "⚠️ Neutral", 2: "✅ Positive"}
        st.info(f"Sentiment: {sentiment_map.get(prediction, 'Unknown')}")

        # Optional: show confidence if model supports it
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_vector)[0]
            st.write(f"Confidence → Negative: {prob[0]*100:.2f}%, Neutral: {prob[1]*100:.2f}%, Positive: {prob[2]*100:.2f}%")

