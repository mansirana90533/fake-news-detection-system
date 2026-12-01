import streamlit as st
import pickle

st.title("📰 Fake News Detector - Real vs Fake")

with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

news = st.text_area("Yahan news paste karo:")

if st.button("Check Karo"):
    if news:
        vec = vectorizer.transform([news])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        st.write(f"FAKE: {prob[0]*100:.1f}% | REAL: {prob[1]*100:.1f}%")
        if pred == 1:
            st.success("✅ YE REAL NEWS HAI")
        else:
            st.error("❌ YE FAKE NEWS HAI")
