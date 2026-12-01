# Fake News Detector - Final Code
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Title - jaise Figure 8.3 me hai
st.title("Fake News Detector")
st.write("Enter the news article here:")

# Small dataset for demo
data = {
    'text': [
        "Government announced new education policy for students",
        "PM Modi inaugurated new metro line in Delhi today",
        "India won cricket match against Australia",
        "Scientists discovered new vaccine for treatment",
        "RBI will replace all paper currency with plastic notes from June 30, 2026",
        "Aliens landed in Mumbai yesterday",
        "Drinking petrol cures corona virus",
        "Government giving free iPhone click link"
    ],
    'label': [1, 1, 1, 1, 0, 0, 0, 0]  # 1=Real, 0=Fake
}

df = pd.DataFrame(data)

# TF-IDF + Model
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
model = LogisticRegression()
model.fit(X, df['label'])

# Input Box - Figure 8.3 jaisa
news = st.text_area("", height=70)

# Predict Button
if st.button("Predict"):
    if news.strip() != "":
        vec_input = vectorizer.transform([news])
        prediction = model.predict(vec_input)[0]
        
        if prediction == 1:
            st.success("This is REAL NEWS")
        else:
            st.error("This is FAKE NEWS")  # Figure 8.4 jaisa
