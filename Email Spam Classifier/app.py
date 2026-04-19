import re
import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Load files
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Preprocessing
def transform_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words and word not in string.punctuation
    ]

    return " ".join(words)


# ---------------- UI ---------------- #

st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        color: #ffffff;
    }
    .subtitle {
        text-align: center;
        color: #aaaaaa;
        margin-bottom: 20px;
    }
    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title">📩 SMS Spam Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detect whether a message is Spam or Ham</div>', unsafe_allow_html=True)

# Input box
input_sms = st.text_area("✍️ Enter your message", height=150, placeholder="Type your SMS here...")

# Button centered
col1, col2, col3 = st.columns([1,2,1])
with col2:
    predict_btn = st.button("🚀 Predict")

# Prediction
if predict_btn:

    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message first.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]
        prob = model.predict_proba(vector_input)[0]

        confidence = max(prob) * 100

        st.markdown("---")

        # Result display
        if result == 1:
            st.markdown(
                f'<div class="result-box" style="background-color:#ff4b4b;">🚨 SPAM ({confidence:.2f}%)</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-box" style="background-color:#00c853;">✅ NOT SPAM ({confidence:.2f}%)</div>',
                unsafe_allow_html=True
            )

        # Extra info
        with st.expander("🔍 See processed text"):
            st.write(transformed_sms)