# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re

@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("models/lstm_imdb.h5")
    with open("models/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

def preprocess(text, tokenizer, max_len=200):
    # basic cleaning; match your notebook pipeline exactly
    text = text.lower().strip()
    text = re.sub(r"<.*?>", " ", text)            # remove html tags
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text) # remove punctuation except apostrophe
    tokens = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(tokens, maxlen=max_len, padding='post', truncating='post')
    return seq

st.set_page_config(page_title="IMDB Sentiment Demo", layout="centered")
st.title("IMDB Movie Review — Sentiment Predictor")
st.write("Enter a movie review or sentence and the model predicts sentiment (positive/negative).")

model, tokenizer = load_model_and_tokenizer()

text = st.text_area("Paste review here", height=160)

col1, col2 = st.columns([1,1])
with col1:
    max_len = st.number_input("Max sequence length", min_value=50, max_value=1000, value=200, step=10)
with col2:
    prob_threshold = st.slider("Positive threshold", min_value=0.0, max_value=1.0, value=0.5)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        seq = preprocess(text, tokenizer, max_len=max_len)
        probs = model.predict(seq, verbose=0)[0]
        # model output shape might be (1,) or (1,1)
        if probs.shape:
            prob = float(probs[0]) if hasattr(probs, '__len__') else float(probs)
        else:
            prob = float(probs)
        label = "Positive" if prob >= prob_threshold else "Negative"
        st.metric("Sentiment", label, delta=f"{prob:.3f}")
        st.write("Confidence:", f"{prob:.4f}")
        # Optionally show raw probabilities and preprocessing
        st.write("---")
        st.write("Preprocessed text example (first 100 tokens):")
        st.write(tokenizer.texts_to_sequences([text])[:1])
