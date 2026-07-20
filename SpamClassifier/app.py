import streamlit as st
import pickle
from step2_preprocess import clean_text

@st.cache_resource
def load_model():
    model = pickle.load(open('model.pkl', 'rb'))
    tfidf = pickle.load(open('tfidf.pkl', 'rb'))
    return model, tfidf

model, tfidf = load_model()

st.title("Spam/Ham Classifier")

user_input = st.text_area("Nhập tin nhắn:")

if st.button("Phân loại"):
    if user_input:
        cleaned = clean_text(user_input)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        if pred == 1:
            st.error("🚨 SPAM!")
        else:
            st.success("✅ Ham (bình thường)")

        # Hiển thị xác suất
        proba = model.predict_proba(vec)[0]
        col1, col2 = st.columns(2)
        col1.metric("P(Ham)",  f"{proba[0]:.1%}")
        col2.metric("P(Spam)", f"{proba[1]:.1%}")   