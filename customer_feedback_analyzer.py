import streamlit as st
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np

# -----------------------------
# App Configuration
# -----------------------------
st.set_page_config(
    page_title="Maxim’s Customer Feedback Analyzer",
    page_icon="🍣",
    layout="centered"
)

st.title("🍣 Maxim’s Customer Feedback Analyzer")
st.caption("Sentiment analysis + comment summarization using fine-tuned Hugging Face models")

# -----------------------------
# Load Models (Cached)
# -----------------------------
@st.cache_resource

def load_sentiment_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        "AlexyzTsang/CustomModel_yelp_test",
        num_labels=5
    )
    tokenizer = AutoTokenizer.from_pretrained(
        "AlexyzTsang/CustomModel_yelp_test"
    )
    return model, tokenizer

@st.cache_resource

def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

model, tokenizer = load_sentiment_model()
summarizer = load_summarizer()

# -----------------------------
# User Input
# -----------------------------
st.subheader("📋 Enter Customer Review / Comments")
text = st.text_area(
    "Paste Yelp review or YouTube comments here:",
    height=250,
    placeholder="Enter customer feedback text..."
)

# -----------------------------
# Run Analysis
# -----------------------------
if st.button("Analyze Feedback"):
    if not text.strip():
        st.warning("Please enter some text before analysis.")
    else:
        # -------- Sentiment Analysis --------
        inputs = tokenizer(
            text,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        probs = probs.cpu().numpy()[0]
        predicted_label = int(np.argmax(probs))

        st.subheader("📊 Sentiment Analysis Result")
        st.write(f"**Predicted Sentiment Class:** {predicted_label}")
        st.caption("(0 = Very Negative, 4 = Very Positive)")

        st.write("**Confidence Scores:**")
        for i, score in enumerate(probs):
            st.write(f"Class {i}: {score:.4f}")

        # -------- Summarization --------
        st.subheader("📝 Comment Summary")
        with st.spinner("Generating summary..."):
            summary = summarizer(text, max_length=120, min_length=40, do_sample=False)

        st.success("Summary generated successfully")
        st.write(summary[0]["summary_text"])

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("ISOM5240 – Deep Learning Business Applications with Python | Streamlit Cloud Deployment")
