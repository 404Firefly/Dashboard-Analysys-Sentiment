
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "./model_indobert"

st.set_page_config(
    page_title="Analisis Sentimen",
    page_icon="📊",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: #f5f7fb;
}

.main .block-container {
    max-width: 800px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

.header {
    text-align: center;
    margin-bottom: 2rem;
}

.header-label {
    color: #2563eb;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.header-title {
    color: #172554;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 10px;
}

.header-description {
    color: #64748b;
    font-size: 15px;
}

.input-title {
    color: #1e293b;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 8px;
}

.stTextArea textarea {
    border-radius: 12px;
    border: 1px solid #dbe3ef;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stTextArea textarea:focus {
    border-color: #2563eb;
    box-shadow: 0 0 0 1px #2563eb;
}

.stButton button {
    width: 100%;
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

.result-title {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    return tokenizer, model, device


def prediksi_sentimen(teks, tokenizer, model, device):
    inputs = tokenizer(
        teks,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilitas = torch.softmax(outputs.logits, dim=1)[0]
    indeks = torch.argmax(probabilitas).item()

    label = model.config.id2label[indeks]
    confidence = probabilitas[indeks].item()

    return label, confidence


st.markdown("""
<div class="header">
    <div class="header-label">SENTIMENT ANALYSIS</div>
    <div class="header-title">Analisis Sentimen</div>
    <div class="header-description">
        Identifikasi sentimen dari ulasan aplikasi dengan mudah.
    </div>
</div>
""", unsafe_allow_html=True)


try:
    tokenizer, model, device = load_model()
except Exception as e:
    st.error("Model gagal dimuat. Pastikan folder model_indobert_final tersedia.")
    st.exception(e)
    st.stop()


st.markdown('<div class="input-title">Masukkan teks ulasan</div>', unsafe_allow_html=True)

teks = st.text_area(
    "Teks ulasan",
    placeholder="Tuliskan ulasan aplikasi di sini...",
    height=150,
    label_visibility="collapsed"
)

if st.button("Analisis Sentimen"):
    if not teks.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        with st.spinner("Sedang menganalisis sentimen..."):
            label, confidence = prediksi_sentimen(
                teks,
                tokenizer,
                model,
                device
            )

        st.markdown("---")

        with st.container(border=True):
            st.markdown(
                '<div class="result-title">HASIL ANALISIS</div>',
                unsafe_allow_html=True
            )

            if label == "POSITIF":
                st.success("● POSITIF")
            else:
                st.error("● NEGATIF")

            st.markdown("**Tingkat Keyakinan**")
            st.progress(confidence)
            st.write(f"{confidence:.2%}")

        st.caption("Hasil prediksi berdasarkan model IndoBERT yang telah dilatih.")
