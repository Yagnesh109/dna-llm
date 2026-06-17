import streamlit as st

from webui_utils import inject_dna_theme, load_checkpoint_model, parameter_count

st.set_page_config(page_title="Model Insights", page_icon="🧠", layout="wide")
inject_dna_theme()

st.title("🧠 Model Insights")
st.caption("Inspect the AI's internal architecture, size, and settings.")

st.markdown("---")

try:
    model, _, _, cfg, device = load_checkpoint_model()

    encoder_layers = int(cfg.get("num_encoder_layers", 6))
    decoder_layers = int(cfg.get("num_decoder_layers", 6))
    nhead = int(cfg.get("nhead", 8))

    # Metric blocks
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Encoder Blocks (Reading)", 
        encoder_layers,
        help="Number of layers used to read and understand the noisy DNA sequence."
    )
    c2.metric(
        "Decoder Blocks (Writing)", 
        decoder_layers,
        help="Number of layers used to rewrite and correct the DNA sequence."
    )
    c3.metric(
        "Attention Lenses (Heads)", 
        nhead,
        help="Number of attention heads. These act like 'lenses' that let the AI focus on different patterns simultaneously."
    )
    c4.metric(
        "Total AI Parameters", 
        f"{parameter_count(model):,}",
        help="The total number of mathematical weights/neurons the AI has learned. More parameters allow it to learn more complex biology."
    )

    st.markdown("### 📋 AI Configuration Settings")
    st.markdown(
        f"""
        <div class="dna-card">
            <b>🧠 Network Architecture:</b> Seq2Seq Transformer (Encoder-Decoder)<br/>
            <b>📚 Word Size (k-mer):</b> {cfg.get('k', 3)} letters per word (the AI splits DNA into 3-letter words like ATG, GCA)<br/>
            <b>📐 Representation Dimension:</b> {cfg.get('d_model', 256)} (internal mathematical vector size representing each base)<br/>
            <b>🌀 Internal Deep Layers:</b> {cfg.get('dim_feedforward', 1024)} (hidden layer size for processing biological rules)<br/>
            <b>🎒 Dropout Rates:</b> {cfg.get('dropout', 0.15)} (regularization rate to prevent overfitting)<br/>
            <b>🖥️ Run hardware:</b> running on {device.type.upper()}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🔄 How Data Flows Through the AI")
    st.code(
        """Damaged DNA input
 ➔ 3-letter word splitter (k-mer Tokenizer)
 ➔ AI Encoder (6 Reading blocks) - analyzes the error context
 ➔ AI Decoder (6 Writing blocks) - predicts the clean bases step-by-step
 ➔ Consensus selector - chooses the best, most logical DNA output""",
        language="text",
    )

    st.markdown("### 💡 Why This Model Size was Chosen")
    st.write(
        "This configuration (6 encoder blocks + 6 decoder blocks) represents a balanced size: "
        "it is large enough to learn complex biological patterns and sequencing errors, "
        "while being compact enough to run in real-time in your browser on standard computers."
    )

except Exception as exc:
    st.error(f"Could not load model metadata: {str(exc)}")
    st.exception(exc)

