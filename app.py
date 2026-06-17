from pathlib import Path
import streamlit as st
from webui_utils import inject_dna_theme

st.set_page_config(
    page_title="Neural DNA Reconstruction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_dna_theme()

st.sidebar.title("🧬 DNA Reconstruction")
st.sidebar.caption("Transformer Seq2Seq Workbench")
st.sidebar.markdown("---")
st.sidebar.markdown("**Navigation:**")
st.sidebar.markdown("- 🏠 **Home (About)**")
st.sidebar.markdown("- 🔮 **Live Reconstruction**")
st.sidebar.markdown("- 📊 **Batch Testing**")
st.sidebar.markdown("- 🧠 **Model Insights**")

# Main Title and Banner
st.title("🧬 Neural DNA Reconstruction")
st.caption("A Deep Learning Sequencing Error Correction & Ancestral Denoising Platform")

st.markdown("---")

# Layout columns
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🏠 About this Project")
    st.write(
        "This platform uses a state-of-the-art **Seq2Seq Transformer model** to "
        "reconstruct clean, ancestral DNA sequences from noisy, mutated DNA reads. "
        "It acts as a neural denoising tool, learning the complex mutation and sequencing error "
        "patterns of high-throughput sequencers (such as Oxford Nanopore) and correcting them."
    )

    st.markdown("### 🧬 The Training Organism: *Escherichia coli*")
    st.write(
        "The model is trained on real-world genomic data from ***Escherichia coli*** "
        "**(specifically the K-12 MG1655 strain)**, a common bacterium. "
        "Because *E. coli* has a well-defined, fully-mapped genome ($\approx 4.6$ million base pairs), "
        "it serves as the gold standard in genomics for validating new biological algorithms and neural models."
    )

    st.markdown("### ⚙️ How it Works")
    st.markdown(
        """
        1. **Mutated Input**: The sequencer reads the DNA. Due to raw chemistry noise or evolution, it contains insertions, deletions (indels), and substitutions.
        2. **k-mer Tokenization**: The sequence is broken down into overlapping $3$-mer words (e.g. `ATG`, `TGC`, `GCA`) to capture local biological motifs.
        3. **Transformer Encoder**: The encoder reads the noisy mutated $3$-mer sequence and projects it into a high-dimensional vector space.
        4. **Transformer Decoder**: The decoder autoregressively predicts the correct clean ancestral sequence step-by-step using causal attention.
        5. **Consensus Voting**: The model runs a beam search to find the top candidate sequences and performs a consensus vote to output the final corrected DNA sequence.
        """
    )

with col2:
    st.markdown("### 🚀 Model Status")
    model_path = Path("src") / "dna_seq2seq.pt"
    if model_path.exists():
        st.success("🤖 **Real-World Model Loaded**\n\n`src/dna_seq2seq.pt` is active and ready for inference.")
    else:
        st.error("⚠️ **Missing Checkpoint**\n\nRun the training script on Kaggle and download `dna_seq2seq.pt` to the `src/` folder.")

    st.markdown("### 💡 Research Insights")
    st.info(
        "**The Indel Shift Problem:**\n\n"
        "In Nanopore data, insertions and deletions (indels) cause the read to shift out of phase, "
        "making simple base-by-base comparisons look like $75\\%$ mutation noise. "
        "This project corrects this by applying a custom **local sliding-window alignment** "
        "before training, which lowered the training error rate down to a realistic $12\\text{--}18\\%$."
    )

st.markdown("---")
st.caption("Neural DNA Reconstruction Project | Local Student Research Implementation | 2026")
