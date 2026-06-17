import pandas as pd
import streamlit as st

from webui_utils import (
    beam_search_candidates,
    build_alignment_rows,
    clean_dna,
    get_consensus_sequence,
    inject_dna_theme,
    load_checkpoint_model,
    render_sequence,
)

st.set_page_config(page_title="Live Reconstruction", page_icon="🔮", layout="wide")
inject_dna_theme()

st.title("🔮 Live DNA Reconstruction")
st.caption("Paste a damaged or mutated DNA sequence below, and watch the AI restore it to its original ancestral form.")

st.markdown("---")

# User Guide
st.info(
    "💡 **How to Use:**\n"
    "1. Paste a DNA sequence (containing letters A, C, G, T) into the text box below.\n"
    "2. (Optional) Adjust the sliders on the left sidebar to change how the AI searches.\n"
    "3. Click **'Run Reconstruction'** to see the AI fix the errors and align the sequences side-by-side."
)

with st.sidebar:
    st.subheader("⚙️ AI Search Settings")
    st.markdown("Adjust how the AI thinks and searches for the original DNA:")
    
    beam_width = st.slider(
        "Search Thoroughness", 
        min_value=1, max_value=10, value=5,
        help="Higher values make the AI check more possibilities, which is slower but more accurate."
    )
    max_len = st.slider(
        "Maximum Output Length", 
        min_value=20, max_value=300, value=140,
        help="The maximum length of the DNA sequence the AI will generate."
    )
    length_penalty = st.slider(
        "DNA Length Preference", 
        min_value=0.1, max_value=1.5, value=0.7, step=0.1,
        help="Higher values encourage the AI to generate longer sequences."
    )
    consensus_topk = st.slider(
        "Consensus Voting Group", 
        min_value=1, max_value=10, value=5,
        help="Number of top AI guesses used to vote for the final 'best' DNA sequence."
    )

st.markdown(
    '<div class="dna-legend"><b>DNA Base Color Guide:</b> '
    '<span class="dna-base dna-A">A</span> Adenine (Green) | '
    '<span class="dna-base dna-T">T</span> Thymine (Red) | '
    '<span class="dna-base dna-C">C</span> Cytosine (Blue) | '
    '<span class="dna-base dna-G">G</span> Guanine (Yellow)</div>',
    unsafe_allow_html=True,
)

st.markdown("<br/>", unsafe_allow_html=True)

# Input area
default_seq = "AGTACGCGCAATTGAAGCACGTATGCTGATAAACCTAAAAACGTGTTTTCTGCAATTCGAAGCGTAATCGCCATTTACCAGTGGAAAAGTCGATTCAGAA"
mutated_input = st.text_area("📋 Paste Mutated/Damaged DNA Sequence Here:", value=default_seq, height=100)

run_btn = st.button("🚀 Run Reconstruction", type="primary")

if run_btn:
    mutated = clean_dna(mutated_input)
    if not mutated:
        st.error("Please enter a valid DNA sequence containing letters A, C, G, or T.")
    else:
        try:
            with st.spinner("AI is analyzing and reconstructing the DNA..."):
                model, tok2idx, idx2tok, cfg, device = load_checkpoint_model()
                k = int(cfg.get("k", 3))
                candidates = beam_search_candidates(
                    model=model,
                    tok2idx=tok2idx,
                    idx2tok=idx2tok,
                    mutated=mutated,
                    k=k,
                    max_len=max_len,
                    beam_width=beam_width,
                    length_penalty=length_penalty,
                    device=device,
                )

                top_k = min(max(1, consensus_topk), len(candidates))
                consensus = get_consensus_sequence([seq for seq, _ in candidates[:top_k]])
                best_pred = candidates[0][0] if candidates else ""

            st.markdown("### 📊 Reconstruction Results")
            col1, col2 = st.columns(2)
            with col1:
                render_sequence("❌ Your Mutated Input Sequence", mutated)
            with col2:
                render_sequence("✅ AI Reconstructed Ancestor Sequence (Consensus)", consensus)

            st.markdown("### 🔍 Side-by-Side Comparison")
            st.markdown("This table aligns your input and the AI's prediction base-by-base so you can see where they match:")
            alignment_df = pd.DataFrame(build_alignment_rows(mutated, consensus))
            st.dataframe(alignment_df, use_container_width=True, height=250)

            st.markdown("### 🏆 Top AI Guess Candidates")
            st.markdown("These are the top guesses the AI generated, ranked by confidence score (closer to 0 is better):")
            beam_df = pd.DataFrame(
                [
                    {"Rank": i + 1, "AI Guess Sequence": seq, "Confidence Score": float(score)}
                    for i, (seq, score) in enumerate(candidates[:top_k])
                ]
            )
            st.dataframe(beam_df, use_container_width=True)

            st.success(f"🎉 Done! Input length was {len(mutated)} bases. Reconstructed DNA length is {len(consensus)} bases.")

        except Exception as exc:
            st.error(f"Something went wrong while loading the model: {str(exc)}")
            st.exception(exc)

