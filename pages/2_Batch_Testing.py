import pandas as pd
import streamlit as st

from webui_utils import (
    beam_search_candidates,
    clean_dna,
    compute_pair_metrics,
    format_metric,
    inject_dna_theme,
    load_checkpoint_model,
    parse_uploaded_csv,
)

st.set_page_config(page_title="Batch Testing", page_icon="📊", layout="wide")
inject_dna_theme()

st.title("📊 Batch DNA Testing")
st.caption("Upload a CSV file containing multiple mutated DNA sequences to evaluate the AI's reconstruction quality.")

st.markdown("---")

# User Guide
st.info(
    "💡 **How to Use:**\n"
    "1. Prepare a CSV file containing a column named `mutated` (with damaged DNA) and an optional column named `ancestor` (with clean DNA).\n"
    "2. Upload the file below, select your AI search settings in the sidebar, and click **'Run Batch Evaluation'**.\n"
    "3. The AI will reconstruct every sequence and compute overall restoration statistics (accuracy, edit distance, etc.)."
)

with st.sidebar:
    st.subheader("⚙️ AI Search Settings")
    st.markdown("Adjust how the AI searches during the batch run:")
    
    beam_width = st.slider(
        "Search Thoroughness", 
        min_value=1, max_value=8, value=3,
        help="Higher values make the AI check more possibilities, but will take longer for large files."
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

uploaded = st.file_uploader("📂 Upload your DNA Dataset CSV file", type=["csv"])

if uploaded:
    rows = parse_uploaded_csv(uploaded.getvalue())
    if not rows:
        st.error("No valid data found. Please ensure your CSV has a column header named 'mutated'.")
    else:
        st.success(f"Successfully loaded {len(rows)} DNA rows from file.")

        if st.button("🚀 Run Batch Evaluation", type="primary"):
            try:
                model, tok2idx, idx2tok, cfg, device = load_checkpoint_model()
                k = int(cfg.get("k", 3))

                results = []
                total_exact = 0.0
                total_char_acc = 0.0
                total_lev = 0.0
                valid_truth_rows = 0

                progress = st.progress(0)
                status_text = st.empty()

                for idx, row in enumerate(rows, start=1):
                    status_text.text(f"Processing row {idx}/{len(rows)}...")
                    mutated = clean_dna(row["mutated"])
                    truth = clean_dna(row.get("ancestor", ""))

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
                    pred = candidates[0][0] if candidates else ""

                    record = {
                        "Row ID": idx,
                        "Mutated DNA": mutated,
                        "AI Predicted DNA": pred,
                        "Ground Truth DNA": truth,
                    }

                    if truth:
                        metrics = compute_pair_metrics(pred, truth)
                        record["Character Accuracy"] = format_metric(metrics["char_acc"])
                        record["Exact Match"] = "Yes" if metrics["exact"] > 0 else "No"
                        record["Edit Distance (Levenshtein)"] = int(metrics["lev"])
                        
                        total_exact += metrics["exact"]
                        total_char_acc += metrics["char_acc"]
                        total_lev += metrics["lev"]
                        valid_truth_rows += 1

                    results.append(record)
                    progress.progress(idx / len(rows))

                status_text.text("✅ Evaluation completed!")

                st.markdown("---")
                st.subheader("📈 Overall Restoration Metrics")
                
                if valid_truth_rows > 0:
                    exact_match = total_exact / valid_truth_rows
                    char_acc = total_char_acc / valid_truth_rows
                    mean_lev = total_lev / valid_truth_rows

                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Average Base Accuracy", 
                        format_metric(char_acc),
                        help="The percentage of individual DNA bases the AI reconstructed correctly."
                    )
                    m2.metric(
                        "Perfect Sequence Recovery Rate", 
                        format_metric(exact_match),
                        help="The percentage of sequences that the AI reconstructed perfectly with 0 mistakes."
                    )
                    m3.metric(
                        "Average Edit Distance (Levenshtein)", 
                        f"{mean_lev:.2f}",
                        help="The average number of base edits (insertions, deletions, substitutions) needed to make the prediction match the truth. Lower is better."
                    )
                else:
                    st.warning("No ground-truth 'ancestor' column found in CSV. Showing reconstructed outputs only (no accuracy metrics available).")

                st.subheader("📋 Detailed Predictions Table")
                result_df = pd.DataFrame(results)
                st.dataframe(result_df, use_container_width=True)

                # Download Button
                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv_out,
                    file_name="dna_batch_predictions.csv",
                    mime="text/csv",
                )

            except Exception as exc:
                st.error(f"Error during batch processing: {str(exc)}")
                st.exception(exc)

