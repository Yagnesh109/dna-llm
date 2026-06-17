# 🧬 DNA-LLM: Attention-Based Seq2Seq Transformer for Ancestral DNA Reconstruction

An attention-based Sequence-to-Sequence (Seq2Seq) Transformer mini language model designed to reconstruct ancestral DNA sequences and denoise high-throughput sequencing reads. The model is trained on real-world Oxford Nanopore genomic sequencing reads of *Escherichia coli* (K-12 MG1655 strain) and synthetic mutations, running on a highly optimized, lightweight 12.8M parameter configuration.

---

## 🚀 Project Overview

ASR (Ancestral Sequence Reconstruction) and sequencing denoising are traditionally handled by computationally expensive phylogenetic tree assumptions or recurrent networks. This project shifts the paradigm to a sequence-to-sequence translation task using self-attention:
- **Input (Noisy Source)**: DNA reads containing substitution and insertion/deletion (indel) errors.
- **Output (Clean Target)**: Restored biological ancestral DNA sequence.
- **Data Target**: *Escherichia coli* K-12 MG1655 strain (genome size: ~4.64 Mbp), utilizing MinION R9.4.1 chemistries.

---

## 🏗️ System Architecture & Preprocessing

### 1. Indel Phase Shift Correction (Preprocessing Filter)
Raw Nanopore reads suffer from frequent insertions and deletions (indels). If a sequencer misses or adds a base, the coordinate system is shifted, resulting in an apparent mutation rate of **74.5%** (random noise).
* **Solution**: We implement a local sliding-window alignment filter (`real_data/prepare_real_dataset.py`).
* **Logic**: For each 100 bp read segment, the filter scans a local range of **±15 bases** in the reference genome, selecting the offset that maximizes base-level matches.
* **Filter Threshold**: Only sequence pairs with **>= 72% sequence identity** (85+ matches) are retained. This drops the training noise to a realistic **12–18% error rate**, restoring coordinate phase and allowing the model to converge.

### 2. Overlapping k-mer Tokenization
To capture biological motifs (codons) and prevent token repetition collapse:
* **Tokenization**: Overlapping 3-mers ($k=3$, stride $=1$). E.g., `ATGGC` becomes tokens `ATG`, `TGG`, `GGC`.
* **Vocabulary Size**: $4^3 = 64$ possible 3-mer codons + 4 special tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`) = **68 total tokens**.

### 3. Seq2Seq Transformer Model
* **Encoder-Decoder Setup**: 6 Encoder layers, 6 Decoder layers.
* **Dimensions**: Embedding dimension ($d_{model}$) = 256, internal feedforward dimension = 1024.
* **Attention Heads**: 8 attention heads.
* **Positional Encoding**: Sinusoidal positional encodings added to both input streams to preserve spatial coordinates along the DNA strand.
* **Parameters**: 12.8 Million (fully executable on consumer CPUs/GPUs).

---

## 📊 Training & Convergence

* **Environment**: NVIDIA Tesla T4 GPU (Kaggle Cloud Platform).
* **Optimization**: AdamW optimizer ($\beta_1=0.9, \beta_2=0.98$, weight decay $=10^{-4}$) with label smoothing of $0.01$.
* **LR Schedule**: 2-epoch linear warmup followed by cosine annealing decay down to 5% of peak ($3 \times 10^{-4}$).
* **Execution Time**: ~90 seconds for 50 epochs.
* **Convergence**: Validation loss reached **0.32**, completely resolving the infinite token repetition loop collapse (`CGCCAGCGCCAG...`) observed in under-trained models.

---

## 💻 Interactive Streamlit Web UI

The project features a premium, responsive dark-themed Web UI built with Streamlit:
1. **Live Reconstruction (`pages/1_Live_Reconstruction.py`)**: 
   * Paste a noisy DNA read and reconstruct the ancestor in real-time.
   * Visualizes base-level mutations (substitutions, insertions, deletions, and matches) using custom-colored HTML diff badges.
2. **Batch Testing (`pages/2_Batch_Testing.py`)**: 
   * Upload a CSV of noisy reads, process them concurrently with a live progress bar, and view summary metrics (Base Accuracy, Identity, Levenshtein Distance).
   * Download a complete reconstructed CSV report.
3. **Model Insights (`pages/3_Model_Insights.py`)**: 
   * Displays model parameters, configurations, and interactive training/validation convergence charts.

---

## 📝 Academic Deliverables

The workspace contains publication-ready academic documentation generated programmatically:
* **Research Paper (`Research Paper DNA-LLM.docx`)**: A 7–8 page paper in IEEE formatting containing native, editable Word mathematical formulas (OMML) for positional encodings and alignment criteria, academic reference citations, and visual figure placeholders.
* **Technical Report (`Final Report DNA-LLM.docx`)**: Detailed engineering report outlining model evolution (LSTM -> Transformer Decoder -> Seq2Seq).

---

## 📂 Project Structure

```
dna-llm/
├── app.py                     # Streamlit Web UI Main Entry Point
├── webui_utils.py             # UI Helper functions (Diff coloring, plotting, batch evaluation)
├── requirements.txt           # Python dependencies
├── Readme.txt                 # Project documentation (this file)
├── pages/                     # Web UI Subpages
│   ├── 1_Live_Reconstruction.py
│   ├── 2_Batch_Testing.py
│   └── 3_Model_Insights.py
├── real_data/                 # Real-world Nanopore pipeline scripts
│   ├── Ecoli_K12_MG1655.fasta # E. coli reference genome
│   ├── reads.fastq.gz         # Raw MinION sequenced reads
│   ├── prepare_real_dataset.py# Sliding-window alignment preprocessor
│   ├── kaggle_train.py        # Cloud GPU training script
│   ├── src/                       # Source code modules
│   ├── dna_seq2seq.pt         # Trained model weights (12.8M params)
│   ├── model_seq2seq.py       # Encoder-Decoder Transformer class
│   ├── dataset.py             # PyTorch dataset class
│   ├── tokenizer.py           # 3-mer overlapping tokenizer class
│   ├── eval_seq2seq.py        # CLI evaluation script (Levenshtein, accuracy)
│   └── generate_seq2seq.py    # CLI inference script
└── data/                      # Synthetic data generators
    └── dataset_creator.py     # Generates synthetic mutation datasets
```

---

## 🛠️ Setup & Execution

### 1. Installation
Clone the repository, navigate to the folder, and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Preprocess the Raw Nanopore Reads
Align raw FastQ reads against the E. coli reference genome and extract aligned training pairs:
```bash
python real_data/prepare_real_dataset.py
```
This extracts aligned windows and saves the processed dataset in the directory.

### 3. Model Training
To train the model on local hardware:
```bash
python src/train_seq2seq.py
```
*Note: To replicate the GPU run, upload `real_data/kaggle_train.py` along with the processed dataset to Kaggle, run it on a T4 GPU, and download the resulting `dna_seq2seq.pt` checkpoint to the `src/` directory.*

### 4. Launch the Web UI
Start the Streamlit web application:
```bash
streamlit run app.py
```
Open the browser at `http://localhost:8501` to access the interactive portal.

### 5. Evaluate the Model (CLI)
Run quantitative metrics on a test set to report exact match rates, Levenshtein edit distance, and base-level accuracies:
```bash
python src/eval_seq2seq.py --batch_size 128 --limit 200
```


---

## 🏁 Milestones & Status

* **LSTM Stage**: Done (early baseline, val loss 1.34)
* **Transformer Decoder Stage**: Done (GPT-style baseline, val loss 1.32)
* **k-mer Tokenization Upgrade**: Done (Vocabulary of 68 tokens)
* **Real-World Read Alignment Filter**: Done (Indel phase shift resolved, identity >= 72%)
* **Seq2Seq Transformer Engine**: Done (12.8M parameters, validation loss 0.32)
* **Premium Web UI**: Done (Streamlit application with dark mode styling and visual diffs)
* **Academic Paper & Reports**: Done (Native OMML formulas and figure placeholders)

---

## 👨‍💻 Project Metadata

* **Context**: DNA Language Modeling & Deep Learning Research
* **Target Strain**: *Escherichia coli* K-12 MG1655
* **Implementation Date**: June 2026
