# Visual Search - Shopee Subset

This project builds a **visual similarity search engine** for e-commerce product images.  
It uses a fine-tuned **EfficientNetB0** backbone, **FAISS** for similarity search, and a **Streamlit** web app for interactive exploration.

---

## Demo Features

- Upload or select an image to find visually similar products  
- Fine-tuned EfficientNetB0 model for image embeddings  
- FAISS index for fast nearest-neighbor search  
- Interactive Streamlit UI for visual inspection

---

## Project Structure

## Project Structure

```bash
ecommerce-visual-search/
├── app.py                       # Streamlit web app
├── run.sh                       # One-click launcher (creates venv & runs app)

├── src/                         # Core scripts
│   ├── make_subset.py
│   ├── fine_tune_classifier.py
│   ├── extract_embeddings_tf.py
│   └── faiss_index_and_search.py

├── notebooks/                   # Jupyter notebooks
│   ├── project_pipeline.ipynb
│   └── visual_search_demo.ipynb

├── models/                      # Trained backbones and FAISS indexes
│   ├── ft_backbone_full.keras
│   ├── ft_backbone.keras
│   ├── faiss_tuned.index
│   └── faiss.index

├── data/                        # Shopee dataset (ignored in .gitignore)
│   ├── raw/
│   │   ├── shopee-product-matching/   # Full Kaggle dataset
│   │   │   ├── train_images/
│   │   │   ├── test_images/
│   │   │   ├── train.csv
│   │   │   ├── test.csv
│   │   │   └── sample_submission.csv
│   │   └── shopee_subset/             # Lightweight demo subset
│   │       ├── images/
│   │       └── labels.csv
│   ├── processed/                     # Processed embeddings + metadata
│   │   ├── embeddings.npy
│   │   └── meta.csv
│   └── processed_tuned/               # Fine-tuned embeddings + metadata
│       ├── embeddings.npy
│       └── meta.csv

├── requirements.txt              # For Linux/Windows/Streamlit Cloud
├── requirements_macos.txt        # For Apple Silicon
├── .gitignore                    # Ignore unnecessary files (data, venv, etc.)
└── README.md                     # Project documentation
```

---

## Model Overview

- **Base model:** EfficientNetB0 pretrained on ImageNet  

- **Fine-tuning:** Lightweight classifier trained on Shopee product label groups  

- **Embeddings:** 1280-D vectors extracted from tuned backbone  

- **Similarity Search:** FAISS index built on cosine similarity

---

## Setup & Run

### Quick Start (Recommended)

```bash
git clone https://github.com/MahanInGit/ecommerce-visual-search.git
cd ecommerce-visual-search
./run.sh
```

**This script automatically:**

- Creates a local `.venv` environment  
- Installs all dependencies  
- Launches the Streamlit app at [http://localhost:8501](http://localhost:8501)

---

### Manual Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# Apple Silicon:
pip install -r requirements_macos.txt

# Linux/Windows or Streamlit Cloud:
# pip install -r requirements.txt

python -m streamlit run app.py
```

---

## Dataset Credit

This project uses the **Shopee Product Matching Dataset** (Kaggle):  
🔗 [https://www.kaggle.com/c/shopee-product-matching](https://www.kaggle.com/c/shopee-product-matching)

---

## Notes on Data

- Place the full dataset in:  
  `data/raw/shopee-product-matching/`

- Or keep a lightweight subset for quick demos in:  
  `data/raw/shopee_subset/`

- The app auto-detects processed data from:  
  - `data/processed/`  
  - `data/processed_tuned/`

---

## Pipeline Summary

1. **Fine-Tune Classifier** → EfficientNetB0 trained on Shopee label groups  

2. **Extract Embeddings** → tuned backbone encodes images into vectors  

3. **Build FAISS Index** → normalized vectors stored for fast nearest-neighbor search  

4. **Streamlit App** → lets you explore and test visual similarity  

---

## Requirements

### `requirements_macos.txt` *(Apple Silicon)*

```bash
streamlit
faiss-cpu
pandas
Pillow
numpy
matplotlib
tensorflow-macos==2.16.2
```

### `requirements.txt` *(Linux/Windows)*

```bash
streamlit
faiss-cpu
pandas
Pillow
numpy
matplotlib
tensorflow==2.16.*
```

---

## Troubleshooting

❌ **Streamlit cannot find FAISS**  
→ Run `python -m streamlit run app.py` (not just `streamlit run app.py`) to ensure `.venv` is used.

❌ **Conda base keeps activating**  
→ Run `conda config --set auto_activate_base false`.

❌ **Permission denied for run.sh**  
→ Run `chmod +x run.sh` once.

⚠️ **TensorFlow GPU warnings (macOS)**  
→ Safe to ignore if using Apple M-series — TensorFlow uses Metal backend automatically.

---

## License

MIT License © 2025 Mahan Abasian





























