import streamlit as st
import numpy as np, pandas as pd, faiss, tensorflow as tf
from tensorflow.keras.applications import efficientnet
from tensorflow.keras.models import load_model
from PIL import Image
from pathlib import Path

# ---- paths (adjust if you place app.py elsewhere) ----
MODEL_PATH = "models/ft_backbone_full.keras"
INDEX_PATH = "models/faiss_tuned.index"
META_CSV   = "data/processed_tuned/meta.csv"
IMAGES_DIR = Path("data/raw/shopee_subset/images")
IMG_SIZE   = 224

@st.cache_resource
def load_assets():
    model = load_model(MODEL_PATH)
    index = faiss.read_index(INDEX_PATH)
    meta  = pd.read_csv(META_CSV)
    return model, index, meta

def preprocess_pil(pil_img, target=(IMG_SIZE, IMG_SIZE)):
    img = pil_img.convert("RGB").resize(target)
    x = tf.convert_to_tensor(np.array(img), dtype=tf.float32)
    x = tf.expand_dims(x, 0)
    x = efficientnet.preprocess_input(x)
    return x, np.array(img)

def embed(model, pil_img):
    x, vis = preprocess_pil(pil_img)
    f = model(x, training=False).numpy()[0]
    f = f / (np.linalg.norm(f) + 1e-12)
    return f.astype("float32"), vis

def search(index, vec, k):
    D, I = index.search(vec[None, :], k)
    return I[0].tolist(), D[0].tolist()

# ---------------- UI ----------------
st.set_page_config(page_title="Visual Search Demo", layout="wide")
st.title("🛍️ Visual Search — Shopee subset")

model, index, meta = load_assets()
st.caption(f"Index vectors: {index.ntotal} | Meta rows: {len(meta)}")

col_left, col_right = st.columns([1,2])
with col_left:
    k = st.slider("Top-K", min_value=3, max_value=12, value=5, step=1)
    mode = st.radio("Query source", ["Upload image", "Pick from dataset"])
    query_img = None

    if mode == "Upload image":
        up = st.file_uploader("Upload a product photo", type=["jpg","jpeg","png"])
        if up:
            query_img = Image.open(up)

    else:
        # ensure we choose a group with >=2 images
        counts = meta["label_group"].value_counts()
        good = counts[counts >= 2].index.tolist()
        group = st.selectbox("Choose a label_group", good)
        choice_rows = meta.index[meta["label_group"] == group].tolist()
        qidx = st.selectbox("Choose an image index", choice_rows)
        query_img = Image.open(IMAGES_DIR / meta.loc[qidx, "image"])

    run = st.button("Search")

with col_right:
    if query_img:
        st.image(query_img, caption="Query", width=256)

    if query_img and run:
        vec, vis = embed(model, query_img)
        idxs, dists = search(index, vec, k+1)  # +1 to possibly drop self

        # map to results; drop self if dataset query
        results = []
        for j in idxs:
            row = meta.iloc[j]
            results.append({
                "image": row["image"],
                "label_group": row["label_group"]
            })

        # draw a grid
        cols = st.columns(5)
        shown = 0
        for i in range(min(k, len(results))):
            img = Image.open(IMAGES_DIR / results[i]["image"]).convert("RGB")
            with cols[i % 5]:
                st.image(img, caption=f"Top{i+1} — {results[i]['label_group']}", use_container_width=True)
                shown += 1
