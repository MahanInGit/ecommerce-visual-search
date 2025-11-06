import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import efficientnet
from tensorflow.keras.applications.efficientnet import EfficientNetB0
from tensorflow.keras.preprocessing import image as kimage

# Use Apple Metal if available (it will be auto-used by TF on M-series)
# No explicit device placement needed.

# ----------------------------------------------------------
# Modify extract_embeddings_tf.py to load tuned backbone
# ----------------------------------------------------------
from tensorflow.keras.models import load_model

def build_model(backbone_path=None):
    """Return embedding extractor; use tuned backbone if provided."""
    if backbone_path:
        # load the saved fine-tuned EfficientNet backbone
        base = load_model(backbone_path)
        print(f"[INFO] Loaded fine-tuned backbone from {backbone_path}")
    else:
        # fallback: pretrained on ImageNet only
        base = tf.keras.applications.EfficientNetB0(weights="imagenet",
                                                    include_top=False,
                                                    pooling="avg")
        print("[INFO] Using ImageNet-pretrained EfficientNetB0")
    base.trainable = False
    return base


def preprocess(img_path, target_size=(224,224)):
    img = kimage.load_img(img_path, target_size=target_size)
    x = kimage.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = efficientnet.preprocess_input(x)
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", type=str, required=True)
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="data/processed")
    ap.add_argument("--backbone_path", type=str, default=None,
                help="Optional path to tuned backbone")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.labels_csv)
    model = build_model(args.backbone_path)

    embs = []
    kept_rows = []

    # Batch predict for speed & memory balance
    batch_paths, batch_rows = [], []
    BATCH = 32

    def flush_batch():
        nonlocal embs, batch_paths, batch_rows
        if not batch_paths:
            return
        X = np.vstack([preprocess(p) for p in batch_paths])
        feats = model.predict(X, verbose=0)  # (batch, 1280)
        # L2 normalize
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
        feats = (feats / norms).astype("float32")
        embs.append(feats)
        kept_rows.extend(batch_rows)
        batch_paths, batch_rows = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Embedding"):
        fname = row["image"]
        p = Path(args.images_dir) / fname
        if not p.exists():
            continue
        batch_paths.append(str(p))
        batch_rows.append(row)
        if len(batch_paths) >= BATCH:
            flush_batch()
    flush_batch()

    if embs:
        E = np.vstack(embs)
    else:
        E = np.empty((0, 1280), dtype="float32")

    # Save artifacts
    np.save(out_dir / "embeddings.npy", E)
    pd.DataFrame(kept_rows).to_csv(out_dir / "meta.csv", index=False)

    print(f"Saved embeddings: {E.shape} -> {out_dir/'embeddings.npy'}")
    print(f"Saved meta: {len(kept_rows)} rows -> {out_dir/'meta.csv'}")

if __name__ == "__main__":
    main()
