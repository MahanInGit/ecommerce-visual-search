import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import faiss

# ---------- Helpers ----------

def _load_embeddings_meta(embeddings_path, meta_path):
    E = np.load(embeddings_path).astype("float32")  # shape: (N, D)
    meta = pd.read_csv(meta_path)
    if len(meta) != len(E):
        print(f"[WARN] embeddings ({len(E)}) and meta rows ({len(meta)}) differ.")
    return E, meta

def _build_ip_index(E: np.ndarray):
    """Build an Inner-Product FAISS index (cosine if E rows are L2-normalized)."""
    d = E.shape[1]
    index = faiss.IndexFlatIP(d)         # This is a basic faiss, for the whole data we should use more complex ones
    index.add(E)
    return index

# ---------- Commands ----------

def build_index(embeddings_path: str, index_out: str):
    E = np.load(embeddings_path).astype("float32")
    # Optional sanity: check average norm ~1.0 (we L2-normalized in Step 3)
    norms = np.linalg.norm(E, axis=1).mean()
    print(f"Avg embedding L2 norm: {norms:.3f}")
    index = _build_ip_index(E)
    faiss.write_index(index, index_out)
    print(f"[OK] FAISS index built: {index_out} | vectors: {index.ntotal}")

def search(index_path: str, meta_path: str, embeddings_path: str, query_idx: int, topk: int = 5):
    index = faiss.read_index(index_path)
    E, meta = _load_embeddings_meta(embeddings_path, meta_path)

    if not (0 <= query_idx < len(E)):
        raise SystemExit(f"query_idx out of range: 0..{len(E)-1}")

    q = E[query_idx:query_idx+1]
    # Ask for topk+1 and drop self if it appears
    D, I = index.search(q, topk + 1)
    ids = I[0].tolist()
    scores = D[0].tolist()

    # Drop self neighbor if present
    cleaned = [(s, i) for s, i in zip(scores, ids) if i != query_idx]
    cleaned = cleaned[:topk]

    qrow = meta.iloc[query_idx]
    print(f"\nQuery [{query_idx}] label_group={qrow['label_group']} image={qrow['image']}")
    print("Top results:")
    for rank, (score, idx) in enumerate(cleaned, 1):
        row = meta.iloc[idx]
        print(f"{rank:>2}. score={score:.3f}  label_group={row['label_group']}  image={row['image']}")

def recall_at_k(index_path: str, meta_path: str, embeddings_path: str, k: int = 5):
    index = faiss.read_index(index_path)
    E, meta = _load_embeddings_meta(embeddings_path, meta_path)
    labels = meta["label_group"].values

    # Search for each vector
    D, I = index.search(E, k + 1)  # include self
    hits = 0
    for i in range(len(E)):
        neighbors = [j for j in I[i] if j != i][:k]
        hit = any(labels[j] == labels[i] for j in neighbors)
        hits += int(hit)
    recall = hits / len(E)
    print(f"Recall@{k}: {recall:.4f}  (fraction of queries with at least one same-product in top-{k})")

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Build FAISS index from embeddings")
    ap.add_argument("--search", action="store_true", help="Run a top-K similarity search")
    ap.add_argument("--eval", action="store_true", help="Compute Recall@K over the dataset")

    ap.add_argument("--embeddings", type=str, default="data/processed/embeddings.npy")
    ap.add_argument("--meta", type=str, default="data/processed/meta.csv")
    ap.add_argument("--index_out", type=str, default="models/faiss.index")
    ap.add_argument("--index_path", type=str, default="models/faiss.index")

    ap.add_argument("--query_idx", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)

    args = ap.parse_args()

    if args.build:
        build_index(args.embeddings, args.index_out)
    if args.search:
        search(args.index_path, args.meta, args.embeddings, args.query_idx, args.k)
    if args.eval:
        recall_at_k(args.index_path, args.meta, args.embeddings, args.k)

    if not any([args.build, args.search, args.eval]):
        print("Nothing to do. Use one of --build / --search / --eval.")

if __name__ == "__main__":
    main()
