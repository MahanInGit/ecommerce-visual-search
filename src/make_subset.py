import argparse, os, shutil
import pandas as pd
from pathlib import Path

def estimate_size(files):
    """Calculate total size (in bytes) of the selected files."""
    return sum(Path(f).stat().st_size for f in files if Path(f).exists())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="data/raw/shopee_subset")
    ap.add_argument("--target_mb", type=int, default=250)
    ap.add_argument("--min_per_group", type=int, default=2)
    ap.add_argument("--max_per_group", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_img = out_dir / "images"
    out_img.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, usecols=["image","label_group"])
    df = df.dropna().drop_duplicates()

    # shuffle label groups for diversity
    groups = df["label_group"].drop_duplicates().sample(frac=1.0, random_state=42).tolist()

    target_bytes = args.target_mb * 1024 * 1024
    total_bytes = 0
    kept_rows = []
    copied = set()

    for g in groups:
        gdf = df[df.label_group == g]
        gdf = gdf.sample(n=min(args.max_per_group, len(gdf)), random_state=42)
        if len(gdf) < args.min_per_group:
            continue

        files = [str(Path(args.images_dir) / fn) for fn in gdf["image"].tolist()]
        inc = estimate_size(files)
        if total_bytes and total_bytes + inc > target_bytes:
            break

        for src in files:
            p = Path(src)
            if not p.exists(): 
                continue
            dest = out_img / p.name
            if dest.name in copied:
                continue
            shutil.copy2(p, dest)
            copied.add(dest.name)
        kept_rows.append(gdf[gdf["image"].isin(copied)])
        total_bytes += inc

    sub = pd.concat(kept_rows, ignore_index=True) if kept_rows else pd.DataFrame(columns=["image","label_group"])
    out_csv = out_dir / "labels.csv"
    sub.to_csv(out_csv, index=False)

    print(f"Subset saved to: {out_dir}")
    print(f"Images copied: {len(copied)}")
    print(f"Labels rows: {len(sub)}")
    print(f"Approx size: {total_bytes/(1024*1024):.1f} MB")

if __name__ == "__main__":
    main()
