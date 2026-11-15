# Description: Script for extracing and preparing the PetFinder dataset for use in the experiments.
# Author: Anton D. Lautrup
# Date: 13-06-2026

import argparse
import os
import re
import unicodedata
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess PetFinder data into an HDF5 file."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="petfinder/train/train.csv",
        help="Path to train.csv (default: petfinder/train/train.csv)",
    )
    parser.add_argument(
        "--images",
        type=str,
        default="petfinder/train_images",
        help="Directory containing training images (default: petfinder/train_images)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="petfinder_dataset.h5",
        help="Output HDF5 file path (default: petfinder_dataset.h5)",
    )
    parser.add_argument(
        "--n_items",
        type=int,
        default=3000,
        help="Maximum number of records to include (default: 3000)",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=256,
        help="Target image size in pixels; images are resized to img_size x img_size "
             "with letterbox padding (default: 256)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

MALAY_WORD_RE = re.compile(
    r"\b(yang|dan|di|dengan|untuk|tidak|ini|itu|ada|pada|ke|dari|ia|mereka"
    r"|kami|kita|saya|anda|boleh|akan|sudah|telah|jika|seperti|lebih|sangat"
    r"|sangatlah|sangat|juga|semua|bagi|oleh|satu|dua|tiga|empat|lima)\b",
    re.IGNORECASE,
)

def clean_text(text: str) -> str:
    """Light cleaning pipeline for pet descriptions."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Normalise to NFC unicode so everything is consistently encoded
    text = unicodedata.normalize("NFC", text)

    # 2. Encode to ASCII with 'ignore' to drop non-latin characters,
    #    then decode back – this removes Malay/Chinese/Tamil script etc.
    text = text.encode("ascii", errors="ignore").decode("ascii")

    # 3. Drop lines that are now mostly empty (were fully non-ASCII)
    lines = [ln for ln in text.splitlines() if len(ln.strip()) > 3]
    text = " ".join(lines)

    # 4. Remove residual Malay tokens that survived ASCII stripping
    malay_count = len(MALAY_WORD_RE.findall(text))
    total_words = max(len(text.split()), 1)
    if malay_count / total_words > 0.35:          # >35 % Malay → discard
        return ""

    # 5. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Drop very short results
    return text if len(text) >= 10 else ""


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def letterbox(img: Image.Image, target: int) -> np.ndarray:
    """
    Resize an image to target×target with grey letterbox/pillarbox padding,
    preserving aspect ratio.  Returns uint8 numpy array (H, W, 3).
    """
    img = img.convert("RGB")
    w, h = img.size
    scale = target / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    canvas = np.full((target, target, 3), 128, dtype=np.uint8)
    pad_top = (target - new_h) // 2
    pad_left = (target - new_w) // 2
    canvas[pad_top: pad_top + new_h, pad_left: pad_left + new_w] = np.array(img)
    return canvas

def find_first_image(pet_id: str, image_dir: Path) -> Path | None:
    """Return the *-1.jpg image for a PetID, or None if not found."""
    candidate = image_dir / f"{pet_id}-1.jpg"
    if candidate.exists():
        return candidate
    # Fallback: any image whose stem starts with the PetID
    matches = sorted(image_dir.glob(f"{pet_id}-*.jpg"))
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    csv_path = Path(args.csv)
    image_dir = Path(args.images)
    output_path = Path(args.output)

    # ---- 1. Load CSV -------------------------------------------------------
    print(f"[1/5] Loading CSV from {csv_path} …")
    df = pd.read_csv(csv_path)
    print(f"      {len(df):,} rows loaded.")

    # ---- 2. Filter: image exists ------------------------------------------
    print(f"[2/5] Scanning image directory {image_dir} …")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    all_image_stems = {p.stem.split("-")[0] for p in image_dir.glob("*.jpg")}
    print(f"      Found images for {len(all_image_stems):,} unique pets.")

    df = df[df["PetID"].isin(all_image_stems)].reset_index(drop=True)
    print(f"      After image filter:   {len(df):,} rows remain.")

    # ---- 3. Filter: non-empty cleaned text --------------------------------
    print("[3/5] Cleaning text descriptions …")
    df["_cleaned_text"] = df["Description"].fillna("").apply(clean_text)
    n_before = len(df)
    df = df[df["_cleaned_text"] != ""].reset_index(drop=True)
    print(f"      Dropped {n_before - len(df):,} rows with empty/non-English text.")
    print(f"      After text filter:    {len(df):,} rows remain.")

    # ---- 4. Filter: complete tabular entry --------------------------------
    print("[4/5] Checking tabular completeness …")
    drop_cols = ["Name", "RescuerID", "PetID", "Description", "_cleaned_text", "State", "VideoAmt", "PhotoAmt"]
    keep_cols = [c for c in df.columns if c not in drop_cols]
    tabular_check = df[keep_cols].copy()

    # Coerce object columns to numeric so NaN detection is meaningful
    for col in tabular_check.select_dtypes(include=["object"]).columns:
        tabular_check[col] = pd.to_numeric(tabular_check[col], errors="coerce")

    complete_mask = tabular_check.notna().all(axis=1)
    n_before = len(df)
    df = df[complete_mask].reset_index(drop=True)
    print(f"      Dropped {n_before - len(df):,} rows with missing tabular values.")
    print(f"      After tabular filter: {len(df):,} rows remain.")

    # ---- 5. Cap at n_items ------------------------------------------------
    if len(df) < args.n_items:
        print(f"      WARNING: only {len(df):,} fully-complete records available "
              f"(requested {args.n_items:,}).")
    df = df.iloc[: args.n_items].reset_index(drop=True)
    print(f"      Capped to:            {len(df):,} records.")

    # ---- Build final arrays -----------------------------------------------
    n = len(df)

    # Text
    cleaned_texts = df["_cleaned_text"].tolist()

    # Tabular
    tabular_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    for col in tabular_df.select_dtypes(include=["object"]).columns:
        tabular_df[col] = pd.to_numeric(tabular_df[col], errors="coerce")
    tabular_array = tabular_df.values.astype(np.float32)
    col_names = list(tabular_df.columns)
    print(f"      Tabular shape: {tabular_array.shape}  columns: {col_names}")

    # Images
    print(f"[5/5] Loading & resizing images to {args.img_size}x{args.img_size} …")
    img_size = args.img_size
    images = np.zeros((n, img_size, img_size, 3), dtype=np.uint8)

    for i, pet_id in enumerate(df["PetID"]):
        img_path = find_first_image(pet_id, image_dir)
        try:
            pil_img = Image.open(img_path)
            images[i] = letterbox(pil_img, img_size)
        except Exception as exc:
            # Should not happen after the image filter, but guard anyway
            print(f"\n      WARNING: could not load image for {pet_id}: {exc}")

        if (i + 1) % 1000 == 0 or (i + 1) == n:
            print(f"      {i + 1}/{n} images processed …", end="\r")

    print()

    # ---- Write HDF5 -------------------------------------------------------
    print(f"Writing HDF5 to {output_path} …")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as hf:
        # --- tabular/dataframe ---
        tab_grp = hf.create_group("tabular")
        tab_grp.create_dataset(
            "dataframe",
            data=tabular_array,
            compression="gzip",
            compression_opts=4,
        )
        # Store column names as metadata
        tab_grp["dataframe"].attrs["columns"] = json_safe_list(col_names)

        # --- images/ndarray ---
        img_grp = hf.create_group("images")
        img_grp.create_dataset(
            "ndarray",
            data=images,
            compression="gzip",
            compression_opts=4,
            chunks=(1, img_size, img_size, 3),  # chunk per image for fast random access
        )
        img_grp["ndarray"].attrs["img_size"] = img_size

        # --- text/ndarray ---
        txt_grp = hf.create_group("text")
        dt = h5py.special_dtype(vlen=str)
        txt_ds = txt_grp.create_dataset("ndarray", shape=(n,), dtype=dt)
        for i, t in enumerate(cleaned_texts):
            txt_ds[i] = t

        # --- top-level metadata ---
        hf.attrs["n_records"] = n
        hf.attrs["n_features"] = tabular_array.shape[1]
        hf.attrs["img_size"] = img_size
        hf.attrs["source_csv"] = str(csv_path)

    # ---- 6. Summary --------------------------------------------------------
    size_mb = output_path.stat().st_size / 1_048_576
    print(f"{'='*55}")
    print(f"  Output : {output_path}")
    print(f"  Size   : {size_mb:.1f} MB")
    print(f"  Records: {n:,}")
    print(f"  Groups :")
    print(f"    tabular/dataframe  → {tabular_array.shape}")
    print(f"    images/ndarray     → {images.shape}")
    print(f"    text/ndarray       → ({n},)  [variable-length strings]")
    print(f"{'='*55}")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def json_safe_list(lst):
    """h5py attrs don't accept plain Python lists of str; encode as numpy array."""
    return np.array(lst, dtype=h5py.special_dtype(vlen=str))

if __name__ == "__main__":
    main()