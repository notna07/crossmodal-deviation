# Description: File to build the UTKFace datasets for the concept drift experiments.
# We create three versions of the dataset, i) baseline, ii) distribution shift, and iii) perturbations/anomalies.
# Each version consists of D0 with 3000 samples, and streaming batches B0,B1,... with some 50 samples each.

# Author: Anton D. Lautrup
# Date: 23-05-2026

import h5py
import random

import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_dataset

import argparse

ds = load_dataset("nu-delta/utkface")

def save_table_to_group(group, table):
    """Save a pandas DataFrame to an HDF5 group"""
    group.attrs["columns"] = list(table.columns)

    for col in table.columns:
        data = table[col].values
        if data.dtype == object and isinstance(data[0], str):
            group.create_dataset(col, data=data, dtype=h5py.string_dtype(encoding='utf-8'))
        else:
            group.create_dataset(col, data=data)

def load_table_from_group(group):
    """Load a pandas DataFrame from an HDF5 group"""
    cols = group.attrs["columns"]
    data_dict = {}
    for col in cols:
        dataset = group[col][()]
        if isinstance(dataset[0], bytes):
            data_dict[col] = dataset.astype(str)
        else:
            data_dict[col] = dataset
    return pd.DataFrame(data_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate UTKFace dataset with concept drift scenarios for streaming anomaly detection experiments.")
    parser.add_argument("--scenario", type=str, choices=["baseline", "biased", "transformed"], default="baseline", help="Type of concept drift scenario to generate.")
    parser.add_argument("--database_size", type=int, default=3000, help="Number of samples in the 'database'.")
    parser.add_argument("--batch_size", type=int, default=100, help="Number of samples in each batch after the 'database'.")
    parser.add_argument("--num_batches", type=int, default=10, help="Number of batches to generate after the 'database'.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save generated dataset.")
    args = parser.parse_args()

    NUM_BATCHES = args.num_batches
    BATCH_SIZE = args.batch_size
    BASELINE_SIZE = args.database_size
    SEED       = args.seed
    OUTPUT_DIR = Path(args.output_dir)

    random.seed(args.seed)

    raw_imgs = ds["train"]["image"]
    ds_tab = ds["train"].to_pandas().drop(columns=["image", "file_name", "date"])

    ds_tab.dropna(inplace=True)  # Drop rows with missing values
    valid_indices = ds_tab.index.to_list()

    ds_tab = ds_tab.reset_index(drop=True) # Reset index after dropping rows
    # Convert selected images to NumPy arrays so they have a `.shape` and can be processed
    ds_imgs = [np.array(raw_imgs[i]) for i in valid_indices]

    indices = list(range(len(ds_tab)))
    random.shuffle(indices)

    match args.scenario:
        case "baseline": ### Baseline Scenario ###
            d0_imgs = [ds_imgs[j] for j in indices[:BASELINE_SIZE]]
            d0_tab = ds_tab.iloc[indices[:BASELINE_SIZE]]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_baseline.h5"

            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_idxs = indices[BASELINE_SIZE + i*BATCH_SIZE : BASELINE_SIZE + (i+1)*BATCH_SIZE]
                    batch_imgs = [ds_imgs[j] for j in batch_idxs]
                    batch_tab = ds_tab.iloc[indices[BASELINE_SIZE + i*BATCH_SIZE : BASELINE_SIZE + (i+1)*BATCH_SIZE]]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)
        
        case "biased": ### Biased Scenario ###
            caucasian_indices = ds_tab[ds_tab["ethnicity"] == "White"].index.tolist()
            non_caucasian_indices = ds_tab[ds_tab["ethnicity"] != "White"].index.tolist()

            young_indices = ds_tab[ds_tab["age"] < 30].index.tolist()
            old_indices = ds_tab[ds_tab["age"] >= 30].index.tolist()

            # database D0: balanced mix of all classes but mostly young and caucasian
            d0_indices = random.sample(young_indices, int(BASELINE_SIZE * 0.5)) + random.sample(old_indices, int(BASELINE_SIZE * 0.2)) + random.sample(caucasian_indices, int(BASELINE_SIZE * 0.2)) + random.sample(non_caucasian_indices, int(BASELINE_SIZE * 0.1))
            d0_imgs = [ds_imgs[j] for j in d0_indices]
            d0_tab = ds_tab.iloc[d0_indices]

            # age in batches should become older
            # Exclude d0 indices to avoid data leakage/duplication
            batch_pool_indices = [idx for idx in old_indices if idx not in d0_indices]
            sorted_age_indices = sorted(batch_pool_indices, key=lambda x: ds_tab.loc[x, "age"])
            age_index_len = len(sorted_age_indices)
            age_batch_size = age_index_len // NUM_BATCHES

            # every 5 batches we introduce a bias towards
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[5::5] = 1  # Introduce bias every 5 batches skipping the first batch

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_biased.h5"

            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_age_indices = sorted_age_indices[i*age_batch_size : (i+1)*age_batch_size]
                    random.shuffle(batch_age_indices)

                    if batch_seeded[i] == 1: # introduce bias
                        if random.random() < 0.5:
                            # ethnicity bias
                            batch_indices = batch_age_indices[:BATCH_SIZE]
                            if random.random() < 0.5:
                                batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "ethnicity"] == "White"]
                            else:
                                batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "ethnicity"] != "White"]
                        else: # gender bias
                            batch_indices = batch_age_indices[:BATCH_SIZE]
                            if random.random() < 0.5:
                                batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "gender"] == "Male"]
                            else:
                                batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "gender"] == "Female"]
                    else: # no bias
                        batch_indices = batch_age_indices[:BATCH_SIZE]

                    batch_imgs = [ds_imgs[j] for j in batch_indices]
                    batch_tab = ds_tab.iloc[batch_indices]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)
        
        case "transformed": ### Scenario with patterns preserved but transformed marginals ###
            # database D0: balanced mix of all classes
            d0_imgs = [ds_imgs[j] for j in indices[:BASELINE_SIZE]]
            d0_tab = ds_tab.iloc[indices[:BASELINE_SIZE]]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_transformed.h5"

            # every 5 batches we introduce transformations
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[5::5] = 1  # Introduce transformations every 5 batches skipping the first batch

            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_indices = indices[BASELINE_SIZE + i*BATCH_SIZE : BASELINE_SIZE + (i+1)*BATCH_SIZE]

                    if batch_seeded[i] == 1: # introduce transformations
                        r = random.choice(["greyscale", "noise", "age_offset"])
                        match r:
                            case "greyscale":
                                batch_imgs = [ds_imgs[j] for j in batch_indices]
                                batch_imgs = [np.mean(img, axis=2).astype(np.uint8) for img in batch_imgs]  # Convert to grayscale but keep as 3-channel by stacking
                                batch_imgs = [np.stack([img]*3, axis=-1) for img in batch_imgs]  # Stack to make it 3-channel again
                                batch_tab = ds_tab.iloc[batch_indices]
                            case "noise":
                                batch_imgs = [ds_imgs[j] for j in batch_indices]
                                noise = np.random.normal(0, 25, batch_imgs[0].shape).astype(np.uint8)
                                batch_imgs = [np.clip(img + noise, 0, 255).astype(np.uint8) for img in batch_imgs]
                                batch_tab = ds_tab.iloc[batch_indices]
                            case "age_offset":
                                batch_imgs = [ds_imgs[j] for j in batch_indices]
                                batch_tab = ds_tab.iloc[batch_indices].copy()
                                batch_tab["age"] = batch_tab["age"] + 20  # Add an offset to the age column to create an anomalous pattern
                                batch_tab["age"] = batch_tab["age"].clip(0, 116)  # Clip age to valid range
                    
                    else: # no anomalies
                        batch_imgs = [ds_imgs[j] for j in batch_indices]
                        batch_tab = ds_tab.iloc[batch_indices]
                    
                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)