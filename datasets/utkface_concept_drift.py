# Description: File to build the UTKFace datasets for the concept drift experiments.
# We various versions of the dataset with different types of concept drift, and save them in HDF5 format.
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
            
def apply_anomaly_to_batch(batch_imgs, batch_tab, anomaly_type):
    """Apply a specific anomaly to a batch of images and their corresponding tabular data"""
    # Reset index to make it positional (0-based) for consistent indexing
    batch_tab = batch_tab.reset_index(drop=True)
    
    match anomaly_type:
        case "female":
            # Now indices are positional (0, 1, 2, ...)
            batch_positions = batch_tab[batch_tab["gender"] == "Female"].index.tolist()
            batch_imgs = [batch_imgs[i] for i in batch_positions]
            batch_tab = batch_tab.iloc[batch_positions]
        case "male":
            batch_positions = batch_tab[batch_tab["gender"] == "Male"].index.tolist()
            batch_imgs = [batch_imgs[i] for i in batch_positions]
            batch_tab = batch_tab.iloc[batch_positions]
        case "non-caucasian":
            batch_positions = batch_tab[batch_tab["ethnicity"] != "White"].index.tolist()
            batch_imgs = [batch_imgs[i] for i in batch_positions]
            batch_tab = batch_tab.iloc[batch_positions]
        case "caucasian":
            batch_positions = batch_tab[batch_tab["ethnicity"] == "White"].index.tolist()
            batch_imgs = [batch_imgs[i] for i in batch_positions]
            batch_tab = batch_tab.iloc[batch_positions]
        case "row_anomaly":
            # Introduce a row anomaly by randomly shuffling a percentage of the rows in the tabular data (but not the images, creating a mismatch)
            percentage = 0.3
            num_rows_to_shuffle = int(len(batch_tab) * percentage)
            shuffle_indices = np.random.choice(len(batch_tab), size=num_rows_to_shuffle, replace=False)
            # Extract the rows to shuffle and shuffle them in-place
            rows_to_shuffle = batch_tab.iloc[shuffle_indices].copy()
            rows_to_shuffle = rows_to_shuffle.sample(frac=1, ignore_index=False)
            # Reassign with proper dtype compatibility
            batch_tab.iloc[shuffle_indices] = rows_to_shuffle.astype(batch_tab.dtypes).values            
        case "greyscale":
            # Convert to grayscale and replicate back to 3-channel
            batch_imgs = [np.repeat(np.mean(img, axis=2, keepdims=True), 3, axis=2).astype(np.uint8) for img in batch_imgs]
        case "noise":
            noise = np.random.normal(0, 25, batch_imgs[0].shape).astype(np.uint8)
            batch_imgs = [np.clip(img + noise, 0, 255).astype(np.uint8) for img in batch_imgs]
        case "age_offset":
            # Explicitly convert to numeric, apply offset, and cast to int
            batch_tab["age"] = pd.to_numeric(batch_tab["age"], errors="coerce")
            batch_tab["age"] = (batch_tab["age"] + 20).clip(0, 116).astype(int)
        case "mirror":
            batch_imgs = [np.fliplr(img) for img in batch_imgs]
    
    return batch_imgs, batch_tab


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate UTKFace dataset with concept drift scenarios for streaming anomaly detection experiments.")
    parser.add_argument("--scenario", type=str, choices=["baseline", "age_drift", "biased", "anomalies", "multiple" ,"transformed"], default="baseline", help="Type of concept drift scenario to generate.")
    parser.add_argument("--database_size", type=int, default=3000, help="Number of samples in the 'database'.")
    parser.add_argument("--batch_size", type=int, default=100, help="Number of samples in each batch after the 'database'.")
    parser.add_argument("--num_batches", type=int, default=10, help="Number of batches to generate after the 'database'.")
    parser.add_argument("--anomaly_frequency", type=int, default=4, help="Frequency of anomalous batches (e.g., every 4 batches). Only relevant for 'biased' and 'multiple' scenarios.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save generated dataset.")
    args = parser.parse_args()

    NUM_BATCHES = args.num_batches
    BATCH_SIZE = args.batch_size
    BASELINE_SIZE = args.database_size
    FREQ       = args.anomaly_frequency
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
            
            # We can use the remaining indices for the batches
            buffer_size = (len(ds_tab) - len(d0_tab)) // NUM_BATCHES
            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    candidate_indecies = indices[BASELINE_SIZE + i*buffer_size : BASELINE_SIZE + (i+1)*buffer_size]
                    random.shuffle(candidate_indecies)

                    # cut the selected indices to the batch size
                    batch_idxs = candidate_indecies[:BATCH_SIZE]
                    batch_imgs = [ds_imgs[j] for j in batch_idxs]
                    batch_tab = ds_tab.iloc[batch_idxs]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)

        case "age_drift": ### Age Drift Scenario ###
            # database D0: balanced mix of all classes but mostly young
            young_indices = ds_tab[ds_tab["age"] < 30].index.tolist()
            old_indices = ds_tab[ds_tab["age"] >= 30].index.tolist()

            # database D0: balanced mix of all classes but mostly young
            d0_indices = random.sample(young_indices, int(BASELINE_SIZE * 0.8)) + random.sample(old_indices, int(BASELINE_SIZE * 0.2))
            
            d0_imgs = [ds_imgs[j] for j in d0_indices]
            d0_tab = ds_tab.iloc[d0_indices]

            # Exclude d0 indices to avoid data leakage/duplication
            batch_pool_indices = [idx for idx in old_indices if idx not in d0_indices]
            sorted_age_indices = sorted(batch_pool_indices, key=lambda x: ds_tab.loc[x, "age"])
            age_index_len = len(sorted_age_indices)
            age_batch_size = age_index_len // NUM_BATCHES

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_age_drift.h5"
            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_indices = sorted_age_indices[i*age_batch_size : (i+1)*age_batch_size]
                    random.shuffle(batch_indices)

                    batch_imgs = [ds_imgs[j] for j in batch_indices[:BATCH_SIZE]]
                    batch_tab = ds_tab.iloc[batch_indices[:BATCH_SIZE]]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)
        
        case "biased": ### Biased Drift Scenario ###
            female_indices = ds_tab[ds_tab["gender"] == "Female"].index.tolist()
            male_indices = ds_tab[ds_tab["gender"] == "Male"].index.tolist()
            caucasian_indices = ds_tab[ds_tab["ethnicity"] == "White"].index.tolist()
            non_caucasian_indices = ds_tab[ds_tab["ethnicity"] != "White"].index.tolist()

            young_indices = ds_tab[ds_tab["age"] < 30].index.tolist()
            old_indices = ds_tab[ds_tab["age"] >= 30].index.tolist()

            # database D0: balanced mix of all classes but mostly young and caucasian
            d0_indices = random.sample(young_indices, int(BASELINE_SIZE * 0.4)) + random.sample(old_indices, int(BASELINE_SIZE * 0.3)) + random.sample(caucasian_indices, int(BASELINE_SIZE * 0.2)) + random.sample(non_caucasian_indices, int(BASELINE_SIZE * 0.1))
            d0_imgs = [ds_imgs[j] for j in d0_indices]
            d0_tab = ds_tab.iloc[d0_indices]

            # Exclude d0 indices to avoid data leakage/duplication
            batch_pool_indices = [idx for idx in indices if idx not in d0_indices]
            random.shuffle(batch_pool_indices)
            buffer_size = (len(ds_tab) - len(batch_pool_indices)) // NUM_BATCHES

            # Every FREQ batches we introduce an anomaly by biasing towards a specific subgroup
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[FREQ-1::FREQ] = 1 
            anomalies = ["female", "male", "non-caucasian", "caucasian"]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_biased.h5"
            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_indices = batch_pool_indices[i*buffer_size : (i+1)*buffer_size]

                    batch_imgs = [ds_imgs[j] for j in batch_indices]
                    batch_tab = ds_tab.iloc[batch_indices]

                    # Introduce an anomalous batch in every FREQth batch
                    if batch_seeded[i] == 1:
                        anomal_idx = (i-(FREQ-1)) // FREQ  # Cycle through anomalies in a deterministic way for reproducibility
                        r = anomalies[anomal_idx % len(anomalies)]

                        batch_imgs, batch_tab = apply_anomaly_to_batch(batch_imgs, batch_tab, r)

                    batch_imgs = batch_imgs[:BATCH_SIZE]
                    batch_tab = batch_tab.iloc[:BATCH_SIZE]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)

        case "anomalies": ### Scenario with different kinds of anomalies ###

            # database D0: balanced mix of all classes
            d0_indices = random.sample(indices, BASELINE_SIZE)
            d0_imgs = [ds_imgs[j] for j in d0_indices]
            d0_tab = ds_tab.iloc[d0_indices]

            # Exclude d0 indices to avoid data leakage/duplication
            batch_pool_indices = [idx for idx in indices if idx not in d0_indices]
            random.shuffle(batch_pool_indices)
            buffer_size = (len(ds_tab) - len(batch_pool_indices)) // NUM_BATCHES

            # Every FREQ batches we introduce an anomaly by biasing towards a specific subgroup
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[FREQ-1::FREQ] = 1 
            anomalies = ["greyscale", "row_anomaly", "female", "age_offset"]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_anomalies.h5"

            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_indices = batch_pool_indices[i*buffer_size : (i+1)*buffer_size]

                    batch_imgs = [ds_imgs[j] for j in batch_indices]
                    batch_tab = ds_tab.iloc[batch_indices]

                    # Introduce an anomalous batch in every FREQth batch
                    if batch_seeded[i] == 1:
                        anomal_idx = (i-(FREQ-1)) // FREQ  # Cycle through anomalies in a deterministic way for reproducibility
                        r = anomalies[anomal_idx % len(anomalies)]

                        batch_imgs, batch_tab = apply_anomaly_to_batch(batch_imgs, batch_tab, r)

                    batch_imgs = batch_imgs[:BATCH_SIZE]
                    batch_tab = batch_tab.iloc[:BATCH_SIZE]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)


        case "multiple": ### Multiple Drift Scenario ###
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

            # Every FREQ batches we introduce an anomaly by biasing towards a specific subgroup
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[FREQ-1::FREQ] = 1 
            anomalies = ["greyscale", "row_anomaly", "female", "age_offset"]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_multiple.h5"

            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_age_indices = sorted_age_indices[i*age_batch_size : (i+1)*age_batch_size]
                    random.shuffle(batch_age_indices)

                    # if batch_seeded[i] == 1: # introduce bias
                    #     cs = ["female", "male", "non-white"]
                    #     r = cs[i % len(cs)]  # Cycle through biases in a deterministic way for reproducibility
                    #     match r:
                    #         case "female":
                    #             batch_indices = batch_age_indices[:BATCH_SIZE]
                    #             batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "gender"] == "Female"]
                    #         case "male":
                    #             batch_indices = batch_age_indices[:BATCH_SIZE]
                    #             batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "gender"] == "Male"]
                    #         case "non-white":
                    #             batch_indices = batch_age_indices[:BATCH_SIZE]
                    #             batch_indices = [idx for idx in batch_indices if ds_tab.loc[idx, "ethnicity"] != "White"]
                    # else: # no bias
                    #     batch_indices = batch_age_indices[:BATCH_SIZE]

                    batch_imgs = [ds_imgs[j] for j in batch_age_indices]
                    batch_tab = ds_tab.iloc[batch_age_indices]

                    if batch_seeded[i] == 1:
                        anomal_idx = (i-(FREQ-1)) // FREQ  # Cycle through anomalies in a deterministic way for reproducibility
                        r = anomalies[anomal_idx % len(anomalies)]

                        batch_imgs, batch_tab = apply_anomaly_to_batch(batch_imgs, batch_tab, r)

                    batch_imgs = batch_imgs[:BATCH_SIZE]
                    batch_tab = batch_tab.iloc[:BATCH_SIZE]

                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)
        
        case "transformed": ### Scenario with patterns preserved but transformed marginals ###
            # database D0: balanced mix of all classes
            d0_imgs = [ds_imgs[j] for j in indices[:BASELINE_SIZE]]
            d0_tab = ds_tab.iloc[indices[:BASELINE_SIZE]]

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            h5_path = OUTPUT_DIR / "utkface_transformed.h5"

            # Every FREQ batches we introduce an anomaly by biasing towards a specific subgroup
            batch_seeded = np.zeros(NUM_BATCHES, dtype=int)
            batch_seeded[FREQ-1::FREQ] = 1 
            anomalies = ["greyscale", "mirror", "age_offset"]

            buffer_size = (len(ds_tab) - len(d0_tab)) // NUM_BATCHES
            with h5py.File(h5_path, "w") as f:
                database = f.create_group("d0")
                database.create_dataset("images", data=d0_imgs, compression="gzip", compression_opts=9)
                save_table_to_group(database, d0_tab)

                for i in range(NUM_BATCHES):
                    batch_indices = indices[BASELINE_SIZE + i*buffer_size : BASELINE_SIZE + (i+1)*buffer_size]
                    random.shuffle(batch_indices)

                    batch_imgs = [ds_imgs[j] for j in batch_indices]
                    batch_tab = ds_tab.iloc[batch_indices]

                    if batch_seeded[i] == 1:
                        anomal_idx = (i-(FREQ-1)) // FREQ  # Cycle through anomalies in a deterministic way for reproducibility
                        r = anomalies[anomal_idx % len(anomalies)]

                        batch_imgs, batch_tab = apply_anomaly_to_batch(batch_imgs, batch_tab, r)

                    batch_imgs = batch_imgs[:BATCH_SIZE]
                    batch_tab = batch_tab.iloc[:BATCH_SIZE]

                    # if batch_seeded[i] == 1: # introduce transformations
                    #     # r = random.choice(["mirror", "greyscale", "age_offset"])
                    #     cs = ["mirror", "greyscale", "age_offset"]
                    #     r = cs[i % len(cs)]  # Cycle through transformations in a deterministic way for reproducibility
                    #     match r:
                    #         case "greyscale":
                    #             batch_imgs = [ds_imgs[j] for j in batch_indices]
                    #             batch_imgs = [np.mean(img, axis=2).astype(np.uint8) for img in batch_imgs]  # Convert to grayscale but keep as 3-channel by stacking
                    #             batch_imgs = [np.stack([img]*3, axis=-1) for img in batch_imgs]  # Stack to make it 3-channel again
                    #             batch_tab = ds_tab.iloc[batch_indices]
                    #         case "noise":
                    #             batch_imgs = [ds_imgs[j] for j in batch_indices]
                    #             noise = np.random.normal(0, 25, batch_imgs[0].shape).astype(np.uint8)
                    #             batch_imgs = [np.clip(img + noise, 0, 255).astype(np.uint8) for img in batch_imgs]
                    #             batch_tab = ds_tab.iloc[batch_indices]
                    #         case "age_offset":
                    #             batch_imgs = [ds_imgs[j] for j in batch_indices]
                    #             batch_tab = ds_tab.iloc[batch_indices].copy()
                    #             # Explicitly convert to numeric, apply offset, and cast to int
                    #             batch_tab["age"] = pd.to_numeric(batch_tab["age"], errors="coerce")
                    #             batch_tab["age"] = (batch_tab["age"] + 20).clip(0, 116).astype(int)
                    #         case "mirror":
                    #             batch_imgs = [ds_imgs[j] for j in batch_indices]
                    #             batch_imgs = [np.fliplr(img) for img in batch_imgs]
                    #             batch_tab = ds_tab.iloc[batch_indices]
                    
                    # else: # no anomalies
                    #     batch_imgs = [ds_imgs[j] for j in batch_indices]
                    #     batch_tab = ds_tab.iloc[batch_indices]
                    
                    batch_group = f.create_group(f"b{i}")
                    batch_group.create_dataset("images", data=batch_imgs, compression="gzip", compression_opts=9)
                    save_table_to_group(batch_group, batch_tab)

    # print(f"Saved to {h5_path}")
    # print(f"  Structure:")
    # print(f"    /d0/              - Contains the 'database' items")
    # print(f"        /images       - Images in the database")
    # print(f"        /columns      - Column headers of the tabular data view")
    # print(f"        /[col_name_1] - The columns are individually saved")
    # print(f"        /...")
    # print(f"    /b0/              - Contains the items for the zeroth batch")
    # print(f"        /...          - Image and tabular sub-categories as above")
    # print(f"    ...               - Following batches")