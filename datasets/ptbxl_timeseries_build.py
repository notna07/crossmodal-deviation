# Description: Script for downloading and building the PTB-XL timeseries dataset for the experiments in the paper.

# Author: Francesco De Luca & Anton D. Lautrup
# Date: 27-05-2026

import os, ast
import random
import requests
import concurrent
import wfdb
import h5py

import numpy as np
import pandas as pd

from pathlib import Path

import argparse


chosen_channel = 0
physionet_base_url = "https://physionet.org/files/ptb-xl/1.0.3/"


def download_wfdb_file(task_info, temp_dir):
    """Downloads a specific file extension (.dat or .hea) from PhysioNet."""
    relative_path, extension = task_info

    # Extract just the filename (e.g., '00001_lr') from the full path
    filename = relative_path.split("/")[-1]
    local_filename = filename + extension
    # Save all files directly in local_download_dir (not in subdirectories)
    local_file_path = os.path.join(temp_dir, local_filename)
    
    # Check if the file is already downloaded to skip redundant requests
    if os.path.exists(local_file_path):
        return f"Skipped: {local_filename} (Already exists)"

    # Build the full download target URL using forward slashes (as required by HTTP)
    # e.g., https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00001_lr.dat
    target_url = f"{physionet_base_url}{relative_path}{extension}"

    try:
        response = requests.get(target_url, timeout=15)
        if response.status_code == 200:
            with open(local_file_path, "wb") as f:
                f.write(response.content)
            return f"Downloaded: {local_filename}"
        else:
            return (
                f"Failed: {local_filename} (HTTP Status {response.status_code})"
            )
    except Exception as e:
        return f"Error downloading {local_filename}: {str(e)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dummy multimodal dataset with tabular data, images, and time-series elements.")
    parser.add_argument("--split_fraction", type=float, default=0.8, help="Fraction of data to use for training/testing.")
    parser.add_argument("--max_series_length", type=int, default=1000, help="Cut the time-series data if longer than this.")
    parser.add_argument("--reduction_factor", type=int, default=1, help="Reduce the number of records by this factor for faster testing (e.g., 10 means use only 1/10th of the data).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save generated dataset.")
    args = parser.parse_args()
    
    SPLIT_FRACTION = args.split_fraction
    MAX_SERIES_LENGTH = args.max_series_length
    REDUCTION_FACTOR = args.reduction_factor
    SEED       = args.seed
    OUTPUT_DIR = Path(args.output_dir)

    # Create a temporary directory to store downloaded files
    temp_dir = Path(".ptbxl_data")
    os.makedirs(temp_dir, exist_ok=True)

    file_path = temp_dir / "ptbxl_database.csv"

    if not os.path.exists(file_path):
        print(f"Downloading ptbxl_database.csv...")
        url = physionet_base_url + "ptbxl_database.csv"
        r = requests.get(url)
        with open(file_path, "wb") as f:
            f.write(r.content)
    
    # Reading the CSV file and recording the relevant metadata for the selected records
    df_real_tabular = pd.read_csv(file_path)
    filter_condition = df_real_tabular["filename_lr"].str.contains("records100/(0000|0100)", na=False)
    df_tabular = df_real_tabular[filter_condition].copy()
    df_tabular =  df_tabular[['ecg_id', 'age', 'sex', 'weight', 'device', 'scp_codes', 'filename_lr']].dropna()
    df_tabular["scp_codes"] = df_tabular["scp_codes"].apply(ast.literal_eval)
    df_tabular["device"] = df_tabular["device"].astype("category")

    df_tabular["device"] = df_tabular["device"].cat.codes
    df_tabular["age"] = df_tabular["age"].replace(300, 90)
    keywords = set(key for d in df_tabular["scp_codes"] for key in d.keys())
    for keyword in keywords:
        df_tabular[keyword] = [scp_codes[keyword] if keyword in scp_codes else 0 for scp_codes in df_tabular.scp_codes]

    # Downloading the .dat and .hea files for the selected records
    download_tasks = []
    for path in df_tabular["filename_lr"]:
        download_tasks.append((path, ".dat"))
        download_tasks.append((path, ".hea"))

    print( f"Starting download of {len(download_tasks)} target files into '{temp_dir}'...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(download_wfdb_file, download_tasks, [temp_dir]*len(download_tasks)))

    print("Process finished! Your DataFrame is ready and files are downloaded.\n")

    # Building the time-series DataFrame by reading the downloaded .dat files using wfdb
    time_series_matrix, actual_ecg_ids = [], []
    for _, row in df_tabular.iterrows():
        # Extract just the filename (e.g., '00001_lr') from the full path
        file_core_name = row["filename_lr"].split("/")[-1]
        record_path = os.path.join(temp_dir, file_core_name)

        # Verify both the .dat and .hea files exist before parsing
        if os.path.exists(record_path + ".hea") and os.path.exists(
            record_path + ".dat"
        ):
            # Read the binary signal using wfdb
            signals, fields = wfdb.rdsamp(record_path)

            # Isolate the second channel (Index 1 -> Lead II)
            second_channel_signal = signals[:, 1]

            time_series_matrix.append(second_channel_signal)
            actual_ecg_ids.append(row["ecg_id"])
        else:
            print(f"Warning: Files for {file_core_name} not found in directory.")
    
    if REDUCTION_FACTOR > 1:
        time_series_matrix = [signal[::REDUCTION_FACTOR] for signal in time_series_matrix]    

    if not time_series_matrix:
        raise RuntimeError(
            "No ECG signals were loaded. Check download/connectivity and file availability in .ptbxl_data."
        )
    
    df_tabular = df_tabular[df_tabular["ecg_id"].isin(actual_ecg_ids)].reset_index(drop=True)
    print(f"Filtered tabular data: kept {len(df_tabular)} rows (removed {len(df_real_tabular[df_real_tabular['filename_lr'].str.contains('records100/(0000|0100)', na=False)]) - len(df_tabular)} rows with missing files)")

    # Ensure each record has the same length before DataFrame creation.
    # We truncate to MAX_SERIES_LENGTH and zero-pad shorter records if needed.
    normalized_time_series = []
    for signal in time_series_matrix:
        clipped = signal[:MAX_SERIES_LENGTH]
        if len(clipped) < MAX_SERIES_LENGTH:
            clipped = np.pad(clipped, (0, MAX_SERIES_LENGTH - len(clipped)), mode="constant")
        normalized_time_series.append(clipped)

    # Define sequential columns: t_0, t_1, ..., t_999 (10 seconds @ 100Hz = 1000 points)
    num_datapoints = MAX_SERIES_LENGTH
    column_names = [f"t_{i}" for i in range(num_datapoints)]

    df_timeseries = pd.DataFrame(normalized_time_series, columns=column_names)
    df_timeseries.insert(0, "ecg_id", actual_ecg_ids)

    # Split the dataset into training and testing sets based on the specified fraction
    train_size = int(len(df_tabular) * SPLIT_FRACTION)
    indexes = df_tabular.index.tolist()
    random_state = np.random.RandomState(seed=SEED)

    random_state.shuffle(indexes)
    train_indexes = indexes[:train_size]
    test_indexes = indexes[train_size:]
    df_tabular_train = df_tabular.loc[train_indexes].reset_index(drop=True).sort_values(by="ecg_id").reset_index(drop=True)
    df_tabular_test = df_tabular.loc[test_indexes].reset_index(drop=True).sort_values(by="ecg_id").reset_index(drop=True)

    # Ensure that the time-series DataFrame is aligned with the tabular DataFrame by filtering based on 'ecg_id'
    df_timeseries_train = df_timeseries[df_timeseries["ecg_id"].isin(df_tabular_train["ecg_id"])].sort_values(by="ecg_id").reset_index(drop=True)
    df_timeseries_test = df_timeseries[df_timeseries["ecg_id"].isin(df_tabular_test["ecg_id"])].sort_values(by="ecg_id").reset_index(drop=True)

    # Check alignment between tabular and time-series
    assert len(df_tabular_train) == len(df_timeseries_train), \
        f"Train set misalignment: {len(df_tabular_train)} tabular rows vs {len(df_timeseries_train)} time-series rows"
    assert len(df_tabular_test) == len(df_timeseries_test), \
        f"Test set misalignment: {len(df_tabular_test)} tabular rows vs {len(df_timeseries_test)} time-series rows"

    h5_path = OUTPUT_DIR / "ptbxl_timeseries.h5"
    with h5py.File(h5_path, "w") as f:
        # 1. Tabular Data (Shape: 794, 65)
        tabular_group = f.create_group("tabular")
        tabular_group.create_dataset(
            "train",
            data=df_tabular_train.drop(["ecg_id", "scp_codes", "filename_lr", "device"], axis=1).values,
            compression="gzip",
            compression_opts=4
        )
        tabular_group.create_dataset(
            "test",
            data=df_tabular_test.drop(["ecg_id", "scp_codes", "filename_lr", "device"], axis=1).values,
            compression="gzip",
            compression_opts=4
        )
        tabular_group.create_dataset(
            "columns",
            data=np.array(df_tabular_train.drop(["ecg_id", "scp_codes", "filename_lr", "device"], axis=1).columns, dtype="S"),
            compression="gzip",
            compression_opts=4
        )

        # 2. Time-Series Data (Shape: 794, 1001)
        series_group = f.create_group("time_series")
        series_group.create_dataset(
            "train",
            data=df_timeseries_train.drop(["ecg_id"], axis=1).values,
            compression="gzip",
            compression_opts=4
        )
        series_group.create_dataset(
            "test",
            data=df_timeseries_test.drop(["ecg_id"], axis=1).values,
            compression="gzip",
            compression_opts=4
        )
    
    # Clean up temporary directory after processing
    for file in temp_dir.glob("*"):
        file.unlink()
    temp_dir.rmdir()

    print(f"Saved to {h5_path}")
    print(f"  Structure:")
    print(f"    /tabular/         - Contains the tabular data view")
    print(f"        /columns      - Names of the tabular features (shape: [65])")
    print(f"        /train        - Training set tabular data (shape: [{train_size}, 65])")
    print(f"        /test         - Testing set tabular data (shape: [{len(df_tabular_test)}, 65])")
    print(f"    /time_series/     - Contains the time-series data view")
    print(f"        /train        - Training set time-series data (shape: [{train_size}, {num_datapoints}])")
    print(f"        /test         - Testing set time-series data (shape: [{len(df_timeseries_test)}, {num_datapoints}])")