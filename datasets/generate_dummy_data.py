# Description: This script generates simple multimodal dataset with tabular features, matching images 
# and time-series elements, where the relationships between them are known by design.

# This gives us a ground truth we can use to test whether our evaluation
# framework correctly detects cross-modal relationships.

# Author: Mads B. Nielsen & Anton D. Lautrup
# Date: 05-05-2026

import h5py

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dummy multimodal dataset with tabular data, images, and time-series elements.")
    parser.add_argument("--n_samples", type=int, default=128, help="Number of samples to generate.")
    parser.add_argument("--image_size", type=int, default=128, help="Size of generated images (square).")
    parser.add_argument("--n_timepoints", type=int, default=64, help="Number of time points for time-series data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save generated dataset.")
    args = parser.parse_args()

    N_SAMPLES  = args.n_samples
    IMAGE_SIZE = args.image_size
    N_TIMEPOINTS = args.n_timepoints
    SEED       = args.seed
    OUTPUT_DIR = Path(args.output_dir)

    # --- Generate tabular data ---
    rng = np.random.default_rng(SEED)

    # T1 and T2: correlated normal dist. 
    mean = [50, 50]
    cov = [[100, 70],
        [70,  100]]

    t1_t2 = rng.multivariate_normal(mean, cov, size=N_SAMPLES)

    # T3, T4: independent uniforms in [0, 1]
    t3 = rng.uniform(0, 1, size=N_SAMPLES)
    t4 = rng.uniform(0, 1, size=N_SAMPLES)

    # T5: independent noise
    t5 = rng.standard_normal(size=N_SAMPLES)

    df = pd.DataFrame({
        "T1": t1_t2[:, 0],
        "T2": t1_t2[:, 1],
        "T3": t3,
        "T4": t4,
        "T5": t5
    })

    # --- Generate images based on tabular data ---
    rng2 = np.random.default_rng(SEED + 1)

    # Radius: T1 -> [10, 40] pixels
    t1_clipped = np.clip(df["T1"].values, 20, 80)
    circle_radius = 10 + (t1_clipped - 20) / 60 * 30

    # Brightness: T1 + noise -> [80, 255]
    brightness_noise = rng2.normal(0, 5, size=N_SAMPLES)
    t1_noisy = np.clip(df["T1"].values + brightness_noise, 20, 80)
    circle_brightness = 80 + (t1_noisy - 20) / 60 * 175

    # Hue: T3 * T4 -> [0, 300] degrees
    circle_hue = (df["T3"].values * df["T4"].values) * 300

    # --- Render images into numpy array ---
    images = np.zeros((N_SAMPLES, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    for i in range(N_SAMPLES):
        # Dark background
        img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (10, 10, 10))
        draw = ImageDraw.Draw(img)

        # Circle centered in image
        cx, cy = IMAGE_SIZE // 2, IMAGE_SIZE // 2
        r = int(circle_radius[i])
        bbox = [cx - r, cy - r, cx + r, cy + r]

        # HSV to RGB color conversion
        h = int(circle_hue[i] * 255 / 360)
        s = 200
        v = int(circle_brightness[i])
        hsv_pixel = Image.new("HSV", (1, 1), (h, s, v))
        rgb_color = hsv_pixel.convert("RGB").getpixel((0, 0))

        draw.ellipse(bbox, fill=rgb_color)

        images[i] = np.array(img)

    # --- Generate time-series data based on tabular data ---
    rng3 = np.random.default_rng(SEED + 2)

    # Amplitude: T2 -> [0, 3]
    t2_clipped = np.clip(df["T2"].values, 20, 80)
    series_amplitude = (t2_clipped - 20) / 60 * 3

    # Frequency: T2 * T4 -> [0.1, 1] Hz
    t2_t4 = t2_clipped * df["T4"].values
    series_frequency = 0.1 + t2_t4 / 60 * 0.9

    # Phase: T5 -> [-10, 10]
    series_phase = (df["T5"].values - df["T5"].values.min()) / (df["T5"].values.max() - df["T5"].values.min()) * 20 - 10

    # --- Generate time-series data ---
    series = np.zeros((N_SAMPLES, N_TIMEPOINTS), dtype=np.float32)

    for i in range(N_SAMPLES):
        t = np.linspace(0, 10, N_TIMEPOINTS)
        signal = series_amplitude[i] * np.sin(2 * np.pi * series_frequency[i] * t + series_phase[i])
        noise = rng3.normal(0, 0.1, size=N_TIMEPOINTS)
        series[i] = signal + noise

    # --- Save to HDF5 file ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    h5_path = OUTPUT_DIR / "multimodal_dataset.h5"

    with h5py.File(h5_path, "w") as f:
        # Tabular data
        tabular_grp = f.create_group("tabular")
        tabular_grp.create_dataset("T1", data=df["T1"].values)
        tabular_grp.create_dataset("T2", data=df["T2"].values)
        tabular_grp.create_dataset("T3", data=df["T3"].values)
        tabular_grp.create_dataset("T4", data=df["T4"].values)
        tabular_grp.create_dataset("T5", data=df["T5"].values)

        # Images as numpy array
        f.create_dataset("images", data=images, compression="gzip", compression_opts=4)

        # Image ground truth features
        gt_grp = f.create_group("image_features")
        gt_grp.create_dataset("I1", data=circle_radius)
        gt_grp.create_dataset("I2", data=circle_brightness)
        gt_grp.create_dataset("I3", data=circle_hue)

        # Time-series data
        f.create_dataset("time_series", data=series, compression="gzip", compression_opts=4)

        # Time-series ground truth features
        ts_gt_grp = f.create_group("time_series_features")
        ts_gt_grp.create_dataset("S1", data=series_amplitude)
        ts_gt_grp.create_dataset("S2", data=series_frequency)
        ts_gt_grp.create_dataset("S3", data=series_phase)


    print(f"Saved to {h5_path}")
    print(f"  Structure:")
    print(f"    /tabular/         - T1, T2, T3, T4, T5 (shape: {(N_SAMPLES,)})")
    print(f"    /images           - RGB image array (shape: {images.shape})")
    print(f"    /image_features/  - I1 (circle_radius), I2 (circle_brightness), I3 (circle_hue) (shape: {(N_SAMPLES,)})")
    print(f"    /time_series      - Time-series data (shape: {series.shape})")
    print(f"    /time_series_features/ - S1 (series_amplitude), S2 (series_frequency), S3 (series_phase) (shape: {(N_SAMPLES,)})")