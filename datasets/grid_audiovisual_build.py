# Description: Script for downloading and building a GRID audiovisual dataset (mouth ROI + audio) in HDF5 format.
# Author: Anton D. Lautrup
# Date: 19-11-2026

"""
Build an HDF5 dataset of mouth-ROI videos + audio tracks from the GRID corpus.

Steps
  1. Download audio + video archives for the chosen speakers.
  2. Extract the archives into a local folder.
  3. For every clip: detect the face with dlib, locate the mouth with the
     68-point landmark model, crop a fixed-size ROI around the (smoothed)
     mouth centre.
  4. Store the mouth ROI frames and the audio waveform in one HDF5 file:

       grid_audiovisual.h5
         /audio_tracks/s1/<clip_id>   int16 waveform   (attrs: sample_rate)
         /audio_tracks/s2/<clip_id>
         /videos/s1/<clip_id>         uint8 (T, H, W)  (attrs: fps)
         /videos/s2/<clip_id>

Install:
    pip install requests tqdm numpy scipy h5py opencv-python dlib

Usage:
    python build_grid_h5.py --speakers 1 2 --workdir data --out grid_audiovisual.h5
    python build_grid_h5.py --every-n 10        # only every 10th clip (~100 per speaker)
    python build_grid_h5.py --delete-downloads  # remove archives when finished
"""
import argparse
import bz2
import logging
import shutil
import tarfile
import zipfile
from pathlib import Path

import cv2
import dlib
import h5py
import numpy as np
import requests
from scipy.io import wavfile
from tqdm import tqdm

log = logging.getLogger("grid")

BASE = "https://spandh.dcs.shef.ac.uk/gridcorpus"
# URL patterns follow the GRID site's layout. If the site changes, adjust here.
AUDIO_URL = BASE + "/s{n}/audio/s{n}.tar"
VIDEO_URL = {
    "normal": BASE + "/s{n}/video/s{n}.mpg_vcd.zip",   # 360x288
    "high": BASE + "/s{n}/video/s{n}.mpg_6000.tar",    # 720x576
}
LANDMARK_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MOUTH_IDX = range(48, 68)  # mouth landmarks in the 68-point model


# --------------------------------------------------------------------------- #
# Download / extract
# --------------------------------------------------------------------------- #
def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("Already downloaded: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def _is_clip(name: str) -> bool:
    p = Path(name)
    return (
        p.suffix.lower() in {".mpg", ".wav"}
        and not p.name.startswith("._")
        and "__MACOSX" not in p.parts
    )


def list_clip_names(archive: Path) -> list:
    """Names of all .mpg/.wav members of a .zip or .tar archive."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
    else:
        with tarfile.open(archive) as t:
            names = [m.name for m in t.getmembers() if m.isfile()]
    return [n for n in names if _is_clip(n)]


def select_stems(video_archive: Path, every_n: int, offset: int) -> set:
    """Pick every Nth clip (by sorted clip id) so audio and video stay matched."""
    stems = sorted({Path(n).stem for n in list_clip_names(video_archive)})
    chosen = set(stems[offset::every_n])
    log.info("Selected %d of %d clips (every %d, offset %d)",
             len(chosen), len(stems), every_n, offset)
    return chosen


def extract(archive: Path, out_dir: Path, stems: set) -> None:
    """Extract only the clips whose id is in `stems`; skips files already on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [n for n in list_clip_names(archive) if Path(n).stem in stems]
    todo = [n for n in wanted if not (out_dir / n).exists()]
    if not todo:
        log.info("Nothing to extract from %s (%d files already present)", archive.name, len(wanted))
        return
    log.info("Extracting %d files from %s -> %s", len(todo), archive.name, out_dir)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for name in tqdm(todo, desc=f"unzip {archive.name}"):
                z.extract(name, out_dir)
    else:  # .tar
        with tarfile.open(archive) as t:
            members = [t.getmember(n) for n in todo]
            try:
                t.extractall(out_dir, members=members, filter="data")  # Python >= 3.12
            except TypeError:
                t.extractall(out_dir, members=members)


def ensure_landmark_model(path: Path) -> Path:
    if path.exists():
        return path
    bz = download(LANDMARK_URL, path.with_suffix(".dat.bz2"))
    log.info("Decompressing landmark model")
    with bz2.open(bz, "rb") as src, open(path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return path


# --------------------------------------------------------------------------- #
# Mouth ROI extraction
# --------------------------------------------------------------------------- #
def smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Moving average with edge padding along axis 0 (reduces crop jitter)."""
    if k <= 1 or len(x) < 2:
        return x
    k = min(k, len(x) | 1)
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    return np.stack(
        [np.convolve(xp[:, i], kernel, mode="valid") for i in range(x.shape[1])], axis=1
    )


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def mouth_centers(frames, detector, predictor):
    """Per-frame mouth centre (x, y). Missing detections are filled in."""
    centers = np.full((len(frames), 2), np.nan, dtype=np.float32)
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)
        if not faces:
            continue
        face = max(faces, key=lambda r: r.width() * r.height())
        shape = predictor(gray, face)
        pts = np.array([(shape.part(j).x, shape.part(j).y) for j in MOUTH_IDX])
        centers[i] = pts.mean(axis=0)

    valid = ~np.isnan(centers[:, 0])
    if not valid.any():
        return None
    # Linear interpolation across missed frames (edges are held constant).
    idx = np.arange(len(frames))
    for c in range(2):
        centers[:, c] = np.interp(idx, idx[valid], centers[valid, c])
    return centers


def crop_rois(frames, centers, size: int, grayscale: bool) -> np.ndarray:
    half = size // 2
    out = []
    for frame, (cx, cy) in zip(frames, centers):
        if grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        padded = cv2.copyMakeBorder(
            frame, half, half, half, half, cv2.BORDER_REPLICATE
        )
        x, y = int(round(cx)) + half, int(round(cy)) + half
        out.append(padded[y - half : y + half, x - half : x + half])
    return np.stack(out).astype(np.uint8)


def extract_mouth_roi(video_path, detector, predictor, size, grayscale, smooth_k):
    frames, fps = read_frames(video_path)
    if not frames:
        return None, fps
    centers = mouth_centers(frames, detector, predictor)
    if centers is None:
        return None, fps
    centers = smooth(centers, smooth_k)
    return crop_rois(frames, centers, size, grayscale), fps


# --------------------------------------------------------------------------- #
# Main build
# --------------------------------------------------------------------------- #
def build(args):
    workdir = Path(args.workdir)
    raw = workdir / "raw"
    predictor_path = ensure_landmark_model(workdir / "shape_predictor_68_face_landmarks.dat")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))

    with h5py.File(args.out, "a") as h5:
        h5.require_group("audio_tracks")
        h5.require_group("videos")

        for n in args.speakers:
            spk = f"s{n}"

            # 1) download
            a_url = AUDIO_URL.format(n=n)
            v_url = VIDEO_URL[args.quality].format(n=n)
            a_arc = download(a_url, workdir / "downloads" / Path(a_url).name)
            v_arc = download(v_url, workdir / "downloads" / Path(v_url).name)

            # 2) extract only every Nth clip (same clips for audio and video)
            a_dir, v_dir = raw / spk / "audio", raw / spk / "video"
            stems = select_stems(v_arc, args.every_n, args.offset)
            extract(a_arc, a_dir, stems)
            extract(v_arc, v_dir, stems)

            audio_files = {p.stem: p for p in a_dir.rglob("*.wav") if p.stem in stems}
            video_files = sorted(p for p in v_dir.rglob("*.mpg") if p.stem in stems)
            log.info("%s: %d videos, %d wavs", spk, len(video_files), len(audio_files))

            g_aud = h5["audio_tracks"].require_group(spk)
            g_vid = h5["videos"].require_group(spk)

            # 3) + 4) process and store
            skipped = 0
            for vp in tqdm(video_files, desc=spk):
                clip = vp.stem
                if clip in g_vid and clip in g_aud:
                    continue  # resume support
                if clip not in audio_files:
                    log.warning("No audio for %s/%s, skipping", spk, clip)
                    skipped += 1
                    continue

                roi, fps = extract_mouth_roi(
                    vp, detector, predictor, args.roi_size, not args.color, args.smooth
                )
                if roi is None:
                    log.warning("No face found in %s/%s, skipping", spk, clip)
                    skipped += 1
                    continue

                sr, wav = wavfile.read(audio_files[clip])
                if wav.ndim > 1:
                    wav = wav.mean(axis=1).astype(wav.dtype)

                # Remove partial entries from a previous crashed run
                for g in (g_vid, g_aud):
                    if clip in g:
                        del g[clip]

                dv = g_vid.create_dataset(clip, data=roi, compression="gzip", compression_opts=4)
                dv.attrs["fps"] = fps
                da = g_aud.create_dataset(clip, data=wav, compression="gzip", compression_opts=4)
                da.attrs["sample_rate"] = sr
                h5.flush()

            log.info("%s done (%d skipped)", spk, skipped)

        h5.attrs["roi_size"] = args.roi_size
        h5.attrs["grayscale"] = not args.color
        h5.attrs["source"] = "GRID corpus, https://spandh.dcs.shef.ac.uk/gridcorpus/"

    # Only reached if every speaker was processed without an exception.
    if args.delete_downloads:
        dl_dir = workdir / "downloads"
        if dl_dir.exists():
            log.info("Removing downloaded archives: %s", dl_dir)
            shutil.rmtree(dl_dir)

def summarize(path):
    """Clip count and longest audio segment (all speakers) in the built h5 file."""
    n_clips, max_samples, max_sec, max_id = 0, 0, 0.0, None
    per_speaker = {}
    with h5py.File(path, "r") as h5:
        for spk, g in h5["audio_tracks"].items():
            per_speaker[spk] = len(g)
            for clip, ds in g.items():
                n_clips += 1
                dur = ds.shape[0] / ds.attrs["sample_rate"]
                if dur > max_sec:
                    max_samples, max_sec, max_id = ds.shape[0], dur, f"{spk}/{clip}"
    return n_clips, per_speaker, max_samples, max_sec, max_id


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--workdir", default="datasets/grid_audiovisual", help="download/extract folder")
    ap.add_argument("--out", default="datasets/grid_audiovisual.h5")
    ap.add_argument("--every-n", type=int, default=1,
                    help="only extract/process every Nth clip per speaker (1 = all)")
    ap.add_argument("--offset", type=int, default=0,
                    help="index of the first clip to keep when using --every-n")
    ap.add_argument("--quality", choices=["normal", "high"], default="normal",
                    help="normal = 360x288, high = 720x576 (adjust --roi-size accordingly)")
    ap.add_argument("--roi-size", type=int, default=96, help="square mouth crop in pixels")
    ap.add_argument("--smooth", type=int, default=5, help="moving-average window for crop centre")
    ap.add_argument("--color", action="store_true", help="store BGR instead of grayscale")
    ap.add_argument("--delete-downloads", action="store_true",
                    help="remove the downloaded archives (<workdir>/downloads) after a successful build")
    args = ap.parse_args()
    if args.every_n < 1:
        ap.error("--every-n must be >= 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(args)

    output_path = Path(args.out)
    size_mb = output_path.stat().st_size / 1_048_576

    print(f"{'='*55}")
    print(f"  Output : {args.out}")
    print(f"  Size   : {size_mb:.1f} MB")
    n_clips, per_speaker, max_samples, max_sec, max_id = summarize(output_path)
    print(f"  Items  : {n_clips} audio/video clips in {len(per_speaker)} speakers")
    for spk, n in sorted(per_speaker.items(), key=lambda kv: int(kv[0][1:])):
        print(f"           {spk}: {n}")
    if max_id is not None:
        print(f"  Longest audio segment: {max_sec:.2f} s ({max_samples} samples, {max_id})")
    print("""
grid_audiovisual.h5
    /audio_tracks/s<id>/<clip_id>   int16 waveform   (attrs: sample_rate)
    /videos/s<id>/<clip_id>         uint8 (T, H, W)  (attrs: fps)
    """
    )
    print(f"{'='*55}")

if __name__ == "__main__":
    main()