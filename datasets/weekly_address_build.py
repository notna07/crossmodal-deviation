#!/usr/bin/env python3
"""
Build an HDF5 dataset of mouth-ROI video + audio segments from the Obama
White House weekly addresses.

Steps
  1. Look up the English weekly addresses for the dates you specify on the listing pages.
  2. For each: download the MP4, scrape the transcript, extract 16 kHz mono audio (PyAV, in-process).
  3. Detect the face + mouth landmarks with dlib, crop a mouth ROI (scaled to the
     speaker's face size, so it is robust to camera framing).
  4. Cut video and audio into short, frame-aligned, matched segments and store them.
  Local video files (--videos) go through steps 3-4 and are stored under a key you choose,
  with an empty transcript.

Output layout (one entry per address, keyed by its date, e.g. 20170114; title/url are stored as attrs):

  weekly_addresses.h5
    /videos/<id>         uint8  (n_segments, frames_per_segment, H, W)   attrs: fps, title, url, date, ...
    /audio_tracks/<id>   int16  (n_segments, samples_per_segment)        attrs: sample_rate
    /segment_times/<id>  float32 (n_segments, 2)  start/end in seconds within the full address
    /transcripts/<id>    string  full transcript of the address

Install:
    pip install requests tqdm numpy scipy h5py opencv-python dlib beautifulsoup4 av
    (PyAV bundles the FFmpeg libraries in its wheel: no ffmpeg install, no subprocesses)

Usage:
    python build_weekly_address_h5.py --dates 20170114 20161231 20161210 --segment-ms 1000 --delete-downloads
    # also add local video files (optional custom key, default = file name without extension):
    python build_weekly_address_h5.py --videos my_clip.mp4=my_clip other.mp4
"""
import argparse
import bz2
import logging
import re
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin

import av
import cv2
import dlib
import h5py
import numpy as np
import requests
from bs4 import BeautifulSoup
from scipy.io import wavfile
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

log = logging.getLogger("weekly")

SITE = "https://obamawhitehouse.archives.gov"
LIST_URL = SITE + "/briefing-room/weekly-address"
PAGE_URL = LIST_URL + "/index__q_page={n}.html"  # pagination pattern used by the site
LANDMARK_URLS = [  # tried in order
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
    "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (research dataset builder)",
           "Accept-Encoding": "identity"}  # no transparent compression, so byte ranges stay exact
ADDRESS_RE = re.compile(r"/the-press-office/(\d{4})/(\d{2})/(\d{2})/([^/?#]+)")
MOUTH_IDX = range(48, 68)
SAMPLE_RATE = 16000

# Progress bars only make sense on a real terminal; elsewhere (IDE consoles, log files)
# every refresh would become its own line, so they are switched off automatically.
_PROGRESS = {"on": sys.stderr.isatty()}


def pbar(iterable=None, **kw):
    """Single-line progress bar that disappears when finished (disabled on non-TTY output)."""
    return tqdm(iterable, disable=not _PROGRESS["on"], leave=False, mininterval=0.5,
                dynamic_ncols=True, **kw)


# --------------------------------------------------------------------------- #
# Scraping
# --------------------------------------------------------------------------- #
def get_soup(session, url, delay):
    time.sleep(delay)  # be polite to the archive
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")


def parse_date(s):
    """Accept YYYYMMDD (as in the video filenames, e.g. 20170114) or YYYY-MM-DD."""
    s = s.strip()
    try:
        if s.isdigit() and len(s) == 8:
            return date(int(s[:4]), int(s[4:6]), int(s[6:]))
        return date.fromisoformat(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad date {s!r}, use YYYYMMDD (e.g. 20170114)")


def match_dates(wanted, items):
    """Map each requested date to an address. Exact URL-date match first, then +1 day
    (the listing shows the Friday recording date, URLs/video files use the Saturday release date)."""
    by_date = {it["d"]: it for it in items}
    out = {}
    for w in wanted:
        for off in (0, 1):
            it = by_date.get(w + timedelta(days=off))
            if it:
                out[w] = it
                break
    return out


def find_addresses(session, wanted, delay):
    """Walk the (newest-first) listing pages until every requested date is found."""
    wanted = sorted(set(wanted))
    items, seen, page = [], set(), 0
    while True:
        url = LIST_URL if page == 0 else PAGE_URL.format(n=page)
        try:
            soup = get_soup(session, url, delay)
        except requests.HTTPError:
            break  # past the last page
        page_dates, new = [], 0
        for a in soup.find_all("a", href=True):
            m = ADDRESS_RE.search(a["href"])
            title = a.get_text(" ", strip=True)
            # "weekly-address" in the slug excludes the Spanish "mensaje-semanal" versions
            if not m or "weekly-address" not in m.group(4) or not title:
                continue
            full = urljoin(SITE, a["href"])
            if full in seen:
                continue
            seen.add(full)
            new += 1
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            page_dates.append(d)
            items.append(dict(url=full, title=title, slug=m.group(4), d=d, date=d.isoformat()))
        matched = match_dates(wanted, items)
        if len(matched) == len(wanted):
            break
        if new == 0 and page > 0:
            break
        if page_dates and min(page_dates) < wanted[0]:
            break  # listing is newest-first; we are already past the oldest requested date
        page += 1

    matched = match_dates(wanted, items)
    for w in wanted:
        if w not in matched:
            log.warning("No English weekly address found for %s", w)
    uniq = {}
    for it in matched.values():
        uniq[it["url"]] = it
    return sorted(uniq.values(), key=lambda it: it["d"])


MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def guess_media_urls(date_str):
    """Fallback if the page has no MP4 link: the site's /videos/<year>/<Month>/<date>_Weekly_Address pattern."""
    y, m, d = date_str.split("-")
    base = f"{SITE}/videos/{y}/{MONTHS[int(m) - 1]}/{y}{m}{d}_Weekly_Address"
    return [base + "_HD.mp4", base + ".mp4"]


def find_media_url(soup):
    """URL of the address video: the MP4 link on the page, preferring HD (None if there is none)."""
    mp4s = [urljoin(SITE, a["href"]) for a in soup.find_all("a", href=True)
            if a["href"].lower().split("?")[0].endswith(".mp4")]
    hd = [u for u in mp4s if "hd" in u.lower()]
    return (hd or mp4s or [None])[0]


HEADER_RE = re.compile(
    r"remarks of|weekly address|the white house|as delivered|as prepared|"
    r"^(saturday|friday)?,?\s*\w+ \d{1,2}, \d{4}$", re.I)


def extract_transcript(soup):
    """Heuristic transcript extraction: paragraphs after the 'Remarks of ...' header up to '###'."""
    texts = [re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip() for p in soup.find_all("p")]
    texts = [t for t in texts if t]

    start = None
    for i, t in enumerate(texts):
        if len(t) < 300 and re.search(r"remarks of|as delivered|as prepared", t, re.I):
            start = i
            break
    if start is None:  # fallback: first long paragraph
        start = next((i for i, t in enumerate(texts) if len(t) > 150), 0)
    else:
        while start < len(texts) and len(texts[start]) < 300 and HEADER_RE.search(texts[start]):
            start += 1

    body = []
    for t in texts[start:]:
        if t.lstrip("\\").startswith("###"):
            break
        body.append(t)
    return "\n\n".join(body)


# --------------------------------------------------------------------------- #
# Download / audio
# --------------------------------------------------------------------------- #
def download(session, url, dest: Path, retries: int = 8) -> Path:
    """Download with a .part file, automatic retries and resume (HTTP Range) after dropped connections."""
    if dest.exists() and dest.stat().st_size > 0:
        log.info("Already downloaded: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        try:
            with session.get(url, stream=True, timeout=(15, 60),
                             headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 416:  # nothing left to fetch: file was already complete
                    break
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored Range -> start over
                    have = 0
                length = int(r.headers.get("content-length", 0))
                total = have + length if length else 0
                with open(tmp, "ab" if have else "wb") as f, pbar(
                        total=total or None, initial=have, unit="B", unit_scale=True, desc=dest.name) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            if total and tmp.stat().st_size < total:
                raise IOError(f"short download ({tmp.stat().st_size} of {total} bytes)")
            break
        except (requests.RequestException, OSError) as e:
            wait = min(30, 2 ** attempt)
            log.warning("Download interrupted (%s). Retry %d/%d in %ds, resuming from %d bytes",
                        type(e).__name__, attempt, retries, wait, tmp.stat().st_size if tmp.exists() else 0)
            time.sleep(wait)
    else:
        raise RuntimeError(f"Could not download {url} after {retries} attempts "
                           f"(partial file kept at {tmp} so a rerun can resume)")
    tmp.rename(dest)
    log.info("Downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def decode_audio(video: Path, sr: int) -> np.ndarray:
    """Decode the video's audio track in-process with PyAV -> int16 mono waveform at `sr` Hz,
    aligned to video time zero."""
    chunks = []

    def collect(frames):
        if frames is None:
            return
        for fr in frames if isinstance(frames, (list, tuple)) else [frames]:
            chunks.append(fr.to_ndarray().reshape(-1))  # packed s16 mono -> (1, n) -> (n,)

    def start_time(stream):
        if stream is None or stream.start_time is None:
            return 0.0
        return float(stream.start_time * stream.time_base)

    with av.open(str(video)) as container:
        a_stream = next((st for st in container.streams if st.type == "audio"), None)
        v_stream = next((st for st in container.streams if st.type == "video"), None)
        if a_stream is None:
            raise RuntimeError(f"{video.name} has no audio stream")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in container.decode(a_stream):
            collect(resampler.resample(frame))
        collect(resampler.resample(None))  # flush the resampler
        offset = start_time(a_stream) - start_time(v_stream)

    audio = np.concatenate(chunks).astype(np.int16) if chunks else np.zeros(0, np.int16)

    # Keep audio aligned to video time zero if the two streams start at different times.
    if abs(offset) > 1.0:
        log.warning("%s: audio/video start offset of %.2f s looks wrong, ignoring it", video.name, offset)
    else:
        shift = int(round(offset * sr))
        if shift > 0:
            audio = np.concatenate([np.zeros(shift, np.int16), audio])
        elif shift < 0:
            audio = audio[-shift:]
    return audio


def extract_audio(video: Path, wav: Path, sr: int):
    """decode_audio() + write the result to a WAV file (skipped if it already exists)."""
    if wav.exists():
        return
    audio = decode_audio(video, sr)
    tmp = wav.with_suffix(".wav.part")
    wavfile.write(str(tmp), sr, audio)
    tmp.replace(wav)


def ensure_landmark_model(path: Path, session) -> Path:
    if path.exists():
        return path
    bz = path.parent / (path.name + ".bz2")
    for attempt in range(2):
        if not bz.exists():
            for url in LANDMARK_URLS:
                try:
                    download(session, url, bz)
                    break
                except RuntimeError as e:
                    log.warning("%s", e)
            else:
                raise RuntimeError("Could not download the dlib landmark model from any mirror. "
                                   "Download shape_predictor_68_face_landmarks.dat.bz2 manually, "
                                   f"decompress it and place it at {path}")
        tmp = path.with_suffix(".dat.part")
        try:
            with bz2.open(bz, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
        except (EOFError, OSError):
            log.warning("Landmark archive is corrupt/truncated, deleting it and downloading again")
            bz.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            continue
        tmp.rename(path)
        bz.unlink(missing_ok=True)
        return path
    raise RuntimeError("Landmark model download keeps failing; see messages above")


# --------------------------------------------------------------------------- #
# Mouth ROI extraction (two passes so we never hold full-res frames in memory)
# --------------------------------------------------------------------------- #
def smooth(x, k):
    if k <= 1 or len(x) < 2:
        return x
    k = min(k, len(x) | 1)
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], kern, mode="valid") for i in range(x.shape[1])], axis=1)


def detect_pass(video, detector, predictor, det_width):
    """Pass 1: per-frame mouth centre + face width (NaN where no face was found)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    centers, widths = [], []
    with pbar(total=total, desc="detect", unit="fr") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            bar.update(1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = min(1.0, det_width / gray.shape[1])
            small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
            faces = detector(small, 0)
            if not faces:
                centers.append((np.nan, np.nan))
                widths.append(np.nan)
                continue
            f = max(faces, key=lambda r: r.width() * r.height())
            rect = dlib.rectangle(int(f.left() / scale), int(f.top() / scale),
                                  int(f.right() / scale), int(f.bottom() / scale))
            shape = predictor(gray, rect)  # landmarks on the full-resolution frame
            pts = np.array([(shape.part(j).x, shape.part(j).y) for j in MOUTH_IDX])
            centers.append(tuple(pts.mean(axis=0)))
            widths.append(rect.width())
    cap.release()
    return np.array(centers, dtype=np.float32), np.array(widths, dtype=np.float32), fps


def build_runs(centers, face_w, max_gap, jump_frac, smooth_k):
    """
    Fill short detection gaps, split the video into continuous 'runs' (a new run
    starts after a long gap or a camera cut / face jump), and smooth the crop
    centre inside each run. Returns (smoothed centres, run_id per frame; -1 = no face).
    """
    n = len(centers)
    filled = centers.copy()
    idx = np.where(~np.isnan(centers[:, 0]))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for c in range(2):
                filled[a + 1:b, c] = np.linspace(centers[a, c], centers[b, c], gap + 2)[1:-1]
    valid = ~np.isnan(filled[:, 0])

    run_id = np.full(n, -1, dtype=int)
    rid = -1
    for i in range(n):
        if not valid[i]:
            continue
        if i == 0 or not valid[i - 1] or np.linalg.norm(filled[i] - filled[i - 1]) > jump_frac * face_w:
            rid += 1
        run_id[i] = rid

    out = filled.copy()
    for r in range(rid + 1):
        m = run_id == r
        out[m] = smooth(filled[m], smooth_k)
    return out, run_id


def crop_pass(video, centers, run_id, side, size, grayscale):
    """Pass 2: crop a square of `side` px around each smoothed centre, resize to `size`."""
    n = len(centers)
    shape = (n, size, size) if grayscale else (n, size, size, 3)
    out = np.zeros(shape, dtype=np.uint8)
    half = max(8, side // 2)
    cap = cv2.VideoCapture(str(video))
    for i in pbar(range(n), desc="crop", unit="fr"):
        ok, frame = cap.read()
        if not ok:
            break
        if run_id[i] < 0:
            continue
        if grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_REPLICATE)
        x, y = int(round(centers[i, 0])) + half, int(round(centers[i, 1])) + half
        patch = padded[y - half:y + half, x - half:x + half]
        out[i] = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    cap.release()
    return out


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def segment(roi, run_id, audio, fps, sr, segment_ms):
    """Cut into non-overlapping, frame-aligned segments. Audio is cut with the same boundaries."""
    n_f = int(round(segment_ms / 1000.0 * fps))
    if n_f < 1:
        log.warning("--segment-ms=%s is shorter than one video frame (%.1f ms); using 1 frame",
                    segment_ms, 1000 / fps)
        n_f = 1
    n_a = int(round(n_f / fps * sr))

    vids, auds, times = [], [], []
    for i in range(len(roi) // n_f):
        s, e = i * n_f, (i + 1) * n_f
        r = run_id[s:e]
        if r[0] < 0 or (r != r[0]).any():  # face missing or camera cut inside the segment
            continue
        a0 = int(round(s / fps * sr))
        if a0 + n_a > len(audio):
            break
        vids.append(roi[s:e])
        auds.append(audio[a0:a0 + n_a])
        times.append((s / fps, e / fps))
    return vids, auds, times, n_f, n_a


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def process_address(item, session, args, detector, predictor, h5, workdir):
    addr_id = item["date"].replace("-", "")  # e.g. 20161105
    if addr_id in h5["videos"]:
        log.info("Skipping %s (already in HDF5)", addr_id)
        return

    soup = get_soup(session, item["url"], args.delay)
    media = find_media_url(soup)
    transcript = extract_transcript(soup)
    if len(transcript) < 200:
        log.warning("%s: transcript looks short (%d chars), check the parser", addr_id, len(transcript))
    if media is None:  # no link on the page: try the known URL pattern
        for u in guess_media_urls(item["date"]):
            try:
                if session.head(u, allow_redirects=True, timeout=30).ok:
                    media = u
                    break
            except requests.RequestException:
                pass
    if media is None:
        log.warning("%s: no video found, skipping", addr_id)
        return

    dl = workdir / "downloads"
    video = dl / f"{addr_id}.mp4"
    download(session, media, video)
    wav = dl / f"{addr_id}.wav"
    extract_audio(video, wav, SAMPLE_RATE)
    sr, audio = wavfile.read(wav)

    (workdir / "transcripts").mkdir(parents=True, exist_ok=True)
    (workdir / "transcripts" / f"{addr_id}.txt").write_text(transcript, encoding="utf-8")

    res = build_segments(video, audio, sr, detector, predictor, args, addr_id)
    if res is None:
        return
    V, A, times, fps, n_f, n_a = res
    store_entry(h5, addr_id, V, A, times, transcript, fps, n_f, n_a, sr,
                dict(title=item["title"], url=item["url"], date=item["date"], media_url=media,
                     requested_segment_ms=args.segment_ms))


def build_segments(video, audio, sr, detector, predictor, args, label):
    """Face/mouth detection -> ROI crops -> matched video/audio segments. None if nothing usable."""
    log.info("%s: detecting face/mouth landmarks and cropping", label)
    centers, widths, fps = detect_pass(video, detector, predictor, args.det_width)
    if len(widths) == 0 or np.isnan(widths).all():
        log.warning("%s: no face found anywhere, skipping", label)
        return None
    face_w = float(np.nanmedian(widths))
    centers, run_id = build_runs(centers, face_w, args.max_gap, args.jump_frac, args.smooth)
    side = int(round(args.mouth_scale * face_w))
    roi = crop_pass(video, centers, run_id, side, args.roi_size, not args.color)

    vids, auds, times, n_f, n_a = segment(roi, run_id, audio, fps, sr, args.segment_ms)
    if not vids:
        log.warning("%s: no valid segments, skipping", label)
        return None
    log.info("%s: %d segments kept of %d (%d frames / %d samples each)",
             label, len(vids), len(roi) // n_f, n_f, n_a)
    return np.stack(vids), np.stack(auds), np.array(times, dtype=np.float32), fps, n_f, n_a


def store_entry(h5, key, V, A, times, transcript, fps, n_f, n_a, sr, video_attrs):
    dv = h5["videos"].create_dataset(key, data=V, chunks=(1,) + V.shape[1:],
                                     compression="gzip", compression_opts=4)
    dv.attrs.update(fps=fps, frames_per_segment=n_f, **video_attrs)
    da = h5["audio_tracks"].create_dataset(key, data=A, chunks=(1,) + A.shape[1:],
                                           compression="gzip", compression_opts=4)
    da.attrs.update(sample_rate=sr, samples_per_segment=n_a)
    h5["segment_times"].create_dataset(key, data=times)
    h5["transcripts"].create_dataset(key, data=transcript, dtype=h5py.string_dtype())
    h5.flush()


def parse_video_spec(spec):
    """'path/to/clip.mp4' or 'path/to/clip.mp4=my_key'  ->  (Path, key). Key defaults to the file name."""
    path, sep, key = spec.rpartition("=")
    if not sep or not path or not key or "/" in key or "\\" in key:  # no key given ('=' is part of the path)
        path, key = spec, Path(spec).stem
    path = Path(path).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"video file not found: {path}")
    return path, key


def process_local_video(path, key, args, detector, predictor, h5):
    """Process a local video file with the same pipeline and store it under `key` (no transcript)."""
    if key in h5["videos"]:
        log.info("Skipping %s (key already in HDF5)", key)
        return
    audio = decode_audio(path, SAMPLE_RATE)
    res = build_segments(path, audio, SAMPLE_RATE, detector, predictor, args, key)
    if res is None:
        return
    V, A, times, fps, n_f, n_a = res
    store_entry(h5, key, V, A, times, "", fps, n_f, n_a, SAMPLE_RATE,
                dict(title=path.name, source_file=str(path.resolve()), requested_segment_ms=args.segment_ms))


def _short(name, width=46):
    return name if len(name) <= width else name[:width - 1] + "…"


def print_summary(path):
    """Print the file structure with item counts and dimensions, read back from the HDF5 file."""
    with h5py.File(path, "r") as h5:
        ids = sorted(h5["videos"].keys())
        print(f"\nSaved to {path}  ({Path(path).stat().st_size / 1e6:.1f} MB)")
        if not ids:
            print("  (no addresses stored)")
            return
        w = max(len(_short(i)) for i in ids)
        n_seg, secs = 0, 0.0
        v0, a0 = h5["videos"][ids[0]], h5["audio_tracks"][ids[0]]

        print("  Structure:")
        print(f"    /videos/          - Mouth-ROI video segments [segments, frames, H, W], {v0.dtype}")
        for i in ids:
            v = h5["videos"][i]
            print(f"        /{_short(i):<{w}}  shape {list(v.shape)}  fps={v.attrs['fps']:.2f}")
        print(f"    /audio_tracks/    - Matched audio segments [segments, samples], {a0.dtype}, "
              f"{int(a0.attrs['sample_rate'])} Hz")
        for i in ids:
            print(f"        /{_short(i):<{w}}  shape {list(h5['audio_tracks'][i].shape)}")
        print("    /segment_times/   - Segment start/end within the full address, seconds [segments, 2]")
        for i in ids:
            t = h5["segment_times"][i][()]
            n_seg += len(t)
            secs += float((t[:, 1] - t[:, 0]).sum())
            print(f"        /{_short(i):<{w}}  shape {list(t.shape)}")
        print("    /transcripts/     - Full transcript text, one string per address")
        for i in ids:
            tr = h5["transcripts"][i][()]
            tr = tr.decode("utf-8") if isinstance(tr, bytes) else tr
            print(f"        /{_short(i):<{w}}  {len(tr):,} characters")
        print(f"  Totals: {len(ids)} entries, {n_seg:,} segments, {secs / 60:.1f} min of matched audio/video")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", type=parse_date, nargs="+", default=[], metavar="YYYYMMDD",
                    help="addresses to build, by release date as in the video filenames "
                         "(e.g. 20170114; YYYY-MM-DD also works; the previous day, which the "
                         "listing page shows, also matches)")
    ap.add_argument("--videos", type=parse_video_spec, nargs="+", default=[], metavar="PATH[=KEY]",
                    help="local video file(s) to add to the same HDF5 file, each with an optional custom "
                         "key (default key: the file name without extension), e.g. clip.mp4=my_clip")
    ap.add_argument("--workdir", default="datasets/weekly_address")
    ap.add_argument("--out", default="datasets/weekly_addresses.h5")
    ap.add_argument("--segment-ms", type=float, default=1000,
                    help="segment length; snapped to a whole number of video frames (min 1 frame)")
    ap.add_argument("--roi-size", type=int, default=96, help="output mouth ROI size (px, square)")
    ap.add_argument("--mouth-scale", type=float, default=0.7,
                    help="crop side as a fraction of the face width (before resizing to --roi-size)")
    ap.add_argument("--det-width", type=int, default=640, help="frame width used for face detection")
    ap.add_argument("--smooth", type=int, default=5, help="moving-average window for crop centre")
    ap.add_argument("--max-gap", type=int, default=3, help="interpolate face-detection gaps up to N frames")
    ap.add_argument("--jump-frac", type=float, default=0.35,
                    help="mouth-centre jump (in face widths) between frames that counts as a camera cut")
    ap.add_argument("--color", action="store_true", help="store BGR instead of grayscale")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between page requests")
    ap.add_argument("--no-progress", action="store_true", help="never show progress bars")
    ap.add_argument("--delete-downloads", action="store_true",
                    help="remove <workdir>/downloads (mp4/wav) after a successful build")
    args = ap.parse_args()
    if not args.dates and not args.videos:
        ap.error("give --dates and/or --videos")
    keys = [k for _, k in args.videos]
    if len(keys) != len(set(keys)):
        ap.error("--videos keys must be unique: " + ", ".join(sorted({k for k in keys if keys.count(k) > 1})))
    if args.no_progress:
        _PROGRESS["on"] = False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    workdir = Path(args.workdir)
    session = requests.Session()
    session.headers.update(HEADERS)

    detector = dlib.get_frontal_face_detector()
    model = ensure_landmark_model(workdir / "shape_predictor_68_face_landmarks.dat", session)
    predictor = dlib.shape_predictor(str(model))

    items = find_addresses(session, args.dates, args.delay) if args.dates else []
    if args.dates:
        log.info("Found %d of %d requested addresses: %s", len(items), len(set(args.dates)),
                 [i["date"] for i in items])

    with logging_redirect_tqdm(), h5py.File(args.out, "a") as h5:
        for g in ("videos", "audio_tracks", "segment_times", "transcripts"):
            h5.require_group(g)
        for k, item in enumerate(items, 1):
            log.info("[%d/%d] %s", k, len(items), item["date"])
            try:
                process_address(item, session, args, detector, predictor, h5, workdir)
            except Exception:
                log.exception("Failed on %s", item["url"])
        for k, (vpath, key) in enumerate(args.videos, 1):
            log.info("[%d/%d] local video %s -> %s", k, len(args.videos), vpath.name, key)
            try:
                process_local_video(vpath, key, args, detector, predictor, h5)
            except Exception:
                log.exception("Failed on %s", vpath)

    print_summary(args.out)

    if args.delete_downloads:
        dl = workdir / "downloads"
        if dl.exists():
            log.info("Removing %s", dl)
            shutil.rmtree(dl)


if __name__ == "__main__":
    main()