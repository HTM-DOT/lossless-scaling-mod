"""Ground-truth LSFG captures from a high-fps video instead of a game (LSFG5.md: selector training data).

The video plays full screen at exactly 30 fps (every source frame shown once, so a 120 fps clip runs at 0.25x)
and Lossless Scaling + the mod treat ffplay as the game: FlowCapture holds a real frame back as truth.dds and
writes the usual fNN_* / fNN_prev_* files (dumps\\<time>_ffplay). Afterwards each capture is matched against
the video: frame0 / truth / frame1 (and the prev pair) must be source frames i, i+1, i+2 (i-2, i-1); a pair
with a dropped or repeated frame, a static pair or missing files moves to <dump>\\rejected\\.

  py tools/replay/video_capture.py <video> [--pairs N] [--start S]   play, then validate the new dump folders
  py tools/replay/video_capture.py --validate <video> <dump dir>... [--start S] [--duration D]
  py tools/replay/video_capture.py --selftest

Needs ffmpeg/ffplay on PATH and, in the installed ls2_lsfg4_mod.ini: FlowCapture=N (s), FlowCaptureBurst=2,
FlowCaptureMax >= N pairs. Switch Lossless Scaling (LSFG 4, x2) on over the ffplay window during the 5 s lead-in.
The played rate must leave room for x2 on the display (30 fps on 60 Hz): at 60 fps LS skipped source frames.
"""
import argparse
import configparser
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_flow_dump import read_dds, write_dds  # noqa: E402

LS_INI = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling\ls2_lsfg4_mod.ini")
TW, TH, LEAD_IN, RATE = 128, 72, 5.0, 30
MAIN = ["frame0.dds", "frame1.dds", "flowA.dds", "flowB.dds", "logits.dds", "cb0.bin", "truth.dds", "mid_lsfg4.dds", "mid_256.dds"]
MAX_DIST = 0.25     # normalised MSE of the best video match; above it the capture is not this video
STATIC_DIST = 1e-3  # frame0 vs frame1 closer than this: no motion, and the frame index is ambiguous


def video_filter(start, duration):
    trim = f"trim=start={start}" + (f":duration={duration}" if duration else "")
    return f"{trim},setpts=N/{RATE}/TB"  # frame n shown at n/RATE s: each source frame once


def area_matrix(n_out, n_in):
    e = np.linspace(0.0, n_in, n_out + 1)
    j = np.arange(n_in)
    m = np.clip(np.minimum(e[1:, None], j + 1) - np.maximum(e[:-1, None], j), 0.0, None)
    return m / m.sum(1, keepdims=True)


def norm(t):
    t = t.reshape(len(t), -1) if t.ndim == 3 else t.reshape(1, -1)
    t = t - t.mean(1, keepdims=True)
    return t / (t.std(1, keepdims=True) + 1.0)  # +1 (of 255): a flat frame stays flat instead of amplifying noise


def coarse(t):  # (n, TH, TW) -> (n, TH/4, TW/4), 4x4 block means
    return t.reshape(len(t), TH // 4, 4, TW // 4, 4).mean((2, 4))


def video_thumbs(video, start, duration):
    """Grey TWxTH thumbnail of every played frame (the same trim + timeline ffplay shows)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                        f"{video_filter(start, duration)},scale={TW}:{TH}:flags=area,format=gray",
                        "-fps_mode", "passthrough", "-f", "rawvideo", "-"],  # no CFR resampling: one row per frame
                       capture_output=True, check=True)
    t = np.frombuffer(r.stdout, np.uint8).reshape(-1, TH, TW)
    sz = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout.split(",")
    return t, int(sz[0]) / int(sz[1])


def capture_thumb(path, aspect):
    """Grey thumbnail of a captured frame: the letterboxed video area ffplay drew, area-resampled like ffmpeg."""
    img = read_dds(path)[..., :3]
    h, w = img.shape[:2]
    cw, ch = (w, round(w / aspect)) if w / h < aspect else (round(h * aspect), h)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    luma = np.clip(img[y0:y0 + ch, x0:x0 + cw] @ np.float32([0.2126, 0.7152, 0.0722]), 0.0, 1.0) * 255.0
    return area_matrix(TH, ch) @ luma @ area_matrix(TW, cw).T


class Matcher:
    def __init__(self, thumbs, aspect):
        self.fine, self.aspect = thumbs, aspect
        self.coarse = norm(coarse(thumbs.astype(np.float32)))

    def near(self, t, center, r=6):
        lo, hi = max(center - r, 0), min(center + r + 1, len(self.fine))
        d = ((norm(self.fine[lo:hi].astype(np.float32)) - norm(t)) ** 2).mean(1)
        return lo + int(d.argmin()), float(d.min())

    def find(self, t):
        d = ((self.coarse - norm(coarse(t[None]))) ** 2).mean(1)
        return min((self.near(t, int(c), 2) for c in np.argsort(d)[:3]), key=lambda b: b[1])


def check(d, nn, m):
    """'' when fNN (and fNN_prev_) are consecutive source frames, else the reason to reject it."""
    p = f"{d / f'f{nn:02d}_'}"
    has_prev = any(d.glob(f"f{nn:02d}_prev_*"))
    missing = [n for n in MAIN if not Path(p + n).exists()] + \
              [f"prev_{n}" for n in MAIN if has_prev and not Path(f"{p}prev_{n}").exists()]
    if missing:
        return "missing " + ",".join(missing)
    keys = ["frame0", "truth", "frame1"] + (["prev_frame0", "prev_truth", "prev_frame1"] if has_prev else [])
    th = {k: capture_thumb(f"{p}{k}.dds", m.aspect) for k in keys}
    if ((norm(th["frame0"]) - norm(th["frame1"])) ** 2).mean() < STATIC_DIST:
        return "static"
    i0, worst = m.find(th["frame0"])
    want = {"truth": 1, "frame1": 2, "prev_frame0": -2, "prev_truth": -1, "prev_frame1": 0}
    bad = {}
    for k in keys[1:]:
        i, dk = m.find(th[k])
        worst = max(worst, dk)
        if i - i0 != want[k]:
            bad[k] = i - i0
    if worst > MAX_DIST:
        return f"no match in the video (dist {worst:.3f})"
    return "frame offsets " + " ".join(f"{k}{v:+d}" for k, v in bad.items()) if bad else ""


def validate(video, dirs, start=0.0, duration=None):
    m = Matcher(*video_thumbs(video, start, duration))
    kept = 0
    for d in map(Path, dirs):
        for nn in sorted({int(q.name[1:3]) for q in d.glob("f??_*") if q.name[1:3].isdigit()}):
            why = check(d, nn, m)
            if not why:
                kept += 1
                continue
            print(f"{d.name}/f{nn:02d}: rejected ({why})")
            (d / "rejected").mkdir(exist_ok=True)
            for q in d.glob(f"f{nn:02d}_*"):
                shutil.move(str(q), str(d / "rejected" / q.name))
    print(f"{kept} valid pairs kept in {len(dirs)} folder(s)")
    return kept


def ini_int(cfg, key, default):
    try:
        return int(cfg.get("LSFG4", key, fallback=str(default)))
    except ValueError:
        return default


def capture(args):
    cfg = configparser.ConfigParser(strict=False, inline_comment_prefixes=(";",))
    cfg.read(args.ini, encoding="utf-8")
    every, burst, cap = ini_int(cfg, "FlowCapture", 0), ini_int(cfg, "FlowCaptureBurst", 1), ini_int(cfg, "FlowCaptureMax", 40)
    if every <= 0:
        sys.exit(f"{args.ini}: set [LSFG4] FlowCapture=1 (seconds between captures) and restart Lossless Scaling")
    if burst != 2:
        print("note: FlowCaptureBurst=2 also writes fNN_prev_* (the selector's temporal candidate needs it)")
    duration = None
    if args.pairs:
        duration = (args.pairs + 1) * every * RATE / args.fps  # source seconds: RATE source frames per wall second
        if cap < args.pairs:
            print(f"note: FlowCaptureMax={cap} stops the mod before {args.pairs} pairs")
    dumps = Path(os.environ.get("LS2LSFG4_DATA_DIR") or Path(os.environ["LOCALAPPDATA"]) / "LS2LSFG4") / "dumps"
    t0 = time.time()
    print(f"Playing {args.video} at {RATE} fps. Switch Lossless Scaling on over the ffplay window within {LEAD_IN:g} s; "
          "keep ffplay in front (q quits).")
    subprocess.run(["ffplay", "-hide_banner", "-loglevel", "error", "-fs", "-an", "-sync", "video", "-autoexit",
                    "-vf", f"{video_filter(args.start, duration)},tpad=start_duration={LEAD_IN}:start_mode=clone",
                    str(args.video)], check=False)
    dirs = sorted(d for d in dumps.glob("*_ffplay") if d.stat().st_mtime >= t0 - 1)
    if not dirs:
        sys.exit(f"no new folder {dumps}/*_ffplay: was Lossless Scaling (LSFG 4) on over ffplay?")
    size = -1
    while size != (size := sum(q.stat().st_size for d in dirs for q in d.iterdir())):  # background writes done
        time.sleep(3)
    validate(args.video, dirs, args.start, duration)
    for d in dirs:
        print(f'  py tools/emulate_lsfg5_offline.py "{d}"')


def selftest():
    tmp = Path(tempfile.mkdtemp(prefix="video_capture_"))
    try:
        video, w, h = tmp / "clip.mkv", 192, 108
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=120", "-t", "0.5",
                        "-c:v", "ffv1", str(video)], check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32) / 255.0
        d = tmp / "dumps"
        d.mkdir()

        def put(nn, tag, idx):  # fake capture of source frames idx = (frame0, truth, frame1)
            for name in MAIN:
                (d / f"f{nn:02d}_{tag}{name}").write_bytes(b"x")
            for name, i in zip(("frame0", "truth", "frame1"), idx):
                write_dds(d / f"f{nn:02d}_{tag}{name}.dds", np.concatenate([frames[i], np.ones((h, w, 1), np.float32)], -1))

        put(0, "", (20, 21, 22)), put(0, "prev_", (18, 19, 20))  # valid burst
        put(1, "", (30, 32, 33))                                # dropped frame: truth is not the middle
        put(2, "", (40, 41, 42)), put(2, "prev_", (37, 39, 40))  # valid pair, but its prev pair spans a drop
        put(3, "", (50, 51, 52))
        (d / "f03_cb0.bin").unlink()                            # incomplete
        assert validate(video, [d]) == 1, "only f00 is consecutive and complete"
        assert (d / "f00_truth.dds").exists() and (d / "f00_prev_truth.dds").exists()
        for nn in (1, 2, 3):
            assert not list(d.glob(f"f{nn:02d}_*")) and list((d / "rejected").glob(f"f{nn:02d}_*")), nn
        print("selftest OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("dirs", nargs="*", help="dump folders (--validate)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pairs", type=int, help="stop after about N captures (default: the whole video)")
    ap.add_argument("--start", type=float, default=0.0, help="source seconds to skip")
    ap.add_argument("--duration", type=float, help="source seconds played (--validate: as captured)")
    ap.add_argument("--fps", type=float, default=120.0, help="source frame rate (--pairs: video span per capture)")
    ap.add_argument("--ini", type=Path, default=LS_INI)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.validate and a.video and a.dirs:
        validate(a.video, a.dirs, a.start, a.duration)
    elif a.video and not a.dirs:
        capture(a)
    else:
        ap.print_help()
