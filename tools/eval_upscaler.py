#!/usr/bin/env python3
"""Offline ground-truth evaluation for the LS3 upscaler (numpy only).

  python tools/eval_upscaler.py --selftest [--bench-exe ls3_bench.exe --ori-dll Lossless_ori.dll --shaders shaders]
  python tools/eval_upscaler.py --seq-dir <hr_frames_dir> --scale 1.5 [--bench-exe ... --ori-dll ... --shaders ...]

--seq-dir reads ground-truth frames <dir>/frame_0000.ppm, frame_0001.ppm, ... (binary P6), makes the
low-res input with an exact area filter, upscales it back with every method and scores it against
the ground truth. With --bench-exe, ls3_bench --eval-dir adds bilinear/ls1/ls2/ls3_eco/ls3_ultra
(the real GPU pipelines; Windows only). Nothing here invents GPU numbers: a method that did not run
is not in the table.

Columns (output pixels; luma in 0..255):
  Staircase   RMS deviation of the per-row edge position from a straight line (lower = smoother edge)
  EdgeWidth   10%-90% rise distance across the edge (lower = sharper)
  Overshoot   ringing past the edge plateaus, as a fraction of the step (lower = cleaner)
  dE2000      mean CIEDE2000 colour error against the ground truth
  TexCorr     correlation of high-pass detail with the ground truth (1 = ideal)
  TexEnergy   high-pass energy ratio to the ground truth (1 = ideal, <1 blurry, >1 oversharpened)
  TempShimmer mean |frame-to-frame change - ground-truth change| in luma (lower = steadier)
  PSNR(dB)    RGB PSNR against the ground truth
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722])


# ---------------------------------------------------------------- PPM I/O
def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    if tokens[0] != b"P6" or tokens[3] != b"255":
        raise ValueError(f"{path}: not a binary P6 PPM with maxval 255")
    w, h = int(tokens[1]), int(tokens[2])
    px = np.frombuffer(data[i + 1:i + 1 + w * h * 3], np.uint8)
    if px.size != w * h * 3:
        raise ValueError(f"{path}: truncated")
    return px.reshape(h, w, 3).astype(np.float64)


def write_ppm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(np.clip(np.rint(img), 0, 255).astype(np.uint8).tobytes())


def read_seq(d):
    frames, i = [], 0
    while os.path.exists(os.path.join(d, f"frame_{i:04d}.ppm")):
        frames.append(read_ppm(os.path.join(d, f"frame_{i:04d}.ppm")))
        i += 1
    return frames


# ---------------------------------------------------------------- resampling (half-pixel centres, clamp)
def _kernel_matrix(n_out, n_in, kernel, support):
    m = np.zeros((n_out, n_in))
    scale = n_in / n_out
    for o in range(n_out):
        c = (o + 0.5) * scale - 0.5
        for k in range(int(math.floor(c - support)) + 1, int(math.floor(c + support)) + 1):
            m[o, min(max(k, 0), n_in - 1)] += kernel(c - k)
    return m / m.sum(axis=1, keepdims=True)


def _area_matrix(n_out, n_in):
    m = np.zeros((n_out, n_in))
    s = n_in / n_out
    for o in range(n_out):
        a, b = o * s, (o + 1) * s
        for k in range(int(math.floor(a)), min(int(math.ceil(b)), n_in)):
            m[o, k] = max(0.0, min(b, k + 1) - max(a, k))
    return m / m.sum(axis=1, keepdims=True)


def _apply(img, my, mx):
    return np.einsum("oy,yxc,px->opc", my, img, mx)


def bilinear(img, w, h):
    tri = lambda x: max(0.0, 1.0 - abs(x))
    return _apply(img, _kernel_matrix(h, img.shape[0], tri, 1), _kernel_matrix(w, img.shape[1], tri, 1))


def _keys(x, a=-0.5):
    x = abs(x)
    if x < 1:
        return (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
    if x < 2:
        return a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a
    return 0.0


def bicubic(img, w, h):
    return _apply(img, _kernel_matrix(h, img.shape[0], _keys, 2), _kernel_matrix(w, img.shape[1], _keys, 2))


def area_downscale(img, w, h):
    return _apply(img, _area_matrix(h, img.shape[0]), _area_matrix(w, img.shape[1]))


# ---------------------------------------------------------------- metrics
def _luma(img):
    return img @ LUMA


def _blur(y, sigma=1.0):
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(y, r, mode="edge")
    p = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, p)


def measure_staircase_wobble(img):
    """RMS (px) of per-row edge centroids around their best-fit line; one dominant edge per row."""
    g = np.abs(np.diff(_luma(img), axis=1))
    w = g.sum(axis=1)
    rows = np.nonzero(w > 0.25 * w.max())[0]
    xc = (g[rows] * (np.arange(g.shape[1]) + 1.0)).sum(axis=1) / w[rows]
    fit = np.polyval(np.polyfit(rows, xc, 1), rows)
    return float(np.sqrt(np.mean((xc - fit) ** 2)))


def measure_edge_width_and_overshoot(img):
    """Mean 10-90% width (px) and overshoot (fraction of step) of the edge crossing each row."""
    y = _luma(img)
    n = y.shape[1]
    q = max(2, n // 5)
    widths, overs = [], []
    for row in y:
        lo, hi = row[:q].mean(), row[-q:].mean()
        if abs(hi - lo) < 8:
            continue
        p = (row - lo) / (hi - lo)
        def cross(t):
            k = np.nonzero((p[:-1] < t) & (p[1:] >= t))[0]
            if k.size == 0:
                return None
            k = k[0]
            return k + (t - p[k]) / (p[k + 1] - p[k])
        a, b = cross(0.1), cross(0.9)
        if a is None or b is None or b < a:
            continue
        widths.append(b - a)
        overs.append(max(0.0, p.max() - 1.0, -p.min()))
    if not widths:
        return float("nan"), float("nan")
    return float(np.mean(widths)), float(np.mean(overs))


def _lab(img):
    c = img / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124564, 0.2126729, 0.0193339],
                        [0.3575761, 0.7151522, 0.1191920],
                        [0.1804375, 0.0721750, 0.9503041]])
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def measure_ciede2000(img, ref):
    L1, a1, b1 = _lab(img)
    L2, a2, b2 = _lab(ref)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(Cm7 / (Cm7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(np.abs(h1p - h2p) > 180, np.where(hs < 360, hs + 360, hs - 360), hs) / 2
    hpm = np.where(C1p * C2p == 0, hs, hpm)
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    SL = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Cpm7 = Cpm ** 7
    RT = -2 * np.sqrt(Cpm7 / (Cpm7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((hpm - 275) / 25) ** 2))))
    de = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))
    return float(de.mean())


def measure_texture_corr_energy(img, ref):
    a = _luma(img) - _blur(_luma(img))
    b = _luma(ref) - _blur(_luma(ref))
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    corr = float((a * b).sum()) / den if den > 0 else float("nan")
    energy = float(a.std() / b.std()) if b.std() > 0 else float("nan")
    return corr, energy


def measure_temporal_shimmer(frames, refs):
    if len(frames) < 2:
        return float("nan")
    d = [np.abs((_luma(frames[t]) - _luma(frames[t - 1])) - (_luma(refs[t]) - _luma(refs[t - 1]))).mean()
         for t in range(1, len(frames))]
    return float(np.mean(d))


def measure_psnr(img, ref):
    mse = float(((img - ref) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


# ---------------------------------------------------------------- native HUD
_FONT = {  # 3x5 digits
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001010010010",
    "8": "111101111101111", "9": "111101111001111"}


def composite_native_hud(lr, hr, text, x0=2, y0=2, k=2, color=(255, 255, 255)):
    """Draws `text` with crisp 1x pixels on the LR grid (k LR pixels per font pixel), the way a game draws
    its HUD at render resolution. The HR ground truth gets the same LR-aligned shapes by nearest mapping,
    never an HR HUD downsampled into the input. Returns (lr, hr, hr_mask)."""
    lr, hr = lr.copy(), hr.copy()
    mask = np.zeros(lr.shape[:2], bool)
    for n, ch in enumerate(text):
        bits = np.array([int(c) for c in _FONT[ch]], bool).reshape(5, 3)
        glyph = np.kron(bits, np.ones((k, k), bool))
        ys, xs = y0, x0 + n * 4 * k
        mask[ys:ys + glyph.shape[0], xs:xs + glyph.shape[1]] |= glyph
    lr[mask] = color
    H, W = hr.shape[:2]
    sy = ((np.arange(H) + 0.5) * lr.shape[0] / H).astype(int)
    sx = ((np.arange(W) + 0.5) * lr.shape[1] / W).astype(int)
    hmask = mask[sy][:, sx]
    hr[hmask] = color
    return lr, hr, hmask


# ---------------------------------------------------------------- synthetic scenes
def _render(fn, w, h, t, ss=4):
    """Supersampled render of fn(u, v, t) -> rgb over normalised [0,1]^2 coordinates."""
    o = (np.arange(ss) + 0.5) / ss
    u = ((np.arange(w)[:, None] + o[None, :]) / w).reshape(-1)
    v = ((np.arange(h)[:, None] + o[None, :]) / h).reshape(-1)
    uu, vv = np.meshgrid(u, v)
    return fn(uu, vv, t).reshape(h, ss, w, ss, 3).mean(axis=(1, 3))


def _hash_noise(u, v, freq, seed):
    x, y = u * freq, v * freq
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    def h(a, b):
        return np.modf(np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453)[0] % 1.0
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    top = h(xi, yi) * (1 - sx) + h(xi + 1, yi) * sx
    bot = h(xi, yi + 1) * (1 - sx) + h(xi + 1, yi + 1) * sx
    return top * (1 - sy) + bot * sy


def _diag(u, v, t):
    e = (u - 0.5 - 0.35 * (v - 0.5) - 0.013 * t) > 0
    return np.where(e[..., None], [210.0, 200.0, 190.0], [30.0, 40.0, 60.0])


def _foliage(u, v, t):
    uu = u + 0.011 * t
    n = 0.5 * _hash_noise(uu, v, 37, 1) + 0.3 * _hash_noise(uu, v, 83, 2) + 0.2 * _hash_noise(uu, v, 151, 3)
    g = 40 + 180 * n
    return np.stack([0.45 * g, g, 0.3 * g], axis=-1)


def _isolum(u, v, t):
    # Red/green pair with the same Rec.709 luma (on the encoded values the metrics use): the edge is chroma only.
    e = (u - 0.5 - 0.35 * (v - 0.5) - 0.013 * t) > 0
    return np.where(e[..., None], [201.0, 107.0, 110.0], [92.0, 140.0, 104.0])


def _hud_bg(u, v, t):
    uu = u + 0.02 * t
    n = _hash_noise(uu, v, 23, 4)
    return np.stack([60 + 120 * n, 50 + 90 * n, 80 + 60 * v], axis=-1)


def _sky(u, v, t):
    base = np.stack([90 + 60 * v, 140 + 50 * v, 230 - 20 * v], axis=-1)
    d2 = (u - 0.3 - 0.015 * t) ** 2 + (v - 0.35) ** 2
    return np.minimum(255.0, base + 255.0 * np.exp(-d2 / (2 * 0.012 ** 2))[..., None])


CATEGORIES = [  # name, scene, metrics with a meaning for it
    ("diagonal_edges", _diag, {"Staircase", "EdgeWidth", "Overshoot"}),
    ("foliage_noise", _foliage, {"TexCorr", "TexEnergy"}),
    ("isoluminant_edges", _isolum, set()),
    ("native_hud", _hud_bg, set()),
    ("sky_highlight", _sky, set()),
]
ALWAYS = {"dE2000", "TempShimmer", "PSNR(dB)"}
COLS = ["Staircase(px)", "EdgeWidth(px)", "Overshoot", "dE2000", "TexCorr", "TexEnergy", "TempShimmer", "PSNR(dB)"]


def make_sequence(fn, lw, lh, hw, hh, frames, hud=False):
    lr = [_render(fn, lw, lh, t) for t in range(frames)]
    hr = [_render(fn, hw, hh, t) for t in range(frames)]
    if hud:
        pairs = [composite_native_hud(a, b, "120") for a, b in zip(lr, hr)]
        lr, hr = [p[0] for p in pairs], [p[1] for p in pairs]
    return lr, hr


# ---------------------------------------------------------------- scoring
def score(outs, refs, want):
    m = {}
    if "Staircase" in want:
        m["Staircase(px)"] = float(np.mean([measure_staircase_wobble(o) for o in outs]))
    if "EdgeWidth" in want or "Overshoot" in want:
        wo = np.array([measure_edge_width_and_overshoot(o) for o in outs])
        m["EdgeWidth(px)"], m["Overshoot"] = float(wo[:, 0].mean()), float(wo[:, 1].mean())
    if "TexCorr" in want or "TexEnergy" in want:
        ce = np.array([measure_texture_corr_energy(o, r) for o, r in zip(outs, refs)])
        m["TexCorr"], m["TexEnergy"] = float(ce[:, 0].mean()), float(ce[:, 1].mean())
    m["dE2000"] = float(np.mean([measure_ciede2000(o, r) for o, r in zip(outs, refs)]))
    m["TempShimmer"] = measure_temporal_shimmer(outs, refs)
    m["PSNR(dB)"] = float(np.mean([measure_psnr(o, r) for o, r in zip(outs, refs)]))
    return m


def run_bench(args, lr, hw, hh):
    """Runs ls3_bench --eval-dir on the LR frames; returns {method: [frames]} for the methods that ran."""
    if not args.bench_exe:
        return {}
    tmp = tempfile.mkdtemp(prefix="ls3eval_")
    try:
        src, dst = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(src)
        for i, f in enumerate(lr):
            write_ppm(os.path.join(src, f"frame_{i:04d}.ppm"), f)
        cmd = [args.bench_exe, "--eval-dir", args.ori_dll, args.shaders, src, dst, str(hw), str(hh)]
        if args.warp:
            cmd.append("--warp")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode not in (0, 5):
            sys.exit(f"error: ls3_bench failed ({r.returncode}): {r.stderr.strip()}")
        got = {}
        for m in ("bilinear", "ls1", "ls2", "ls3_eco", "ls3_ultra"):
            d = os.path.join(dst, m)
            if os.path.isdir(d):
                fr = read_seq(d)
                if len(fr) == len(lr):
                    got["gpu_" + m] = fr
        return got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def upscale_all(args, lr, hw, hh):
    res = {"np_bilinear": [bilinear(f, hw, hh) for f in lr], "np_bicubic": [bicubic(f, hw, hh) for f in lr]}
    res.update(run_bench(args, lr, hw, hh))
    return res


def print_table(title, rows):
    print(f"\n## {title}")
    print("Method | " + " | ".join(COLS))
    for name, m in rows.items():
        cells = [("-" if c not in m else f"{m[c]:.3f}") for c in COLS]
        print(f"{name} | " + " | ".join(cells))


# ---------------------------------------------------------------- modes
def selftest(args):
    failures = []
    def check(cond, msg):
        if not cond:
            failures.append(msg)

    # Metric identities on a real frame.
    _, hr = make_sequence(_foliage, 48, 32, 72, 48, 2)
    ident = score(hr, hr, {"TexCorr", "TexEnergy"})
    check(ident["dE2000"] < 1e-9 and ident["TempShimmer"] == 0, "identity must give dE 0 and no shimmer")
    check(abs(ident["TexCorr"] - 1) < 1e-9 and abs(ident["TexEnergy"] - 1) < 1e-9, "identity texture must be 1/1")
    check(math.isinf(ident["PSNR(dB)"]), "identity PSNR must be infinite")
    hud_lr, hud_hr, hud_mask = composite_native_hud(np.zeros((32, 48, 3)), np.zeros((48, 72, 3)), "8")
    check(set(np.unique(hud_lr)) <= {0.0, 255.0}, "native HUD must be crisp 1x pixels on the LR grid")
    check(hud_mask.sum() > 0 and set(np.unique(hud_hr)) <= {0.0, 255.0}, "HUD ground truth must stay crisp")

    lw, lh, scale, frames = 96, 64, 1.5, 6
    hw, hh = round(lw * scale), round(lh * scale)
    for name, fn, want in CATEGORIES:
        lr, hr = make_sequence(fn, lw, lh, hw, hh, frames, hud=name == "native_hud")
        rows = {m: score(o, hr, want) for m, o in upscale_all(args, lr, hw, hh).items()}
        print_table(f"{name} {lw}x{lh} -> {hw}x{hh}, {frames} frames", rows)
        for meth, m in rows.items():
            check(all(math.isfinite(v) for v in m.values()), f"{name}/{meth}: non-finite metric {m}")
            check(m["PSNR(dB)"] > 18, f"{name}/{meth}: PSNR {m['PSNR(dB)']:.2f} implausibly low")
        bl, bc = rows["np_bilinear"], rows["np_bicubic"]
        if name == "diagonal_edges":
            check(bc["EdgeWidth(px)"] < bl["EdgeWidth(px)"], "bicubic edge must be narrower than bilinear")
            check(bl["Overshoot"] < 1e-9 < bc["Overshoot"], "bilinear cannot ring, bicubic must")
            check(bl["Staircase(px)"] < 0.5, "bilinear staircase on an antialiased edge must stay sub-pixel")
        if name == "foliage_noise":
            check(bl["TexEnergy"] < bc["TexEnergy"] < 1.05, "texture energy order: bilinear < bicubic < ~GT")
            check(bc["TexCorr"] >= bl["TexCorr"] - 0.01, "bicubic texture must correlate at least as well")
        if name == "sky_highlight":
            check(bl["dE2000"] < 2 and bc["dE2000"] < 2, "smooth sky must stay under dE 2")
        check(bc["PSNR(dB)"] >= bl["PSNR(dB)"] - 0.5, f"{name}: bicubic PSNR well below bilinear")

    if failures:
        print("\nSELFTEST FAILED")
        for f in failures:
            print("  - " + f)
        return 1
    print("\nSELFTEST PASSED")
    return 0


def seq_mode(args):
    hr = read_seq(args.seq_dir)
    if not hr:
        sys.exit(f"error: no {args.seq_dir}/frame_0000.ppm")
    hh, hw = hr[0].shape[:2]
    if any(f.shape != hr[0].shape for f in hr):
        sys.exit("error: frames differ in size")
    lw, lh = max(1, round(hw / args.scale)), max(1, round(hh / args.scale))
    lr = [area_downscale(f, lw, lh) for f in hr]
    want = {"Staircase", "EdgeWidth", "Overshoot", "TexCorr", "TexEnergy"}
    rows = {m: score(o, hr, want) for m, o in upscale_all(args, lr, hw, hh).items()}
    print_table(f"{args.seq_dir}: {len(hr)} frames {lw}x{lh} -> {hw}x{hh}", rows)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--seq-dir")
    p.add_argument("--scale", type=float, default=1.5)
    p.add_argument("--bench-exe")
    p.add_argument("--ori-dll")
    p.add_argument("--shaders")
    p.add_argument("--warp", action="store_true")
    args = p.parse_args()
    if args.scale <= 1.0:
        p.error("--scale must be > 1")
    if args.bench_exe and not (args.ori_dll and args.shaders):
        p.error("--bench-exe needs --ori-dll and --shaders")
    return selftest(args) if args.selftest else seq_mode(args)


if __name__ == "__main__":
    sys.exit(main())
