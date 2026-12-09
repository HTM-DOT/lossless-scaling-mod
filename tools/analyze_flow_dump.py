"""Analyse an LSFG 4 flow capture (Ctrl+Shift+F10 -> %LOCALAPPDATA%\\LS2LSFG4\\dumps\\<time>).

Ordinary dumps have no true mid-frame, so they measure flow *consistency*: each candidate warps
frame0 and frame1 to the generated time exactly as Shader 256 does; where the two warped samples
disagree, that candidate's flow is wrong (or the pixel is occluded / off-screen). Consistency can be
fooled (flat or repeating texture), so never pick flows by it and then score with it.

Ground-truth dumps (timed FlowCapture=N) also hold truth.dds, the real frame between frame0 and
frame1 (one source frame was held back, so the motion is twice the game's), plus the t = 0.5 frames
of LSFG 4 (mid_lsfg4.dds) and LSFG 3.1 (mid_256.dds): those are scored against the truth.

Usage:  python analyze_flow_dump.py <dump dir>      (writes fNN_residual.png / fNN_disagree.png there)
        python analyze_flow_dump.py --selftest
"""
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# DXGI format -> (numpy dtype, channels, scale to 0..1 or None for float)
FORMATS = {
    2: (np.float32, 4, None), 10: (np.float16, 4, None), 11: (np.uint16, 4, 65535.0),
    16: (np.float32, 2, None), 28: (np.uint8, 4, 255.0), 29: (np.uint8, 4, 255.0),
    87: (np.uint8, 4, 255.0), 91: (np.uint8, 4, 255.0), 34: (np.float16, 2, None),
    41: (np.float32, 1, None), 54: (np.float16, 1, None), 49: (np.uint8, 2, 255.0),
    56: (np.uint16, 1, 65535.0), 61: (np.uint8, 1, 255.0),
}


def read_dds(path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"DDS " or raw[84:88] != b"DX10":
        raise ValueError(f"{path}: not a DX10 DDS")
    h, w = struct.unpack_from("<II", raw, 12)
    fmt = struct.unpack_from("<I", raw, 128)[0]
    if fmt == 24:  # R10G10B10A2_UNORM
        v = np.frombuffer(raw, np.uint32, h * w, 148).reshape(h, w)
        return np.stack([(v >> s) & 0x3FF for s in (0, 10, 20)], -1).astype(np.float32) / 1023.0
    if fmt not in FORMATS:
        raise ValueError(f"{path}: DXGI format {fmt} not supported")
    dt, ch, scale = FORMATS[fmt]
    a = np.frombuffer(raw, dt, h * w * ch, 148).reshape(h, w, ch).astype(np.float32)
    if scale:
        a /= scale
    if fmt in (87, 91):
        a[..., :3] = a[..., 2::-1].copy()  # BGRA -> RGBA
    return a


def write_dds(path, arr, fmt=2):
    """Test helper: RGBA32F or other float32 array as DX10 DDS (same layout the mod writes)."""
    h, w, ch = arr.shape
    hdr = [0] * 37
    hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[7] = 0x20534444, 124, 0x100F, h, w, w * ch * 4, 1
    hdr[19], hdr[20], hdr[21], hdr[27] = 32, 4, 0x30315844, 0x1000
    hdr[32], hdr[33], hdr[35] = fmt, 3, 1
    Path(path).write_bytes(struct.pack("<37I", *hdr) + arr.astype(np.float32).tobytes())


def sample(img, x, y):
    """Bilinear sample with clamp-to-edge (like Lossless's sampler) at pixel-centre coords."""
    h, w = img.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1)
    y = np.clip(y - 0.5, 0, h - 1)
    x0 = np.minimum(np.floor(x).astype(int), w - 2 if w > 1 else 0)
    y0 = np.minimum(np.floor(y).astype(int), h - 2 if h > 1 else 0)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def luma(c):
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def analyse_frame(d, prefix):
    f0 = read_dds(d / f"{prefix}frame0.dds")
    f1 = read_dds(d / f"{prefix}frame1.dds")
    cb = (d / f"{prefix}cb0.bin").read_bytes()
    inv_scale, ts = struct.unpack_from("<ff", cb, 0x18)
    h, w = f0.shape[:2]
    py, px = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    res, flows, oob = [], [], []
    for name in ("flowA", "flowB"):
        fl = read_dds(d / f"{prefix}{name}.dds")
        fh, fw = fl.shape[:2]
        f = sample(fl, px * fw / w, py * fh / h) * inv_scale  # same uv lookup as the shader
        x0, y0 = px + f[..., 0] * 2 * ts, py + f[..., 1] * 2 * ts
        x1, y1 = px + f[..., 2] * 2 * (1 - ts), py + f[..., 3] * 2 * (1 - ts)
        c0 = sample(f0, x0, y0)
        c1 = sample(f1, x1, y1)
        res.append(np.abs(luma(c0) - luma(c1)))
        flows.append(f)
        out = (x0 < 0) | (x0 > w) | (y0 < 0) | (y0 > h) | (x1 < 0) | (x1 > w) | (y1 < 0) | (y1 > h)
        oob.append(out)
    best = np.minimum(res[0], res[1])
    disagree = np.linalg.norm(flows[0] - flows[1], axis=-1)
    mag = np.linalg.norm(flows[0][..., :2], axis=-1)
    edge = np.zeros((h, w), bool)
    bx, by = max(1, w // 20), max(1, h // 20)
    edge[:by], edge[-by:], edge[:, :bx], edge[:, -bx:] = True, True, True, True
    bad = best > 0.08
    stats = {
        "ts": ts, "flow_scale": 1.0 / inv_scale if inv_scale else 0.0,
        "flow_mean": float(mag.mean()), "flow_p95": float(np.percentile(mag, 95)),
        "res_mean": float(best.mean()), "res_p95": float(np.percentile(best, 95)),
        "bad_pct": 100.0 * float(bad.mean()),
        "bad_edge_pct": 100.0 * float(bad[edge].mean()), "bad_inner_pct": 100.0 * float(bad[~edge].mean()),
        "disagree_mean": float(disagree.mean()), "oob_pct": 100.0 * float((oob[0] & oob[1]).mean()),
    }
    Image.fromarray((np.clip(best / 0.25, 0, 1) * 255).astype(np.uint8)).save(d / f"{prefix}residual.png")
    Image.fromarray((np.clip(disagree / 8.0, 0, 1) * 255).astype(np.uint8)).save(d / f"{prefix}disagree.png")
    return stats


def score_truth(d, prefix):
    """Error of each t = 0.5 frame against the held-back real frame (RGB, 0..1)."""
    truth = read_dds(d / f"{prefix}truth.dds")[..., :3]
    f0 = read_dds(d / f"{prefix}frame0.dds")[..., :3]
    f1 = read_dds(d / f"{prefix}frame1.dds")[..., :3]
    h, w = truth.shape[:2]
    edge = np.zeros((h, w), bool)
    by, bx = max(1, h // 20), max(1, w // 20)
    edge[:by], edge[-by:], edge[:, :bx], edge[:, -bx:] = True, True, True, True
    out = {}
    for name, img in (("lsfg4", read_dds(d / f"{prefix}mid_lsfg4.dds")[..., :3]),
                      ("lsfg3", read_dds(d / f"{prefix}mid_256.dds")[..., :3]), ("blend", 0.5 * (f0 + f1))):
        err = np.abs(luma(img) - luma(truth))
        mse = float(((img - truth) ** 2).mean())
        out[name] = {"psnr": 10 * np.log10(1.0 / max(mse, 1e-12)), "mae": float(err.mean()),
                     "bad": 100.0 * float((err > 0.08).mean()), "bad_edge": 100.0 * float((err[edge] > 0.08).mean())}
        if name == "lsfg4":
            Image.fromarray((np.clip(err / 0.25, 0, 1) * 255).astype(np.uint8)).save(d / f"{prefix}truth_err.png")
    return out


def analyse(d):
    d = Path(d)
    truth = sorted({p.name.split("_")[0] + "_" for p in d.glob("f??_truth.dds")})
    if truth:
        print("ground truth (t = 0.5 vs held-back real frame): PSNR dB | luma MAE | bad% all/edge")
        print("frame   LSFG 4                         LSFG 3.1                       blend f0+f1")
        tot = {}
        for p in truth:
            s = score_truth(d, p)
            for k, v in s.items():
                for m, x in v.items():
                    tot.setdefault(k, {}).setdefault(m, []).append(x)
            print(p[:-1] + "   " + "   ".join(f"{s[k]['psnr']:5.2f} {s[k]['mae']:.4f} {s[k]['bad']:4.1f}/{s[k]['bad_edge']:4.1f}"
                                            for k in ("lsfg4", "lsfg3", "blend")))
        print("mean  " + "   ".join(f"{np.mean(tot[k]['psnr']):5.2f} {np.mean(tot[k]['mae']):.4f} "
                                    f"{np.mean(tot[k]['bad']):4.1f}/{np.mean(tot[k]['bad_edge']):4.1f}" for k in ("lsfg4", "lsfg3", "blend")))
        print(f"LSFG 4 error heatmaps: {d}\\fNN_truth_err.png (white = 0.25 luma error)\n")
    prefixes = sorted({p.name.split("_")[0] + "_" for p in d.glob("f??_frame0.dds")})
    if not prefixes:
        sys.exit(f"no fNN_frame0.dds in {d}")
    print("frame   ts  scale  |flow| mean/p95   residual mean/p95   bad% all/edge/inner   flowA-B  offscreen%")
    for p in prefixes:
        s = analyse_frame(d, p)
        print(f"{p[:-1]}  {s['ts']:.2f}  {s['flow_scale']:.2f}  {s['flow_mean']:6.2f} / {s['flow_p95']:6.2f}"
              f"     {s['res_mean']:.4f} / {s['res_p95']:.4f}      {s['bad_pct']:5.1f} / {s['bad_edge_pct']:5.1f} / {s['bad_inner_pct']:5.1f}"
              f"     {s['disagree_mean']:6.2f}   {s['oob_pct']:5.1f}")
    print("bad% = pixels whose best candidate still disagrees by > 0.08 luma (wrong flow, occlusion or off-screen).")
    print(f"heatmaps: {d}\\fNN_residual.png (white = 0.25 luma error), fNN_disagree.png (white = 8 px)")


def selftest():
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="lsmod_dumptest_"))
    w, h, s = 96, 64, 12.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    scene = lambda x, y: np.stack([0.5 + 0.3 * np.sin(x * 0.4) * np.cos(y * 0.3)] * 3 + [np.ones_like(x)], -1)
    write_dds(d / "f00_frame0.dds", scene(xx, yy))
    write_dds(d / "f00_frame1.dds", scene(xx - s, yy))
    flow = np.zeros((h // 2, w // 2, 4), np.float32)  # half-res flow, flow scale 0.5
    flow[..., 0], flow[..., 2] = -s * 0.5 * 0.5, s * 0.5 * 0.5
    write_dds(d / "f00_flowA.dds", flow)
    write_dds(d / "f00_flowB.dds", flow + np.array([3.0, 0, 3.0, 0], np.float32))
    (d / "f00_cb0.bin").write_bytes(bytes(0x18) + struct.pack("<ff", 2.0, 0.5) + bytes(16))
    st = analyse_frame(d, "f00_")
    assert abs(st["flow_scale"] - 0.5) < 1e-6, st
    assert abs(st["flow_mean"] - s * 0.5) < 1e-3, st                    # flows rescaled to full-res pixels
    inner = st["bad_inner_pct"]
    assert inner < 1.0 and st["res_mean"] < 0.02, st                   # exact candidate A warps consistently
    assert st["bad_edge_pct"] > inner, st                              # entering content shows at the edge
    assert abs(st["disagree_mean"] - 3.0 * 2 * np.sqrt(2)) < 1e-2, st  # |A-B| over 4 channels, x2 scale
    print("selftest ok", {k: round(v, 4) for k, v in st.items()})
    # Ground truth: LSFG 4 = exact mid frame, LSFG 3.1 = half a step off, blend = ghosted.
    write_dds(d / "f00_truth.dds", scene(xx - s * 0.5, yy))
    write_dds(d / "f00_mid_lsfg4.dds", scene(xx - s * 0.5, yy))
    write_dds(d / "f00_mid_256.dds", scene(xx - s * 0.25, yy))
    tr = score_truth(d, "f00_")
    assert tr["lsfg4"]["mae"] < 1e-6 and tr["lsfg4"]["psnr"] > 100, tr
    assert tr["lsfg3"]["mae"] > 0.01 and tr["blend"]["mae"] > 0.01, tr
    assert (d / "f00_truth_err.png").exists()
    print("truth selftest ok", {k: round(v["mae"], 4) for k, v in tr.items()})


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 2:
        analyse(sys.argv[1])
    else:
        sys.exit(__doc__)
