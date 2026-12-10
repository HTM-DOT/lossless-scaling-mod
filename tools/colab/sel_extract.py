"""Learned-selector dataset: per sampled pixel, the 6 endpoints (A0 A1 B0 B1 C0 C1) of LSFG 4 + C_T with
their base score s0 (= LSFG 4's logit - penalty, -inf if off-screen), luma and features, plus truth.
usage: py tools/colab/sel_extract.py <dump dir> tools <out.npz> [pixels per pair]  (needs fNN_prev_* burst pairs)"""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from emulate_lsfg5_offline import load, Pair, synth, plum, temporal

d, out = Path(sys.argv[1]), Path(sys.argv[3])
NPIX = int(sys.argv[4]) if len(sys.argv) > 4 else 30000
rng = np.random.default_rng(1234)
EP = ["A0", "A1", "B0", "B1", "C0", "C1"]
acc = {k: [] for k in ("s0", "Y", "F", "truth", "ov", "ovY", "y4", "yct", "pair")}

for pi, p in enumerate(sorted({q.name.split("_")[0] + "_" for q in d.glob("f??_truth.dds")})):
    if not (d / f"{p}prev_truth.dds").exists():
        continue
    D, prev = load(d, p), load(d, p + "prev_")
    if D["hdr"] or prev["fla"].shape != D["fla"].shape:
        continue
    args = (D["f0"], D["f1"], D["fla"], D["flb"], D["logits"], D["inv"])
    P = Pair(*args)
    ct, _ = temporal(prev, D, P.w)
    PC = Pair(*args, flc=ct)
    y4, yct = plum(synth(P)[..., :3]), plum(synth(PC)[..., :3])
    h, w = P.h, P.w
    idx = rng.choice(h * w, size=min(NPIX, h * w), replace=False)
    yy, xx = idx // w, idx % w
    at = lambda a: a[yy, xx]

    # LSFG 4 core (synth, cw = 1, no extras), at the sampled pixels.
    names = PC.cands
    valid = np.stack([at(PC.valid[k]) for k in EP], -1)
    lg = at(PC.logits)  # (n, 6) endpoint logits, C = max(A, B) per side
    err = np.stack([np.abs(at(PC.Y[k + "0"]) - at(PC.Y[k + "1"])) for k in names], -1)  # (n, 3)
    b = err.min(-1, keepdims=True)
    excess = (err - b) / (0.03 + b) * 2.0
    bidir = 1 / (1 + np.abs(lg[:, 0::2] - lg[:, 1::2]) * 0.75)
    both = valid[:, 0::2] * valid[:, 1::2]
    pen = np.minimum(excess * bidir * both, 6.0)
    s0 = lg - np.repeat(pen, 2, -1)
    s0 = np.where(valid > 0, s0, -1e4)
    Y = np.stack([plum(at(PC.c[k])[..., :3]) for k in EP], -1)

    # Overrides that the learned blend leaves alone (static lock / LSFG 4 fallback).
    f0, f1 = at(P.f0)[..., :3], at(P.f1)[..., :3]
    du = np.abs(f0 - f1).max(-1)
    fsq = at(P.flowSq)
    best_ab = err[:, :2].min(-1)
    ov = ((fsq < 2.25) & (best_ab > 0.08) & (du < 0.015)) | ((fsq < 0.2025) & (du < 0.015))
    ovY = plum(0.5 * (f0 + f1))

    # Check: s0 with no correction reproduces the emulator's +C_T output.
    wgt = np.exp(s0 - s0.max(-1, keepdims=True))
    yrep = (wgt * Y).sum(-1) / np.maximum(wgt.sum(-1), 1e-20)
    yrep = np.where(ov, ovY, yrep)
    ok = (wgt.sum(-1) > 0)
    dev = np.abs(yrep - at(yct))[ok]
    assert np.percentile(dev, 99.9) < 2e-3, f"replication off: p99.9 {np.percentile(dev, 99.9)}"

    # Features per endpoint.
    fl = {k: at(PC.f[k]) for k in names}  # (n, 4) t2 layout, full-res px
    vmag = {k: np.linalg.norm(fl[k][:, 2:] - fl[k][:, :2], axis=-1) for k in names}
    agree = {k: np.min([np.linalg.norm(fl[k] - fl[j], axis=-1) for j in names if j != k], axis=0) for k in names}
    ybase = yrep
    # Spec 5.5 ideas as endpoint features (the CV decides their weight): chroma / ordinal-gradient endpoint
    # disagreement per candidate, and the flow-divergence side bias (+ = revealed in F1, - = covered in F1).
    ech = {k: np.abs(at(PC.CC[k + "0"]) - at(PC.CC[k + "1"])).sum(-1) for k in names}
    eord = {k: 0.5 * np.abs(at(PC.G[k + "0"]) - at(PC.G[k + "1"])) for k in names}
    dv = at(PC.div)
    bo = np.sign(dv) * np.clip((np.abs(dv) - 0.25) / 0.25, 0, 1)
    bo_err = bo * np.clip((b[:, 0] - 0.04) / 0.04, 0, 1)
    F = []
    for i, k in enumerate(EP):
        c, s = k[0], int(k[1])
        ci = names.index(c)
        o = 2 * ci + (1 - s)  # other side of the same candidate
        F.append(np.stack([
            err[:, ci] * 10, np.minimum(excess[:, ci], 20) / 4, lg[:, i] / 4, lg[:, o] / 4,
            np.abs(lg[:, i] - lg[:, o]) / 4, valid[:, o], vmag[c] / 16, np.minimum(agree[c], 32) / 8,
            np.full(len(idx), s, np.float32), np.full(len(idx), float(c == "C"), np.float32),
            np.abs(at(PC.G[k])), np.abs(Y[:, i] - ybase) * 10, b[:, 0] * 10, du * 10,
            ech[c] * 10, eord[c], (2 * s - 1) * bo, (2 * s - 1) * bo_err,
        ], -1))
    F = np.stack(F, 1).astype(np.float32)  # (n, 6, nf)

    for k, v in (("s0", s0), ("Y", Y), ("F", F), ("truth", plum(at(D["truth"])[..., :3])), ("ov", ov), ("ovY", ovY),
                 ("y4", at(y4)), ("yct", at(yct)), ("pair", np.full(len(idx), pi, np.int16))):
        acc[k].append(v.astype(np.float32) if v.dtype == np.float64 else v)
    print(p, "ok", flush=True)

np.savez_compressed(out, **{k: np.concatenate(v) for k, v in acc.items()})
print("saved", out, sum(len(v) for v in acc["pair"]))
