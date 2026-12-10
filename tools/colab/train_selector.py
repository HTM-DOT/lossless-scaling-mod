"""CPU trainer for the LSFG 5 learned endpoint selector (kSelectW in shaders/lsfg4_interpolate.hlsl).

Reads sel_*.npz from sel_extract.py, fits the linear score correction s = s0 + F[:, :, FEATS] . w by L-BFGS on a
Charbonnier luma loss (what the Colab notebook does with Adam), validates it leaving one game out, and prints
the shader line. Scoring = bad% (|luma error| > 0.08) over every sampled pixel, overrides (static lock /
LSFG 4 fallback) applied, as in the emulator.

usage: py tools/colab/train_selector.py <sel_*.npz> [...] [--per-pair N] [--l2 X] [--feats 0-11,14-17]
                                       [--dumps <dumps root>] [--phase]
       (the game name is the npz name after its timestamp: sessions of the same game are pooled in CV)
--dumps reads each pair's ts_flow from <root>/<session>/fNN_cb0.bin (sel_<session>.npz). The captures synthesise
the mid frame at t = 0.5 from flows the CNN computed for ts_flow; in game both phases always match. --phase adds
the feature (2 side - 1)(1 - 2 ts_flow) so the fit attributes that capture-only mismatch to it; the shader
leaves it out (0 at matched phase). "in-phase" = pairs with |ts_flow - 0.5| < 0.2, the game-like subset.
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BAD, EPS = 0.08, 1e-4
# 11 (|Y - softmax-blended Y|) needs a second softmax and measured no gain; 12, 13 are per pixel (cancel in the
# softmax); 14.. = spec 5.5 chroma / ordinal / divergence features (no gain in leave-one-game-out either).
FEATS = list(range(11))


PHASE = False


def load(paths, per_pair, rng, dumps=None):
    games = {}
    for p in paths:
        d = dict(np.load(p))
        live = (~d["ov"].astype(bool)) & (d["s0"].max(-1) > -1e3)
        d["live"] = live
        m = re.match(r"sel_\d+_\d+_?(.*)", Path(p).stem)
        game = (m.group(1) if m and m.group(1) else Path(p).stem)
        # Training subset: per_pair live pixels of each pair.
        tr = []
        for q in np.unique(d["pair"]):
            idx = np.flatnonzero(live & (d["pair"] == q))
            tr.append(rng.choice(idx, size=min(per_pair, len(idx)), replace=False))
        d["train"] = np.concatenate(tr)
        d["name"] = Path(p).stem
        d["ts"] = np.full(len(d["truth"]), 0.5, np.float32)
        if dumps:
            pre = sorted({q.name.split("_")[0] for q in (Path(dumps) / d["name"][4:]).glob("f??_truth.dds")})
            for q in np.unique(d["pair"]):
                cb = (Path(dumps) / d["name"][4:] / f"{pre[q]}_cb0.bin").read_bytes()
                d["ts"][d["pair"] == q] = struct.unpack_from("<f", cb, 0x1C)[0]
        games.setdefault(game, []).append(d)
    return games


def feats(d, idx):
    F = d["F"][idx][..., FEATS]
    if PHASE:
        side = np.array([-1, 1, -1, 1, -1, 1], np.float32)
        F = np.concatenate([F, (side[None, :] * (1 - 2 * d["ts"][idx])[:, None])[..., None]], -1)
    return F


def predict(w, s0, F, Y):
    s = s0 + F @ w
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return (p * Y).sum(-1), p


def fit(sets, l2, w0=None):
    s0 = np.concatenate([d["s0"][d["train"]] for d in sets]).astype(np.float64)
    F = np.concatenate([feats(d, d["train"]) for d in sets]).astype(np.float64)
    Y = np.concatenate([d["Y"][d["train"]] for d in sets]).astype(np.float64)
    t = np.concatenate([d["truth"][d["train"]] for d in sets]).astype(np.float64)
    n = len(t)

    def f(w):
        s = s0 + F @ w
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        y = (p * Y).sum(-1)
        r = y - t
        c = np.sqrt(r * r + EPS)
        dy = r / c / n
        # dy/dw = sum_e p_e (Y_e - y) F_e
        g = np.einsum("n,ne,nef->f", dy, p * (Y - y[:, None]), F)
        return c.mean() + l2 * (w @ w), g + 2 * l2 * w

    res = minimize(f, np.zeros(F.shape[-1]) if w0 is None else w0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x.astype(np.float32)


def evaluate(w, d, game_phase=False):
    """bad% LSFG 4 / C_T / learned over every sampled pixel; per-pair learned vs C_T (> 0.5 pp).
    game_phase: the phase feature at 0 (matched phase), as the shader runs it."""
    y = d["yct"].copy()
    live = np.flatnonzero(d["live"])
    for c in range(0, len(live), 300000):
        i = live[c:c + 300000]
        F = feats(d, i)
        if PHASE and game_phase:
            F[..., -1] = 0.0
        y[i] = predict(w, d["s0"][i], F, d["Y"][i])[0]
    y = np.where(d["ov"].astype(bool), d["ovY"], y)
    e = lambda yy: np.abs(yy - d["truth"]) > BAD
    b4, bc, bl = e(d["y4"]), e(d["yct"]), e(y)
    per = [(100 * bc[d["pair"] == q].mean(), 100 * bl[d["pair"] == q].mean()) for q in np.unique(d["pair"])]
    ph = np.abs(d["ts"] - 0.5) < 0.2
    pm = lambda b: 100 * b[ph].mean() if ph.any() else float("nan")
    return dict(lsfg4=100 * b4.mean(), ct=100 * bc.mean(), learned=100 * bl.mean(), np=int(len(np.unique(d["pair"][ph]))),
                p4=pm(b4), pct=pm(bc), pl=pm(bl),
                better=sum(b < a - 0.5 for a, b in per), worse=sum(b > a + 0.5 for a, b in per), frames=len(per),
                worst=max(b - a for a, b in per))


def show(tag, r):
    print(f"  {tag:45s} bad% LSFG4 {r['lsfg4']:5.2f}  C_T {r['ct']:5.2f}  learned {r['learned']:5.2f} "
          f"({100 * (r['learned'] / r['lsfg4'] - 1):+5.1f}% vs LSFG4) | pairs vs C_T +{r['better']}/-{r['worse']} "
          f"of {r['frames']}, worst {r['worst']:+.1f} pp | in-phase ({r['np']} pairs) {r['p4']:5.2f} / {r['pct']:5.2f} / "
          f"{r['pl']:5.2f}", flush=True)


def main():
    args = sys.argv[1:]
    per_pair = int(args[args.index("--per-pair") + 1]) if "--per-pair" in args else 6000
    l2 = float(args[args.index("--l2") + 1]) if "--l2" in args else 1e-4
    paths = [a for a in args if a.endswith(".npz")]
    if "--feats" in args:
        FEATS[:] = [i for part in args[args.index("--feats") + 1].split(",")
                    for i in (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))]
    print("features", FEATS)
    global PHASE
    PHASE = "--phase" in args
    games = load(paths, per_pair, np.random.default_rng(7), args[args.index("--dumps") + 1] if "--dumps" in args else None)
    allsets = [d for v in games.values() for d in v]
    print(f"{len(allsets)} sessions, games: {', '.join(f'{g} ({len(v)})' for g, v in games.items())}")

    cur = np.array([0.6896, 0.9552, -0.2244, 0.2502, -0.1821, 0.1171, -1.1296, 0.1247, 2.2668, 1.2463, -0.6281], np.float32)
    if FEATS == list(range(11)):
        print("current shader weights (in-sample for the sessions they were trained on):")
        for d in allsets:
            show(d["name"], evaluate(np.append(cur, 0.0) if PHASE else cur, d, True))

    if len(games) > 1:
        print("leave one game out:")
        for g in games:
            w = fit([d for h, v in games.items() if h != g for d in v], l2)
            for d in games[g]:
                show(f"{d['name']} (held out)", evaluate(w, d, True))

    w = fit(allsets, l2)
    print("final (all sessions, in-sample):")
    tot = {k: 0.0 for k in ("lsfg4", "ct", "learned")}
    for d in allsets:
        r = evaluate(w, d, True)
        show(d["name"], r)
        for k in tot:
            tot[k] += r[k] / len(allsets)
    print(f"  mean bad%: LSFG4 {tot['lsfg4']:.2f}  C_T {tot['ct']:.2f}  learned {tot['learned']:.2f}")
    if PHASE:
        print(f"phase feature weight {w[-1]:.4f} (capture-only, dropped from the shader)")
        w = w[:-1]
    print(f"static const float kSelectW[{len(w)}] = {{" + ", ".join(f"{v:.4f}f" for v in w) + "};  // features", FEATS)


if __name__ == "__main__":
    main()
