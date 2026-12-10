"""LSFG 5 Phase 0 offline emulator: score the spatial LSFG 5 ideas against real ground-truth dumps.

Ports CS_LSFG4_SynthesisFast (full-res patch-luma path, the one Intel iGPUs run) to NumPy, checks the
port against the GPU's mid_lsfg4.dds, then adds the LSFG 5 spatial changes one at a time and scores
every variant against truth.dds (the held-back real mid frame):
  chroma   - candidate error = (1-w)|dY| + w(|dCo|+|dCg|) + l_ord * ordinal-gradient term   (spec 5.5.3)
  disocc   - flow-divergence unilateral endpoint weighting                                 (spec 5.5.1)
  hud      - nearest-phase lock on changing static HUD pixels (single-pair envelope, no EMA) (spec 5.5.2)
  detail   - hull-clamped Catmull-Rom endpoint samples (anti mid-frame blur)               (spec 5.7.1)
Burst captures (FlowCaptureBurst=2) also hold fNN_prev_*, the (f0, f2) pair before the (f2, f4) test pair;
for those the temporal subsystem (5.4) is scored too:
  C_T      - prior-pair velocity carried to the current mid grid, a third softmax candidate
  tiebreak - prefer the CNN candidate nearer C_T where A and B fit equally well
  quad     - constant-acceleration trajectory correction; 'quad(spec sign)' uses the spec's opposite sign

Usage:  py tools/emulate_lsfg5_offline.py <dump dir> [<dump dir> ...] [max frames per dir]
        py tools/emulate_lsfg5_offline.py --selftest
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_flow_dump import read_dds, sample  # noqa: E402

LOG2E = 1.442695


def plum(c):  # PerceptualLuma (SDR)
    return 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]


def cocg(c):
    return np.stack([c[..., 0] - c[..., 2], c[..., 1] - 0.5 * (c[..., 0] + c[..., 2])], -1)


def catmull_rom(img, x, y):
    """Catmull-Rom sample at pixel-centre coords, clamped to the 2x2 bilinear footprint (no ringing)."""
    h, w = img.shape[:2]
    x, y = np.clip(x - 0.5, 0, w - 1), np.clip(y - 0.5, 0, h - 1)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = (x - ix)[..., None], (y - iy)[..., None]

    def wts(t):
        return [((-t + 2) * t - 1) * t * 0.5, ((3 * t - 5) * t * t + 2) * 0.5,
                ((-3 * t + 4) * t + 1) * t * 0.5, (t - 1) * t * t * 0.5]
    wx, wy = wts(tx), wts(ty)
    out, lo, hi = 0.0, None, None
    for j in range(4):
        yy = np.clip(iy + j - 1, 0, h - 1)
        row = 0.0
        for i in range(4):
            v = img[yy, np.clip(ix + i - 1, 0, w - 1)]
            row = row + v * wx[i]
            if i in (1, 2) and j in (1, 2):
                lo = v if lo is None else np.minimum(lo, v)
                hi = v if hi is None else np.maximum(hi, v)
        out = out + row * wy[j]
    return np.clip(out, lo, hi)


def flow_at(fl, px, py, w, h, inv_scale):
    fh, fw = fl.shape[:2]
    return sample(fl, px * fw / w, py * fh / h) * inv_scale


def winner_flow(fla, flb, logits, inv_scale):
    """Candidate with the higher raw logit, per flow pixel, in full-res px."""
    win_a = np.maximum(logits[..., 0], logits[..., 1]) >= np.maximum(logits[..., 2], logits[..., 3])
    return np.where(win_a[..., None], fla, flb) * inv_scale


def carry_prior(vp, cell, splat=True, k=1.0):
    """Carry the prior velocity field k pairs forward (constant velocity), on the flow grid.
    splat=False is the spec's scatter-free 2-step pull q = p - V(q): it starts from V at p itself, so
    where an object now is but was not (its leading part, |V| of a few cells) it reads background motion.
    splat=True scatters every prior cell to p + V (largest |V| wins a cell, like an InterlockedMax on a
    packed key in cs_5_0) and keeps the pull only for cells nothing landed on."""
    fh, fw = vp.shape[:2]
    gy, gx = np.mgrid[0:fh, 0:fw].astype(np.float32) + 0.5
    q = np.stack([gx, gy], -1) - k * vp / cell
    q = np.stack([gx, gy], -1) - k * sample(vp, q[..., 0], q[..., 1]) / cell
    pulled = sample(vp, q[..., 0], q[..., 1])
    if not splat:
        return pulled
    out = np.zeros_like(vp)
    best = np.full((fh, fw), -1.0, np.float32)
    mag = np.linalg.norm(vp, axis=-1)
    tx, ty = gx + k * vp[..., 0] / cell - 0.5, gy + k * vp[..., 1] / cell - 0.5
    for ox in (0, 1):  # 2x2 footprint: no holes inside a uniformly moving region
        for oy in (0, 1):
            ix, iy = (np.floor(tx) + ox).astype(int).ravel(), (np.floor(ty) + oy).astype(int).ravel()
            ok = (ix >= 0) & (ix < fw) & (iy >= 0) & (iy < fh)
            order = np.argsort(mag.ravel()[ok])  # ascending: the largest |V| is written last and wins
            src = np.flatnonzero(ok)[order]
            out[iy[src], ix[src]] = vp.reshape(-1, 2)[src]
            best[iy[src], ix[src]] = mag.ravel()[src]
    return np.where((best >= 0)[..., None], out, pulled)


def temporal(prev, cur, w, ts=0.5, accel_scale=0.75, splat=True):
    """Spec 5.4 from a burst capture: prev = (f0, f2) pair, cur = (f2, f4) pair, both 2 dt apart.
    Returns (C_T at flow res in full-res px, quadratic sample shift at flow res in full-res px).
    The prior velocity lives on the (f0, f2) mid grid (time f1); constant velocity carries it one pair
    (f1 -> f3) onto the current mid grid."""
    vp = winner_flow(prev["fla"], prev["flb"], prev["logits"], prev["inv"])
    vp = vp[..., 2:] - vp[..., :2]
    vc = winner_flow(cur["fla"], cur["flb"], cur["logits"], cur["inv"])
    vc = vc[..., 2:] - vc[..., :2]
    # The prior flow was estimated on its sub-frame's grid (phase ts_flow of the prior pair): (1 - tau_hist + ts) pairs
    # separate it from the current grid. Dumps without ts_flow (selftests) are mid-pair.
    prior = carry_prior(vp, w / vc.shape[1], splat, k=1.0 - prev.get("ts_flow", 0.5) + ts)
    ct = np.concatenate([-0.5 * prior, 0.5 * prior], -1)  # t2 layout: the shader scales xy by 2ts, zw by 2(1-ts)
    a = vc - prior
    v = np.linalg.norm(vc, axis=-1, keepdims=True)
    coh = np.exp(-(a ** 2).sum(-1, keepdims=True) / (0.35 * v + 1.25) ** 2)
    a = np.clip(a, -0.45 * v, 0.45 * v) * coh * accel_scale
    # Constant acceleration: the true position at ts sits -0.5 ts (1-ts) a off the linear chord, so the
    # pixel that now shows a point sees it shifted by that much: its warp sources move back by it.
    return ct, -0.5 * ts * (1 - ts) * a


class Pair:
    """Everything a variant needs, sampled once per dump frame (t = 0.5, like mid_lsfg4.dds)."""

    def __init__(self, f0, f1, fla, flb, logits, inv_scale, ts=0.5, flc=None, delta=None):
        """flc: optional third (temporal) candidate at flow res, already in full-res px, scored with
        neutral logits. delta: optional per-pixel full-res px shift subtracted from every warp source
        (the quadratic-trajectory correction)."""
        self.f0, self.f1, self.ts, self.its = f0, f1, ts, 1.0 - ts
        h, w = f0.shape[:2]
        self.h, self.w = h, w
        py, px = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        fA, fB = flow_at(fla, px, py, w, h, inv_scale), flow_at(flb, px, py, w, h, inv_scale)
        self.flowSq = np.maximum(np.maximum((fA[..., :2] ** 2).sum(-1), (fA[..., 2:] ** 2).sum(-1)),
                                 np.maximum((fB[..., :2] ** 2).sum(-1), (fB[..., 2:] ** 2).sum(-1)))
        lh, lw = logits.shape[:2]
        self.c, self.valid, self.Y, self.CC, self.G, self.CR, self._xy = {}, {}, {}, {}, {}, {}, {}
        self.f = {"A": fA, "B": fB}
        if flc is not None:
            self.f["C"] = flow_at(flc, px, py, w, h, 1.0)
            logits = np.concatenate([logits, np.maximum(logits[..., 0:1], logits[..., 2:3]),
                                     np.maximum(logits[..., 1:2], logits[..., 3:4])], -1)
        self.cands = list(self.f)
        dx, dy = (0.0, 0.0) if delta is None else (delta[..., 0], delta[..., 1])
        lg = []
        for k, f in self.f.items():
            for e, img, off, tt in (("0", f0, f[..., :2], 2 * ts), ("1", f1, f[..., 2:], 2 * self.its)):
                x, y = px + off[..., 0] * tt - dx, py + off[..., 1] * tt - dy
                key = k + e
                self.valid[key] = ((x >= 0) & (x <= w) & (y >= 0) & (y <= h)).astype(np.float32)
                c = sample(img, x, y)
                self.c[key] = c
                yp, ym = plum(sample(img, x + 0.5, y + 0.5)), plum(sample(img, x - 0.5, y - 0.5))
                self.Y[key] = (plum(c) + 0.5 * (yp + ym)) * 0.5  # (center + PatchLuma) / 2
                self.CC[key] = cocg(c)
                self.G[key] = np.tanh(16.0 * (yp - ym))  # ordinal sign of the diagonal gradient
                self.CR[key] = None
                self._xy[key] = (img, x, y)
                ch = {"A0": 0, "A1": 1, "B0": 2, "B1": 3, "C0": 4, "C1": 5}[key]
                lg.append(sample(logits[..., ch:ch + 1], x * lw / w, y * lh / h)[..., 0])
        self.logits = np.stack(lg, -1)  # A0, A1, B0, B1 (, C0, C1) == shader's x, y, z, w

        # Flow-res maps for disocclusion / HUD (winner by raw logits at flow res).
        fh, fw = fla.shape[:2]
        fl = winner_flow(fla, flb, logits, inv_scale)
        V = fl[..., 2:] - fl[..., :2]  # full-pair forward motion F0 -> F1, full-res px
        div = np.zeros((fh, fw), np.float32)
        div[:, 1:-1] += (V[:, 2:, 0] - V[:, :-2, 0]) * 0.5
        div[1:-1, :] += (V[2:, :, 1] - V[:-2, :, 1]) * 0.5
        self.div_flow = div / (w / fw)  # px of motion change per full-res px
        fx, fy = px * fw / w, py * fh / h
        self.div = sample(self.div_flow[..., None], fx, fy)[..., 0]
        self.vmag = np.linalg.norm(sample(V, fx, fy), axis=-1)
        self._fres = (fx, fy, fh, fw, fla, flb, inv_scale)
        self._win, self._hud, self._coll = fl, None, {}

    def collision(self, r=6):
        """Side bias from endpoint collisions at flow res: +1 = trust F1 only, -1 = trust F0 only.
        Where two flow pixels with different motion pull the same F0 location, that location is shown
        by only one of them in F0 (the other is revealed later): both pixels are still correct in F1,
        so the uncontested side is safe for both, and no depth order is needed."""
        if r in self._coll:
            return self._coll[r]
        fh, fw = self._win.shape[:2]
        cell = self.w / fw
        gy, gx = np.mgrid[0:fh, 0:fw].astype(np.float32) * cell + 0.5 * cell
        p = np.stack([gx, gy], -1)
        e0, e1 = p + self._win[..., :2] * 2 * self.ts, p + self._win[..., 2:] * 2 * self.its
        V = self._win[..., 2:] - self._win[..., :2]
        pad = lambda a: np.pad(a, ((r, r), (r, r), (0, 0)), constant_values=np.nan)
        E0, E1, VV = pad(e0), pad(e1), pad(V)
        c0, c1 = np.zeros((fh, fw), bool), np.zeros((fh, fw), bool)
        for oy in range(2 * r + 1):
            for ox in range(2 * r + 1):
                if oy == r and ox == r:
                    continue
                s = (slice(oy, oy + fh), slice(ox, ox + fw))
                dv = np.linalg.norm(VV[s] - V, axis=-1)
                moving = dv > 2.0 + 0.2 * np.maximum(np.linalg.norm(V, axis=-1), np.linalg.norm(VV[s], axis=-1))
                with np.errstate(invalid="ignore"):
                    c0 |= moving & (np.linalg.norm(E0[s] - e0, axis=-1) < 0.75 * cell)
                    c1 |= moving & (np.linalg.norm(E1[s] - e1, axis=-1) < 0.75 * cell)
        b = (c0 & ~c1).astype(np.float32) - (c1 & ~c0).astype(np.float32)
        fx, fy = self._fres[:2]
        self._coll[r] = sample(b[..., None], fx, fy)[..., 0]
        return self._coll[r]

    def detail(self, key):
        if self.CR[key] is None:
            self.CR[key] = catmull_rom(*self._xy[key])
        return self.CR[key]

    def div_dilated(self, r):
        if r <= 0:
            return self.div
        d = self.div_flow
        pad = np.pad(d, r)
        best = d.copy()
        for oy in range(2 * r + 1):
            for ox in range(2 * r + 1):
                v = pad[oy:oy + d.shape[0], ox:ox + d.shape[1]]
                best = np.where(np.abs(v) > np.abs(best), v, best)  # keep the sign of the strongest edge
        fx, fy = self._fres[:2]
        return sample(best[..., None], fx, fy)[..., 0]

    def global_motion(self):
        """Median of 16 coarse block means of the winning |V| (px per pair): SceneCutBuf[1] in the spec."""
        m = np.linalg.norm(self._win[..., 2:] - self._win[..., :2], axis=-1)
        fh, fw = m.shape
        return float(np.median([m[i * fh // 4:(i + 1) * fh // 4, j * fw // 4:(j + 1) * fw // 4].mean()
                                for i in range(4) for j in range(4)]))

    def hud_zone(self, grad_thr=0.20):
        if self._hud is not None:
            return self._hud
        fx, fy, fh, fw, fla, flb, inv = self._fres
        y0 = plum(self.f0)
        g = np.zeros_like(y0)
        g[:, 1:-1] = np.abs(y0[:, 2:] - y0[:, :-2]) * 0.5
        g[1:-1, :] = np.maximum(g[1:-1, :], np.abs(y0[2:, :] - y0[:-2, :]) * 0.5)
        ys, xs = np.arange(self.h) * fh // self.h, np.arange(self.w) * fw // self.w
        edge = np.zeros((fh, fw), bool)  # max-pool the edge mask onto the flow grid
        np.logical_or.at(edge, (np.broadcast_to(ys[:, None], g.shape), np.broadcast_to(xs[None, :], g.shape)), g > grad_thr)
        fsq = np.maximum.reduce([((f * inv)[..., s] ** 2).sum(-1) for f in (fla, flb) for s in (slice(0, 2), slice(2, 4))])
        m = edge & (fsq < 0.25)
        pad = np.pad(m, 1)
        z = np.zeros_like(m)
        for oy in range(3):
            for ox in range(3):
                z |= pad[oy:oy + fh, ox:ox + fw]
        self._hud = z[ys[:, None], xs[None, :]]
        return self._hud


def synth(P, cw=1.0, chroma=0.0, l_ord=0.0, disocc=0.0, theta_div=0.25, theta_err=0.04, dil=1, hud=0.0, detail=0.0,
          occl="div", coll_r=6, tiebreak=0.0, hud_gate=4.0):
    """CS_LSFG4_SynthesisFast (non-half path) + optional LSFG 5 terms. All extras 0 and no C == LSFG 4.
    A temporal candidate C in P joins the softmax with neutral logits; tiebreak > 0 also penalises the
    CNN candidate farther from C where A and B fit equally well (aperture ambiguity, spec 5.4.2)."""
    ts, its = P.ts, P.its
    names = P.cands
    c = dict(P.c)
    if detail > 0:
        env = 4 * ts * its * detail
        for k in c:
            c[k] = c[k] + env * (P.detail(k) - c[k])
    valid = np.stack([P.valid[k + e] for k in names for e in "01"], -1)
    bothValid = np.stack([P.valid[k + "0"] * P.valid[k + "1"] for k in names], -1)
    logits = P.logits.copy()
    errY = {k: np.abs(P.Y[k + "0"] - P.Y[k + "1"]) for k in names}
    best = np.minimum(errY["A"], errY["B"])  # luma-only, drives LSFG 4's static fallback
    err = errY
    if chroma > 0 or l_ord > 0:
        def dist(k):
            ec = np.abs(P.CC[k + "0"] - P.CC[k + "1"]).sum(-1)
            eo = 0.5 * np.abs(P.G[k + "0"] - P.G[k + "1"])
            return (1 - chroma) * errY[k] + chroma * ec + l_ord * eo
        err = {k: dist(k) for k in names}
    E = np.stack([err[k] for k in names], -1)
    if cw > 0:
        b = E.min(-1)
        excess = (E - b[..., None]) * (1.0 / (0.03 + b))[..., None] * (2.0 * cw)
        bidir = 1 / (1 + np.abs(logits[..., 0::2] - logits[..., 1::2]) * 0.75)
        pen = np.minimum(excess * bidir * bothValid, 6.0)
        if tiebreak > 0 and "C" in P.f:
            dA, dB = (np.linalg.norm(P.f[k] - P.f["C"], axis=-1) for k in ("A", "B"))
            amb = (np.abs(err["A"] - err["B"]) < 0.015) & (np.linalg.norm(P.f["A"] - P.f["B"], axis=-1) > 2.0)
            pen[..., 0] += np.where(amb & (dA > dB), 3.0 * tiebreak, 0.0)
            pen[..., 1] += np.where(amb & (dB > dA), 3.0 * tiebreak, 0.0)
        logits -= np.repeat(pen, 2, axis=-1)
        logits -= logits.max(-1, keepdims=True)
    w = np.exp2(logits * LOG2E) * valid
    wsum = w.sum(-1)
    tw = w / np.maximum(wsum, 1e-20)[..., None] * np.tile(np.array([its, ts], np.float32), len(names))
    if disocc > 0:
        if occl == "collide":
            bo = P.collision(coll_r)
        else:
            dv = P.div_dilated(dil)
            bo = np.sign(dv) * np.clip((np.abs(dv) - theta_div) / theta_div, 0, 1)
        if theta_err > 0:
            bo = bo * np.clip((E.min(-1) - theta_err) / theta_err, 0, 1)
        bo = bo * disocc
        f0_keep, f1_keep = 1 - np.maximum(bo, 0), 1 - np.maximum(-bo, 0)  # div>0 revealed: only in F1
        tw = tw * np.stack([f0_keep, f1_keep] * len(names), -1)
    num = sum(c[k + e] * tw[..., 2 * i + j:2 * i + j + 1] for i, k in enumerate(names) for j, e in enumerate("01"))
    den = tw.sum(-1, keepdims=True)
    nearest = P.f0 if ts < 0.5 else P.f1
    out = np.where((den > 0) & (wsum[..., None] > 0), num / np.maximum(den, 1e-20), nearest)

    du = np.abs(P.f0[..., :3] - P.f1[..., :3]).max(-1)
    lerp = P.f0 + (P.f1 - P.f0) * ts
    if cw > 0:
        out = np.where(((P.flowSq < 2.25) & (best > 0.08) & (du < 0.015))[..., None], lerp, out)
        out = np.where(((P.flowSq < 0.2025) & (du < 0.015))[..., None], lerp, out)  # staticLocked
    if hud > 0 and P.global_motion() >= hud_gate:  # still camera: static texture would pass as HUD
        out = np.where((P.hud_zone() & (P.flowSq < 1.0) & (du >= 0.08))[..., None], nearest, out)
    return out


# Learned linear endpoint scorer, fitted by tools/colab/train_selector.py on 149 burst pairs (4 games) at tau = 0.5
# (features 0..10 of sel_extract.py). Feature order as in
# synth_select; mirrored by CS_LSFG5_SynthesisSelect (kSelectW).
SELECT_W = np.array([0.6896, 0.9552, -0.2244, 0.2502, -0.1821, 0.1171, -1.1296, 0.1247, 2.2668, 1.2463, -0.6281],
                    np.float32)


def synth_select(P, w=SELECT_W):
    """CS_LSFG5_SynthesisSelect: the endpoint score of LSFG 4 (logit - penalty) plus w . features, softmax over
    every endpoint (A0 A1 B0 B1 [C0 C1]). w = 0 is LSFG 4 (+ C_T). The side term fades as 4 tau (1 - tau)."""
    names = P.cands
    EP = [k + e for k in names for e in "01"]
    valid = np.stack([P.valid[k] for k in EP], -1)
    lg = P.logits
    err = np.stack([np.abs(P.Y[k + "0"] - P.Y[k + "1"]) for k in names], -1)
    b = err.min(-1, keepdims=True)
    excess = (err - b) / (0.03 + b) * 2.0
    bidir = 1 / (1 + np.abs(lg[..., 0::2] - lg[..., 1::2]) * 0.75)
    pen = np.minimum(excess * bidir * valid[..., 0::2] * valid[..., 1::2], 6.0)
    side_w = np.tile(np.array([P.its, P.ts], np.float32), len(names))

    def weights(sc):
        sc = np.where(valid > 0, sc, -1e4)
        return np.exp(sc - sc.max(-1, keepdims=True)) * valid * side_w

    s0 = lg - np.repeat(pen, 2, -1)
    env = 4.0 * P.ts * P.its
    sc = s0.copy()
    for i, k in enumerate(EP):
        c, sd = k[0], int(k[1])
        ci = names.index(c)
        o = 2 * ci + (1 - sd)
        fk = P.f[c]
        vmag = np.linalg.norm(fk[..., 2:] - fk[..., :2], axis=-1)
        agree = np.min([np.linalg.norm(fk - P.f[j], axis=-1) for j in names if j != c], axis=0)
        sc[..., i] += (w[0] * err[..., ci] * 10 + w[1] * np.minimum(excess[..., ci], 20) / 4 + w[2] * lg[..., i] / 4
                       + w[3] * lg[..., o] / 4 + w[4] * np.abs(lg[..., i] - lg[..., o]) / 4 + w[5] * valid[..., o]
                       + w[6] * vmag / 16 + w[7] * np.minimum(agree, 32) / 8 + w[8] * sd * env + w[9] * (c == "C")
                       + w[10] * np.abs(P.G[k]))
    wt = weights(sc)
    den = wt.sum(-1, keepdims=True)
    num = sum(P.c[k] * wt[..., i:i + 1] for i, k in enumerate(EP))
    nearest = P.f0 if P.ts < 0.5 else P.f1
    out = np.where(den > 0, num / np.maximum(den, 1e-20), nearest)
    du = np.abs(P.f0[..., :3] - P.f1[..., :3]).max(-1)
    lerp = P.f0 + (P.f1 - P.f0) * P.ts
    best = err[..., :2].min(-1)
    out = np.where(((P.flowSq < 2.25) & (best > 0.08) & (du < 0.015))[..., None], lerp, out)
    return np.where(((P.flowSq < 0.2025) & (du < 0.015))[..., None], lerp, out)


def score(img, truth, masks):
    err = np.abs(plum(img[..., :3]) - plum(truth[..., :3]))
    mse = float(((img[..., :3] - truth[..., :3]) ** 2).mean())
    s = {"psnr": 10 * np.log10(1.0 / max(mse, 1e-12)), "mae": float(err.mean()), "bad": 100.0 * float((err > 0.08).mean())}
    for name, m in masks.items():
        s[name] = 100.0 * float((err[m] > 0.08).mean()) if m.any() else float("nan")
    return s


VARIANTS = {
    "lsfg4(emu)": {},
    "+chroma": {"chroma": 0.35, "l_ord": 0.1},
    "+disocc": {"disocc": 0.9},
    "+hud": {"hud": 1.0},
    "+detail": {"detail": 0.4},
    "all": {"chroma": 0.35, "l_ord": 0.1, "disocc": 0.9, "hud": 1.0, "detail": 0.4},
}


def load(d, p):
    cb = (d / f"{p}cb0.bin").read_bytes()
    inv_scale, ts_flow = struct.unpack_from("<ff", cb, 0x18)
    fla, flb = d / f"{p}flowA_smooth.dds", d / f"{p}flowB_smooth.dds"  # what mid_lsfg4 used (FlowSmoothing=1)
    if not fla.exists():
        fla, flb = d / f"{p}flowA.dds", d / f"{p}flowB.dds"
    return dict(f0=read_dds(d / f"{p}frame0.dds"), f1=read_dds(d / f"{p}frame1.dds"), fla=read_dds(fla), flb=read_dds(flb),
                logits=read_dds(d / f"{p}logits.dds"), truth=read_dds(d / f"{p}truth.dds"),
                gpu=read_dds(d / f"{p}mid_lsfg4.dds"), s256=read_dds(d / f"{p}mid_256.dds"),
                inv=inv_scale, ts_flow=ts_flow, hdr=struct.unpack_from("<I", cb, 0x14)[0])


SKIP_T = (1.0, 4.0, 16.0)  # px^2 on the t2 4-vector; the shader uses 1
TEMPORAL = ["lsfg4(emu) burst", "+C_T", "+C_T select", "select (no C_T)", *[f"+C_T skip<={t:g}" for t in SKIP_T], "+C_T+tiebreak", "+quad", "+quad(spec sign)", "temporal all"]


def upsample(m, h, w):
    fh, fw = m.shape[:2]
    py, px = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    return sample(m, px * fw / w, py * fh / h)


def run_temporal(D, prev, P, masks):
    ct, shift = temporal(prev, D, P.w)
    sh = upsample(shift, P.h, P.w)
    args = (D["f0"], D["f1"], D["fla"], D["flb"], D["logits"], D["inv"])
    PC = Pair(*args, flc=ct)
    base, with_c = synth(P), synth(PC)
    # GPU rule (CS_LSFG5_SynthesisTemporal): where C_T lies within 1 px^2 (t2 4-vector) of A or B it adds
    # nothing new and the pixel runs plain LSFG 4.
    dc = np.minimum(((PC.f["C"] - PC.f["A"]) ** 2).sum(-1), ((PC.f["C"] - PC.f["B"]) ** 2).sum(-1))
    D["ct_distinct"] = {t: float((dc > t).mean()) for t in SKIP_T}
    outs = {"lsfg4(emu) burst": base, "+C_T": with_c, "+C_T select": synth_select(PC), "select (no C_T)": synth_select(P),
            **{f"+C_T skip<={t:g}": np.where((dc > t)[..., None], with_c, base) for t in SKIP_T},
            "+C_T+tiebreak": synth(PC, tiebreak=1.0),
            "+quad": synth(Pair(*args, delta=sh)), "+quad(spec sign)": synth(Pair(*args, delta=-sh)),
            "temporal all": synth(Pair(*args, flc=ct, delta=sh), tiebreak=1.0)}
    return {k: score(v, D["truth"], masks) for k, v in outs.items()}


def port_lsfg5(d, p, D, P):
    """TemporalPrior=1 dumps: CS_LSFG5_SplatPrior/ResolvePrior and CS_LSFG5_SynthesisTemporal against this
    emulator, each fed the GPU's own inputs (fNN_history.dds -> fNN_prior.dds -> fNN_mid_lsfg5.dds).
    Returns (mean |carry - GPU C_T| px, % cells off by > 0.5 px, synthesis PSNR dB)."""
    hist, prior = read_dds(d / f"{p}history.dds"), read_dds(d / f"{p}prior.dds")
    valid, has_ct = hist[..., 3] > 0.5, prior[..., 2] > 0.5
    k = 1.0 - float(hist[..., 2][valid].mean()) + 0.5 if valid.any() else 1.0
    dv = np.linalg.norm(carry_prior(hist[..., :2], P.w / hist.shape[1], True, k=k) - prior[..., :2], axis=-1)[has_ct]
    ct = np.concatenate([-0.5 * prior[..., :2], 0.5 * prior[..., :2]], -1)
    PC = Pair(D["f0"], D["f1"], D["fla"], D["flb"], D["logits"], D["inv"], flc=ct)
    py, px = np.mgrid[0:P.h, 0:P.w].astype(np.float32) + 0.5
    conf = flow_at(np.repeat(prior[..., 2:3], 4, -1), px, py, P.w, P.h, 1.0)[..., 0]
    dc = np.minimum(((PC.f["C"] - PC.f["A"]) ** 2).sum(-1), ((PC.f["C"] - PC.f["B"]) ** 2).sum(-1))
    gpu = read_dds(d / f"{p}mid_lsfg5.dds")[..., :3]
    # TemporalPrior=1: C_T only where it is valid and distinct; TemporalPrior=2: the selector everywhere (A/B only
    # where C_T is invalid). The better match tells which mode the capture ran.
    outs = (np.where(((conf > 0.5) & (dc > 1.0))[..., None], synth(PC), synth(P)),
            np.where((conf > 0.5)[..., None], synth_select(PC), synth_select(P)))
    psnr = [10 * np.log10(1.0 / max(float(((o[..., :3] - gpu) ** 2).mean()), 1e-12)) for o in outs]
    return (float(dv.mean()) if dv.size else 0.0, 100.0 * float((dv > 0.5).mean()) if dv.size else 0.0,
            max(psnr), 1 + int(psnr[1] > psnr[0]))


def run(d, max_frames=None):
    d = Path(d)
    prefixes = sorted({q.name.split("_")[0] + "_" for q in d.glob("f??_truth.dds")})[:max_frames]
    if not prefixes:
        sys.exit(f"no fNN_truth.dds in {d}")
    rows = {k: [] for k in ["gpu lsfg4", "shader256"] + list(VARIANTS)}
    trows = {k: [] for k in TEMPORAL}
    port, phase, port5 = [], [], []
    for p in prefixes:
        D = load(d, p)
        if D["hdr"]:
            print(f"{p[:-1]}: HDR dump skipped (emulator is SDR only)")
            continue
        P = Pair(D["f0"], D["f1"], D["fla"], D["flb"], D["logits"], D["inv"])
        edge = np.zeros((P.h, P.w), bool)
        by, bx = max(1, P.h // 20), max(1, P.w // 20)
        edge[:by], edge[-by:], edge[:, :bx], edge[:, -bx:] = True, True, True, True
        masks = {"edge": edge, "fast": P.vmag > 8.0, "disocc": np.abs(P.div) > 0.25}
        rows["gpu lsfg4"].append(score(D["gpu"], D["truth"], masks))
        rows["shader256"].append(score(D["s256"], D["truth"], masks))
        for name, kw in VARIANTS.items():
            out = synth(P, **kw)
            rows[name].append(score(out, D["truth"], masks))
            if name == "lsfg4(emu)":
                port.append(10 * np.log10(1.0 / max(float(((out[..., :3] - D["gpu"][..., :3]) ** 2).mean()), 1e-12)))
        phase.append((D["ts_flow"], rows["gpu lsfg4"][-1]["bad"]))
        if (d / f"{p}mid_lsfg5.dds").exists():
            port5.append(port_lsfg5(d, p, D, P))
            print(f"{p[:-1]} LSFG 5 port: carry |dV| {port5[-1][0]:.3f} px, {port5[-1][1]:4.1f}% cells > 0.5 px | "
                  f"synthesis {port5[-1][2]:5.1f} dB (TemporalPrior={port5[-1][3]})", flush=True)
        if (d / f"{p}prev_truth.dds").exists():
            prev = load(d, p + "prev_")
            if prev["fla"].shape == D["fla"].shape:
                for k, v in run_temporal(D, prev, P, masks).items():
                    trows[k].append(v)
                print(f"{p[:-1]} C_T distinct % px (>1/4/16): {'/'.join(f"{100 * v:.0f}" for v in D['ct_distinct'].values())} | temporal bad%: " + " ".join(f"{k}={trows[k][-1]['bad']:4.1f}" for k in TEMPORAL))
        print(f"{p[:-1]} ts_flow={D['ts_flow']:.2f} port {port[-1]:5.1f} dB | bad%: gpu {rows['gpu lsfg4'][-1]['bad']:4.1f} "
              + " ".join(f"{n}={rows[n][-1]['bad']:4.1f}" for n in VARIANTS), flush=True)
    print("\nvariant        PSNR dB  luma MAE  bad%   bad% edge  bad% |V|>8px  bad% |div|>0.25")
    for name, r in rows.items():
        m = {k: np.nanmean([x[k] for x in r]) for k in r[0]}
        print(f"{name:13s}  {m['psnr']:6.2f}   {m['mae']:.4f}  {m['bad']:5.2f}   {m['edge']:7.2f}   {m['fast']:9.2f}    {m['disocc']:9.2f}")
    print(f"\nport check: emulated LSFG 4 vs GPU mid_lsfg4 mean PSNR {np.mean(port):.1f} dB (min {np.min(port):.1f})")
    if port5:
        c = np.array(port5)
        print(f"port check LSFG 5 (TemporalPrior={'/'.join(sorted({str(int(m)) for m in c[:, 3]}))}, n={len(c)}):carry |dV| {c[:, 0].mean():.3f} px, "
              f"{c[:, 1].mean():.1f}% cells > 0.5 px | synthesis vs mid_lsfg5 {c[:, 2].mean():.1f} dB (min {c[:, 2].min():.1f})")
    if trows["+C_T"]:
        print(f"temporal (burst captures only, n={len(trows['+C_T'])})")
        for name, r in trows.items():
            m = {k: np.nanmean([x[k] for x in r]) for k in r[0]}
            print(f"{name:17s}  {m['psnr']:6.2f}   {m['mae']:.4f}  {m['bad']:5.2f}   {m['edge']:7.2f}   {m['fast']:9.2f}    {m['disocc']:9.2f}")
    else:
        print("no fNN_prev_* burst pairs here: temporal subsystem not scored (capture with FlowCaptureBurst=2)")
    ts, bad = np.array(phase).T
    near = np.abs(ts - 0.5) < 0.2
    print(f"phase check (flows computed for ts_flow, mid frames synthesised at 0.5): GPU LSFG 4 bad% "
          f"|ts_flow-0.5|<0.2: {bad[near].mean() if near.any() else float('nan'):.2f} (n={near.sum()}), "
          f"others: {bad[~near].mean() if (~near).any() else float('nan'):.2f} (n={(~near).sum()}), "
          f"corr(|ts-0.5|, bad%) = {np.corrcoef(np.abs(ts - 0.5), bad)[0, 1]:.2f}")


def selftest():
    rng = np.random.default_rng(1)
    h, w, s = 64, 128, 16
    bg = np.repeat(np.repeat(rng.random((h // 2, w // 2, 1)), 2, 0), 2, 1).astype(np.float32)
    bg = np.concatenate([bg, bg * 0.8, bg * 0.6, np.ones_like(bg)], -1)

    def frame(x):
        f = bg.copy()
        f[16:48, x:x + 32] = [0.9, 0.2, 0.1, 1.0]
        return f
    f0, f1, truth = frame(40), frame(40 + s), frame(40 + s // 2)
    fl = np.zeros((h // 4, w // 4, 4), np.float32)  # exact mid-frame flow at 1/4 res, inv_scale 1
    fl[4:12, (40 + s // 2) // 4:(40 + s // 2 + 32) // 4] = [-s / 2, 0, s / 2, 0]
    P = Pair(f0, f1, fl, fl, np.zeros_like(fl), 1.0)
    base = synth(P)
    assert np.array_equal(base, synth(P, chroma=0, disocc=0, hud=0, detail=0)), "extras at 0 must equal LSFG 4"
    band = np.zeros((h, w), bool)
    band[16:48, 40:40 + s // 2 + 4] = True             # trailing edge: background revealed in F1
    band[16:48, 40 + 32 - 4:40 + s + 32] = True        # leading edge: background covered in F1
    e_base = np.abs(base - truth)[band].mean()
    e_unil = np.abs(synth(P, disocc=1.0) - truth)[band].mean()
    assert e_unil < 0.65 * e_base, (e_base, e_unil)
    e_coll = np.abs(synth(P, disocc=1.0, occl="collide") - truth)[band].mean()
    assert e_coll < 0.65 * e_base, (e_base, e_coll)
    a, b = np.array([0.6, 0.2, 0.4, 1]), np.array([0.2, 0.4425, 0.2, 1])  # equal luma, different chroma
    assert abs(plum(a) - plum(b)) < 2e-3 and np.abs(cocg(a) - cocg(b)).sum() > 0.5
    img = rng.random((16, 16, 4)).astype(np.float32)
    xs, ys = rng.random(500) * 16, rng.random(500) * 16
    assert np.isfinite(catmull_rom(img, xs, ys)).all()
    print(f"selftest ok: silhouette band error {e_base:.4f} -> div {e_unil:.4f} / collide {e_coll:.4f}")
    selftest_temporal()


def selftest_temporal():
    """Burst f0..f4 of a textured block on static noise; flows are the linear chords LSFG would see."""
    rng = np.random.default_rng(2)
    h, w, bw = 64, 160, 32
    bgn = rng.random((h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5

    def frame(x0):
        inside = (xx >= x0) & (xx < x0 + bw) & (yy >= 16) & (yy < 48)
        v = np.where(inside, 0.5 + 0.4 * np.sin(1.3 * (xx - x0)) * np.cos(0.9 * yy), bgn)
        return np.stack([v, v, v, np.ones_like(v)], -1).astype(np.float32)

    def chord_flow(xa, xb, zero=False):
        fl = np.zeros((h // 4, w // 4, 4), np.float32)
        c = 0.5 * (xa + xb)
        if not zero:
            fl[4:12, int(np.ceil(c / 4)):int((c + bw) // 4)] = [-(xb - xa) / 2, 0, (xb - xa) / 2, 0]
        return fl

    def dump(fl):
        return {"fla": fl, "flb": fl, "logits": np.zeros_like(fl), "inv": 1.0}

    def interior(x0):
        m = np.zeros((h, w), bool)
        m[20:44, int(x0) + 6:int(x0) + bw - 6] = True
        return m

    # C_T: constant velocity, the CNN missed the block on the test pair (zero flow); the prior pair did not.
    p = lambda t: 20 + 8 * t
    f2, f4, truth = frame(p(2)), frame(p(4)), frame(p(3))
    cur = dump(chord_flow(p(2), p(4), zero=True))
    ct, _ = temporal(dump(chord_flow(p(0), p(2))), cur, w)
    m = interior(p(3))
    e_base = np.abs(synth(Pair(f2, f4, cur["fla"], cur["flb"], cur["logits"], 1.0)) - truth)[m].mean()
    e_ct = np.abs(synth(Pair(f2, f4, cur["fla"], cur["flb"], cur["logits"], 1.0, flc=ct)) - truth)[m].mean()
    assert e_ct < 0.3 * e_base, (e_base, e_ct)
    ct_pull, _ = temporal(dump(chord_flow(p(0), p(2))), cur, w, splat=False)
    e_pull = np.abs(synth(Pair(f2, f4, cur["fla"], cur["flb"], cur["logits"], 1.0, flc=ct_pull)) - truth)[m].mean()
    assert e_ct < 0.5 * e_pull, (e_pull, e_ct)  # the spec's scatter-free pull loses the block's leading part
    # Quadratic: mild acceleration (inside the coherence gate); the derived sign must beat no shift and the spec sign.
    p = lambda t: 20 + 6 * t + 0.25 * t * t
    f2, f4, truth = frame(p(2)), frame(p(4)), frame(p(3))
    cur = dump(chord_flow(p(2), p(4)))
    _, shift = temporal(dump(chord_flow(p(0), p(2))), cur, w, accel_scale=1.0)
    sh = upsample(shift, h, w)
    m = interior(p(3))
    err = {k: np.abs(synth(Pair(f2, f4, cur["fla"], cur["flb"], cur["logits"], 1.0, delta=d)) - truth)[m].mean()
           for k, d in (("none", None), ("derived", sh), ("spec", -sh))}
    assert err["derived"] < err["none"] < err["spec"], err
    print(f"temporal selftest ok: C_T block error {e_base:.4f} -> pull {e_pull:.4f} / splat {e_ct:.4f}; quad error "
          + ", ".join(f"{k} {v:.4f}" for k, v in err.items()))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) >= 2:
        n = int(sys.argv[-1]) if sys.argv[-1].isdigit() else None
        for folder in (a for a in sys.argv[1:] if not a.isdigit()):  # one folder per scenario: never pool scenes
            print(f"=== {folder}")
            run(folder, n)
    else:
        sys.exit(__doc__)

