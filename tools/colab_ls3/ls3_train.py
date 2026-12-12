#!/usr/bin/env python3
"""LS3 student training and .ls3w export (PyTorch; Google Colab or any local GPU/CPU).

  python tools/colab_ls3/ls3_train.py selftest
  python tools/colab_ls3/ls3_train.py train --frames <dir of HR .png/.ppm> --tier eco --out ls3_eco.ls3w
  python tools/colab_ls3/ls3_train.py inl --eco ls3_eco.ls3w [--ultra ls3_ultra.ls3w] > include/ls3_default_weights.inl

Put a trained .ls3w next to the shaders and set [LS3] WeightsFile=ls3_eco.ls3w (or bake it in with
`inl`). Without a pack LS3 runs its analytic kernel predictor; a pack only adds residuals to it.

The student mirrors shaders/ls3_upscale.hlsl (SDR): ContextNet at 1/2 resolution -> KernelNet
residuals on top of the analytic Di Zenzo predictor (Pass B) -> spatial NGK reconstruction (Pass C
without history). Each block trains with DW-RepConv branches (3x3 dw, 1x1 dw, fixed Sobel-X/Y and
Laplacian, identity) and is folded at export into the single 3x3 depthwise kernel the shader runs.
Not mirrored (small effects): 10/8-bit field quantization, 16x16 tile-border clamping (replicate pad
here), the flat-tile bilinear shortcut, chroma clarity, gamut projection, dither and history.
The student learns straight from ground-truth frames (no Swin teacher); loss = Oklab Charbonnier
+ 0.25 FFT + 0.10 overshoot (the LPIPS and temporal-warp terms of the spec are left out).
"""
import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHAPES = {1: (8, 12), 2: (16, 24)}  # tier -> (context channels C, kernel channels Cb)
LUMA = (0.299, 0.587, 0.114)        # kLuma601
MAX_ABS = 64.0


def block_size(n):
    return 3 * n * n + 13 * n


def weight_count(tier):
    C, Cb = SHAPES[tier]
    return 9 * C + 2 * block_size(C) + (8 + C) * Cb + Cb + block_size(Cb) + Cb * 7 + 7


# ------------------------------------------------------------------------------------- helpers
def pad1(x):
    return F.pad(x, (1, 1, 1, 1), mode="replicate")


def luma(x):
    return LUMA[0] * x[:, 0:1] + LUMA[1] * x[:, 1:2] + LUMA[2] * x[:, 2:3]


def blur121(x):
    k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
    k = (k[:, None] * k[None, :] / 16.0).expand(x.shape[1], 1, 3, 3)
    return F.conv2d(pad1(x), k, groups=x.shape[1])


def srgb_to_lin(c):
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055).clamp_min(1e-12) ** 2.4)


def lin_to_srgb(c):
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)


def oklab(rgb_lin):
    m1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                       [0.0883024619, 0.2817188376, 0.6299787005]], device=rgb_lin.device)
    m2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                       [0.0259040371, 0.7827717662, -0.8086757660]], device=rgb_lin.device)
    lms = torch.einsum("ij,bjhw->bihw", m1, rgb_lin).clamp_min(0.0)
    return torch.einsum("ij,bjhw->bihw", m2, (lms + 1e-6) ** (1.0 / 3.0))


SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
SOBEL_Y = SOBEL_X.t().contiguous()
LAPLACE = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
DELTA = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


# ------------------------------------------------------------------------------------- student
class Block(nn.Module):
    """DW-RepConv 3x3 (training branches) -> PW expand n->2n -> SimpleGate -> PW project + residual."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.dw3 = nn.Parameter(torch.randn(n, 1, 3, 3) * 0.1)
        self.dw1 = nn.Parameter(torch.zeros(n))
        self.fixed = nn.Parameter(torch.zeros(n, 3))  # gains on Sobel-X, Sobel-Y, Laplacian
        self.dwb = nn.Parameter(torch.zeros(n))
        self.expand = nn.Conv2d(n, 2 * n, 1)
        self.project = nn.Conv2d(n, n, 1)
        nn.init.zeros_(self.project.weight)  # starts as identity
        nn.init.zeros_(self.project.bias)

    def folded_kernel(self):
        dev = self.dw3.device
        k = self.dw3[:, 0] + (self.dw1[:, None, None] + 1.0) * DELTA.to(dev)  # identity skip folded in
        k = k + self.fixed[:, 0, None, None] * SOBEL_X.to(dev) + self.fixed[:, 1, None, None] * SOBEL_Y.to(dev)
        return k + self.fixed[:, 2, None, None] * LAPLACE.to(dev)

    def forward(self, x):
        d = F.conv2d(pad1(x), self.folded_kernel()[:, None], self.dwb, groups=self.n)
        e = self.expand(d)
        return x + self.project(e[:, : self.n] * e[:, self.n:])

    def export(self):
        n = self.n
        k = self.folded_kernel().reshape(n, 9).t()  # [k][c]
        return [k.reshape(-1), self.dwb, self.expand.weight[:, :, 0, 0].t().reshape(-1), self.expand.bias,
                self.project.weight[:, :, 0, 0].t().reshape(-1), self.project.bias]


class Ls3Student(nn.Module):
    def __init__(self, tier):
        super().__init__()
        self.tier = tier
        C, Cb = SHAPES[tier]
        self.C, self.Cb = C, Cb
        self.ctx_stem = nn.Conv2d(8, C, 1)
        self.ctx_blocks = nn.ModuleList([Block(C), Block(C)])
        self.ker_stem = nn.Conv2d(8 + C, Cb, 1)
        self.ker_block = Block(Cb)
        self.head = nn.Conv2d(Cb, 7, 1)
        nn.init.zeros_(self.head.weight)  # starts as the analytic predictor
        nn.init.zeros_(self.head.bias)

    def export(self):
        def pw(conv):
            return [conv.weight[:, :, 0, 0].t().reshape(-1), conv.bias]
        parts = pw(self.ctx_stem) + self.ctx_blocks[0].export() + self.ctx_blocks[1].export()
        parts += pw(self.ker_stem) + self.ker_block.export() + pw(self.head)
        v = torch.cat([p.detach().float().reshape(-1).cpu() for p in parts]).numpy()
        assert v.size == weight_count(self.tier)
        return v

    # ---- ContextNet (CS_LS3_ContextNet) ----
    def context(self, x):
        H, W = x.shape[-2:]
        h = F.avg_pool2d(F.pad(x, (0, W % 2, 0, H % 2), mode="replicate"), 2)
        L = luma(h)
        Lp = pad1(L)
        gx = 2.0 * (Lp[..., 1:-1, 2:] - Lp[..., 1:-1, :-2])
        gy = 2.0 * (Lp[..., 2:, 1:-1] - Lp[..., :-2, 1:-1])
        rng = F.max_pool2d(Lp, 3, 1) + F.max_pool2d(-Lp, 3, 1)
        f = torch.cat([h, L, gx, gy, rng, 4.0 * (L - blur121(L))], 1)
        y = self.ctx_blocks[1](self.ctx_blocks[0](self.ctx_stem(f)))
        return y.clamp(-1.0, 1.0)


def tensor_field(x):
    xp = pad1(x)
    sx = F.conv2d(xp, SOBEL_X.to(x.device).expand(3, 1, 3, 3), groups=3)
    sy = F.conv2d(xp, SOBEL_Y.to(x.device).expand(3, 1, 3, 3), groups=3)
    return torch.cat([(sx * sx).sum(1, True), (sx * sy).sum(1, True), (sy * sy).sum(1, True)], 1)


def predict_kernel_field(model, x, psf):
    """Pass B. x: perceptual (sRGB) input B,3,H,W. Returns (mxx, myy, mxy) B,3,H,W and KF1 B,4,H,W."""
    B, _, H, W = x.shape
    Jraw = tensor_field(x)
    L = luma(x)
    blur = blur121(L)
    r = torch.zeros(B, 7, H, W, device=x.device)
    if model is not None:
        ctx = model.context(x)
        ys, xs = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
        grid = torch.stack([(xs + 0.5) / W * 2 - 1, (ys + 0.5) / H * 2 - 1], -1)[None].expand(B, H, W, 2)
        ctx_full = F.grid_sample(ctx, grid, mode="bilinear", padding_mode="border", align_corners=False)
        f = torch.cat([x, L, 4.0 * Jraw, 4.0 * (L - blur), ctx_full], 1)
        r = model.head(model.ker_block(model.ker_stem(f)))
    J = blur121(Jraw)
    jxx, jxy, jyy = J[:, 0:1], J[:, 1:2], J[:, 2:3]
    hd = 0.5 * (jxx - jyy)
    root = torch.sqrt(hd * hd + jxy * jxy + 1e-20)
    l1 = 0.5 * (jxx + jyy) + root
    l2 = 0.5 * (jxx + jyy) - root
    coh = ((l1 - l2) / (l1 + l2 + 1e-7)) ** 2 * (torch.sqrt(l1.clamp_min(0.0) + 1e-20) * 20.0).clamp(0.0, 1.0)
    nx, ny = l1 - jyy, jxy
    nn_ = torch.sqrt(nx * nx + ny * ny)
    ok = nn_ * nn_ > 1e-12
    nx = torch.where(ok, nx / nn_.clamp_min(1e-12), torch.ones_like(nx))
    ny = torch.where(ok, ny / nn_.clamp_min(1e-12), torch.zeros_like(ny))
    r0, r1 = r[:, 0:1].clamp(-2, 2), r[:, 1:2].clamp(-2, 2)
    r2 = r[:, 2:3].clamp(-math.pi / 2, math.pi / 2)
    nx, ny = nx * torch.cos(r2) - ny * torch.sin(r2), nx * torch.sin(r2) + ny * torch.cos(r2)
    tx, ty = -ny, nx
    sigma0 = 0.45 * torch.exp(r1)
    st = sigma0 * (1.0 + 6.0 * coh) * torch.exp(r0)
    sn = sigma0 / (1.0 + coh)
    sxx = st * tx * tx + sn * nx * nx + psf
    syy = st * ty * ty + sn * ny * ny + psf
    sxy = st * tx * ty + sn * nx * ny
    inv_det = 1.0 / (sxx * syy - sxy * sxy).clamp_min(1e-8)
    mxx = (syy * inv_det).clamp(0.25, 4.25)
    myy = (sxx * inv_det).clamp(0.25, 4.25)
    bound = 0.98 * torch.sqrt(mxx * myy)
    mxy = torch.maximum(torch.minimum(-sxy * inv_det, bound), -bound).clamp(-3.0, 3.0)
    A1 = (L - blur) * (1.0 - coh) + r[:, 5:6] * 0.25
    A2 = r[:, 6:7] * 0.25
    kf1 = torch.cat([r[:, 3:4], r[:, 4:5], 4.0 * A1, 4.0 * A2], 1).clamp(-1.0, 1.0)
    return torch.cat([mxx, myy, mxy], 1), kf1


def gather(img, cy, cx):
    """img B,C,H,W; integer maps B,OH,OW (clamped here) -> B,C,OH,OW."""
    B, C, H, W = img.shape
    idx = (cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)).reshape(B, 1, -1).expand(B, C, -1)
    return img.reshape(B, C, -1).gather(2, idx).reshape(B, C, *cy.shape[1:])


def reconstruct(model, x, out_hw, ultra, detail_gain=0.8):
    """Pass C, spatial only. x: sRGB B,3,H,W in [0,1]. Returns sRGB B,3,OH,OW."""
    B, _, H, W = x.shape
    OH, OW = out_hw
    psf = (0.42 / max(min(OW / W, OH / H), 0.25)) ** 2
    m, kf1 = predict_kernel_field(model, x, psf)
    dev = x.device
    ys, xs = torch.meshgrid(torch.arange(OH, device=dev), torch.arange(OW, device=dev), indexing="ij")
    u, v = (xs + 0.5) / OW, (ys + 0.5) / OH
    grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)[None].expand(B, OH, OW, 2)
    mk = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
    pcx, pcy = (u * W - 0.5)[None].expand(B, OH, OW), (v * H - 0.5)[None].expand(B, OH, OW)
    q0x, q0y = torch.floor(pcx), torch.floor(pcy)
    fqx, fqy = pcx - q0x, pcy - q0y
    cen = torch.zeros(B, 2, OH, OW, device=dev)
    heat1 = torch.zeros(B, 1, OH, OW, device=dev)
    heat2 = torch.zeros_like(heat1)
    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        w = (fqx if ox else 1 - fqx) * (fqy if oy else 1 - fqy)
        k1 = gather(kf1, q0y.long() + oy, q0x.long() + ox)
        rr = torch.sqrt((fqx - ox) ** 2 + (fqy - oy) ** 2 + 1e-12)
        cen = cen + w[:, None] * k1[:, 0:2]
        heat1 = heat1 + (w * k1[:, 2] * torch.cos(math.pi / 2 * rr))[:, None]
        heat2 = heat2 + (w * k1[:, 3] * torch.cos(math.pi * rr))[:, None]
    px, py = pcx + cen[:, 0] * 0.45, pcy + cen[:, 1] * 0.45
    c0x, c0y = torch.floor(px), torch.floor(py)
    fx, fy = px - c0x, py - c0y
    lin = srgb_to_lin(x)
    acc = torch.zeros(B, 3, OH, OW, device=dev)
    wsum = torch.zeros(B, 1, OH, OW, device=dev)
    lo = torch.full((B, 1, OH, OW), 1e9, device=dev)
    hi = torch.full((B, 1, OH, OW), -1e9, device=dev)
    for j in range(4):
        for i in range(4):
            corner = i in (0, 3) and j in (0, 3)
            ty, tx = c0y.long() + j - 1, c0x.long() + i - 1
            if not corner or ultra:
                dx, dy = (i - 1) - fx, (j - 1) - fy
                r2 = mk[:, 0] * dx * dx + 2.0 * mk[:, 2] * dx * dy + mk[:, 1] * dy * dy
                w = ((1.0 - 0.25 * r2).clamp_min(0.0) ** 3)[:, None]
                acc = acc + w * gather(lin, ty, tx)
                wsum = wsum + w
            if 1 <= i <= 2 and 1 <= j <= 2:
                Lt = luma(gather(x, ty, tx))
                lo, hi = torch.minimum(lo, Lt), torch.maximum(hi, Lt)
    per = lin_to_srgb(acc / wsum.clamp_min(1e-4))
    att1 = math.exp(-0.5 * 2.4674011 * psf)
    att2 = math.exp(-0.5 * 9.8696044 * psf)
    Y = luma(per)
    dY = detail_gain * (att1 * heat1 + att2 * heat2) * 0.25
    Yc = torch.maximum(torch.minimum(Y + dY, torch.maximum(hi, Y)), torch.minimum(lo, Y))
    return per + (Yc - Y)


# ------------------------------------------------------------------------------------- .ls3w
def write_ls3w(path, tier, values):
    values = np.asarray(values, np.float32)
    assert values.size == weight_count(tier)
    assert np.all(np.isfinite(values)) and np.abs(values).max(initial=0.0) <= MAX_ABS, "weights out of range"
    payload = values.astype("<f2").tobytes()
    C, Cb = SHAPES[tier]
    head = b"LS3W" + struct.pack("<5I", 1, tier, C | (Cb << 8), values.size, zlib.crc32(payload) & 0xFFFFFFFF)
    Path(path).write_bytes(head + payload)


def read_ls3w(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"LS3W", "bad magic"
    ver, tier, ch, n, crc = struct.unpack_from("<5I", b, 4)
    payload = b[24:]
    assert ver == 1 and tier in SHAPES and n == weight_count(tier) and len(payload) == 2 * n, "bad header"
    assert ch == SHAPES[tier][0] | (SHAPES[tier][1] << 8), "bad channel counts"
    assert zlib.crc32(payload) & 0xFFFFFFFF == crc, "CRC mismatch"
    v = np.frombuffer(payload, "<f2").astype(np.float32)
    assert np.all(np.isfinite(v)) and np.abs(v).max(initial=0.0) <= MAX_ABS, "bad values"
    return tier, v


def load_into(model, values):
    """Deploy values -> student (branches reset; the folded dw kernel goes into dw3)."""
    v = torch.as_tensor(np.asarray(values, np.float32))
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        return v[pos - n:pos]

    def pw(conv, cin, cout):
        conv.weight.data.copy_(take(cin * cout).reshape(cin, cout).t()[:, :, None, None])
        conv.bias.data.copy_(take(cout))

    def blk(b):
        n = b.n
        k = take(9 * n).reshape(9, n).t().reshape(n, 3, 3)
        b.dw3.data.copy_((k - DELTA)[:, None])
        b.dw1.data.zero_()
        b.fixed.data.zero_()
        b.dwb.data.copy_(take(n))
        pw(b.expand, n, 2 * n)
        pw(b.project, n, n)

    with torch.no_grad():
        pw(model.ctx_stem, 8, model.C)
        blk(model.ctx_blocks[0])
        blk(model.ctx_blocks[1])
        pw(model.ker_stem, 8 + model.C, model.Cb)
        blk(model.ker_block)
        pw(model.head, model.Cb, 7)
    assert pos == v.numel()


def deploy_block(x, w, off, n):
    """Reference of LS3_NAF_BLOCK reading the flat layout exactly like the shader (selftest)."""
    xp = pad1(x)
    H, W = x.shape[-2:]
    dw = torch.zeros_like(x)
    for c in range(n):
        a = torch.full_like(x[:, c], float(w[off + 9 * n + c]))
        for k in range(9):
            a = a + float(w[off + k * n + c]) * xp[:, c, k // 3:k // 3 + H, k % 3:k % 3 + W]
        dw[:, c] = a
    eo, eb = off + 10 * n, off + 10 * n + 2 * n * n
    g = torch.zeros_like(x)
    for o in range(n):
        e1 = float(w[eb + o]) + sum(float(w[eo + j * 2 * n + o]) * dw[:, j] for j in range(n))
        e2 = float(w[eb + n + o]) + sum(float(w[eo + j * 2 * n + n + o]) * dw[:, j] for j in range(n))
        g[:, o] = e1 * e2
    po = eb + 2 * n
    out = torch.zeros_like(x)
    for q in range(n):
        out[:, q] = x[:, q] + float(w[po + n * n + q]) + sum(float(w[po + j * n + q]) * g[:, j] for j in range(n))
    return out


# ------------------------------------------------------------------------------------- training
def load_frames(folder):
    from PIL import Image
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".ppm", ".jpg", ".bmp"))
    assert files, f"no frames in {folder}"
    return [torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)
            for p in files]


def loss_fn(out, gt):
    lab_o, lab_g = oklab(srgb_to_lin(out)), oklab(srgb_to_lin(gt))
    charb = torch.sqrt((lab_o - lab_g) ** 2 + 1e-6).mean()
    Yo, Yg = luma(out), luma(gt)
    fft = (torch.fft.rfft2(Yo, norm="ortho") - torch.fft.rfft2(Yg, norm="ortho")).abs().mean()
    gmax, gmin = F.max_pool2d(pad1(Yg), 3, 1), -F.max_pool2d(pad1(-Yg), 3, 1)
    over = (F.relu(Yo - gmax) + F.relu(gmin - Yo)).mean()
    return charb + 0.25 * fft + 0.10 * over


def sample_batch(frames, batch, crop, gen):
    hr, lr = [], []
    s = float(torch.empty(1).uniform_(1.15, 2.5, generator=gen))
    lo = max(8, int(round(crop / s)))
    for _ in range(batch):
        f = frames[int(torch.randint(len(frames), (1,), generator=gen))]
        y = int(torch.randint(f.shape[1] - crop + 1, (1,), generator=gen))
        x = int(torch.randint(f.shape[2] - crop + 1, (1,), generator=gen))
        hr.append(f[:, y:y + crop, x:x + crop])
    hr = torch.stack(hr)
    lr = lin_to_srgb(F.interpolate(srgb_to_lin(hr), size=(lo, lo), mode="area"))  # exact area filter in linear light
    return lr, hr


def train(args):
    tier = {"eco": 1, "ultra": 2}[args.tier]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames = load_frames(args.frames)
    model = Ls3Student(tier).to(dev)
    if args.resume:
        load_into(model, read_ls3w(args.resume)[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator().manual_seed(1234)
    for step in range(1, args.steps + 1):
        lr_img, hr = sample_batch(frames, args.batch, args.crop, gen)
        lr_img, hr = lr_img.to(dev), hr.to(dev)
        loss = loss_fn(reconstruct(model, lr_img, hr.shape[-2:], tier == 2), hr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():  # keep every weight exportable as fp16 within the loader's range
            for p in model.parameters():
                p.clamp_(-MAX_ABS / 2, MAX_ABS / 2)
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                base = loss_fn(reconstruct(None, lr_img, hr.shape[-2:], tier == 2), hr)
            print(f"step {step:6d}  loss {loss.item():.5f}  analytic {base.item():.5f}", flush=True)
        if step % 1000 == 0 or step == args.steps:
            write_ls3w(args.out, tier, model.export())
    print("wrote", args.out)


def inl(args):
    def arr(name, path):
        if not path:
            return f"constexpr uint8_t {name}[] = {{0}};\nconstexpr size_t {name}Size = 0;\n"
        read_ls3w(path)  # validate
        b = Path(path).read_bytes()
        rows = [", ".join(f"0x{c:02X}" for c in b[i:i + 16]) for i in range(0, len(b), 16)]
        return f"constexpr uint8_t {name}[] = {{\n    " + ",\n    ".join(rows) + f"}};\nconstexpr size_t {name}Size = {len(b)};\n"
    print("// Compiled-in LS3 weight packs (spec 6.3), one .ls3w image per tier as bytes.")
    print("// Generated by tools/colab_ls3/ls3_train.py inl. An empty array means no pack for that tier:")
    print("// LS3 then runs its analytic (no-training) kernel predictor.\n")
    print("namespace lsmod::ls3_default {\n")
    print(arr("kLs3DefaultEco", args.eco))
    print(arr("kLs3DefaultUltra", args.ultra))
    print("} // namespace lsmod::ls3_default")


# ------------------------------------------------------------------------------------- selftest
def selftest(_args):
    torch.manual_seed(0)
    assert weight_count(1) == 1547 and weight_count(2) == 4911
    # 1. RepConv fold + flat layout: student block == shader-order reference on the exported values.
    for n in (8, 12):
        b = Block(n)
        with torch.no_grad():
            for p in b.parameters():
                p.add_(torch.randn_like(p) * 0.2)
        x = torch.randn(2, n, 9, 11)
        ref = deploy_block(x, torch.cat([t.detach().reshape(-1) for t in b.export()]), 0, n)
        d = (b(x) - ref).abs().max().item()
        print(f"block n={n}: student vs shader-layout reference max |diff| = {d:.2e}")
        assert d < 1e-4
    # 2. Export -> .ls3w -> load gives the same network (fp16 rounding only).
    tmp = Path(__file__).resolve().parent / "_selftest.ls3w"
    for tier in (1, 2):
        m = Ls3Student(tier)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        write_ls3w(tmp, tier, m.export())
        t2, v = read_ls3w(tmp)
        m2 = Ls3Student(tier)
        load_into(m2, v)
        assert t2 == tier and np.abs(m2.export() - m.export()).max() < 2e-3
        x = torch.rand(1, 3, 20, 23)
        d = (reconstruct(m, x, (30, 35), tier == 2) - reconstruct(m2, x, (30, 35), tier == 2)).abs().max().item()
        print(f"tier {tier}: export/load round trip, output max |diff| = {d:.2e}")
        assert d < 5e-3
    tmp.unlink()
    # 3. Untrained student (zero head) == analytic predictor.
    x = torch.rand(1, 3, 24, 24)
    m = Ls3Student(1)
    d = (reconstruct(m, x, (36, 36), False) - reconstruct(None, x, (36, 36), False)).abs().max().item()
    print(f"untrained student vs analytic: max |diff| = {d:.2e}")
    assert d < 1e-6
    # 4. A few training steps on a synthetic scene lower the loss.
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 96), torch.linspace(0, 1, 96), indexing="ij")
    scene = torch.stack([(xx * 0.8 + yy * 0.6 > 0.7).float(), 0.5 + 0.4 * torch.sin(xx * 40), yy], 0)
    gen = torch.Generator().manual_seed(1)
    m = Ls3Student(1)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    lr_img, hr = sample_batch([scene], 4, 64, gen)
    first = None
    for _ in range(40):
        loss = loss_fn(reconstruct(m, lr_img, hr.shape[-2:], False), hr)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"40 steps on one batch: loss {first:.5f} -> {loss.item():.5f}")
    assert loss.item() < first
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--frames", required=True)
    t.add_argument("--tier", choices=("eco", "ultra"), default="eco")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=192)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--resume")
    i = sub.add_parser("inl")
    i.add_argument("--eco")
    i.add_argument("--ultra")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"train": train, "inl": inl, "selftest": selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
