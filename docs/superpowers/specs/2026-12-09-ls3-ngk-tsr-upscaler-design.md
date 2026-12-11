# LS3 (`NGK-TSR`): Transformer-Distilled Anisotropic Gaussian & Heat-Field Global Upscaler Specification

> **Status:** Design Specification (Pre-Implementation — Zero Code Changes Applied, Revision 3 — Rev 2 + Per-Frame LS1 Fallback Latch, Per-Texel SPD `KernelField0` Encoding, `.def` Export Hookup)  
> **Date:** 2026-12-10  
> **Target Host:** Lossless Scaling 3.2.2.0 (`Lossless_ori.dll`, SHA-256 `626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb`, x64 Direct3D 11 `cs_5_0`)  
> **Companion UI Hook:** `LS2LSFG4.UiHook.dll` (.NET 9 `STARTUP_HOOKS`, zero `LosslessScaling.dll` IL/BAML modification)  
> **Selected Architecture:** Approach 1 — Continuous Neural Anisotropic Gaussian & 4-Corner Heat-Field Kernel Predictor + Dual-Rate Temporal Super-Resolution (`NGK-TSR`, `Eco` & `Ultra` Tiers)  
> **Supersedes:** Earlier non-specialist draft `2026-12-09-ls2-next-best-global-upscaler-design.md` / `2026-12-09-ls3-mvp.md` (deprecated; do not use).

---

## 1. Intent, Why Now, and Paradigm Shift

### 1.1 Why Existing Global Upscalers Look Dated — and Why Stacking Passes on LS2 Fails
Every shipping screen-space global upscaler (vanilla **LS1**, **FSR 1.0**, **NIS**, **Magpie / FSRCNNX / ArtCNN**, **RTX VSR** spatial paths, and our own **LS2 V4**) hits a hard visual and performance wall for three structural reasons:

1. **Pass-Stacking & Bandwidth Inflation ("Plaster Over LS1"):**
   - Measured in-repo (`MOD_SPEC_LS2_LSFG4.md` §V3.2 / §V4.5 at `1280×720 → 1920×1080`), **LS2 V4** executes **6 compute dispatches + 1 UAV clear** per presented frame (`CS_LS2_EdgeAA` → `LS1 P1` → `LS1 P2` → `LS1 P3` writing a full `2×InW × 2×InH` texture → `ClearUAV` → `CS_LS2_ReconstructFlat` → `CS_LS2_ReconstructEdge[Xe]` via `DispatchIndirect` over 1D scattered coordinates).
   - That writes **`> 7.0 × InPixels`** of intermediate VRAM traffic before touching the swapchain, costing **`1.94 ms` on Intel Iris Xe** (`+69%` slower than vanilla LS1's `1.15 ms`) and **`1.14 ms` on NVIDIA GTX 1650** (vs. LS1's `0.97 ms`). Adding more pre/post passes on top of LS2 would collapse frame pacing.
   - Worse, in `Effect::RenderTick` (`0x180014c90`), **Frame Generation runs BEFORE the Upscaler** (`Capture → LSFG → Upscaler → Present`). At 60–120+ Hz output, the upscaler executes on **every presented frame** (both real captured frames and LSFG-synthesized sub-frames).

2. **Destructive Pre-Blur + Fixed-`2×` Hallucination + Resampling Blur:**
   - Morphological pre-AA (`CS_LS2_EdgeAA` / FXAA / SMAA) irreversibly destroys high-frequency phase before neural inference.
   - Classic SISR CNNs (LS1's 3-layer 8-bit luma network with a `5×5` receptive field and 2 px dead border, or fixed-`2×` PixelShuffle networks) predict pixels on a rigid `2.0×` grid and bilinearly/bicubically resample them to `1.50×` (`1280×720 → 2560×1440 → 1920×1080`), wasting 78% of output compute and introducing beat-frequency moiré and softness.

3. **Zero Multi-Frame Sub-Pixel Integration & Luma-Only Blindness:**
   - Single-frame spatial filters cannot recover sub-pixel geometry sampled across consecutive frames in motion (causing shimmering fences, foliage, wires, and thin text) and LS2 V4's luma-only edge gates (`s_aaLuma`, `hi - lo > 0.025`, `lum[4][4]`) drop isoluminant colored edges straight to bilinear while recomposing in gamma-encoded BT.601.

### 1.2 The DLSS 4.5 Mathematical Insight Adapted to In-Process D3D11 (`cs_5_0`)
Modern Transformer-era upscalers (**DLSS 4.5** Transformer v2) and continuous neural field methods (**Thera** Neural Heat Fields) do **not** predict raw `2×` RGB pixels and downsample them:
- They process a **multi-scale continuous representation at input render resolution** (`24×24`+ receptive field) to predict **per-pixel anisotropic Gaussian reconstruction filters, sub-pixel centroid offsets, high-frequency continuous basis weights, and temporal confidence**, evaluating the output surface **analytically at the exact target scale $S$** and integrating true sub-pixel samples over time.
- Because **filter geometry, sub-pixel phase, and local Fourier/heat basis amplitudes** live on a low-dimensional, color-invariant manifold (unlike raw $256^3$ RGB pixel combinations), a heavy **Swin-Transformer v2 Teacher** trained offline in PyTorch/Colab can be **structurally re-parameterized (`DW-RepConv` collapse + `SimpleGate`)** into a **4-dispatch coalesced `cs_5_0` student** (`1/4×` → `1/2×` → `1×` → `Out`) that is simultaneously **visually transformative** and **~2× faster than LS2 V4**.

---

## 2. Goals, Non-Goals, and Anti-Goals

### 2.1 Goals *(All Projected Metrics/Timings Are Targets — Unverified Until Built & Measured)*
> [!IMPORTANT]
> Per Project Ground Rule #1, only current LS1 / LS2 V4 / LSFG 4 numbers cited from `MOD_SPEC_LS2_LSFG4.md` and `HANDOFF_PROMPT.md` are measured facts. Every `LS3` target below must be proven via `ls3_tests.exe`, `eval_upscaler.py` on real-game ground-truth captures, and `ls3_bench.exe` hardware timestamp queries on Intel Iris Xe and NVIDIA GTX 1650 before any claim is made.

1. **DLSS-4.5-Class Visual Fidelity in Pure Global Screen-Space:**
   - Eliminate diagonal staircase aliasing (including shallow 12+ px diagonals and isoluminant chroma edges) **without pre-blur**, preserve razor-sharp `1 px` UI/text glyphs, reconstruct natural PBR micro-texture and lighting depth in Linear RGB + Oklab, and suppress in-motion sub-pixel shimmer via Dual-Rate Temporal Super-Resolution (`TSR`).
2. **Simultaneous Performance Leap Over LS2 V4 (and Parity/Win Over Vanilla LS1):**
   - Collapse LS2 V4's 6–7 dispatches (including `2×` intermediate CNN textures and scattered 1D `DispatchIndirect`) down to **4 coalesced 2D dispatches** (`Pass A0 @ 1/4×`, `Pass A1 @ 1/2×`, `Pass B @ 1×`, `Pass C @ Out`), completely bypassing LS1's 3-pass CNN (`147..149`) and `2×` intermediate texture.
   - **Closed Bandwidth Budget (`1280×720 → 1920×1080`, SDR):**
     - Real frames: **`~22.6 B/InPx` (`Eco`)** / **`~24.6 B/InPx` (`Ultra`)** total intermediate writes (including `R10G10B10A2` perceptual history), `~44–49 MB/frame` total R+W including swapchain.
     - LSFG-synthesized sub-frames: **`~12.5 B/InPx` (`Eco`)** / **`~14.5 B/InPx` (`Ultra`)** (45% fewer writes — history write disabled).
   - **Target GPU Cost (`1280×720 → 1920×1080`):**
     - **Intel Iris Xe (`Eco` tier):** `≤ 0.95 ms` on real frames / `≤ 0.80 ms` effective average under LSFG X2 (vs. LS2 V4 `1.94 ms` and LS1 `1.15 ms` measured).
     - **NVIDIA GTX 1650 (`Ultra` tier):** `≤ 0.60 ms` on real frames / `≤ 0.48 ms` effective average under LSFG X2 (vs. LS2 V4 `1.14 ms` and LS1 `0.97 ms` measured).
3. **100% Zero-Conflict Coexistence With LSFG 5, LS2 V4, and Vanilla LS1:**
   - Expose **`LS3`** as a separate selectable scaling option (`[Off, LS3, LS2, LS1, ...]`) keeping `LS2 V4` and vanilla `LS1` bit-identical, and strictly respecting the **LSFG 5 Isolation Contract** (§3.2).

### 2.2 Non-Goals
- **No game-process injection or engine G-buffer hooks:** 100% external screen-space, zero anti-cheat risk.
- **No external ML runtimes or sidecar DLLs:** Zero `DirectML.dll`, `onnxruntime.dll`, CUDA, TensorRT, or multi-megabyte `.onnx` runtime dependencies; 100% self-contained C++20 + D3D11 `cs_5_0`.
- **No Intel driver crash workaround:** Do not touch the `igd10um64xe.DLL` (`31.0.101.4502`) WER fault, per explicit project rule.

### 2.3 Anti-Goals *(Automatic Failure Even If Synthetic PSNR Rises)*
- **No fake sharpening, ringing halos, or crunchy edges:** Overshoot past ground-truth acutance on edges or bitmap text is a failure.
- **No temporal ghosting, HUD digit trails, or LSFG feedback poisoning:** Never write LSFG-interpolated frames into temporal history; never smear changing speedometer/ammo digits (`"59" → "60"`), particles, or water reflections.
- **No texture flattening or GAN plastic artifacts:** Never repeat LS2 V3's texture correlation drop (`0.794`) or hallucinate oil-paint patterns on flat/noisy surfaces.
- **No `fxc` warnings, Intel EU register spills, TGSM overflows, or silent HLSL fallbacks:** Zero `int` modulus in loops, zero dynamically indexed local array writes inside non-unrolled loops, zero simultaneous SRV+UAV binding hazards, strictly `< 32 KB` TGSM per dispatch.

---

## 3. Hard Constraints & LSFG 5 Zero-Conflict Isolation Contract

### 3.1 Inherited Binary & Runtime Constraints
1. **Immutable 11-Export Proxy ABI (`src/dllmain.cpp`):** Exact forwarding of all 11 `Lossless.dll` exports and 33-arg `cdecl` `ApplySettings` (`0x18002be80`).
2. **Untouched `LosslessScaling.dll`:** Managed UI integration exclusively via `LS2LSFG4.UiHook.dll` (`STARTUP_HOOKS`). Selecting `LS3` keeps the hidden `ScalingType` ComboBox at `1` (`ScalingTypeEnum.LS1`) so `XmlSerializer` (`Settings.xml`), the `Performance` toggle, and the `Sharpness` slider (`0..4`) work unmodified.
3. **Multi-Device Vtable Re-Arming (`src/mod_hooks.cpp`):** Preserve per-`(vtable, slot)` tracking, `RearmContextHooks` after every original context call, and full CS state save/restore (`ComputeShader`, `SRV`, `UAV`, `CB`, `Sampler`) around intercepted dispatches.

### 3.2 Strict Coexistence & Zero-Conflict Contract With Active LSFG 5 Work
Because Claude Code is concurrently developing **LSFG 5** in this repository (`include/lsfg4_pipeline.h`, `src/lsfg4_pipeline.cpp`, `shaders/lsfg4_interpolate.hlsl`, `src/shader_rewriter.cpp`, `tools/colab/`, `tools/emulate_lsfg5_offline.py`, `tools/bench/bench.cpp`, and `lsfg4_*` lines in shared headers/INI), `LS3` enforces four hard boundaries:

| Boundary | Exact Rule Ensuring Zero Conflict With LSFG 5 |
| :--- | :--- |
| **1. Variant Bitmask Partition** | `ui_hook/Infrastructure.cs` already defines `BitLs2 = 1` (`0x01`), `BitLsfg4 = 2` (`0x02`), and **`BitLsfg5 = 4` (`0x04`)**, while LSFG 5 reserves `BitLsfg5ForceEco = 8` (`0x08`). **`LS3` allocates `BitLs3 = 16` (`0x10`) and `BitLs3ForceEco = 32` (`0x20`)**. Upscaler mask `kUpscalerVariantMask = BitLs2 \| BitLs3 \| BitLs3ForceEco` (`0x31`) is orthogonal to FrameGen mask `0x0E`. |
| **2. Native Bridge Capability Bitmask** | Keep `LsModGetApiVersion()` backward-compatible (`>= 3` for LSFG 5) and add an additive `uint32_t LsModGetCapabilities()` export (`CapLs2 = 1`, `CapLsfg4 = 2`, `CapLsfg5 = 4`, `CapLs3 = 8`). `Entry.cs` gates `LS3` strictly on `(Capabilities & CapLs3) != 0` so `LS3` and `LSFG 5` can be built, tested, and merged in any order without enabling the other prematurely. |
| **3. Zero `shader_rewriter.cpp` or `lsfg4_*` Touches** | LSFG 5 extends `src/shader_rewriter.cpp` for CNN shaders `257..302`. Because `LS3` completely bypasses LS1's CNN shaders (`141..145`, `147..161`), **`LS3` never touches `src/shader_rewriter.cpp`, `lsfg4_pipeline.*`, `lsfg4_interpolate.hlsl`, `capture_opt.cpp`, `telemetry.cpp`, `test_mod_core.cpp`, or `tools/bench/bench.cpp`**. |
| **4. Standalone Development & Late-Binding Hookup** | All `LS3` C++ classes, HLSL shaders, `.ls3w` weight packs, Colab scripts (`tools/colab_ls3/`), WARP tests (`tests/test_ls3.cpp`), and GPU benchmarks (`tools/bench/ls3_bench.cpp`) live in **100% new `ls3_*` files**. The ~25-line surgical hookup in `lossless_types.h`, `mod_hooks.h/.cpp`, `dllmain.cpp`, `src/ls2_lsfg4_mod.def` (export list), `ui_hook/`, `ls2_lsfg4_mod.ini`, and `CMakeLists.txt` is isolated to a single integration step coordinated only when shared files are clean. |

---

## 4. Architectural Approaches Considered & Selection Rationale

Three modern specialist paradigms were evaluated against the dual mandate (**DLSS-4.5-class image beauty + major speed leap over LS2 V4 within D3D11 `cs_5_0`**):

| Approach | Summary | Trade-Offs | Decision |
| :--- | :--- | :--- | :---: |
| **1. `NGK-TSR` — Continuous Multi-Scale Anisotropic Gaussian & 4-Corner Heat-Field Predictor + Dual-Rate TSR** | Distills an offline Swin-Transformer v2 teacher into a compact `1/4×` + `1/2×` + `1×` `DW-RepConv` + `SimpleGate` predictor using hardware bilinear sub-texel TMU taps and `cbuffer` constant-cache weights. Predicts per-pixel sub-pixel centroid offsets, SPD anisotropic Gaussian precision tensors, and scale-attenuated 4-corner Neural Heat-Field basis weights, fused with Dual-Rate TSR in a single 2D-coalesced output pass. | **Pros:** **Highest visual beauty ceiling** — continuous across subtle PBR reflections, skin/asphalt micro-texture, gradients, and HDR speculars (zero LUT grid quantization); scales cleanly from `Eco` (Iris Xe) to `Ultra` (dGPU); ~2× faster than LS2 V4 (`~0.75–0.92 ms` Iris Xe, `~0.42–0.58 ms` GTX 1650).<br/>**Cons:** Requires offline PyTorch/Colab Swin-teacher distillation to calibrate `.ls3w` weights. | **Selected** |
| **2. `TMU-Field` — Hardware-Trilinear `AutoLUT / MuLUT` Spatial Continuous Field** | Bakes local non-linear neural extractors into `< 256 KB` 3D lookup textures (`Texture3D`) evaluated in 1 cycle via GPU TMU trilinear interpolation + analytic continuous reconstruction (zero temporal buffers). | **Pros:** Fastest possible execution (`~0.45–0.65 ms` Iris Xe, `~0.22–0.35 ms` GTX 1650); zero ghosting risk.<br/>**Cons:** Small receptive field (`~9×9`) and zero temporal sub-pixel accumulation cannot stop motion shimmer on foliage/fences or resolve long shallow diagonals at DLSS-4.5 quality. | Rejected |
| **3. `Aether-SR` — Hybrid `AutoLUT 3D` Front-End + `RepConv` Bottleneck + Dual-Rate TSR** | Replaces Pass A/B's first convolutional extractor with quantized `17×17×17` 3D LUT texture fetches feeding the `1/2×` `RepConv` bottleneck and TSR. | **Pros:** Slightly lower ALU load than Approach 1 (`~0.05–0.10 ms` faster on iGPU).<br/>**Cons:** `4-bit` (`17^3`) lattice discretization in the first layer subtly steps smooth specular/sky/HDR micro-gradients, sacrificing peak visual beauty that continuous convolution + hardware bilinear sub-texel TMU taps preserve at nearly identical speed. | Rejected |

---

## 5. `LS3 (NGK-TSR)` Technical Architecture Specification

### 5.1 Dispatch Collapse & Interception Strategy (`src/ls3_pipeline.cpp`)
In `Lossless_ori.dll`, `LS1::Process` (`0x18001d9b0`) dispatches `P1 (147..161) → P2 → P3 → Pass 4 (146)`, while `LS1_P::Process` (`0x18001e410`) dispatches `P1 (141..145) → Pass 2 (146)`.
At **`Shader 146` (`LS1_Shared_Reconstruct`)**, `Lossless_ori.dll` already binds:
- `t1`: untouched `InputTexture` (`InW × InH`, SDR `R8G8B8A8_UNORM` / `B8G8B8A8_UNORM`, HDR10 PQ `R10G10B10A2_UNORM`, or scRGB `R16G16B16A16_FLOAT`),
- `u0`: final swapchain / output UAV (`OutputWidth × OutputHeight` at `OutOffset`),
- `b0`: `LS1_CB` (48 bytes) populated with exact `InputWidth/Height`, `CropWidth/Height`, `CropOffsetX/Y`, `HdrSupport`, `OutputWidth/Height`, and `OutOffsetX/Y`,
- `s0`: linear clamp sampler.

**Per-Frame Readiness Latch (Fallback Contract):** The decision to skip LS1 is taken **once per frame at P1**, never at `146`, because a skipped P1..P3 leaves no CNN residual for the original `146` to read.
- At P1, inspect the input SRV already bound by `Lossless_ori.dll` and evaluate `Ls3Ready(device, format, CropW, CropH, OutW, OutH)`: all four `LS3` shaders **and** `CS_LS3_NeutralBilinear` compiled, every intermediate/history resource allocated for the current crop/output/format, weights uploaded to `b2`. Latch the result in `ls1_skipped_this_frame_`.
- `Ls3Ready() == false` → do **not** skip: P1..P3 and the original `146` run untouched (the frame is pure vanilla LS1; `HistoryTex` is marked for `ResetHistory` on the next `LS3` frame).
- At `146`, if `ls1_skipped_this_frame_ == false` (e.g. `LS3` became ready mid-frame) → run the original `146`. If it is `true` but a late step fails (CB `Map`, format/size changed since P1) → run `CS_LS3_NeutralBilinear` (needs only `t1`, `u0`, `b0`, `s0`, guaranteed compiled by `Ls3Ready`) and set `ResetHistory`. **A frame that skipped P1 never reaches the original `146`.**

Therefore, when `Ls3Active()` is true and the latch is set:
1. **`LS1_Balanced_P1` (`147,150,153,156,159`):** Record `frame_preset_ = entry->variant` (`0..4` UI Sharpness slider), set `ui_perf_hint_ = false`, and **immediately return `true` (skip dispatch)**.
2. **`LS1_Perf_P1` (`141..145`):** Record `frame_preset_ = entry->variant`, set `ui_perf_hint_ = true` (when `[LS3] Tier=auto`, native UI `Performance` toggle selects **`LS3 Eco`** deterministically), and **immediately return `true` (skip dispatch)**.
3. **`LS1_Balanced_P2` & `LS1_Balanced_P3`:** **Immediately return `true` (skip dispatches)**.
4. **`LS1_Shared_Reconstruct` (`146`):** Inspect `t1`'s `DXGI_FORMAT` (`SDR`, `HDR10_PQ`, or `HDR_SCRGB`), save touched CS slots **once**, execute the **4 coalesced 2D `LS3` dispatches** (`Pass A0 @ 1/4×` → `Pass A1 @ 1/2×` → `Pass B @ 1×` → `Pass C @ Out`), restore CS slots **once**, and return `true`.
   - *Neutral Regression Contract:* When `[LS3] DebugMode=ls1_bilinear`, `Pass C` runs `CS_LS3_NeutralBilinear` reproducing `Shader 146` within `< 1e-4` for automated geometry/crop parity tests.

```mermaid
flowchart LR
    subgraph Skip["Bypassed Vanilla Passes (0 GPU Cost)"]
        P1["LS1 Pass 1..3 (141..145, 147..161)<br/>Intercepted & Skipped"]
    end

    subgraph PassA0["Pass A0: CS_LS3_CoarsePyramid (1/4 InW x 1/4 InH)"]
        In["InputTex (t1 @ 146)"] --> QDown["Linear/HDR Tone-Map -> 1/4x Luma + Coarse Context"]
        QDown --> QLK["Coarse LK Flow (±28px Input Range) + Scene-Cut Metric<br/>-> CoarseFlowCtx (RGBA16F @ 1/4x)"]
    end

    subgraph PassA1["Pass A1: CS_LS3_ContextAndMotion (1/2 InW x 1/2 InH)"]
        In --> HalfStem["TMU Sub-Texel Stem + 2-Stage DW-RepConv+SimpleGate<br/>(20x20 Packed uint FP16 TGSM: 9.6KB Eco / 16KB Ultra)"]
        QLK --> HalfStem
        HalfStem --> CtxOut["Context0..N (RGBA8_SNORM @ 1/2x: 8ch Eco / 16ch Ultra)"]
        QLK --> RefineLK["Refined Sub-Pixel LK + 3x3 Foreground Velocity Dilation<br/>+ Static HUD Persistence -> MotionConfTex (RGBA16F @ 1/2x)"]
    end

    subgraph PassB["Pass B: CS_LS3_PredictKernelField (InW x InH)"]
        In --> Tile18["TGSM 18x18 Linear/Oklab Tile + DW-RepConv + PW Fusion"]
        CtxOut -->|"TMU Bilinear 2x"| Tile18
        Tile18 --> KF["KernelField0 (R10G10B10A2 @ 1x): SPD Precision M + 2-bit Activity<br/>KernelField1 (RGBA8_SNORM @ 1x): Centroid delta + Heat Basis (A1, A2)"]
    end

    subgraph PassC["Pass C: CS_LS3_ContinuousReconstructTSR (OutW x OutH -> u0)"]
        KF --> Eval["Coherent Tile Gate (groupshared bool):<br/>Flat Tile -> Linear Fetch + Dither (Bypass TSR)<br/>Active Tile -> 12/16-Tap Linear-RGB Gaussian + 4-Corner Heat Field"]
        In --> Eval
        RefineLK --> TSR["Oklab Dual-Rate TSR (Center + Min/Max + Catmull-Rom History):<br/>Real Frame -> Write R10G10B10A2 sqrt History[curr] & u0<br/>LSFG Sub-Frame -> Read-Only Anti-Pump (No History Write)<br/>Adaptive Guard -> Auto Spatial-Only After >=4 Synth Frames"]
        Eval --> TSR --> Out["Swapchain UAV u0<br/>(Exact SDR/PQ/scRGB Encode + 64x64 Blue-Noise Dither)"]
    end
```

---

### 5.2 Perceptual Color, Format-Safe HDR Compression & Safe Oklab Math (`shaders/ls3_color.hlsli`)
1. **Explicit 3-Mode Color & Transfer Handling (`HdrMode` in `ModeFlags[5:4]`):**
   - **`0` — SDR (`R8G8B8A8_UNORM` / `B8G8B8A8_UNORM`):** Exact piecewise sRGB $\leftrightarrow$ Linear BT.709.
   - **`1` — HDR10 PQ (`R10G10B10A2_UNORM` with `HdrSupport != 0`):** Apply ST.2084 EOTF to normalized nit radiance (`1.0 = 100 nits`), convert `BT.2020 → BT.709` linear before Oklab, and invert `BT.709 → BT.2020` + ST.2084 OETF on output.
   - **`2` — scRGB (`R16G16B16A16_FLOAT`):** Already linear BT.709; split into non-negative in-gamut core $\mathbf{c}_+ = \max(\mathbf{c}, 0)$ and wide-gamut negative residual $\mathbf{c}_- = \min(\mathbf{c}, 0)$ (filtered linearly and re-added on output).
2. **Explosion-Proof Max-Channel HDR Compression:**
   - Rather than dividing by luminance $1 + Y_{2020}$ (which fails to bound saturated blues and explodes on inverse when detail boosts $\tilde{Y} \to 1$), compress non-negative linear HDR radiance by its peak component $m = \max(c_r, c_g, c_b)$:
     $$\tilde{\mathbf{c}} = \frac{\mathbf{c}_+}{1 + m}, \qquad \tilde{m} = \max(\tilde{c}_r, \tilde{c}_g, \tilde{c}_b) \in [0, 1)$$
   - Attenuate Heat-Field detail by $(1 - \tilde{m})^2$ and clamp reconstructed peak $\tilde{m}_{out} \le \min(\tilde{m}_{localMax},\, 0.995)$ before exact inversion $\mathbf{c}_{out} = \tilde{\mathbf{c}}_{out} / (1 - \tilde{m}_{out})$. This makes HDR firefly divergence mathematically impossible even at `rgb = (30, 20, 1)`.
3. **NaN-Free SFU Oklab & Linear-RGB Inner Loop:**
   - All 12/16 anisotropic Gaussian spatial taps execute in **compressed Linear RGB** (zero `cbrt` calls inside the inner tap loop, saving `~118M` SFU ops/frame at 1080p).
   - Convert only the filtered result, local neighborhood bounds, and warped history sample into Oklab $(L, a, b)$ using safe FP32 SFU cube-root:
     ```hlsl
     float SafeCbrt(float x) {
         return (x < 0.0f ? -1.0f : 1.0f) * exp2(log2(max(abs(x), 1e-12f)) * (1.0f / 3.0f));
     }
     ```
   - Zero `0/0` NaNs on black pixels, safe on out-of-gamut LMS negatives, and faster than bit-hack Newton-Raphson on Intel Xe and GTX 1650.
4. **Constant-Hue Soft Gamut Projection & Spatiotemporal Blue-Noise Dither:**
   - Before writing SDR output, if high-frequency synthesis pushes linear RGB outside $[0, 1]$, project back toward achromatic $L$ along constant Oklab hue angle $\text{atan2}(b, a)$ (zero hue twist on saturated reds/blues), then apply a 64×64 periodic R2/blue-noise dither offset `((xy + frame_idx * uint2(37, 17)) & 63)` (`±0.5 / 255.0`) to eliminate 8-bit sky/shadow banding.

---

### 5.3 Pass A0 & Pass A1: Coarse-to-Fine Motion Pyramid & Multi-Scale Context
1. **Pass A0 — `CS_LS3_CoarsePyramid` (`1/4×` Input Crop, `[numthreads(16, 16, 1)]`):**
   - `320×180` for `720p` (`0.0625× InPixels`, `~0.04 ms`).
   - Downsamples `InputTex` via 4 bilinear TMU taps to compressed linear luma + coarse chroma gradients.
   - On real frames, runs a 2-iteration TGSM Inverse-Compositional Lucas-Kanade (`5×5` window) against `PrevQuarterLuma` (`R16F`), tracking motion up to **`±28 px`** in input space (handling fast racing roads and camera pans) and outputting coarse flow + scene-cut innovation residual into `CoarseFlowCtx` (`RGBA16F` @ `1/4×`).
2. **Pass A1 — `CS_LS3_ContextAndMotion` (`1/2×` Input Crop, `[numthreads(16, 16, 1)]`):**
   - **Strict `cs_5_0` TGSM Budget (`< 32 KB`):** Because `fxc` expands `groupshared min16float` to 32-bit, all intermediate feature tiles (`20×20`, `halo = 2`) are explicitly packed as two FP16 values per `uint` (`f32tof16` / `f16tof32`):
     - `Eco` (`8 ch` = `uint4`): `6.4 KB` feature TGSM + `3.2 KB` LK TGSM = **`9.6 KB` total**.
     - `Ultra` (`16 ch` = `uint4[2]`): `12.8 KB` feature TGSM + `3.2 KB` LK TGSM = **`16.0 KB` total**.
   - **2-Stage Depthwise-Separable `RepConv + SimpleGate`:** Uses **2 stages** (`halo = 2`, strictly matching the `20×20` tile with zero boundary seams) fused with bilinear `CoarseFlowCtx` (`1/4×`) to reach an effective **`24×24+` input receptive field** while writing `Context0..N` in **`DXGI_FORMAT_R8G8B8A8_SNORM`** (`2×` in `Eco`, `4×` in `Ultra` — cutting context bandwidth by 50% with native bilinear TMU upsampling).
   - **Refined Sub-Pixel Flow, Foreground Velocity Dilation & HUD Persistence (`MotionConfTex`, `RGBA16F` @ `1/2×`):**
     - Refines `CoarseFlowCtx` via 1 TGSM LK step against `PrevRealHalfTex` (`RGBA8_UNORM`: Oklab `L, a, b` + 8-bit Census).
     - Applies **`3×3` max-magnitude foreground velocity dilation** in TGSM before writing `MotionConfTex` so silhouette edges of moving cars/characters inherit the moving object's velocity rather than static background flow.
     - Updates static HUD persistence $h_{static}$ (`alpha_rise = 0.30`, instant release `alpha_decay = 1.0` when raw pixel delta `> 0.04` to protect ticking digits `"59" → "60"`).
3. **Autonomous Real vs. LSFG-Synthesized & Adaptive Frame Classification:**
   - **Primary (LSFG 4 / LSFG 5):** `ModHooks` records a lightweight read-only `LsfgFrameHint { bool is_synth; float phase; }` when intercepting LSFG's synthesis dispatch (zero changes to `lsfg4_pipeline.cpp` internals).
   - **Fallback (Vanilla LSFG 3.1):** `t1` `ID3D11Resource*` pointer alternation + 64-point sparse luma cadence guard.
   - **LSFG Adaptive Safety Guard:** If `consecutive_synth_frames >= 4` (e.g., LSFG Adaptive synthesizing every frame), `LS3Pipeline` automatically sets `TemporalStrength = 0` and `AntiPumpStrength = 0` (clean pure-spatial NGK mode) instead of locking onto a stale frame-0 history.

---

### 5.4 Pass B: Continuous Anisotropic Gaussian & Heat-Field Predictor (`CS_LS3_PredictKernelField`)
**Dispatch Grid:** `ceil(CropW / 16) × ceil(CropH / 16) × 1` at `[numthreads(16, 16, 1)]` (`1×` input crop).

1. **In-Register Multi-Scale Fusion:**
   - Loads an `18×18` compressed Linear-RGB tile into TGSM (`3.9 KB`), samples `Context0..N` via hardware bilinear TMU, and evaluates 1 fused `DW-RepConv 3×3 + PW 1×1 + SimpleGate` block (`12 ch` `Eco` / `24 ch` `Ultra`) reading weights from **`cbuffer LS3WeightsCB : register(b2)`** (`≤ 16 KB` `Eco`, `≤ 48 KB` `Ultra` — strictly inside D3D11's `64 KB` constant cache for zero SRV stall).
2. **Compact Bandwidth-Optimized Outputs (`8 B/InPx`, half of `2× RGBA16F`):**
   - **`KernelField0` (`DXGI_FORMAT_R10G10B10A2_UNORM`, `4 B/InPx`):**
     - `R, G` (`10-bit` each): precision tensor diagonals $m_{xx}, m_{yy} = 0.25 + k \cdot \tfrac{4}{1023}$, $k \in [0, 1023]$ (range $[0.25, 4.25]$, step `0.0039`), pre-inverted at `1×` from $\big(\Sigma_{neural} + \sigma_{PSF}^2(S)\mathbf{I}\big)^{-1}$.
     - `B` (`10-bit`): off-diagonal $m_{xy} = (k - 512) \cdot \tfrac{3}{512}$, $k \in [0, 1023]$ (range $[-3.0, +2.994]$, step `0.0059`). Centred on code `512` so that $m_{xy} = 0$ (isotropic) is **exactly representable**; a symmetric $[-3, +3]$ UNORM map would put zero between codes `511`/`512` and skew every isotropic kernel.
     - **Per-Texel SPD Enforcement (Mandatory at Pass B Write):** The ranges above do **not** by themselves make every texel positive-definite (e.g. $m_{xx} = m_{yy} = 0.25$, $m_{xy} = 1$ is indefinite). Pass B therefore (1) quantizes the diagonals first to codes $k_{xx}, k_{yy}$, (2) clamps $|m_{xy}| \le 0.98\sqrt{\hat m_{xx}\hat m_{yy}}$ using the **decoded quantized** diagonals, then (3) quantizes $m_{xy}$ **toward zero** (`k = 512 + sign(m) * floor(|m| * 512/3)`) and writes `k / 1023.0f` explicitly, so hardware round-to-nearest can never push $|m_{xy}|$ past the bound. The worst case ($\hat m_{xx} = \hat m_{yy} = 0.25$) still leaves $\det \mathbf{M} \ge 0.0024 > 0$. The PyTorch STE head mirrors steps (1)–(3) bit-exactly.
     - Only after every texel is SPD does convexity apply: decode is affine in the stored codes, so hardware bilinear `SampleLevel` of `KernelField0` in Pass C is a convex combination of SPD matrices and is therefore **strictly positive-definite**, smooth along diagonals, and naturally isotropic at T-junctions/corners. Pass C decodes with the same affine formulas (no extra SPD fix-up in the hot loop).
     - `A` (`2-bit`): tile activity class (`0 = flat`, `1 = mild`, `2 = edge/detail`, `3 = high-contrast/text`).
   - **`KernelField1` (`DXGI_FORMAT_R8G8B8A8_SNORM`, `4 B/InPx`):**
     - `RG`: sub-pixel de-aliasing centroid shift $(\delta_x, \delta_y) / 0.45 \in [-1, 1]^2$ (`0.0035 px` resolution).
     - `BA`: Neural Heat-Field basis amplitudes $(A_1, A_2)$ scaled by UI Sharpness preset (`0..4`).

---

### 5.5 Pass C: Single-Pass 2D-Coalesced Reconstruction & Dual-Rate TSR (`CS_LS3_ContinuousReconstructTSR`)
**Dispatch Grid:** `ceil(OutW / 16) × ceil(OutH / 16) × 1` at `[numthreads(16, 16, 1)]`.

1. **Contention-Free Coherent Flat-Tile Fast Path:**
   - Uses a single `groupshared uint s_anyDetail` (zeroed by thread `(0,0)`, barrier, then `if (actClass != 0u) s_anyDetail = 1u;`, barrier — zero `InterlockedMax` atomic contention).
   - **Flat Tile Rule (`s_anyDetail == 0`):** Skips the 12/16-tap loop **and** bypasses TSR accumulation (`alpha = 0`), writing the clean linear fetch + blue-noise dither directly to `u0` (and `HistoryTex[curr]` on real frames). Eliminates `16×16` ghosting blocks when moving geometry enters flat sky/walls.
2. **Linear-RGB Anisotropic Gaussian Filter + Seam-Free 4-Corner Neural Heat Field:**
   - Evaluates the `12-tap` (`Eco`) or `16-tap` (`Ultra`) compact Wendland/Gaussian kernel $w_{ij} = \max(1 - 0.25\,r_{ij}^2, 0)^3$ in **compressed Linear RGB** using bilinearly sampled `KernelField0` precision matrix $\mathbf{M}$, simultaneously tracking the `3×3` local min/max RGB envelope.
   - **Seam-Free Continuous Heat-Field Detail (Zero Grid Artifacts):** Rather than evaluating $\cos(\omega \mathbf{f})$ from a single rounded pixel (which jumps discontinuously at every integer input boundary), Pass C evaluates a **4-corner local bilinear ensemble** (`Thera`/LIIF formulation) over the 4 surrounding input grid points $\mathbf{q}_{ab} \in \{0,1\}^2$ using relative displacements $\mathbf{d}_{ab} = \mathbf{f} - \mathbf{q}_{ab}$ and bilinear weights $B_{ab}(\mathbf{f})$:
     $$\Delta L_{heat}(\mathbf{f}, S) = \sum_{a,b \in \{0,1\}} B_{ab}(\mathbf{f}) \Big[ A_{1,ab}\,e^{-\frac{(\pi/2)^2\sigma_{PSF}^2(S)}{2}}\psi_1(\mathbf{d}_{ab}) \;+\; A_{2,ab}\,e^{-\frac{\pi^2\sigma_{PSF}^2(S)}{2}}\psi_2(\mathbf{d}_{ab}) \Big]$$
     Guarantees $C^0$/$C^1$ continuity across every input texel boundary and is mirrored 1:1 in the PyTorch training forward pass. Soft-bounded by local Oklab contrast $\sigma_L$ and HDR factor $(1 - \tilde{m})^2$.
3. **Color-Accurate Perceptual History (`R10G10B10A2_UNORM` `sqrt`) & Dual-Rate TSR:**
   - **History Format:** Stores compressed linear RGB in **`DXGI_FORMAT_R10G10B10A2_UNORM` using `sqrt(rgb)` perceptual encoding** for SDR (uniform **10 bits** across R, G, and B — eliminating `R11G11B10_FLOAT`'s 5-bit blue-channel tint/banding at the exact same `4 B/px`), and `DXGI_FORMAT_R16G16B16A16_FLOAT` for HDR.
   - Samples `HistoryTex[prev]` via 5-tap Catmull-Rom at $\mathbf{outUv} + \mathbf{v}_{uv}$, converts center, neighborhood stats, and warped history to Oklab, and applies the **Oklab Variance Ellipsoid** clip:
     - **Real Frame (`IsRealFrame == 1`):** $\gamma_{real} = \text{lerp}(0.65, 1.15, c_{temp}(1 - h_{static}))$, writes both `u0` and `HistoryTex[curr]` (`u1`), flips `hist_idx_ ^= 1`.
     - **LSFG Sub-Frame (`IsRealFrame == 0`):** `u1 = nullptr` (strict read-only history); uses `LsfgFrameHint.phase` to scale velocity with tight clip $\gamma_{synth} = 0.50$ and $\alpha_{synth} = 0.45\,c_{temp}(1 - h_{static})$.

---

## 6. Offline Swin-Transformer Distillation & Weight Delivery (`tools/colab_ls3/`)

Heavy ML training happens **100% offline in Python/PyTorch (Google Colab)** while the shipped mod remains lightweight C++/HLSL:

1. **Teacher Network & Realistic Native-UI Training Pipeline (Offline PyTorch Only):**
   - 4-stage **Swin-U-Net v2** (`64–96` channels) + exact differentiable `NGK` reconstruction head (mirroring the exact `R10G10B10A2`/`RGBA8_SNORM` quantization via Straight-Through Estimator and the 4-corner local ensemble Heat-Field equation).
   - **Anti-Bias Native-Resolution UI/HUD Composition:** Real games running at `720p` rasterize `1 px` crisp bitmap/vector UI text directly onto the `720p` grid — they do *not* downsample `1080p` text. Therefore, the dataset generator downsamples only the 3D scene (`1.15×–2.50×`, both point-aliased and TAA-softened) and **composites native-resolution (`1×`) crisp UI/HUD text, crosshairs, and ticking digits** onto the LR input while pairing them with matching high-res vector/supersampled UI ground truth.
   - **Composite Perceptual Loss (Zero GAN Hallucination):**
     $$\mathcal{L} = \mathcal{L}_{\text{Oklab-Charbonnier}} + 0.25\,\mathcal{L}_{\text{FocalFreq (2D FFT)}} + 0.15\,\mathcal{L}_{\text{LPIPS-VGG}} + 0.20\,\mathcal{L}_{\text{Temporal-Warp}} + 0.10\,\mathcal{L}_{\text{Overshoot-Penalty}}$$
2. **Algebraically Valid `DW-RepConv + SimpleGate` Student Block:**
   - Because `SimpleGate` halves channel width (`2C → C`) while an identity skip only collapses algebraically when $C_{in} = C_{out}$, every student block is factored cleanly as:
     1. **`DW-RepConv 3×3` ($C \to C$):** Multi-branch training block (`3×3 Depthwise + 1×1 Depthwise + Fixed Sobel-X/Y + Laplacian + Identity Skip`), which **collapses algebraically at export into a single `3×3` depthwise kernel + bias (`0` runtime branches)**.
     2. **`PW Expand 1×1` ($C \to 2C$) → `SimpleGate` ($2C \to C$) → `PW Project 1×1` ($C \to C$) + Residual Skip.**
   - Cuts Pass A1 / Pass B MACs by **`~3.5×`** vs. dense `3×3` `RepConv` while matching NAFNet/SPAN expressivity.
3. **Zero-Fragility Weight Packaging (`cbuffer` Constant Cache + `.ls3w`):**
   - **Compiled-In Defaults (`include/ls3_default_weights.inl`):** Default `Eco` (`≤ 16 KB`) and `Ultra` (`≤ 48 KB`) FP16-packed `uint4` arrays are compiled into `Lossless.dll` and uploaded once per device into an immutable **`ID3D11Buffer` (`D3D11_BIND_CONSTANT_BUFFER`, slot `b2`)** (`≤ 64 KB` D3D11 limit, giving dedicated GPU constant-cache broadcast reads instead of SRV texture stalls).
   - **Hot-Swappable External `.ls3w` Override (`[LS3] WeightsFile=`):** Versioned binary container (`magic = "LS3W"`, `version = 1`, `tier_id`, `channel_counts`, `crc32`, NaN/Inf sanitizer) with automatic fallback to compiled-in defaults.

---

## 7. Constant Buffer, INI Configuration & UI Integration

### 7.1 `LS3ParamsCB` (`register(b1)`, 48 Bytes `alignas(16)`)
```cpp
struct alignas(16) LS3ParamsCB {
    float InvScaleX;          // CropW / OutW
    float InvScaleY;          // CropH / OutH
    float PsfSigmaSq;         // (0.42f / min(OutW/CropW, OutH/CropH))^2
    float PresetDetailGain;   // Derived from LS1 UI Sharpness slider (0..4) * [LS3] DetailStrength

    float TemporalStrength;   // [0..1] default 0.85 (0 = pure spatial NGK, no TSR)
    float AntiPumpStrength;   // [0..1] default 0.45 (read-only history assist on LSFG sub-frames)
    float ChromaClarity;      // [0..0.25] default 0.06 (subtle Oklab mid-chroma recovery)
    float HdrPeakScale;       // 1.0f default

    uint32_t FrameIndex;      // Monotonic counter for 64x64 spatiotemporal blue-noise dither
    uint32_t ModeFlags;       // Bit 0: IsRealFrame | Bit 1: UltraTier | Bit 2: NeutralBilinear | Bit 3: ResetHistory | Bits 4..5: HdrMode (0=SDR, 1=PQ, 2=scRGB)
    uint32_t HalfWidth;       // ceil(CropW / 2)
    uint32_t HalfHeight;      // ceil(CropH / 2)
};
static_assert(sizeof(LS3ParamsCB) == 48, "LS3ParamsCB must be 48 bytes");
```

### 7.2 `[LS3]` Section in `ls2_lsfg4_mod.ini`
```ini
[LS3]
; Mode: option = selectable as "LS3" in UI | replace = override LS1 | off = disabled
Mode=option
; Tier: auto = Ultra on discrete GPU (>=2GB VRAM, unless UI Performance toggle is on), Eco on iGPU | eco | ultra
Tier=auto
; 1 = expose separate "LS3 (Ultra)" and "LS3 (Eco)" entries in Scaling Type dropdown
ExposeTierEntries=0
; Scale applied to learned Neural Heat-Field high-frequency detail basis (0..2, default 1.0)
DetailStrength=1.0
; Dual-rate temporal super-resolution accumulation strength on real frames (0..1, 0 = spatial only)
TemporalStrength=0.85
; Read-only tight-box history assist on LSFG-interpolated sub-frames to prevent 30/60 Hz detail pumping (0..1)
AntiPumpStrength=0.45
; Subtle Oklab mid-tone chroma recovery (0..0.25, neutral on grays and saturated primaries)
ChromaClarity=0.06
; Optional external .ls3w weight pack path relative to shaders\ (empty = use built-in compiled weights)
WeightsFile=
```

### 7.3 Managed UI Hook Integration (`ui_hook/`)
- `VariantStore` (`ui_hook/Infrastructure.cs`):
  - Keep `BitLs2 = 1`, `BitLsfg4 = 2`, `BitLsfg5 = 4` untouched; add `BitLs3 = 16` (`0x10`) and `BitLs3ForceEco = 32` (`0x20`).
  - Note: `OverlayCombo` (`ui_hook/Entry.cs:193-227`) **already supports `(string Label, int Bit)[]` multi-item arrays**.
  - In `Entry.cs:159`: when `(NativeBridge.Capabilities & NativeBridge.CapLs3) != 0`, pass `new[] { ("LS3", VariantStore.BitLs3), ("LS2", VariantStore.BitLs2) }` to `OverlayCombo.TryCreate(scaling, ...)` so the dropdown renders **`[Off, LS3, LS2, LS1, FSR, NIS, ...]`** while `ScalingType.SelectedIndex` stays `1` (`LS1`) for both `LS3` and `LS2`, and `BitLsfg4 / BitLsfg5` remain completely independent.

---

## 8. Objective Verification, Ground-Truth Evaluation & Benchmark Protocol

Nothing ships without passing all three objective gates:

### Gate 1: Offline Real-Game Ground-Truth Suite (`tools/eval_upscaler.py`)
- Evaluates 16–32-frame native `1080p/1440p` real-game captures downsampled (`1.50×` and `2.00×`, both aliased point/box and TAA-softened) across 5 scenes: **(1)** Roblox third-person driving (diagonal car edges, poles, fast road), **(2)** TAA-soft 3D foliage/fences, **(3)** isoluminant red/blue/green signage, **(4)** static HUD + changing speedometer digits **rasterized natively at input resolution (`720p`)** over scrolling 3D road, and **(5)** HDR specular highlights + sky gradients.
- Compares **`Bilinear` · `Vanilla LS1 Balanced (real DXBC)` · `FSR 1.0` · `LS2 V4` · `LS3 (Eco)` · `LS3 (Ultra)`** on:
  - **Luma & Isoluminant Chroma Staircase Wobble (px):** Target `≤ 0.09 px` luma (`> 40%` reduction vs. LS2 V4's `0.151 px`) and `≥ 45%` reduction on isoluminant chroma edges vs. bilinear/LS2 V4.
  - **Edge Width (px) & Halo Overshoot Rate:** Edge width within `±0.12 px` of 8×8-supersampled ground truth; **halo overshoot strictly `≤` ground truth** (proving zero fake sharpening).
  - **Perceptual Color Fidelity (CIEDE2000 $\Delta E_{00}$ & Oklab MAE):** Lowest edge & saturated $\Delta E_{00}$ of all global upscalers tested; flat-color drift `< 1.5e-3`.
  - **Texture Realism (Correlation, Energy, LPIPS):** Texture correlation `≥ 0.985` (above LS2 V4's `0.977`), energy in `[0.98, 1.08]`, #1 LPIPS across all 5 scenes.
  - **Temporal Shimmer & HUD Ghosting:** `≥ 50%` frame-to-frame warped high-frequency flicker reduction in motion vs. LS2 V4/LS1; **zero ghosting (`max |out - truth| < 2e-3` inside toggling HUD digit glyphs)**; **zero feedback drift when synthetic interpolated frames are interleaved (`Real, Synth, Real, Synth`)**.

### Gate 2: Isolated WARP Unit & Fidelity Suite (`tests/test_ls3.cpp` → `build\ls3_tests.exe`)
- Kept in its own test binary (`ls3_tests.exe`) so `tests/test_mod_core.cpp` remains 100% untouched during LSFG 5 work (while `build\ls2_lsfg4_tests.exe` must continue passing with `ALL TESTS PASSED.` and zero `[SKIP]`).
- Required deterministic tests:
  1. `TestLs3NeutralMatchesRealShader146`: `ModeFlags = NeutralBilinear` matches real `Lossless_ori.dll` `Shader 146` within `< 1e-4` across arbitrary crops and `OutOffset`.
  2. `TestLs3VariantBitOrthogonality`: Toggling `BitLs3 (16)`, `BitLs2 (1)`, `BitLsfg4 (2)`, and `BitLsfg5 (4)` preserves FrameGen bits and enforces `LS3 > LS2 > LS1` mutual exclusion.
  3. `TestLs3DualRateSyntheticIsolation`: Interleaves corrupted/noisy synthetic frames (`IsRealFrame = 0`) between clean real frames (`IsRealFrame = 1`) and asserts `HistoryTex` bits are **100% unpolluted** by the synthetic frames while anti-pump read assist stays bounded.
  4. `TestLs3AdaptiveSynthGuard`: Sends 8 consecutive frames with `IsRealFrame = 0` and verifies automatic transition to pure-spatial mode (zero stale history lock).
  5. `TestLs3GridSeamFreeAndFlatBlackSafe`: Verifies 100% black (`0,0,0`) input produces zero `NaN`/`Inf` pixels and a continuous diagonal ramp exhibits zero discontinuities across integer input texel boundaries and `32×32` threadgroup tile boundaries.
  6. `TestLs3RepConvEquivalenceAndWeights`: Verifies GPU `Pass A0 + A1 + Pass B` output matches float32 CPU reference within `< 2e-3`, and verifies `.ls3w` loader rejects bad magic, CRC mismatch, truncation, and FP16 NaN/Inf while seamlessly falling back to compiled-in weights.
  7. `TestLs3HdrPqAndScRgbSafety`: Tests both `R10G10B10A2_UNORM` (PQ BT.2020) and `R16G16B16A16_FLOAT` (`rgb = (30.0, 20.0, 1.0)` + negative scRGB `-0.03`) on odd dimensions `677×375 → 1016×563` with non-zero crop/offset, asserting 100% finite pixels, zero firefly blowup, zero OOB writes, and zero 2 px dead border.
  8. `TestLs3D3D11StateRestore`: Verifies verbatim restoration of `CS`, `t0..t7`, `u0..u5`, `b0..b2`, `s0` (including null slots) and clean device-switch re-initialization.
  9. `TestLs3ReadinessLatchFallback`: (a) `Ls3Ready() == false` at P1 → P1..P3 and original `146` run and output matches vanilla LS1 bit-exactly; (b) latch set at P1 + forced late failure at `146` → output matches `CS_LS3_NeutralBilinear` (`< 1e-4` vs. real `146` bilinear base) and `ResetHistory` is set; (c) the original `146` is never dispatched on a frame whose P1 was skipped.
  10. `TestLs3KernelFieldSpd`: Feeds Pass B adversarial raw predictions (minimal diagonals with $|m_{xy}| = 3$, both signs) and asserts every decoded `KernelField0` texel has $\det \mathbf{M} > 0$, that $m_{xy} = 0$ round-trips to code `512` exactly, and that Pass C bilinear samples between extreme texels stay positive-definite.

### Gate 3: Dual-GPU Hardware Benchmark (`tools/bench/ls3_bench.cpp` → `build\ls3_bench.exe`)
- Standalone benchmark executable (zero edits to `tools/bench/bench.cpp`) timing `LS1 Balanced`, `LS2 V4 Balanced`, `LS3 Eco (Real / LSFG-Subframe)`, and `LS3 Ultra (Real / LSFG-Subframe)` via D3D11 timestamp queries on **both Intel Iris Xe and NVIDIA GTX 1650** at `1280×720 → 1920×1080` and `678×376 → 1017×564`.

---

## 9. Phased Execution Roadmap & What Is Left to the Builder

### Phased Rollout (Conflict-Free Order)
1. **Phase 0 — Runtime Verification & Offline Eval Harness (Zero Shared File Edits):**
   - Build `tools/eval_upscaler.py` (`--selftest`) with native-resolution HUD composition and verify `t1` `ID3D11Resource*` pointer alternation on real vs. LSFG-synthesized frames in `Lossless_ori.dll`.
2. **Phase 1 — Standalone `LS3Pipeline`, Continuous Anisotropic Gaussian/Heat-Field Shaders & `ls3_bench.exe` (100% New `ls3_*` Files):**
   - Implement `include/ls3_pipeline.h`, `src/ls3_pipeline.cpp`, `include/ls3_weights.h`, `src/ls3_weights.cpp`, `shaders/ls3_color.hlsli`, `shaders/ls3_upscale.hlsl`, `tests/test_ls3.cpp`, and `tools/bench/ls3_bench.cpp` with initial analytical/identity-initialized `.ls3w` weights; verify GPU ms targets on Iris Xe & GTX 1650 **before** touching any shared hook file.
3. **Phase 2 — Colab Swin-Transformer v2 Teacher Distillation (`tools/colab_ls3/`):**
   - Train Swin-U-Net v2 teacher on multi-frame game datasets with native-resolution UI/HUD composition, distill & algebraically collapse `DW-RepConv` student packs (`Eco` & `Ultra`), bake `include/ls3_default_weights.inl`, and pass Gate 1 perceptual/staircase/overshoot benchmarks.
4. **Phase 3 — Surgical Late-Binding Hookup (After LSFG 5 Shared Files Are Clean & Committed):**
   - Apply the minimal ~25-line wiring in `lossless_types.h`, `mod_hooks.h/.cpp`, `dllmain.cpp` (adding `LsModGetCapabilities()`), `src/ls2_lsfg4_mod.def` (listing `LsModGetCapabilities` next to `LsModGetApiVersion`: `__declspec(dllexport)` already exports it, but the `.def` is the single reviewed export list kept in sync with every `LsMod*` export, and `dumpbin /exports` / the ABI test must show it before `Entry.cs` gates on `CapLs3`), `ui_hook/` (`BitLs3 = 16`, `CapLs3 = 8`), and `ls2_lsfg4_mod.ini`, then run full `ctest` + live in-game A/B validation (`LS1` vs. `LS2 V4` vs. `LS3` + `LSFG 5`).

### Explicitly Left to the Builder
- Exact HLSL constant packing layout of `include/ls3_default_weights.inl` inside `cbuffer LS3WeightsCB : register(b2)` (`uint4` FP16-packed arrays vs. specialized macro-unrolled literals for the 8-channel `Eco` bottleneck, chosen by whichever `ls3_bench.exe` measures faster on Intel Iris Xe).
- Exact Wendland/Gaussian polynomial falloff coefficients and `SafeCbrt` epsilon, provided round-trip flat-color error stays `< 1.5e-3`, zero `NaN` occurs on black/HDR inputs, and `fxc` compiles with zero warnings under `D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS`.
- Exact hyperparameter weights in the offline Colab loss ($\lambda_{\text{FFT}}, \lambda_{\text{LPIPS}}, \lambda_{\text{Overshoot}}$) and exact Swin teacher depth, tuned empirically against `tools/eval_upscaler.py` ground truth.