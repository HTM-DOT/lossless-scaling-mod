# LS3: Architecture Specification for a Best-in-Class Global Upscaler Mod

> **Target Codebase**: Lossless Scaling 3.2.2.0 Mod (`fix/multi-device-hooks`, current baseline: **LS2 V4** + **LSFG 4 V4**)  
> **Status**: Design Specification Locked (Ready for Implementation Planning — No code implemented)  
> **Date**: 2026-12-09  
> **Language**: English (per repository documentation convention)  
> **Evidence Discipline**: Current numbers are strictly from measured repo baselines (`MOD_SPEC_LS2_LSFG4.md`, `HANDOFF_PROMPT.md`). Every projected metric or GPU cost for proposed stages is explicitly labeled **Target / Unverified** until measured via `ls2_lsfg4_tests.exe`, `ls2_lsfg4_bench.exe`, and real-game ground-truth captures.

---

## Locked Architectural Decisions (User-Confirmed)

| # | Decision Area | Locked Choice | Direct Architectural Consequence |
| :---: | :--- | :--- | :--- |
| **1** | **Hardware Priority** | **Maximum Quality Ceiling First** | Prioritize top-tier reconstruction quality (deep neural SR via DirectML + Temporal SR + full perceptual pipeline) for discrete GPUs (RTX / RDNA3+ / Arc / GTX 1650), while keeping a clean D3D11 `cs_5_0` fallback tier for Intel Iris Xe rather than capping architecture to Iris Xe's 1.9 ms budget. |
| **2** | **UI Exposure** | **Separate `LS3` Entry** | Expose **`LS3`** as its own selectable scaling option (`Off | LS3 | LS2 | LS1 | ...`) via `LS2LSFG4.UiHook.dll` + `[LS3]` INI section + `LS3Pipeline`. **LS2 V4** and vanilla **LS1** remain 100% untouched for live A/B comparison. |
| **3** | **Neural Weights Strategy** | **Open-Licensed Models First** | Build an offline converter (`tools/convert_weights.py`) to port/distill permissive open-licensed architectures (**MIT / BSD / Apache-2.0** — e.g., **SPAN**, **ArtCNN**, **RLFN**, **Anime4K-Restore**) into FP16/INT8 ONNX (DirectML) and FP16 `.ls2w` (D3D11). Custom PyTorch fine-tuning becomes an optional later refinement rather than a blocker. |

---

## 1. Project Concept & Strategic Diagnosis

### 1.1 How the Mod Works Today
The project is a non-invasive drop-in mod for **Lossless Scaling 3.2.2.0** (Steam, Windows, Direct3D 11 `cs_5_0`):
- **Proxy DLL (`src/dllmain.cpp`)**: Preserves the exact 11-export ABI of `Lossless.dll` (including 33-arg cdecl `ApplySettings`) and forwards to `Lossless_ori.dll`.
- **D3D11 Hook Layer (`src/mod_hooks.cpp`)**: Intercepts `D3D11CreateDevice`, COM device/context vtables (with per-device tracking and `RearmContextHooks`), and classifies shaders by DXBC SHA-256.
- **Managed UI Hook (`ui_hook/LS2LSFG4.UiHook.dll`)**: Injected cleanly via `.NET 9` `STARTUP_HOOKS` without patching `LosslessScaling.dll` IL/BAML; exposes **LS2** and **LSFG 4** as separate selectable entries while keeping vanilla **LS1** and **LSFG 3.1** byte-identical and `Settings.xml` `XmlSerializer`-safe.
- **Current LS2 V4 Pipeline (`src/ls2_pipeline.cpp`, `shaders/ls2_upscale.hlsl`)**:
  1. `CS_LS2_EdgeAA` (input resolution): single-pass H/V morphological AA on luma before the CNN.
  2. Detail residual (`2×` input): either LS1's original 3-pass CNN (`147..161`, optionally rewritten to `min16float` via `src/shader_rewriter.cpp`) or `CS_LS2_FusedDetail` (hull-clamped Catmull-Rom minus bilinear).
  3. `CS_LS2_ReconstructFlat` + `CS_LS2_ReconstructEdge[Xe]` (replaces Shader `146`): classifies flat vs edge pixels, compacts edge pixels into an indirect dispatch list, applies a structure-tensor directional 4×4 windowed-sinc kernel gated by monotonicity, adds the luma residual, applies deringing/CAS, and recomposes RGB via Shader `146`'s inverse BT.601 coefficients.

### 1.2 Why Every Current Global Upscaler Hits a Ceiling (And Exact Blind Spots in LS2 V4)
In-engine upscalers (DLSS 3.5/4, FSR 3.1/4, XeSS 2, TSR) beat global post-process upscalers (LS1, FSR 1.0, NIS, Magpie/Anime4K/ArtCNN, LS2 V4) for five physical reasons. Inspecting `shaders/ls2_upscale.hlsl` and `MOD_SPEC_LS2_LSFG4.md` reveals the exact bottlenecks **LS3** will break:

| Dimension | Market Global Upscalers (LS1 / FSR1 / NIS / Magpie) | Current LS2 V4 (Verified in Code) | Root Bottleneck Limiting Market Leadership |
| :--- | :--- | :--- | :--- |
| **Temporal Information** | 0% (pure single-frame spatial) | 0% (pure single-frame spatial) | **#1 gap vs DLSS/TSR**: thin geometry, fences, foliage, and sub-pixel edges shimmer/crawl in motion; no multi-frame sub-pixel recovery. |
| **Chroma & Isoluminant Edges** | LS1/FSR1/NIS largely luma-driven; ArtCNN varies | `CS_LS2_EdgeAA` (`s_aaLuma`), `ReconstructFlat` (`hi - lo > 0.025f`), `ComputeEdgeMetric` (`lum[4][4]`), and LS1 CNN are **100% luma-only** | Colored edges with similar luminance (e.g., red lights on blue, green foliage on brown) bypass AA, bypass edge compaction, and fall back to **bilinear**. |
| **Color Space & Depth Math** | Mostly sRGB/gamma filtering + additive BT.601 luma | Filters in gamma-encoded sRGB; recomposes via additive BT.601 `R = Yo + Cr`, `B = Yo + Cb` (`ls2_upscale.hlsl:297-318`) | Filtering in gamma darkens thin highlights; adding `delta` to `Y` without scaling `Cr/Cb` desaturates highlights and shifts hues in darks; misses perceptual depth. |
| **Neural Network Capacity** | LS1: 3-layer luma CNN (8-bit UNORM intermediates); Magpie: D3D11 spatial CNNs without Tensor/XMX matrix ops | Relies on LS1's 2022 CNN (`3×3 → 2×2 → 2×2` = 5×5 RF, 4 channels quantized to `R8G8B8A8_UNORM`, `R8_SNORM` luma-only output, 2 px dead border) | Severe quantization collapse, tiny receptive field, zero chroma detail, no deblurring of TAA-soft games, fixed 2× output then bilinearly resampled to 1.5×. |
| **Pre-AA Geometry** | None (LS1/FSR1/NIS) or basic FXAA | H/V-only morphological search (`ls2_upscale.hlsl:108-178`) | Misses 45° diagonals and corner crossings; limited text/HUD differentiation (`isRidge1px` heuristic only). |
| **HUD / Text / Content Routing** | Uniform processing across entire frame | Uniform processing (no HUD mask, no TAA-blur vs aliased adaptation) | Risks blurring crisp bitmap UI/fonts or over-processing TAA-soft games vs raw aliased games. |
| **Arbitrary Scale Quality (e.g., 1.5×)** | LS1 builds 2× residual then bilinear-samples it | Same: `EffectTex` (2×) is bilinearly sampled into `1.5×` output (`ls2_upscale.hlsl:610`) | Double-resampling softens fine detail and introduces moiré on non-integer scales (1.25×, 1.33×, 1.5×, 1.7×). |

### 1.3 This Mod's Unfair Architectural Advantages
Unlike standalone spatial shaders (Magpie/ReShade) or vendor-locked tools (NIS/RSR/RTX VSR), **LS3** inside Lossless Scaling 3.2.2.0 gains three structural advantages:
1. **Stateful Multi-Frame GPU Pipeline**: Intercepts every captured frame inside `Lossless.dll`'s D3D11 device context, enabling persistent temporal history buffers, optical flow, and optional D3D11↔D3D12 DirectML neural execution with zero game injection (100% anti-cheat safe).
2. **Co-Residence with LSFG 4**: When frame generation runs alongside upscaling, `LSFG4Pipeline` already sees LSFG 3.1's multi-scale optical flow (`t2`/`t3`) and 6-level CNN UI/HUD mask (`Shaders 275..279`). *(Exact runtime dispatch order between LSFG and LS1 must be verified in Phase 0 before wiring cross-pipeline texture sharing.)*
3. **Clean Live A/B UX & Cross-Vendor Hardware Reach**: `LS2LSFG4.UiHook.dll` exposes `LS3` alongside untouched `LS2` and `LS1`, scaling across **NVIDIA RTX/GTX, AMD RDNA, Intel Arc, and Intel Iris Xe** via DirectML (Windows-native) + pure D3D11 `cs_5_0` fallback.

---

## 2. Goals, Non-Goals, Anti-Goals & Hard Constraints

### Goals
- **Undisputed Market-Leading Quality Ceiling**: Outperform LS1, FSR 1.0, NIS, LS2 V4, and standalone spatial shaders (ArtCNN / FSRCNNX / Anime4K) on real-game ground-truth benchmarks across **edge fidelity (staircase & width), color accuracy (CIEDE2000 ΔE), perceptual texture realism (LPIPS/SSIM), and temporal stability (shimmer/flicker)** — while competing with RTX VSR on detail quality across *games, HDR, and all GPU vendors*.
- **Deliver User Visual Priorities**: Noticeably better **anti-aliasing**, **color fidelity**, and **perceptual depth** — strictly through faithful signal reconstruction, deep open-weight neural SR, temporal sub-pixel accumulation, and multi-scale micro-contrast, **never fake sharpening**.
- **Zero-Regression Live Comparison**: Keep `LS2` (V4) and vanilla `LS1` 100% untouched alongside `LS3`.
- **Ceiling-First, Universal Fallback**: Push maximum neural + temporal quality first via DirectML (`ultra_ai`) and deep D3D11 FP16 (`pro`), with graceful automatic fallback to lightweight D3D11 `cs_5_0` (`balanced` / `fast`) on constrained iGPUs (Intel Iris Xe).

### Non-Goals
- Injecting into target game processes or hooking game swapchains/G-buffers (must remain 100% global and anti-cheat safe).
- Altering vanilla LS1, LSFG 3.1, or LS2 V4 behavior.
- Patching `LosslessScaling.dll` binaries or working around the Intel driver crash (`igd10um64xe.DLL`).
- Training large neural networks from scratch before validating open-licensed models (custom fine-tuning is optional post-v1 only).

### Anti-Goals (Immediate Failure Criteria)
- **Fake Sharpening / Halos**: Boosting 1 px Nyquist contrast past ground-truth bounds (ringing/overshoot around edges or text).
- **Temporal Ghosting or Trails**: Any persistent trailing behind fast cars, particles, camera whips, or changing HUD numbers.
- **Texture Flattening or GAN Plasticity**: Repeating LS2 V3's texture flattening (`0.794` vs V4's `0.977`) or introducing hallucinated GAN/oil-painting noise.
- **Color Shifts / Washed Highlights**: Any ΔE regression on saturated colors or flat-color drift (`> 2e-3`).
- **ABI / Stability Regression**: Breaking the 11-export ABI, multi-device vtable re-arming, `Settings.xml` compatibility, or silent HLSL fallback masking compile errors.

### Hard Technical Constraints (Inherited from Repo Rules)
1. **11-Export Proxy ABI & 33-arg `ApplySettings`** immutable (`include/lossless_types.h`, `src/dllmain.cpp`).
2. **D3D11 `cs_5_0` Core + Optional D3D12/DirectML Interop**: `Lossless_ori.dll` is D3D11-only. DirectML acceleration runs via DXGI Shared NT Handles / D3D11↔D3D12 fences in a modular backend (`ls3_dml_backend.dll`) with zero-crash fallback to D3D11 `cs_5_0`.
3. **`D3DCOMPILE_WARNINGS_ARE_ERRORS`**: All HLSL compiles cleanly under `fxc` `cs_5_0` (avoiding non-unrolled `int`-indexed array writes; unbinding UAVs before binding SRVs).
4. **License Hygiene**: Every bundled or auto-converted open model weight pack MUST use a permissive license (**MIT / BSD / Apache-2.0**) with upstream attribution recorded in `THIRD_PARTY_NOTICES.md`. Exclude GPL/LGPL-only weight derivatives.
5. **Test & Evidence Gate**: `build\ls2_lsfg4_tests.exe` must pass with zero `[SKIP]`; every claimed gain must be backed by offline real-game ground-truth scores and `ls2_lsfg4_bench.exe` timings.

---

## 3. Architectural Approaches Evaluated & Selected Architecture

Three concrete architectures were evaluated:

| Criterion | Approach A: Pure D3D11 Spatial+Perceptual | Approach B: Pure D3D11 Temporal + FP16 CNN | Approach C (Selected): Full-Ceiling `LS3` (Perceptual + Open-Weight DirectML & D3D11 Neural SR + Temporal `T-LS3`) |
| :--- | :---: | :---: | :---: |
| **Static Image Quality Ceiling** | High (beats LS1/FSR1/NIS/V4) | Very High (sub-pixel accumulation) | **Market-Leading (Full SPAN / ArtCNN / RLFN Matrix Ops)** |
| **In-Motion Stability / Shimmer** | Moderate (spatial ceiling) | Breakthrough (Temporal AA + SR) | **Breakthrough (Deep Neural + Temporal AA/SR + HUD Mask)** |
| **dGPU Ceiling (RTX / RDNA3+ / Arc / GTX)** | Moderate | High | **Maximum Possible Global Ceiling** |
| **Intel Iris Xe Compatibility** | Excellent | Good | **Full Fallback via D3D11 `balanced`/`fast` tiers** |
| **Ghosting / Artifact Risk** | Very Low | Medium (variance clip + HUD guard) | Medium (variance clip + HUD guard + toggleable Temporal) |
| **Implementation Scope** | Low–Medium | Medium–High | High (cleanly phased so each phase ships measurable wins) |

### Why Approach C Was Selected (Aligned With Locked Decisions)
- **Approach A** leaves the temporal shimmer ceiling unbroken and limits neural capacity to tiny `cs_5_0` shader loops.
- **Approach B** solves temporal shimmer universally in D3D11, but without hardware matrix execution (DirectML FP16/INT8 Tensor/WMMA/XMX), its neural SR model size remains bounded by scalar/SIMT ALU throughput.
- **Approach C (Selected)** combines **all three advantages under a separate `LS3` option**:
  1. **Perceptual Linear/Oklab + Chroma Geometry + SMAA-Diag Pre-AA + Scale-Exact EWA + Multi-Scale Depth** (core D3D11 front-end/back-end shared by every tier).
  2. **Open-Weight Dual-Backend Neural SR Engine**: runs flagship open-licensed networks (**SPAN / ArtCNN / RLFN / Anime4K-Restore**) at full capacity via **Windows-native DirectML (`ls3_dml_backend.dll`, D3D11↔D3D12 zero-copy interop)** on capable dGPUs, AND runs distilled/compact FP16 ports in pure **D3D11 `cs_5_0` (`LS3-Pro-RGB` / `LS3-Compact-RGB`)** on GTX 1650 / Intel Iris Xe / fallback devices.
  3. **Zero-Engine-Hook Temporal Super-Resolution (`T-LS3`) + HUD Isolation Mask**: eliminates motion shimmer and recovers genuine multi-frame sub-pixel detail across every GPU.

---

## 4. Detailed Technical Specification of the Six Core Innovations

### LS3 Frame Dataflow

```mermaid
flowchart LR
    In["Captured Input Frame (InW x InH)"] --> Lin["1. Linear/Oklab Decode & Input Classifier"]
    Lin --> PreAA["2. Chroma-Aware SMAA-Diag Pre-AA (Conditional on Blur)"]
    PreAA --> SRGate{"3. Neural Backend Select"}
    SRGate -->|"dGPU Ultra AI"| DML["3A. DirectML Backend (D3D11-D3D12 Shared NT + Fence: SPAN / ArtCNN / RLFN FP16-INT8)"]
    SRGate -->|"D3D11 Pro / Fallback"| D3D11SR["3B. Pure D3D11 cs_5_0 FP16 RGB CNN (.ls2w Weight Packs)"]
    DML --> EWA["4. Scale-Exact Anisotropic EWA Reconstruct (Di Zenzo RGB Tensor + Non-Integer Exact)"]
    D3D11SR --> EWA
    In --> Flow["5A. Motion & HUD Mask (LSFG4 Flow Synergy OR 3-Lvl Pyramid Flow)"]
    Flow --> Temp["5B. T-LS3 Temporal Accumulator (Catmull-Rom Warp + YCoCg Variance Clip + Disocclusion)"]
    EWA --> Temp
    Temp --> Depth["6. Oklab Multi-Scale Perceptual Depth + HUD Composite + Blue-Noise Dither"]
    Depth --> Out["Swapchain Output (OutW x OutH)"]
```

---

### 4.1 Innovation 1: Perceptual Color & Linear-Light Pipeline (Color Fidelity + Depth)

**Root Cause Fixed**:
- `ls2_upscale.hlsl:177,480` blends and filters directly in gamma-encoded sRGB, darkening thin bright edges and shifting mid-tone chroma.
- `ls2_upscale.hlsl:297-318` recomposes RGB via additive BT.601 `R = Yo + Cr`, `B = Yo + Cb`, which washes out highlights (`delta > 0`) and shifts hue/clips in shadows (`delta < 0`).

**Specification**:
1. **Linear-Light Filtering & Specular Compression**:
   - SDR (`InputConsts2.z == 0`): Exact piecewise sRGB ↔ Linear transfer during Pre-AA, EWA resampling, and temporal blending.
   - HDR (`InputConsts2.z != 0`): Karis reversible tone-compression (`c / (1 + luma)`) in linear BT.2020 before spatial/temporal filtering, exact inverse after — prevents ultra-bright specular peaks (`> 1.0`) from causing halo ringing.
2. **Modern Color Matrices**:
   - Use **BT.709** (`0.2126, 0.7152, 0.0722`) for SDR and **BT.2020** (`0.2627, 0.6780, 0.0593`) for HDR in all `LS3` passes. (LS2's BT.601 Shader `146` compatibility path stays untouched inside `LS2Pipeline`.)
3. **Hue- & Saturation-Preserving Recombination (Oklab / Chroma-Ratio YCoCg-R)**:
   - Operate perceptual depth and detail recombination in **Oklab `(L, a, b)`** (or fast ratio-scaled `YCoCg-R`: `C' = C * clamp(Yo / max(Y, 1e-4), 0.80, 1.25)`), followed by constant-hue soft gamut projection whenever RGB exits `[0, 1]`.
4. **Spatiotemporal Blue-Noise Dithering**:
   - 64×64 tileable blue-noise LUT indexed by `(xy + frame_index * golden_offset) & 63` to eliminate static grain and 8-bit SDR banding in gradients.

---

### 4.2 Innovation 2: Chroma-Aware Edge Geometry & SMAA-Class Pre-AA

**Root Cause Fixed**:
- `CS_LS2_EdgeAA`, `CS_LS2_ReconstructFlat`, and `ComputeEdgeMetric` only inspect scalar luma, leaving isoluminant colored edges jagged and missing 45° diagonal staircases.

**Specification**:
1. **Di Zenzo Multi-Channel Structure Tensor**:
   - Compute local structure tensor from perceptual `YCoCg`:
     $$J_{xx} = g_{Y,x}^2 + w_c(g_{Co,x}^2 + g_{Cg,x}^2), \quad J_{yy} = g_{Y,y}^2 + w_c(g_{Co,y}^2 + g_{Cg,y}^2), \quad J_{xy} = g_{Y,x}g_{Y,y} + w_c(g_{Co,x}g_{Co,y} + g_{Cg,x}g_{Cg,y})$$
     with chroma weight $w_c \approx 0.5$ (tuned against CIEDE2000 ground truth).
   - Keep V4's **coherence × monotonicity (`stepness`)** gate (which achieved `0.977` texture correlation), extending monotonicity across the dominant gradient channel so colored step edges stretch cleanly while colored textures remain isotropic and unclamped.
2. **Chroma-Aware Edge Compaction (`CS_LS3_ReconstructFlat`)**:
   - Route an output pixel to the indirect edge kernel when **either** `hi_Y - lo_Y > 0.025` **or** `max(hi_Co - lo_Co, hi_Cg - lo_Cg) > 0.035`.
3. **SMAA-Class Pre-AA (`CS_LS3_EdgeAA`)**:
   - **Perceptual Max-Channel Edge Detection**: `max(|dR|, |dG|, |dB|)` weighted by perceptual sensitivity (catches isoluminant color jaggies).
   - **45° Diagonal Search**: Compact 4-step diagonal pattern detector (`+1,+1` / `-1,-1`, `+1,-1` / `-1,+1`) alongside H/V spans.
   - **Corner & 1 px Stroke Preservation**: Crossing-edge endpoint detection protects sharp L/Z corners, wireframes, and bitmap text from rounding off.
   - **Blur-Aware Gating**: Automatically reduces/bypasses Pre-AA on TAA-soft inputs to avoid double-blurring.

---

### 4.3 Innovation 3: Open-Weight Dual-Backend Neural SR Engine (Maximum Ceiling)

**Root Cause Fixed**:
- LS1's 2022 CNN is luma-only, 3 layers (5×5 RF), quantized to 8-bit `R8G8B8A8_UNORM` / `R8_SNORM`, has a 2 px dead border, and bilinearly resamples its fixed 2× output onto non-integer scales like 1.5×.

**Specification**:
1. **Permissive Open-Licensed Model Portfolio (Decision 3 — Verify Exact Upstream License Before Bundling)**:
   All models are converted offline via `tools/convert_weights.py` (no Python shipped to users) into two standardized artifacts: optimized **FP16/INT8 `.onnx`** (for DirectML `ultra_ai`) and compact **FP16 `.ls2w`** packed binary weights (for pure D3D11 `cs_5_0`).

| Model Role | Upstream Candidate Family (Permissive License Target) | Primary Backend | Target Content & Strength |
| :--- | :--- | :--- | :--- |
| **`Ultra-3D` (Flagship Ceiling)** | **SPAN** (NTIRE 2024 Efficient SR, Apache-2.0) or **ArtCNN-R8F64 / R16F96** (MIT) | DirectML (`ls3_dml_backend.dll`, FP16/INT8 Tensor/WMMA/XMX) | Maximum photographic/3D PBR detail, crisp curves, natural micro-texture, zero GAN hallucination. |
| **`Ultra-Restore` (TAA-Soft / Compressed)** | **SPAN-Degraded / Real-PLKSR-Tiny / NAFNet-Tiny** (MIT/Apache-2.0) | DirectML (`ls3_dml_backend.dll`) | Blind deblurring + super-resolution for modern TAA/FSR1-smeared 3D games and compressed video. |
| **`Ultra-Anime` (2D / Cel-Shaded)** | **ArtCNN-C4F32 / Anime4K v4 Restore+Upscale** (MIT) | DirectML or D3D11 FP16 | Razor-clean dark line art, flat cel shading, zero ringing or color bleed. |
| **`Pro-D3D11` (dGPU Universal)** | **ArtCNN-C4F16-RGB / RLFN-16** (MIT/Apache-2.0) | Pure D3D11 `cs_5_0` `min16float` (`.ls2w`) | Full RGB FP16 neural SR on GTX 1650 / non-DML systems (zero 8-bit hidden quantization, zero 2 px dead border). |
| **`Compact-D3D11` (Iris Xe Fallback)** | **ArtCNN-C4F8-RGB / RLFN-Nano** (MIT/Apache-2.0) | Pure D3D11 `cs_5_0` TGSM-fused `min16float` (`.ls2w`) | Lightweight RGB residual fallback staying usable on Intel Iris Xe without dropping back to LS1's 8-bit luma CNN. |

   *License Hygiene Note*: Exclude GPL/LGPL-encumbered shader/weight packs (e.g., certain FSRCNNX forks); ship only MIT, BSD, or Apache-2.0 weights with `THIRD_PARTY_NOTICES.md`.

2. **DirectML Zero-Copy Interop Backend (`ls3_dml_backend.dll`)**:
   - Dynamically loaded only when `LS3` selects `ultra_ai` (default on supported RTX / RDNA3+ / Arc adapters) and Windows `DirectML.dll` is present.
   - **Zero-Copy Texture Sharing**: Allocates shared NT textures (`D3D11_RESOURCE_MISC_SHARED_NTHANDLE`) and a shared timeline fence (`ID3D11Device5::CreateFence` ↔ `ID3D12Device::OpenSharedHandle`).
   - **Execution Flow**: D3D11 signals input fence → D3D12 executes pre-compiled DirectML operator graph (FP16 `FLOAT16` or DP4a/WMMA `INT8` quantized convs + symmetric attention + 2× pixel-shuffle into `RGBA16F` output) → D3D12 signals output fence → D3D11 resumes Stage 4 (Scale-Exact EWA + Temporal + Depth).
   - **Safety Guard**: Multi-device aware (bound to adapter LUID); any init error, device-lost, or sustained frame-time overshoot automatically falls back to `Pro-D3D11` with a single warning in `mod.log`.

3. **Scale-Exact Arbitrary-Ratio Reconstruction (Fixing 1.5× / 1.33× / 1.7× Double-Resampling)**:
   - Neural SR produces a full-RGB **2× super-resolved linear surface** (`Neural2xTex`, `R16G16B16A16_FLOAT`).
   - Rather than bilinearly downsampling `2.0× → 1.5×` (which blurs and aliases), Stage 4 resamples `Neural2xTex` onto exact `OutW × OutH` using a **scale-adaptive Kaiser/Lanczos-2 Elliptical Weighted Average (EWA)** kernel guided by the Di Zenzo RGB structure tensor, automatically scaling filter footprint by `max(1.0, 2.0 / scale)` for crisp, moiré-free arbitrary ratios.

---

### 4.4 Innovation 4: Zero-Engine-Hook Temporal Super-Resolution (`T-LS3`)

**Why This Breaks the Market Ceiling**:
Every global upscaler today (LS1, FSR 1.0, NIS, Magpie, RTX VSR spatial modes) processes each frame independently, causing severe sub-pixel edge crawl and shimmering in motion. Because real 3D camera panning, driving, and walking continuously sample sub-pixel offsets across consecutive frames, coupling **dense sub-pixel optical flow** with **strictly rectified high-res history accumulation** recovers genuine sub-pixel resolution and crushes temporal shimmer without engine hooks.

**Specification**:
1. **Motion Vector Source (Dual Path)**:
   - **Path 1 — LSFG 4 Co-Active Synergy *(Verify Execution Order in Phase 0)***:
     - Check in `Effect::RenderTick` (`0x180014c90`) whether LSFG runs before or after LS1 and how real frames vs interpolated frames (`t ∈ (0,1)`) are flagged.
     - If LSFG's bidirectional flow (`t2`/`t3`) and 6-level UI mask (`275..279`) exist at LS3 dispatch time, consume them read-only from `LSFG4Pipeline` (zero redundant flow compute!).
     - *Hard Rule*: Update persistent `HistoryTex` **only on real captured frames**, never on LSFG-synthesized frames (prevents feedback compounding of interpolation errors).
   - **Path 2 — Standalone Multi-Scale Pyramid Optical Flow (`CS_LS3_FlowPyramid`)**:
     - Maintains `PrevInputTex` (1-frame input ring).
     - Builds 4-level `Y + ChromaEdge` pyramid (`1/1`, `1/2`, `1/4`, `1/8` input res — dGPU tier can run higher-accuracy half-res final refinement!) via single-pass SPD.
     - Coarse-to-fine **Inverse Compositional Lucas-Kanade + Forward-Backward Consistency Check** outputs `FlowTex` (`R16G16_FLOAT` sub-pixel MV) + `OcclusionTex` (`R8_UNORM` forward-backward divergence confidence).
2. **High-Res History Accumulation (`CS_LS3_TemporalAccum`)**:
   - **Ping-Pong History Buffers**: `HistoryTex[2]` (`OutW × OutH`, `R16G16B16A16_FLOAT` for max precision on dGPU/HDR; optional `R11G11B10_FLOAT` 32 bpp compact mode for Iris Xe bandwidth savings) + `HistoryMetaTex` (`R8G8_UNORM`: `.x` = sample confidence/age, `.y` = HUD static counter).
   - **Sharp History Sampling**: 5-tap **Catmull-Rom bicubic** warp of `HistoryTex[prev]` at `uv + mv` (prevents bilinear blur accumulation).
   - **Zero-Ghosting Rectification Stack**:
     1. **YCoCg 3×3 Variance Clipping (Salvi/Karis)**: Clip warped history toward current spatial-SR mean $\mu$ onto $[\mu - \gamma\sigma, \mu + \gamma\sigma]$, tightening $\gamma \in [0.75, 1.25]$ with local motion speed and reactivity.
     2. **Photometric + Divergence Reactivity**: Measure warped `PrevInput` vs `CurrInput` RGB difference plus flow divergence (`|\nabla \cdot \mathbf{v}|`). Drop history weight $\alpha \to 0$ immediately on disocclusions, animated water, headlights, and particles.
     3. **Scene-Cut Guard**: Reuse `CS_LSFG4_SceneCut`'s proven 16-block + global-luma detector (verified zero false triggers on 8 px pans) to flush history (`HistoryMeta = 0`) instantaneously on camera cuts or menu switches.
   - **Adaptive Blend Factor**:
     - Coherent sub-pixel moving edges with low reactivity: $\alpha \approx 0.75\text{–}0.88$ (~5–8 frames effective sub-pixel supersampling, eliminating edge crawl/shimmer).
     - Static areas with zero sub-pixel shift: conservative lock to spatial neural SR (prevents slow temporal drift).
     - Disocclusions / HUD / scene cuts: $\alpha = 0$ (instant fallback to Stage 3/4 spatial neural SR).

---

### 4.5 Innovation 5: Content-Adaptive Routing, HUD/Text Protection & Perceptual Depth

1. **Smart HUD / Text / Static-Overlay Isolation (`HudMask ∈ [0, 1]`)**:
   - Combines three signals:
     - **Temporal Static Persistence**: Zero pixel delta across ≥ 3 consecutive frames while global camera flow is non-zero (`HistoryMeta.y` EMA counter).
     - **1 px Stroke / High-Contrast Box Detector**: Sharp bimodal stroke geometry matching bitmap UI fonts, crosshairs, and borders.
     - **LSFG UI Mask**: Blended in when LSFG 4 is co-active.
   - **Routing**: Pixels with high `HudMask` bypass temporal accumulation (zero ghosting on ticking digits or scrolling worlds behind translucent HUDs) and receive crisp **hull-clamped Lanczos-2 vector scaling** without AA smear or neural hallucination.
2. **Content / Degradation Profiles (`[LS3] ContentProfile`)**:
   - `auto` (estimates per-frame aliasing vs TAA-blur via high-frequency kurtosis + 1 px step ratio), `3d_sharp` (Roblox/emulators: SMAA-Diag + `Ultra-3D` + `T-LS3`), `3d_taa` (modern AAA: skip Pre-AA → `Ultra-Restore` + `T-LS3` + Depth), `2d_anime` (`Ultra-Anime` + deband, conservative temporal), `video` (deblock + deband + `Ultra-Restore`).
3. **True Perceptual Depth Engine (`CS_LS3_PerceptualDepth`, Zero Fake Sharpening)**:
   - Extracts a **2-scale edge-preserving local mean** (separable bilateral-weighted low-pass in Oklab `L` at 2–6 px radius — zero halo across strong edges).
   - Enhances ONLY **mid-frequency relief** (`L_mid = L_s1 - L_s2`: surface roughness, ambient occlusion crevices, lighting roll-off) while leaving 1 px Nyquist edges untouched.
   - Applies perceptual shadow/highlight roll-off (`L < 0.08` and `L > 0.90` attenuated) with strict bounded delta (`|ΔL| ≤ 0.04`) + subtle mid-chroma saturation recovery (`ChromaClarity`, strictly neutral on grays and saturated primaries).

---

## 5. Integration Into the Existing Mod Architecture (`LS3` Separate Option)

### 5.1 Separate `LS3` UI & Native Wiring (Preserving LS2 V4 & Vanilla LS1)
To honor **Decision 2** without touching `LosslessScaling.dll` IL/BAML or breaking `Settings.xml`:
- **UI Hook (`ui_hook/LS2LSFG4.UiHook.dll`)**:
  - Overlay `ScalingType` ComboBox displays: **`[Off, LS3, LS2, LS1, ...]`** (or `[Off, LS2, LS3, LS1, ...]` — recommend `LS3` first for visibility).
  - Selecting either `LS2` or `LS3` sets the hidden original ComboBox to `ScalingTypeEnum.LS1` (keeping `XmlSerializer` byte-identical and preserving LS1's Performance toggle + Sharpness slider).
  - Extend `%LOCALAPPDATA%\LS2LSFG4\profiles.txt` from a single LS2 flag to an explicit upscaler variant tag (`ls_upscaler=0|1|2` for `LS1|LS2|LS3`) while remaining backward-compatible with existing LS2 profiles.
- **Proxy / Resolver ABI (`src/dllmain.cpp`, `src/mod_hooks.cpp`)**:
  - Extend the active variant mask returned by `LsModRegisterVariantResolver` / `LsModGetActiveVariants` to distinguish `kVariantLs2` vs `kVariantLs3` (exact bit layout & `LsModGetApiVersion` bump to `3` with `v2` fallback to be confirmed against `ui_hook/` during Phase 0).
  - `ModHooks::Hooked_Dispatch` routes LS1 shader dispatches (`141..161`) to:
    - `LS3Pipeline` when `Ls3Active()`,
    - `LS2Pipeline` when `Ls2Active()` (completely untouched V4!),
    - vanilla `Lossless_ori.dll` when neither is active.
  - Note: When `Ls3Active()` is true, `Hooked_CreateComputeShader` does **not** need LS1 Balanced shader rewriting (`shader_rewriter.cpp`) because `LS3Pipeline` replaces the entire LS1 CNN + Shader 146 sequence (`141..161`) with its own neural + EWA + temporal pipeline!

### 5.2 Quality Tiers & Hardware Targets

> **Evidence Notice**: Only the `LS1` and `LS2 V4` rows are measured baselines (`MOD_SPEC_LS2_LSFG4.md` V3.2/V4.5 @ `1280×720 → 1920×1080`). All `LS3` rows are **Target Budgets (Unverified)** until measured via `ls2_lsfg4_bench.exe`.

| Tier (`[LS3] Tier`) | Neural Backend & Model | Temporal (`T-LS3`) | RTX / RDNA3+ / Arc Target (`720p→1080p`) | GTX 1650 Target (`720p→1080p`) | Iris Xe Target (`720p→1080p`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Baseline: LS1 Balanced* | Original 147–149 + 146 | Off | `< 0.3 ms` *(est.)* | `0.97 ms` *(measured)* | `1.15 ms` *(measured)* |
| *Baseline: LS2 V4 Balanced* | EdgeAA + LS1 CNN + Reconstruct | Off | `< 0.4 ms` *(est.)* | `1.10–1.14 ms` *(measured)* | `1.94 ms` *(measured)* |
| **`ultra_ai` (Ceiling Default on Tensor/WMMA/XMX)** | DirectML FP16/INT8 (`SPAN` / `ArtCNN-R8F64` / `Ultra-Restore`) | On (`RGBA16F`) | **≤ 2.2 ms** *(target)* | Auto-fallback → `pro` | Auto-fallback → `balanced` |
| **`pro` (Ceiling Default on GTX / Non-DML dGPU)** | D3D11 FP16 (`ArtCNN-C4F16-RGB` / `RLFN-16` `.ls2w`) | On (`RGBA16F`) | **≤ 1.1 ms** *(target)* | **≤ 2.4 ms** *(target)* | Heavy (opt-in only) |
| **`balanced` (Iris Xe / iGPU Fallback)** | D3D11 TGSM-Fused FP16 (`ArtCNN-C4F8-RGB` / `RLFN-Nano`) | Opt-in (`R11G11B10F`) | **≤ 0.5 ms** *(target)* | **≤ 1.3 ms** *(target)* | **≤ 2.0–2.5 ms** *(target)* |
| **`auto` (Recommended Default)** | Picks `ultra_ai` → `pro` → `balanced` automatically by adapter capability + frame budget | On (spatial fallback if over budget) | Optimal | Optimal | Optimal |

### 5.3 Exact Repository Touchpoints

| Component | Exact Files | Planned Changes | Invariant Preserved |
| :--- | :--- | :--- | :--- |
| **New LS3 Pipeline** | `include/ls3_pipeline.h`, `src/ls3_pipeline.cpp` | Independent class owning `PrevInputTex`, ping-pong `HistoryTex[2]`, `HistoryMetaTex`, flow pyramid, `.ls2w` weight SRVs, optional `ls3_dml_backend.dll` bridge, and CS state save/restore. | `LS2Pipeline` (`src/ls2_pipeline.cpp`, `shaders/ls2_upscale.hlsl`) stays **100% untouched**. |
| **New DirectML Backend** | `dml_backend/ls3_dml_backend.cpp`, `dml_backend/dml_graph.cpp` | Optional standalone DLL (`ls3_dml_backend.dll`): D3D12 device on matching adapter LUID, DirectML graph compiler for `.onnx` models, DXGI shared NT texture + fence sync. | Zero hard dependency in `Lossless.dll`; builds cleanly with/without DML SDK. |
| **LS3 Shaders** | `shaders/ls3_upscale.hlsl`, `shaders/ls3_color.hlsli`, `shaders/ls3_aa.hlsli`, `shaders/ls3_neural.hlsli`, `shaders/ls3_temporal.hlsli`, `shaders/ls3_depth.hlsli` | Modular `cs_5_0` HLSL shaders; update `CompileCachedHlslBlob` in `src/mod_hooks.cpp` to hash all `#include`d `.hlsli` files so `.cso` cache never goes stale. | `D3DCOMPILE_WARNINGS_ARE_ERRORS` enforced. |
| **Open Weight Packs & Converter** | `tools/convert_weights.py`, `shaders/weights/*.onnx`, `shaders/weights/*.ls2w`, `shaders/weights/blue_noise_64.bin`, `THIRD_PARTY_NOTICES.md` | Offline converter from upstream MIT/BSD/Apache-2.0 PyTorch/ONNX models to FP16/INT8 `.onnx` and `.ls2w` binary tensors, with automated numeric verification against PyTorch reference (`max diff < 1e-3`). | Zero runtime Python; verified permissive licenses only. |
| **Config & Hooks** | `include/lossless_types.h`, `src/mod_hooks.cpp`, `src/dllmain.cpp`, `ls2_lsfg4_mod.ini` | Add `LS3ParamsCB`, `[LS3]` INI keys (`Mode`, `Tier`, `ContentProfile`, `TemporalStrength`, `DepthContrast`, `ChromaClarity`, `HudProtection`, `DmlBudgetMs`), and `Ls3Active()` routing. | 11-export ABI & 33-arg `ApplySettings` untouched. |
| **UI Hook** | `ui_hook/` (`LS2LSFG4.UiHook.dll`) + `tests/ui_harness/` | Add `"LS3"` to overlay `ScalingType` list (`[Off, LS3, LS2, LS1, ...]`), persist `LS3` in `profiles.txt`, add UI harness test verifying LS3/LS2/LS1 switching & XML safety. | `LosslessScaling.dll` untouched; `Settings.xml` stays valid `LS1`. |
| **LSFG Synergy** | `include/lsfg4_pipeline.h`, `src/lsfg4_pipeline.cpp` | After Phase 0 order verification, optionally publish read-only `SharedFlowView` (flow SRVs, UI mask SRV, real-frame flag, scene-cut buffer) for `LS3Pipeline`. | LSFG 3.1 / LSFG 4 untouched when LS3 is off. |
| **Eval & Telemetry** | `tools/eval_upscaler.py`, `src/telemetry.cpp`, `tests/test_mod_core.cpp` | Real-game multi-frame ground-truth benchmark + per-stage LS3 GPU ms & temporal rejection % in `telemetry.csv` + WARP unit tests for LS3. | Existing `ls2_lsfg4_tests.exe` assertions stay green. |

---

## 6. Objective Verification & Ground-Truth Benchmark Plan

Every phase must pass strict offline ground-truth verification before shipping — never relying on subjective impressions or consistency-only metrics.

### 6.1 Real-Game Multi-Frame Ground-Truth Suite (`tools/eval_upscaler.py`)
1. Capture **16–32 consecutive native frames** (`1920×1080` and `2560×1440`) across 5 canonical test categories:
   - **Cat 1 — Aliased 3D Motion**: Roblox driving, thin poles, diagonal car body edges, fast road pan.
   - **Cat 2 — Modern TAA-Soft 3D**: Foliage, distant fences, subtle PBR roughness and shadows.
   - **Cat 3 — Isoluminant Color & Saturated Edges**: Red-on-blue signs, colored foliage, neon/HUD badges.
   - **Cat 4 — Crisp HUD & Small Text Over Scrolling World**: Speedometer, minimap, 9–12 px text over moving road.
   - **Cat 5 — Stylized / Cel-Shaded / Anime**: Sharp outlines, flat shaded panels, sky gradients.
2. Downsample cleanly to `1.5×` (`1280×720 → 1920×1080`) and `2.0×` (`960×540 → 1920×1080`) using both point/box (aliased) and soft bicubic/TAA degradations.
3. Score head-to-head against: **`Bilinear` · `LS1 Balanced (real DXBC)` · `FSR 1.0 (EASU+RCAS)` · `NIS` · `Standalone ArtCNN` · `LS2 V4` · `LS3 (Balanced / Pro / Ultra AI)`**.

### 6.2 Mandatory Go/No-Go Acceptance Gates

| Metric | What It Measures | Baseline (LS2 V4 Synthetic) | Target Gate for LS3 Flagship |
| :--- | :--- | :---: | :--- |
| **Staircase Wobble (px)** | Edge aliasing (luma + isoluminant chroma) | `0.151 px` (luma only) | **≤ 0.09 px** on luma AND **≥ 45% reduction** on isoluminant chroma edges |
| **Edge Width (px)** | Crispness without blur or crunch | `1.16 px` (GT `1.35 px`) | Within **`±0.12 px` of ground truth** (no over-sharpened `< 0.95 px` crunch) |
| **CIEDE2000 ΔE (Edges / Saturated)** | Perceptual color fidelity | `6.58` / `1.74` (RGB ΔE) | **Lowest ΔE2000 of all global upscalers tested**; flat-color drift `< 2e-3` |
| **Texture Correlation / Energy** | Real texture preservation | `0.977` / `1.06` | Correlation **≥ 0.985**, Energy **`0.98–1.10`** (zero flattening or crunch) |
| **LPIPS / MS-SSIM (Real Game GT)** | Perceptual realism & micro-contrast depth | *Unmeasured (Phase 0)* | **#1 across all 5 categories** vs LS1, FSR1, NIS, ArtCNN, LS2 V4 |
| **Temporal Shimmer Index (tOF / Warped Flicker)** | Frame-to-frame edge crawl in motion | *Unmeasured (Phase 0)* | **≥ 50% reduction** vs LS2 V4 and LS1 on Cat 1 & Cat 2 pans |
| **Disocclusion & HUD Ghosting** | Temporal artifacts on fast motion / HUD | `0` (spatial) | **≤ +0.25% bad-pixel regression** on disocclusions; **0 visible HUD trails** |
| **Halo / Ringing Overshoot Rate** | Proof of zero fake sharpening | *Unmeasured (Phase 0)* | Overshoot **≤ ground-truth natural acutance** (strictly `< LS1` & `< FSR1+RCAS`) |
| **Live Stability & A/B Integrity** | Non-regression of LS2 / LS1 / ABI | Passing | `ls2_lsfg4_tests.exe` green (zero `[SKIP]`), UI harness green, LS2 V4 outputs unchanged |

---

## 7. Phased Roadmap (Ceiling-First, Separate `LS3`, Open Weights)

### Phase 0 — Ground-Truth Eval Harness, Runtime Recon & `LS3` Scaffolding
1. **Runtime Recon (REA / Hook Trace)**: Verify LSFG ↔ LS1 execution order in `Effect::RenderTick` (`0x180014c90`), check whether LSFG's flow/UI mask SRVs are live when LS1 runs, and verify how real vs interpolated frames are distinguished.
2. **Eval Infrastructure**: Build `tools/eval_upscaler.py` + capture reference 1080p multi-frame sequences (Cats 1–5); extend `TestLs2QualityVsGroundTruth` with isoluminant chroma, 45° diagonals, 1 px bitmap text, and HDR speculars.
3. **`LS3` Separate Plumbing**: Wire `LS3` into `ui_hook` (`[Off, LS3, LS2, LS1, ...]`), `profiles.txt`, `src/dllmain.cpp`, `src/mod_hooks.cpp`, `[LS3]` INI section, and skeleton `LS3Pipeline` (plus UI harness test). Confirm LS2 V4 and LS1 stay byte-identical.

### Phase 1 — Perceptual Front-End & Geometry Core (`LS3` Spatial Foundation)
- Implement Linear/Oklab color pipeline + Karis HDR specular compression + hue-preserving chroma scaling + blue-noise dithering.
- Implement Di Zenzo RGB structure tensor, chroma-aware edge compaction, SMAA-Diag + corner-preserving `CS_LS3_EdgeAA`, scale-exact EWA resampling (`1.5×` fix), and `CS_LS3_PerceptualDepth`.
- Update `CompileCachedHlslBlob` to hash `#include`d `.hlsli` files.
- **Gate**: Measurably beats LS2 V4 on ΔE2000, isoluminant edges, diagonals, 1.5× crispness, and perceptual depth on real-game GT.

### Phase 2 — Maximum-Ceiling Open-Weight Neural Engine (DirectML `ultra_ai` + D3D11 `pro`/`balanced`)
- Build `tools/convert_weights.py` + `THIRD_PARTY_NOTICES.md`, converting verified MIT/Apache-2.0 **SPAN / ArtCNN / RLFN / Anime4K-Restore** weights to FP16/INT8 `.onnx` and `.ls2w`.
- Implement **`ls3_dml_backend.dll`** (D3D11↔D3D12 shared NT handle + fence interop + DirectML execution + frame-time budget fallback) for maximum ceiling on RTX / RDNA3+ / Arc.
- Implement pure-D3D11 FP16 `.ls2w` neural runners (`LS3-Pro-RGB` for GTX 1650 / universal dGPU + `LS3-Compact-RGB` fallback for Iris Xe).
- **Gate**: Beats LS1, FSR1, NIS, standalone ArtCNN, and LS2 V4 across real-game PSNR/LPIPS/ΔE2000 at `1.5×` and `2.0×`, with verified automatic DML→D3D11 fallback.

### Phase 3 — Zero-Engine-Hook Temporal Super-Resolution (`T-LS3`) + HUD Isolation
- Implement `PrevInputTex`, ping-pong `HistoryTex[2]`, `HistoryMetaTex`, 4-level standalone optical flow pyramid (plus LSFG 4 flow/UI-mask sharing if Phase 0 confirms), 5-tap Catmull-Rom warp, YCoCg 3×3 variance clipping, photometric + divergence reactivity, scene-cut guard, and HUD/text isolation mask.
- **Gate**: ≥ 50% temporal shimmer reduction on Cat 1 & Cat 2 real-game motion pans, zero visible HUD ghosting on Cat 4, disocclusion error within gate.

### Phase 4 — Content-Adaptive Intelligence, Telemetry & Tuning Pass
- Add automatic input degradation classifier (`3D-Sharp` / `3D-TAA` / `2D-Anime` / `Video`) switching Pre-AA and model selection cleanly.
- Add per-stage `LS3` GPU ms breakdown and temporal rejection rate to `src/telemetry.cpp`.
- Run final optimization & benchmark pass across RTX/dGPU, GTX 1650, and Intel Iris Xe via `ls2_lsfg4_bench.exe`.

---

## 8. Key Risks & Mitigations

| Risk | Likelihood | Concrete Mitigation |
| :--- | :---: | :--- |
| **Temporal ghosting on fast motion / water / HUD** | High | Strict YCoCg 3×3 variance clipping + forward-backward divergence + HUD static/stroke mask + instant scene-cut flush; offline verification on Roblox driving & HUD sequences before shipping. |
| **D3D11↔D3D12 DirectML fence sync stutter or driver quirks** | Medium | Isolate DirectML inside dynamically-loaded `ls3_dml_backend.dll`; bind strictly to matching adapter LUID; enforce automatic fallback to `LS3-Pro-RGB` D3D11 if init fails or GPU time exceeds `DmlBudgetMs`. |
| **Open-weight license ambiguity** | Medium | Audit upstream `LICENSE` files per model before conversion; allow ONLY MIT / BSD / Apache-2.0 weights; reject GPL/LGPL derivatives; ship `THIRD_PARTY_NOTICES.md`. |
| **Shader include cache staleness** | Medium | Update `CompileCachedHlslBlob` (`src/mod_hooks.cpp`) to hash all included `.hlsli` files so cached `.cso` blobs invalidate automatically. |
| **iGPU / GTX 1650 usability while targeting max ceiling** | Medium | `Tier=auto` selects `ultra_ai` → `pro` → `balanced` automatically by adapter capability and measured frame budget; `R11G11B10_FLOAT` compact history option halves memory bandwidth on Iris Xe. |

---

## 9. Ready for Next Step

All major architectural decisions are locked. Next step when ready to execute: invoke **`superpowers:writing-plans`** to break **Phase 0 + Phase 1** (and subsequent phases) into concrete, file-level, test-first implementation tasks — coordinating file ownership with Claude Code before editing.
