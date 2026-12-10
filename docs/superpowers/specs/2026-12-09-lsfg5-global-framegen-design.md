# LSFG 5 — Dual-Tier Next-Generation Global Frame Generation Specification

> **Status:** Design Specification (Pre-Implementation — Zero Code Changes Applied)  
> **Date:** 2026-12-09  
> **Target Host:** Lossless Scaling 3.2.2.0 (`Lossless_ori.dll`, SHA-256 `626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb`, x64 Direct3D 11 `cs_5_0`)  
> **Companion UI Hook:** `LS2LSFG4.UiHook.dll` (.NET 9 `STARTUP_HOOKS`, no `LosslessScaling.dll` IL/BAML modification)  
> **Selected Architecture:** Approach A — In-Process D3D11 Dual-Tier Hybrid Pipeline (`Eco` for iGPU / Tight-Budget + `Ultra` for dGPU / Hybrid Optimus Offload)

---

## 1. Intent, Market Positioning, and Empirical Diagnosis

### 1.1 Why "Best Global FrameGen on the Market" Is an Open Engineering Niche
Modern frame generators split into two fundamentally different categories:

1. **Engine-Integrated Frame Generation (DLSS 3/4 FG, FSR 3/4 FG, XeSS-FG):** Reads ground-truth engine motion vectors, reversed-Z depth buffers, and HUD-less scene color before UI composition. High quality, but unavailable in thousands of DX9/DX11/Vulkan titles, emulators, locked UWP/web runtimes (e.g., Roblox), retro ports, and multiplayer games where engine/memory hooks trigger anti-cheat bans.
2. **Global Screen-Space Frame Generation (LSFG 3.1, AMD AFMF 2, NVIDIA Smooth Motion):** Operates purely on final captured frames outside the game process—zero anti-cheat risk, universal compatibility. However, every shipping global solution has severe weaknesses:
   - **AMD AFMF 2:** Locked to AMD RDNA GPUs; disables interpolation (drops back to native cadence) during fast camera pans to hide flow breakdown, causing jarring smoothness drops.
   - **NVIDIA Smooth Motion:** Locked to RTX 40/50 hardware optical-flow/AI accelerators; unavailable on Intel, AMD, GTX 16-series, or hybrid iGPU scanout paths.
   - **Vanilla LSFG 3.1:** Vendor-agnostic D3D11 (`cs_5_0`), but crippled by five binary-verified architectural bottlenecks (Section 1.2).

**Goal of LSFG 5:** Deliver the highest-quality, lowest-latency **vendor-agnostic global frame generator** on the market—running natively on Direct3D 11 (`cs_5_0`) across Intel, AMD, and NVIDIA (including hybrid Optimus laptops) without ever disabling frame generation on fast camera motion.

### 1.2 Measured Baseline & Root-Cause Ceiling of LSFG 4 (V4)
All baseline figures below are **measured** on the reference hybrid laptop (`i7-11370H`, **Intel Iris Xe** driving the 60 Hz display and running Lossless Scaling, **NVIDIA GTX 1650 TU117** running a third-person car game in Roblox at scale `1.50`, Adaptive `X2` target `60`, `FlowScale=100`):

| Metric / Evidence Source | Vanilla LSFG 3.1 (`256`) | Current LSFG 4 V4 | Plain `0.5*(f0+f1)` Blend | Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **35 Ground-Truth Captures** (`dumps\20261209_114248`, `t=0.5` vs held-back real frame `f1`) — **Bad Pixels (`\|luma err\| > 0.08`)** | `3.4%` | **`3.3%`** | `6.8%` | Synthesis-only replacement (`Shader 256`) has hit its mathematical ceiling because it consumes LSFG 3.1's raw candidate flows (`t2`, `t3`). |
| **35 Ground-Truth Captures — PSNR** | `31.34 dB` | **`31.36 dB`** | `28.84 dB` | Synthetic-test wins touch too few real-game pixels when both CNN candidates are wrong or occluded. |
| **Synthesis GPU Cost (`ls2_lsfg4_bench`, 339×188 flow)** | `~0.20 ms` (Iris Xe) | `0.23 ms` (Iris Xe) / `0.10 ms` (GTX 1650) | — | Synthesis is < 2% of total GPU time; the bottleneck is elsewhere. |
| **Live In-Game Telemetry (`telemetry.csv`, clean 2 s windows)** | — | **`12.28–13.76 ms` avg** (`13.06–15.16 ms` p95) on Iris Xe | — | Out of a `16.67 ms` 60 Hz budget, Iris Xe has only **`~1.5 ms` of p95 headroom**. |
| **D3D11 Dispatches per Frame (`telemetry.csv`: `12,499 / 120`)** | `~104` / frame | `~104` / frame (`~4` replaced) | — | **`~10+ ms/frame`** on Iris Xe is spent in LSFG 3.1's ~100 untouched CNN dispatches (`RT_RCDATA 257..279`). |
| **Hybrid dGPU Headroom (`telemetry.csv` PDH counters)** | — | GTX 1650 uses **`608–625 MB / 3938 MB`** VRAM | — | **`> 3.3 GB` VRAM and massive FP16 ALU sit idle on GTX 1650** while Iris Xe runs near saturation. |

### 1.3 The Five Unresolved Bottlenecks LSFG 5 Must Break
1. **Unoptimized LSFG 3.1 CNN Bytecode (`RT_RCDATA 257..302`):** Every convolutional optical-flow and UI-mask shader in `Lossless_ori.dll` was compiled with `dcl_globalFlags refactoringAllowed | skipOptimization | enableMinimumPrecision` and `[8,8,1]` threadgroups (only 2 EU waves/warps per CTA, unscheduled register lifetimes, zero TGSM spatial halo reuse), burning `~10+ ms` on Iris Xe.
2. **Memoryless Frame-Pair Optical Flow:** LSFG 3.1 estimates motion strictly between $(F_{k-1}, F_k)$ with zero memory of $(F_{k-2}, F_{k-1})$. Fast translation aliases, curved/accelerating motion warps linearly off-trajectory, and periodic textures flip candidates frame-to-frame.
3. **Symmetric Blending Across Disocclusions:** Where a foreground object uncovers background in $F_k$, that background does not exist in $F_{k-1}$. Symmetric `lerp`/`softmax` across $F_{k-1}$ and $F_k$ (or blending toward unwarped nearest frames) creates ghost halos around moving silhouettes.
4. **Blindness to Isoluminant Chroma, Cyclic Surfaces, and Dynamic HUD Digits:**
   - Shader `255` builds a 7-level `R8_SNORM` BT.601 luma-only pyramid; isoluminant edges (e.g., saturated red car against equal-luma grey/green terrain) vanish.
   - Non-Lambertian cyclic surfaces (water, lava, fire) violate brightness constancy (`|Y0 - Y1|`), causing false consistency penalties.
   - Single-frame UI thresholding (`UiThreshold = 0.5f` in `279`/`302`) shimmers on scrolling backgrounds and smears rapidly changing digits (speedometers, timers, ammo counters).
5. **Suboptimal Hybrid-GPU Execution & Cross-Adapter Churn:** Running LS on the display iGPU while the game runs on a dGPU triggers cross-adapter CPU staging (`DD::CaptureLoopThread` `0x18000d080`: `CopySubresourceRegion -> STAGING Map(READ) -> scalingDevice->CreateTexture2D(pInitialData)` every captured frame) and starves the iGPU budget, while `MaxFrameLatency=3` adds up to `50 ms` of input lag.

---

## 2. Goals, Non-Goals, and Anti-Goals

### 2.1 Engineering Goals *(Targets — Unverified Until Built & Measured)*
> [!IMPORTANT]
> Per Project Ground Rule #1, none of the target numbers below are claimed results. Every stage must be verified offline against real ground-truth dumps (`truth.dds`) and timed on Intel Iris Xe + NVIDIA GTX 1650 before shipping.

- **G1 — Break the `3.3%` Ground-Truth Error Ceiling:** Reduce real-game ground-truth bad-pixel rate (`|luma err| > 0.08` on held-back `truth.dds` captures via `tools/analyze_flow_dump.py`) from `3.3%` toward **`< 2.4%` (`Eco`)** and **`< 1.8%` (`Ultra`)**, with concentrated reductions in car/character silhouette disocclusion bands, high-speed motion (`|flow| > 8 px`), dynamic HUD digits, and isoluminant edges.
- **G2 — Net GPU Cost Reduction on iGPU (`Eco` Tier):** Reduce total Iris Xe LS GPU frame time from `12.3–13.8 ms` avg (`15.1 ms` p95) to **`< 10.0 ms` avg (`< 11.5 ms` p95)** by reclaiming `2.5–4.0 ms` from DXBC CNN optimization (`257..302`) and spending `< 0.45 ms` on temporal/occlusion/HUD shaders.
- **G3 — Unleash dGPU Headroom (`Ultra` Tier):** Keep total LS GPU execution on GTX 1650 **`< 3.5 ms/frame`** at `1280×720 -> 1920×1080` X2 while eliminating cross-adapter CPU staging on hybrid Optimus setups.
- **G4 — Multi-Frame (`X2`/`X3`/`X4`/Adaptive) Temporal Fidelity & Low Latency:** Support curved quadratic trajectories for arbitrary `Timestamp` $\tau \in (0,1)$, eliminate sharpness pumping between real and generated frames, and cut capture-to-present latency via smart queue clamping.

### 2.2 Non-Goals
- **No game-process injection or engine hooks:** Never touch the target game's process, memory, D3D device, depth buffer, or motion vectors (strictly zero anti-cheat exposure).
- **No external ML runtime dependencies:** No `DirectML.dll`, `onnxruntime.dll`, CUDA, TensorRT, or multi-megabyte `.onnx` weight files.
- **No Intel driver crash workaround:** Do not attempt to fix the WER access violation inside `igd10um64xe.DLL` (`31.0.101.4502`), per explicit project rule.

### 2.3 Anti-Goals *(Failure Conditions Even If Tests Pass)*
- **Never select flows by endpoint consistency and score with consistency:** Any flow/synthesis change that improves synthetic consistency while regressing `truth.dds` or adding per-pixel speckle in-game (as the discarded global quadratic camera model did) must be rejected.
- **Never drop frame generation during fast camera pans:** Unlike AFMF 2, `CS_LSFG4_SceneCut` / `CS_LSFG5_SceneCut` must fire **only** on true scene cuts/teleports, never on fast camera rotation.
- **Never regress vanilla LS1 / LSFG 3.1 / LSFG 4:** Selecting vanilla options must remain bit-identical to unmodded Lossless Scaling 3.2.2.0.
- **Never introduce `fxc` warnings or Intel EU register spills:** All HLSL compiles under `D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS`; never use `int` modulus in loops or dynamically indexed local arrays inside non-unrolled loops.

---

## 3. Hard Binary & Architectural Constraints

1. **11-Export Proxy ABI (`src/dllmain.cpp`):** `Lossless.dll` must preserve exact x64 forwarding for all 11 exports (`Activate`, `ApplySettings`, `GetAdapterNames`, `GetDisplayNames`, `GetDwmRefreshRate`, `GetForegroundWindowEx`, `Init`, `IsWindowsBuildAtLeast`, `SetDriverSettings`, `SetWindowsSettings`, `UnInit`). `ApplySettings` (`0x18002be80`) takes 33 `cdecl` arguments (`regs[0..3]`, `entry_rsp[5..33]`); only documented stack slots (`frame_generation_size` at `entry_rsp[10]`, `max_frame_latency` at `entry_rsp[20]`, `capture_api` at `entry_rsp[23]`, `gpu_id` at `entry_rsp[26]`) may be overridden in `LsModPreApplySettings` when an LSFG mod variant is active (see `§5.6.1` for headless Optimus `gpu_id` + `WGC` coupling).
2. **Untouched Managed Binary (`LosslessScaling.dll`):** Every `ProfilePage` `ComboBox` maps `SelectedIndex == (int)enum` and serializes via `XmlSerializer`. `LS2LSFG4.UiHook.dll` must keep `FrameGeneration.SelectedIndex == 1` (`LSFG3`) whenever `LSFG 4` or `LSFG 5` is selected so multiplier, adaptive target, flow scale, and XML saving work unmodified.
3. **Per-Vtable Multi-Device Hook Safety (`src/mod_hooks.cpp`):** Original COM pointers are tracked per `(vtable, slot)` in `g_slot_originals`. Because D3D11 rewrites immediate-context heap vtable slots (`Dispatch`, `CSSetShader`) with a one-shot trampoline after blocking CPU↔GPU syncs (`Map(READ)`), `RearmContextHooks` after every original call and `ReassertHooks` on `Present`/`CreateBuffer`/`CreateSRV` remain mandatory.
4. **D3D11 Resource State Discipline:** A buffer or texture bound as a `UAV` cannot simultaneously be bound as an `SRV` (D3D11 silently binds `NULL` SRV). Every intercepted `Dispatch` must unbind conflicting slots before binding mod passes and restore **every** touched CS slot (`SRV`, `UAV`, `CB`, `Sampler`, `ComputeShader`) before returning to `Lossless_ori.dll`.

---

## 4. Approaches Considered & Selection Rationale

| Approach | Summary | Trade-Offs | Decision |
| :--- | :--- | :--- | :---: |
| **A. In-Process D3D11 Dual-Tier Hybrid Pipeline** | **Eco (iGPU):** DXBC-to-HLSL optimizing rewriter for `257..302` + temporal flow projection ($t_{-1}\to t_0$) + flow-divergence unilateral disocclusion + dynamic HUD/chroma-census synthesis.<br/>**Ultra (dGPU/Optimus):** Smart dGPU routing / persistent cross-GPU ring + `YCoCg8 + Census` guided sub-pixel flow refinement + quadratic multi-frame anti-pump synthesis. | **Pros:** 100% self-contained C++/HLSL (`cs_5_0`), zero external ML DLLs, runs fast on both Iris Xe and GTX 1650 (Turing TU117, which has 2× FP16 ALU but **no Tensor Cores**), preserves LSFG 3.1's learned object/UI priors while breaking its pair-only luma-only limits.<br/>**Cons:** Requires careful DXBC opcode template lifting for `257..302` and offline parameter calibration against ground-truth dumps. | **Selected** |
| **B. D3D12 / DirectML ONNX Neural Sidecar** | Intercepts `Shader 254` (Crop), bypasses `255..302`, shares textures via D3D11↔D3D12 fences, and runs a quantized `.onnx` optical-flow/synthesis network (`Lite-RIFE` / `NeuFlow`) on dGPU. | **Pros:** High semantic ceiling on RTX/RDNA3+ matrix hardware.<br/>**Cons:** Adds heavy `DirectML`/`ONNX` runtime dependencies, `+0.5–1.5 ms` D3D11↔D3D12 interop fence overhead per frame, risks blowing past `16.67 ms` on GTX 1650 (no Tensor Cores), and leaves the iGPU `Eco` tier stagnant. | Rejected |
| **C. Pure Analytical HLSL Optical Flow (No CNN)** | Replaces `255..302` entirely with a hand-crafted `cs_5_0` DIS-Flow / FSR3-style Census pyramid + PatchMatch + variational solver across Eco and Ultra. | **Pros:** Eliminates all 100 CNN dispatches and handles brightness shifts well.<br/>**Cons:** Discards LSFG 3.1's trained convolutional weights, which already segment thin structures and static UI probability masks (`275..279`). | Rejected |

---

## 5. LSFG 5 Architecture Specification (Approach A)

### 5.1 End-to-End Dual-Tier Pipeline Overview

```mermaid
flowchart TD
    subgraph Pre["1. Activation & Capture Routing (dllmain.cpp + capture_opt.cpp)"]
        UI["UI Hook OverlayCombo<br/>[Off, LSFG 5, LSFG 4, LSFG 3.1, ...]"]
        AS["LsModPreApplySettings (33-arg thunk)<br/>Tier Resolver: Eco (iGPU) vs Ultra (dGPU)"]
        GPU["Ultra Optimus Auto-Routing (PDH LUID VRAM Sensor):<br/>gpu_id -> dGPU + capture_api -> WGC on headless dGPU<br/>(VRAM-local capture, 0 cross-adapter CPU staging)"]
        LAT["SmartLatencyClamp (MaxFrameLatency=1..2)<br/>+ LRU SRV Cache"]
        UI --> AS --> GPU --> LAT
    end

    subgraph Backbone["2. LSFG 3.1 CNN Backbone Upgraded (shader_rewriter.cpp)"]
        C254["Shader 254 (Crop Copy)<br/>Marks new source pair + swaps Frame0/Frame1 feature slot"]
        C255["Shader 255 / CS_LSFG5_BuildFlowFeatures (1x per new frame)<br/>Eco: R8 Luma Pyramid | Ultra: + Flow-Res YCoCg8 & 8-bit Census"]
        CNN["Shaders 257..302 (DXBC -> Optimizing HLSL Rewriter, per sub-frame tau)<br/>Strips skipOptimization, min16float, disk .cso cache<br/>Reclaims ~2.5-4.0 ms on Iris Xe"]
        C254 --> C255 --> CNN
    end

    subgraph PairState["3A. Once-Per-Source-Pair State Commit (@ flow res)"]
        SC["CS_LSFG5_SceneCut (16 coarse blocks + global luma spread)"]
        PH["CS_LSFG5_UpdatePairHistory<br/>Commits normalized prev pair V(k-2->k-1) in F0 space<br/>+ updates dilated Static-HUD EMA envelope"]
        C254 --> SC --> PH
    end

    subgraph SubFrame["3B. Per-Generated-Subframe Phase Engine (@ flow res, phase tau)"]
        GR["CS_LSFG5_GuidedRefine (Ultra Only @ phase tau)<br/>TGSM 6-seed PatchMatch {fA, fB, tau-advected C_T, spatial}<br/>on YCoCg8+Census + Parabolic Sub-Pixel Fit"]
        SM["CS_LSFG5_SmoothAndPack (@ phase tau, Eco + Ultra)<br/>Eco fuses tau-advection of C_T & A(x,tau) + bilateral smooth<br/>+ packs phase-aligned Divergence b_occ & HudLock"]
        CNN -->|Ultra| GR --> SM
        CNN -->|Eco| SM
        PH --> GR
        PH --> SM
    end

    subgraph Synth["4. Phase-Accurate Frame Synthesis (Per Generated Frame tau in 0..1)"]
        SY["CS_LSFG5_Synthesis (Replaces Shader 256)<br/>1. 3-Candidate Selection (fA, fB, C_T) via Luma+CoCg+Ordinal error<br/>2. Clamped Quadratic Trajectory: -0.5*tau*(1-tau)*A(x,tau)<br/>3. Divergence Unilateral Warp (Disocclusion -> F1, Occlusion -> F0)<br/>4. Crisp Nearest-Phase Dynamic HUD Digit Lock<br/>5. Phase-Adaptive Micro-Detail Compensation (anti-strobing)"]
        SM --> SY
        SC --> SY
    end

    LAT --> C254
```

### 5.2 UI Integration & Variant Bitmask Contract (`ui_hook/` + `dllmain.cpp`)
To avoid touching `LosslessScaling.dll` while keeping `LSFG 3.1`, `LSFG 4`, and `LSFG 5` selectable side-by-side per profile:

1. **Generalized `OverlayCombo` (`ui_hook/Entry.cs`):**
   - Upgrade `OverlayCombo` from a single custom item to an ordered array of custom variant descriptors `(string Label, int VariantBit)` that all map to `orig.SelectedIndex = 1` (`LSFG3` on `FrameGeneration`, `LS1` on `ScalingType`).
   - Default `FrameGeneration` visible list: **`[Off, LSFG 5, LSFG 4, LSFG 3.1, LSFG 2.1, LSFG 1.1]`**.
   - *(Builder Call — Optional Power-User Toggle):* When `[LSFG5] ExposeTierEntries=1` in `ls2_lsfg4_mod.ini`, the dropdown expands to `[Off, LSFG 5 (Ultra), LSFG 5 (Eco), LSFG 4, LSFG 3.1, ...]`. By default (`ExposeTierEntries=0`), a single **`LSFG 5`** entry is shown and `[LSFG5] Tier=auto` picks `Ultra` or `Eco` automatically based on adapter hardware.
2. **`VariantStore` Bit Allocation (`ui_hook/Infrastructure.cs` & `include/mod_hooks.h`):**
   - `BitLs2 = 1` (`0x01`) — unchanged.
   - `BitLsfg4 = 2` (`0x02`) — unchanged (100% backward compatible with existing `%LOCALAPPDATA%\LS2LSFG4\profiles.txt`).
   - `BitLsfg5 = 4` (`0x04`) — enables LSFG 5 (`Tier=auto|eco|ultra`).
   - `BitLsfg5ForceEco = 8` (`0x08`) — used only when `ExposeTierEntries=1` selects `LSFG 5 (Eco)` explicitly.
   - Bump `LsModGetApiVersion()` from `2` to `3` (`Entry.cs` accepts `>= 2` and enables `LSFG 5` overlay items when `>= 3`).
3. **Automatic Tier Resolution (`Tier=auto`):**
   - Evaluates **Ultra** when the execution adapter (after hybrid routing, §5.6) is a discrete GPU with `DedicatedVideoMemory >= 2048 MB` and `VendorId != 0x8086` (or discrete Intel Arc with `DedicatedVideoMemory >= 4096 MB`).
   - Evaluates **Eco** on all integrated GPUs (e.g., Intel Iris Xe, AMD Vega/RDNA iGPUs with `< 2 GB` dedicated carveout) or when `Tier=eco`.

---

### 5.3 Subsystem 1: LSFG 3.1 CNN DXBC-to-HLSL Optimizer (`Eco` + `Ultra`)

**Target:** Reclaim `2.5–4.0 ms/frame` on Intel Iris Xe across `RT_RCDATA 257..302` (`~100` dispatches/frame).

#### 5.3.1 Binary Fact & Opportunity
Disassembly of `257..302` shows every CNN pass was compiled with `dcl_globalFlags refactoringAllowed | skipOptimization | enableMinimumPrecision` at `[numthreads(8, 8, 1)]` (up to 914 instruction slots and `r0..r21` temporaries in `Shader 258`). On Intel Iris Xe (EU SIMD16/SIMD32 threads), `[8,8,1]` = 64 threads per threadgroup under-utilizes shared L3/sampler coalescing, while `skipOptimization` leaves un-CSE'd address calculations, unscheduled `sample_l`/`ld` latencies, and redundant `mov` chains in the DXBC stream.

#### 5.3.2 Exact Extension to `src/shader_rewriter.cpp`
1. **Complete Runtime Hash Inventory (`src/mod_hooks.cpp`):**
   - Call `RegisterRuntimeRsrc` at module attach for all remaining LSFG 3.1 resources `257..302` (Balanced `257..279`, Performance `280..302`), assigning `ShaderRole` tags (`LSFG3_CNN_ConvBlock`, `LSFG3_Flow_Init`, `LSFG3_Flow_Refine`, `LSFG3_Flow_UIAtten`, `LSFG3_UI_Entry`, `LSFG3_UI_ThresholdPyramid`).
2. **Deterministic SHEX Token Lifter (`TryRewriteLsfg3CnnDxbc`):**
   - Unlike LS1 (`147..149`), which has 3 fixed shader topologies with 5 weight presets, LSFG 3.1 has ~12 distinct structural DAGs across `257..302`. Rather than hand-coding 46 shaders, implement a **general, bounded CS 5.0 SHEX-to-HLSL translator** supporting the exact closed opcode subset present in `257..302`:
     - Declarations: `dcl_ConstantBuffer`, `dcl_sampler`, `dcl_resource_texture2d`, `dcl_uav_typed_texture2d`, `dcl_Input` (`vThreadID`, `vThreadIDInGroup`, `vThreadGroupID`, `vThreadIDInGroupFlattened`), `dcl_Temps`, `dcl_tgsm_structured` / `dcl_tgsm_raw`, `dcl_thread_group`.
     - ALU & Control: `add`, `mul`, `mad`, `dp2`, `dp3`, `dp4`, `mov`, `movc`, `max`, `min`, `ge`, `lt`, `eq`, `ne`, `and`, `or`, `ishl`, `ishr`, `ushr`, `iadd`, `imul`, `utof`, `ftou`, `ftoi`, `itof`, `exp`, `log`, `rcp`, `rsq`, `sqrt`, `frc`, `round_ni`, `round_pi`, `round_z`, `if_nz`/`if_z`/`else`/`endif`, `ret`, `retc_nz`/`retc_z`, `sync`.
     - Memory: `ld_indexable`, `ld_aoffimmi`, `sample_l_indexable`, `store_uav_typed`, `ld_structured`, `store_structured`.
   - Preserve `min16float` precision qualifiers on registers marked with minimum-precision operand extensions so Intel Xe and NVIDIA Turing execute packed FP16 rate.
   - Compile with `D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS` via `CompileCachedHlslBlob` (`"lsmod-cache-v3"` key prefix -> cached `.cso` in `%LOCALAPPDATA%\LS2LSFG4\shadercache\`, so startup compilation occurs **once** on first launch and takes `< 5 ms` thereafter).
3. **Optional Threadgroup Coalescing (`[8,8,1]` -> `[16,8,1]` / `[16,16,1]`):**
   - For pure elementwise/stencil CNN shaders that use **only** `SV_DispatchThreadID` (`vThreadID`) and contain **zero** `dcl_tgsm_*` / `sync` / `vThreadGroupID` / `vThreadIDInGroup` tokens:
     - Emit `[numthreads(16, 16, 1)]` with an explicit early-out guard reading UAV dimensions (`uint2 uavDim; u0.GetDimensions(uavDim.x, uavDim.y); if (tid.x >= uavDim.x || tid.y >= uavDim.y) return;` — verified `fxc`-warning-clean when no subsequent barrier exists).
     - In `Hooked_Dispatch`, divide `(ThreadGroupCountX + 1) >> 1` and `(ThreadGroupCountY + 1) >> 1` for shaders tagged `coalesced_16x16 = true`.
   - Shaders using TGSM (`255`, `279`, `302`) keep their exact original `[32,32,1]` threadgroup dimensions.
4. **Hard Safety & Equivalence Contract:**
   - If **any** unknown opcode/modifier is encountered or `D3DCompile` fails, `TryRewriteLsfg3CnnDxbc` returns `false` and `Hooked_CreateComputeShader` falls back transparently to the original DXBC bytes.
   - Unit test `TestLsfg3CnnRewriterEquivalence` must run every rewritten shader in `257..302` against the original `Lossless_ori.dll` DXBC on random aperiodic inputs on WARP and assert `max |diff| <= 2e-3f` (`<= 1 LSB` on `R8_SNORM` / `R8G8B8A8_UNORM` outputs).

---

### 5.4 Subsystem 2: Two-Cadence Temporal Flow Memory & Clamped Quadratic Trajectory (`Eco` + `Ultra`)

**Target:** Eliminate memoryless pair-to-pair flow jitter, stabilize periodic road/fence textures, and track curved object/camera acceleration across `X2`/`X3`/`X4`/Adaptive phases without spatial phase drift.  
**Expected Cost:** `~0.08 ms` once per source pair (`CS_LSFG5_UpdatePairHistory`) + `~0.14 ms` per generated sub-frame fused directly into `CS_LSFG5_SmoothAndPack` at `339×188` flow resolution on Iris Xe (**zero** extra sub-frame dispatches on `Eco` compared to LSFG 4!).

#### 5.4.1 Binary Phase Fact & Persistent Resources (`LSFG5Pipeline`)
Disassembly of `RT_RCDATA 257, 258, 262, 280` confirms LSFG 3.1's flow CNN reads `Timestamp` (`cb0[1].w`) and recomputes `t2` (`FlowA`) and `t3` (`FlowB`) **every generated sub-frame**, centered at intermediate spatial phase $\tau \in (0, 1)$. Consequently, temporal state splits strictly into **Stage 3A (once per source pair, anchored at `Frame0` = $F_{k-1}$)** and **Stage 3B (per generated sub-frame $\tau$, advected to phase $\tau$)**:

- `history_flow_tex_[2]` (`DXGI_FORMAT_R16G16B16A16_FLOAT`, `SRV | UAV`, anchored in $F_{k-1}$ space):
  - `.xy`: winning normalized full-pair forward velocity $\mathbf{V}_{k-2 \to k-1}$ in flow-space pixels (recovered phase-independently from the prior pair's last sub-frame via $\mathbf{V} = (\mathbf{f}_{zw} - \mathbf{f}_{xy})$ in half-scale flow units).
  - `.z`: temporal confidence $c_{hist} \in [0, 1]$ (exponentially decayed on mismatches).
  - `.w`: packed validity / age counter.
- `temporal_cand_tex_` (`DXGI_FORMAT_R16G16B16A16_FLOAT`, `SRV | UAV`, bound to synthesis as `t8` at current phase $\tau$):
  - `.xy` = phase-aligned projected displacement toward `Frame0` (same sign/scale convention as `t2.xy`); `.zw` = projected displacement toward `Frame1` (same convention as `t2.zw`).
- `accel_tex_` (`DXGI_FORMAT_R16G16_FLOAT`, `SRV | UAV`, bound to synthesis as `t9` at current phase $\tau$):
  - `.xy` = clamped phase-aligned acceleration $\mathbf{a}(\mathbf{p}, \tau)$ in full-res pixels.

#### 5.4.2 Stage 3A (Once-Per-Pair Commit) & Stage 3B (Per-Subframe $\tau$-Advection)
1. **Stage 3A — `CS_LSFG5_UpdatePairHistory` (1× when `Shader 254` Crop transitions `(frame0, frame1)`, skipped during duplicate hold-back ticks):**
   - Reads `SceneCutBuf[0]`. If `cut > 0.5f` or `history_valid_ == false`, clears `history_flow_tex_[curr]` confidence to `0` and resets `hud_envelope_tex_`.
   - Otherwise, commits the just-finished pair's winning normalized full-pair velocity into `history_flow_tex_[curr]` (anchored at the new `Frame0` = $F_{k-1}$ via inverse pull lookup $\mathbf{x} - \mathbf{V}_{prev}$) and updates the dilated static-HUD EMA envelope (`§5.5.2`).
2. **Stage 3B — Per-Subframe $\tau$-Advection (Fused into `CS_LSFG5_SmoothAndPack` on `Eco`; pre-evaluated for `CS_LSFG5_GuidedRefine` on `Ultra`):**
   - For the current sub-frame's `Timestamp` $\tau \in (0, 1)$, pulls prior velocity from `Frame0` space to intermediate phase $\tau$ using a scatter-free 2-step fixed-point back-trace ($\mathbf{p}_0 = \mathbf{p} - \tau\,\mathbf{V}_{hist}(\mathbf{p})$, refined at $\mathbf{p} - \tau\,\mathbf{V}_{hist}(\mathbf{p}_0)$), yielding phase-exact prior $\hat{\mathbf{v}}_{prior}(\mathbf{p}, \tau)$ and `temporal_cand_tex_` (`t8`).
3. **Current Winner & Acceleration Estimation at Phase $\tau$:**
   - Compares current `t2`/`t3` (`fA`, `fB`) against $\hat{\mathbf{v}}_{prior}(\mathbf{p}, \tau)$: when `fA` and `fB` suffer aperture ambiguity (`|errA - errB| < 0.015` while `|fA - fB| > 2 px`), proximity to $\hat{\mathbf{v}}_{prior}(\mathbf{p}, \tau)$ breaks the tie deterministically across all sub-frames $\tau_1..\tau_M$.
   - Computes phase-aligned kinematic acceleration:
     $$\mathbf{a}_{raw}(\mathbf{p}, \tau) = \mathbf{v}_{best}(\mathbf{p}, \tau) - \hat{\mathbf{v}}_{prior}(\mathbf{p}, \tau)$$
     $$w_{coh} = c_{hist} \cdot \exp2\!\left(-\frac{\|\mathbf{a}_{raw}\|^2}{(0.35\,\|\mathbf{v}_{best}\| + 1.25)^2} \cdot \log_2 e\right)$$
     $$\mathbf{a}(\mathbf{p}, \tau) = w_{coh} \cdot \text{clamp}\!\left(\mathbf{a}_{raw}(\mathbf{p}, \tau), -0.45\,\|\mathbf{v}_{best}\|, +0.45\,\|\mathbf{v}_{best}\|\right)$$
4. **Quadratic Endpoint Displacement in `CS_LSFG5_Synthesis` (for any $\tau = \text{Timestamp} \in (0, 1)$):**
   $$\boldsymbol{\delta}_{quad}(\tau) = -0.5 \cdot \tau (1 - \tau) \cdot \mathbf{a}(\mathbf{p}, \tau)$$
   $$\mathbf{uv}_{0}(\tau) = \frac{\mathbf{pix} + \mathbf{f}_{xy} \cdot (2\tau) + \boldsymbol{\delta}_{quad}(\tau)}{\mathbf{dim}}, \qquad \mathbf{uv}_{1}(\tau) = \frac{\mathbf{pix} + \mathbf{f}_{zw} \cdot 2(1-\tau) + \boldsymbol{\delta}_{quad}(\tau)}{\mathbf{dim}}$$
   At $\tau \to 0$ and $\tau \to 1$, $\boldsymbol{\delta}_{quad}(\tau) \to \mathbf{0}$ (exact endpoint interpolation), while at intermediate sub-frames (`X2`, `X3`, `X4`, `Adaptive`) every sub-frame tracks curved vehicle/camera trajectories with phase-exact occlusion masks!

---

### 5.5 Subsystem 3: Flow-Divergence Unilateral Disocclusion & Dynamic HUD / Cyclic Shield (`Eco` + `Ultra`)

**Target:** Eliminate foreground silhouette halos, stop HUD digit double-exposure (`8` blended over `9`), resolve isoluminant color edges, and prevent water/lava brightness shimmer.  
**Expected Cost:** Fused into `CS_LSFG5_SmoothAndPack` (`~0.12 ms` at flow resolution on Iris Xe) + lightweight branches in `CS_LSFG5_Synthesis` (`~0.08 ms`).

#### 5.5.1 Divergence-Driven Unilateral Warp (Solving Disocclusion Halos)
At flow resolution, `CS_LSFG5_SmoothAndPack` computes central differences of the winning forward flow field $\mathbf{V}(\mathbf{x}) = (\mathbf{f}_{zw} - \mathbf{f}_{xy})$ (scaled to pixels):
$$\text{div}(\mathbf{V}) = \frac{V_x(x+1, y) - V_x(x-1, y)}{2} + \frac{V_y(x, y+1) - V_y(x, y-1)}{2}$$
Combined with endpoint mismatch $e_{best} = \min(e_A, e_B, e_T)$:
- **Disocclusion ($\text{div}(\mathbf{V}) > +\theta_{div}$ and $e_{best} > \theta_{err}$):** Background is expanding/uncovering; the pixel exists in **`Frame1` ($F_k$)** at $\mathbf{uv}_1$ but was covered by foreground in **`Frame0` ($F_{k-1}$)** at $\mathbf{uv}_0$.
  - Encode unilateral bias $b_{occ} \in [0, +1]$ (`AuxMaskTex.r`).
  - In `CS_LSFG5_Synthesis`, attenuate `Frame0` weight: `w0 *= (1.0f - b_occ)`, shifting the sample cleanly to **`Frame1` (`c1`)**!
- **Occlusion ($\text{div}(\mathbf{V}) < -\theta_{div}$ and $e_{best} > \theta_{err}$):** Background is folding/being covered by incoming foreground; the pixel exists cleanly in **`Frame0` ($F_{k-1}$)** at $\mathbf{uv}_0$ and disappears in **`Frame1` ($F_k$)**.
  - Encode unilateral bias $b_{occ} \in [-1, 0]$.
  - In `CS_LSFG5_Synthesis`, attenuate `Frame1` weight: `w1 *= (1.0f - abs(b_occ))`, shifting the sample cleanly to **`Frame0` (`c0`)**!
- **Why this beats `OcclusionFallback`:** Instead of pasting an *unwarped* static pixel (which tears moving backgrounds), unilateral selection warps the **one valid visible endpoint** along the motion vector.

#### 5.5.2 Dynamic HUD Digit & Crosshair Lock
LSFG 3.1's UI mask (`275..279`) zeros flow on static HUD borders, but changing digits inside a speedometer/timer (`"59"` $\to$ `"60"`) have high temporal pixel difference $|F_0 - F_1|$:
- Current `CS_LSFG4_SynthesisFast` (lines `338–348` of `lsfg4_interpolate.hlsl`) checks `flowSq < 0.2025 && max(|u0 - u1|) < 0.015` and outputs `lerp(u0, u1, ts)`. When a digit changes (`max(|u0 - u1|) = 0.80`), `staticLocked` is **false** and even if blended, `lerp(u0, u1, 0.5)` draws `"59"` and `"60"` superimposed at 50% opacity!
- **LSFG 5 Fix (`HudDynamicLock` in `AuxMaskTex.g`):**
  1. Maintain a persistent flow-res `hud_envelope_tex_` (`DXGI_FORMAT_R8_UNORM`) updated via asymmetric EMA ($\alpha_{rise} = 0.25, \alpha_{decay} = 0.04$) over pixels with near-zero flow (`flowSq < 0.25 px²`) and sharp high-contrast edges (`localGrad > 0.20`).
  2. Perform a `3×3` max-dilation on `hud_envelope_tex_` so the interior of static HUD boxes/digit slots inherits `hud_zone > 0.6`.
  3. Inside `hud_zone > 0.6`, if center flow is small (`flowSq < 1.0 px²`) **and** unwarped `max(|u0 - u1|) >= 0.08` (a digit, crosshair hit-marker, or status icon just toggled in-place!), `CS_LSFG5_Synthesis` outputs **crisp nearest-phase selection** (`ts < 0.5f ? u0 : u1`) instead of `lerp(u0, u1, ts)` or a broken motion warp!

#### 5.5.3 Chroma-Opponent (`CoCg`) + Ordinal Gradient Consistency (Isoluminant & Water/Lava Fix)
In `CS_LSFG5_Synthesis` (and half-res feature cache):
- Replace scalar BT.601 luma-only endpoint error $|Y_0 - Y_1|$ with a **3-term illumination-robust distance**:
  $$D(P_0, P_1) = 0.65\,|Y_0 - Y_1| + 0.35\,\left(|Co_0 - Co_1| + |Cg_0 - Cg_1|\right) + \lambda_{ord}\,\Phi_{ord}(P_0, P_1)$$
  where $Co = R - B$, $Cg = G - 0.5(R + B)$, and $\Phi_{ord}$ compares the normalized sign of the 2-tap diagonal gradient $\text{tanh}(8(Y(\mathbf{x}+\mathbf{h}) - Y(\mathbf{x}-\mathbf{h})))$ between `Frame0` and `Frame1`.
- **Effect:**
  - Red/blue/green isoluminant objects ($Y_0 \approx Y_1$ but $|Co_0 - Co_1| \gg 0$) now strongly penalize wrong-candidate warps.
  - Shimmering water/lava/fire where mean brightness shifts slightly between frames while local ripple slope sign agrees no longer suffers false candidate thrashing.

---

### 5.6 Subsystem 4 (`Ultra` Tier): Hybrid dGPU Offload & Guided `YCoCg-Census` Sub-Pixel Refiner

#### 5.6.1 Smart Hybrid Optimus GPU Routing & Headless `WGC` Coupling
On muxless Optimus laptops (`GTX 1650` rendering game with **no display output** + `Iris Xe` owning the panel):

1. **REA Binary Fact (`DD::Init` `0x18000c300` vs. `WGC::Init` `0x180032ba0`):**
   - Desktop Duplication (`CaptureApi = DXGI = 0`) always binds capture to the adapter owning `MonitorFromWindow` (`Iris Xe`). Moving `gpu_id` (`entry_rsp[26]`) to a headless dGPU (`GTX 1650`) while leaving `capture_api = DXGI (0)` would flip `dd->crossAdapter` (`+0x1c8`) from `0` to `1` and **cause** per-frame `STAGING Map(READ)` + `CreateTexture2D(pInitialData)` CPU churn!
   - Conversely, Windows Graphics Capture (`CaptureApi = WGC = 1`, `WGC::Init` `0x180032ba0`) creates `Direct3D11CaptureFramePool` directly on `scalingDevice` (`GTX 1650`), copying captured game frames GPU-locally inside `GTX 1650` VRAM with **zero CPU staging** and zero cross-thread immediate-context contention.
2. **Process-Free PDH LUID Residency Sensor & Coupled Override (`[LSFG5] HybridGpuRouting=auto`):**
   - *Why not `IDXGIAdapter3::QueryVideoMemoryInfo` or `OpenProcess`?* `IDXGIAdapter3::QueryVideoMemoryInfo` only reports `LosslessScaling.exe`'s own per-process usage (`0 MB` on the dGPU before routing), while `OpenProcess` + `D3DKMTQueryVideoMemoryInfo` on the game violates Non-Goal #1 (strict zero-touch anti-cheat rule).
   - Instead, `LsModPreApplySettings` reads the process-free system-wide **PDH `\GPU Adapter Memory(*)\Dedicated Usage` counter matched by dGPU `AdapterLuid`** (already sampled in `src/telemetry.cpp` via `PdhInstanceMatchesLuid`):
     - Identify discrete GPU (`DedicatedVideoMemory >= 2048 MB`, highest dedicated VRAM).
     - Check residency & headroom: if system-wide dGPU dedicated usage is `>= 256 MB` (or PDH warm-up has not completed yet on initial apply) **and** `(DedicatedVideoMemory - pdh_used_bytes) >= 768 MB`:
       - Check whether the dGPU owns an `IDXGIOutput` matching `MonitorFromWindow(GetForegroundWindow())`.
       - **Desktop / Muxed dGPU (owns monitor output):** Rewrite `entry_rsp[26]` (`gpu_id`) to the dGPU index; preserve user's `capture_api` (`DXGI` or `WGC` both run `crossAdapter == 0`).
       - **Headless Optimus dGPU (zero outputs for target monitor):** If `HybridForceWgc=1` (default), rewrite **both** `entry_rsp[26]` (`gpu_id -> dGPU`) **and** `entry_rsp[23]` (`capture_api -> WGC = 1`). If the user explicitly sets `HybridForceWgc=0` while `capture_api == DXGI`, decline headless routing and remain on the monitor's iGPU (`Eco`, `dd->crossAdapter == 0`) rather than triggering cross-adapter CPU staging or unsafe multi-threaded `ID3D11DeviceContext::Map` calls on `DD::CaptureLoopThread`.

#### 5.6.2 Guided `YCoCg8 + 8-Bit Census` Sub-Pixel Flow Refiner (`CS_LSFG5_GuidedRefine`, `Ultra` Only)
Why previous ±2 px brute-force block matching failed on Iris Xe (`+3.8 ms` for `0.14%` gain): it searched 25 blind offsets per pixel on scalar luma without edge guidance.  
On `Ultra` (dGPU), `CS_LSFG5_GuidedRefine` runs per generated sub-frame $\tau$ at flow resolution (`~0.40–0.55 ms` on GTX 1650) **before** `CS_LSFG5_SmoothAndPack`:

1. **Compact Feature Descriptor (`CS_LSFG5_BuildFlowFeatures`, 1 pass per new source frame — pointer-swapped ring):**
   - Downsamples the newly arrived source frame to flow resolution $(W_f, H_f)$ into `DXGI_FORMAT_R8G8B8A8_UNORM` (reusing the previous pair's `Feat1` slot as the new `Feat0`):
     - `.r`: perceptual luma $Y \in [0,1]$
     - `.g`: chroma $Co \times 0.5 + 0.5$
     - `.b`: chroma $Cg \times 0.5 + 0.5$
     - `.a`: **8-neighbor binary Census byte** (bit $i = 1 \iff Y(\mathbf{p} + \mathbf{o}_i) > Y(\mathbf{p}) + 0.008$, packed as `uint8 / 255.0f`) — 100% invariant to monotonic illumination/reflection changes!
2. **TGSM Spatial-Temporal Candidate Propagation (PatchMatch-Lite, 6 Seeds, Zero Brute-Force Grid):**
   - `[numthreads(16, 16, 1)]` loads a `20×20` feature tile into `groupshared uint` TGSM.
   - Evaluates **only 6 high-probability candidate vectors** per flow pixel:
     1. LSFG 3.1 CNN Candidate A (`fA`)
     2. LSFG 3.1 CNN Candidate B (`fB`)
     3. Temporal Forward-Projected Candidate (`C_T`)
     4. Best spatial neighbor along highest-coherence image tangent (edge-aligned propagation!)
     5. Orthogonal spatial neighbor (4 px stride)
     6. Zero-motion anchor `(0, 0, 0, 0)`
   - Cost function over a `3×3` patch:
     $$E(\mathbf{v}) = \sum_{\mathbf{q} \in 3\times 3} w_{bilat}(I_0(\mathbf{p}), I_0(\mathbf{q})) \left[ \|YCoCg_0(\mathbf{q}_0) - YCoCg_1(\mathbf{q}_1)\|_1 + 0.25\,\frac{\text{ countbits}(C_0(\mathbf{q}_0) \oplus C_1(\mathbf{q}_1))}{8} \right] + \lambda_{prior}\|\mathbf{v} - \mathbf{v}_{cnn}\|_2$$
3. **Closed-Form Parabolic Sub-Pixel Vertex Fit (4 Cardinal Samples Only):**
   - Around winning vector $\mathbf{v}^*$, evaluates cost at $(\pm 1, 0)$ and $(0, \pm 1)$ flow pixels and solves the 1D parabola minimum:
     $$\Delta v_x = \text{clamp}\!\left(\frac{E(-1,0) - E(+1,0)}{2\,\max(E(-1,0) - 2E(0,0) + E(+1,0),\, 10^{-3})},\, -0.5,\, +0.5\right)$$
     (and analogously $\Delta v_y$), achieving continuous sub-pixel precision for **10 total evaluations instead of 25+**, followed by joint-bilateral edge snapping in `CS_LSFG5_SmoothAndPack` weighted by `Frame0`/`Frame1` `YCoCg` contrast so flow discontinuities align strictly with object boundaries.

---

### 5.7 Subsystem 5: Multi-Frame (`X2`/`X3`/`X4`/Adaptive) Anti-Pump & Low-Latency Pacing (`Eco` + `Ultra`)

1. **Phase-Adaptive Detail Preservation (Solving Mid-Frame Blur Pumping):**
   - Bilinear texture sampling at fractional warped coordinates $(\mathbf{uv}_0, \mathbf{uv}_1)$ acts as a low-pass filter whose attenuation peaks at $\tau = 0.5$ (`0.5, 0.5` sub-texel phase), while real pass-through frames ($\tau = 0$ or $1$) retain full native micro-contrast. At `30 -> 60/90/120 Hz`, alternating sharp real frames with bilinearly softened mid-frames produces visible **detail strobing**.
   - In `CS_LSFG5_Synthesis`, when `PhaseDetailComp > 0`:
     - Weight compensation envelope by $4\tau(1-\tau) \in [0, 1]$ (0 at real frames $\tau \in \{0,1\}$, 1.0 at $\tau = 0.5$, 0.75 at $\tau \in \{0.25, 0.75\}$).
     - Use a 4-tap unsharp / Catmull-Rom high-frequency luma restoration clamped strictly to the local `Frame0`/`Frame1` endpoint min/max hull (zero ringing, zero fake overshoot, runs only on the winning candidate's samples!).
2. **Smart Latency Clamp & Queue Drain (`src/dllmain.cpp` + `src/capture_opt.cpp`):**
   - Generalize `IntelClampLatency` into `[Capture] SmartLatencyClamp=1` across **all** GPU vendors when LSFG 4/5 is active: clamp `ApplySettings` `max_frame_latency` (`entry_rsp[20]`) to `MaxFrameLatency` (default `1` when tearing/VRR is permitted, `2` on fixed VSync iGPU if `hitch_gpu > 0`), preventing the 3-frame (`~50 ms`) DXGI flip queue buildup documented in V3.5.

---

## 6. Constant Buffer & Configuration Schema

### 6.1 `LSFG5ParamsCB` (`register(b1)`, 48 Bytes `alignas(16)`)
Extends the 32-byte `LSFG4ParamsCB` cleanly to 48 bytes (`3 × float4`) for LSFG 5 shaders while keeping LSFG 4's 32-byte buffer untouched when `LSFG 4` is selected:

```cpp
struct alignas(16) LSFG5ParamsCB {
    float ConsistencyWeight;    // [0..2] default 1.0 (0 = bit-identical to Shader 256 when extras=0)
    float SceneCutThreshold;    // [0..1] default 0.30
    float FlowSmoothing;        // [0..1] default 1.0
    float PreSmoothed;          // 0.0 or 1.0 (internal flag)

    float TemporalWeight;       // [0..1] default 0.85 (0 disables C_T candidate & quadratic arc)
    float QuadraticAccelScale;  // [0..1] default 0.75 (clamped 2nd-order trajectory curvature)
    float DisocclusionWeight;   // [0..1] default 0.90 (divergence-driven unilateral endpoint shift)
    float DynamicHudLock;       // [0..1] default 1.0  (nearest-phase crisp lock on changing HUD digits)

    float ChromaWeight;         // [0..1] default 0.35 (CoCg + ordinal gradient consistency weight)
    float PhaseDetailComp;      // [0..1] default 0.40 (4*tau*(1-tau) hull-clamped bilinear de-blur)
    uint32_t UltraGuidedActive; // 0 = Eco, 1 = Ultra guided refiner active
    float Pad0;
};
static_assert(sizeof(LSFG5ParamsCB) == 48, "LSFG5ParamsCB must be 48 bytes");
```

### 6.2 `ls2_lsfg4_mod.ini` Additions

```ini
[LSFG5]
; Mode: option = selectable as "LSFG 5" in UI | replace = override LSFG 3.1 | off = disabled
Mode=option
; Tier: auto = Ultra on dGPU (>=2GB VRAM), Eco on iGPU | eco | ultra
Tier=auto
; 1 = show separate "LSFG 5 (Ultra)" and "LSFG 5 (Eco)" items in the Frame Generation list
ExposeTierEntries=0
; Rewrite LSFG 3.1 CNN DXBC shaders (257..302) via optimizing fxc -O3 + disk .cso cache
OptimizeCnnShaders=1
; Optimus laptops: route Lossless Scaling onto the active game dGPU when PDH free VRAM >= 768 MB (auto | dgpu | igpu | off)
HybridGpuRouting=auto
; When routing to a headless Optimus dGPU (no display output), switch CaptureApi to WGC so capture stays in dGPU VRAM
HybridForceWgc=1
ConsistencyWeight=1.0
SceneCutThreshold=0.30
FlowSmoothing=1.0
TemporalWeight=0.85
QuadraticAccelScale=0.75
DisocclusionWeight=0.90
DynamicHudLock=1.0
ChromaWeight=0.35
PhaseDetailComp=0.40
; Ground-truth capture interval in seconds (0 = off; FlowCaptureBurst=2 holds back f1 & f3 for matched-2dt temporal truth)
FlowCapture=0
FlowCaptureBurst=2
```

---

## 7. Ground-Truth Validation & Anti-Regression Protocol

Every phase **must** pass all three validation gates in order. Nothing ships on synthetic consistency metrics.

### Gate 1: Offline Ground-Truth Python Emulator (`tools/emulate_lsfg5_offline.py`)
- Extends `tools/analyze_flow_dump.py` to emulate `CS_LSFG5_UpdatePairHistory`, `CS_LSFG5_GuidedRefine`, `CS_LSFG5_SmoothAndPack` (with $\tau$-advection), and `CS_LSFG5_Synthesis` in NumPy against real `.dds` dumps.
- **Matched-$2\Delta t$ Temporal Ground-Truth Burst (`FlowCaptureBurst=2`):**
  - Holding back only a single frame `f2` would feed a $1\Delta t$ prior pair `(f0, f1)` into a $2\Delta t$ held-back test pair `(f1, f3)` (injecting $+100\%$ fake acceleration) and wipe history during the duplicate `(f1, f1)` tick.
  - Instead, `FlowCaptureBurst=2` holds back **two consecutive odd source frames (`f1` and `f3`)** across 5 source frames `f0..f4` while **freezing `history_flow_tex_` / `hud_envelope_tex_` updates on the duplicate `(f0, f0)` and `(f2, f2)` ticks**:
    1. `(f0, f2)` runs through the real LSFG CNN at **$2\Delta t$**, committing natural $2\Delta t$ history into `history_flow_tex_` (and dumping `prev_frame0/1.dds`, `prev_flowA/B.dds`, `prev_cb0.bin`).
    2. `f3` is held back as `truth.dds` while `(f2, f4)` runs at the **identical $2\Delta t$ time-step** on the **100% unmodified production shader**, dumping `mid_lsfg5.dds`, `mid_lsfg4.dds`, and `mid_256.dds` at `Timestamp = 0.5` for direct scoring against `truth.dds = f3`!
- Required segmented scoreboard against `dumps\20261209_114248` (35 captures) + new matched-$2\Delta t$ temporal burst captures:
  - Global PSNR (dB), Global Luma MAE, Chroma $\Delta E$, Bad% (`|luma err| > 0.08`)
  - High-motion slice (`|flow| > 8 px` p95)
  - Disocclusion slice (`|div(flow)| > 0.25`)
  - Screen-edge band (outer 5%)
  - Static-HUD / changing-digit ROI

### Gate 2: Automated WARP Test Suite (`tests/test_mod_core.cpp`)
All existing 16 tests must stay green (`ALL TESTS PASSED.`, zero `[SKIP]`), plus 6 new deterministic tests:
1. `TestLsfg3CnnRewriterEquivalence`: Verifies every rewritten shader in `257..302` vs `Lossless_ori.dll` DXBC on WARP (`max |diff| <= 2e-3f`, fallback test on corrupted bytecode).
2. `TestLsfg5TemporalTieBreakAndAcceleration`: Rotating/accelerating aperiodic textured body over 3 sequential frames `(f0, f1, f2)` with true `t=1.5` mid-frame and multi-phase `tau in {0.25, 0.50, 0.75}`; asserts temporal quadratic warp beats pair-only linear LSFG 4 RMSE by `>= 20%`.
3. `TestLsfg5DisocclusionUnilateral`: Moving foreground rectangle over aperiodic noise background; asserts unilateral divergence warp cuts silhouette halo RMSE by `>= 35%` vs symmetric softmax blend.
4. `TestLsfg5DynamicHudDigits`: High-contrast HUD box with toggling pixel glyph (`"8"` $\to$ `"9"`) over panning background; asserts zero ghosted intermediate intensity (`max |out - nearest| < 1e-3` inside glyph).
5. `TestLsfg5IsoluminantChromaAndWater`: Red square moving across equal-BT.601-luma grey background + brightness-pulsing ripple texture; asserts candidate selection locks onto chroma edge without ripple flicker.
6. `TestUiHarnessLsfg5Variants`: Extends `tests/ui_harness/` to verify `[Off, LSFG 5, LSFG 4, LSFG 3.1, ...]`, `profiles.txt` persistence (`BitLsfg5 = 4`), and `Settings.xml` byte-exactness (`LSFG3`).

### Gate 3: Dual-GPU Hardware Benchmark & Live Telemetry
- Run `build\ls2_lsfg4_bench.exe "<Lossless_ori.dll>" shaders 678 376 678 376` and `1280 720 1920 1080` on **both** `Intel Iris Xe` and `NVIDIA GTX 1650`.
- Verify in live `telemetry.csv` (60 s Roblox run, `FlowCapture=0` so dump stalls do not pollute p99):
  - `Eco` on Iris Xe: `ls_gpu_avg_ms < 10.0 ms`, `hitch_gpu == 0`.
  - `Ultra` with `HybridGpuRouting=auto` (`HybridForceWgc=1`) on GTX 1650: adapter logged as `NVIDIA GeForce GTX 1650`, `CaptureApi=WGC`, `ls_gpu_avg_ms < 3.5 ms`, `hitch_gpu == 0`, `hitch_queue == 0`.

---

## 8. Phased Implementation Order & Builder Latitude

### Recommended Rollout Phases (Each Independently Shippable & Testable)
1. **Phase 0 — Matched-$2\Delta t$ Burst Ground-Truth & Offline Python Emulator:** Add `FlowCaptureBurst=2` dual odd-frame hold-back (with duplicate-tick history freeze) and build `tools/emulate_lsfg5_offline.py`; validate all math on the 35 existing captures + 1 new burst session before writing LSFG 5 HLSL.
2. **Phase 1 — LSFG 3.1 CNN DXBC Rewriter (`257..302`):** Implement `TryRewriteLsfg3CnnDxbc` + `TestLsfg3CnnRewriterEquivalence` + `ls2_lsfg4_bench` CNN suite timing on Iris Xe and GTX 1650. *(Immediate win for both Eco and Ultra).*
3. **Phase 2 — LSFG 5 `Eco` Core (`lsfg5_interpolate.hlsl` + `lsfg5_pipeline.cpp` + UI Hook v3):** Add `"LSFG 5"` UI option, Stage 3A `CS_LSFG5_UpdatePairHistory`, Stage 3B `CS_LSFG5_SmoothAndPack` (fused $\tau$-advection + divergence disocclusion + dynamic HUD lock), and `CS_LSFG5_Synthesis` (3-candidate chroma/ordinal consistency + quadratic arc + phase detail compensation).
4. **Phase 3 — Hybrid Optimus GPU Auto-Routing (`PDH LUID` + Headless `WGC` Coupling) & Smart Latency Clamp:** Implement `HybridGpuRouting=auto` + `HybridForceWgc=1` + `SmartLatencyClamp=1` in `LsModPreApplySettings` (`src/dllmain.cpp`).
5. **Phase 4 — LSFG 5 `Ultra` Guided `YCoCg8 + Census` Sub-Pixel Refiner:** Implement `CS_LSFG5_BuildFlowFeatures` (pointer-swapped 1-pass/frame) + per-$\tau$ `CS_LSFG5_GuidedRefine` (TGSM 6-seed PatchMatch + parabolic sub-pixel fit), auto-enabled when `Tier` resolves to `Ultra`.

### Explicitly Left to the Builder
- **Exact scalar tuning constants** (`theta_div`, `lambda_ord`, `lambda_prior`, EMA `alpha_rise`/`alpha_decay`, `PhaseDetailComp` default): initialize to the spec defaults above, then sweep offline in `tools/emulate_lsfg5_offline.py` against the 35+ real ground-truth dumps to maximize real `truth.dds` PSNR / minimize `bad%`.
- **File organization between `lsfg4_pipeline` and `lsfg5_pipeline`:** The builder may either host `LSFG 4` and `LSFG 5` inside a unified `LSFGPipeline` class gated by `ActiveVariantBits()` (`BitLsfg4` vs `BitLsfg5`) or split `src/lsfg5_pipeline.cpp` + `shaders/lsfg5_interpolate.hlsl` so `LSFG 4` remains frozen and zero-risk. Splitting `shaders/lsfg5_interpolate.hlsl` is recommended to keep `LSFG 4` untouched.
- **CTA `[16,16,1]` upsizing in Phase 1:** Ship pure `fxc -O3` + `min16float` DXBC recompilation at original `[8,8,1]` first; enable `[16,16,1]` dispatch coalescing per shader role only where `ls2_lsfg4_bench.exe` measures a strict speedup on Iris Xe.
