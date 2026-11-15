# Lossless Scaling 3.2.2.0 Reverse-Engineering & LS2 / LSFG 4 Optimization Mod Specification

> **Target Binary**: `C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling\Lossless.dll` (x86_64 PE32+, 7,521,280 bytes, ImageBase `0x180000000`, SHA-256 `626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb`)
> **Companion Managed Assembly**: `LosslessScaling.dll` (.NET 9 IL-only, 166,912 bytes, MVID `55e3bf6f-9537-4ffb-85fd-c18b581bb253`, SHA-256 `e4ea2dbb1371ea1920d73c87202f19b6f095ef6f521a8a7a139d19f34f1fe866`)
> **Mod Deliverable**: `ls2_lsfg4_mod.dll` + HLSL Compute Shaders (`shaders/ls2_upscale.hlsl`, `shaders/lsfg4_interpolate.hlsl`)

---

## V4 — cursor lock, texture/colour fidelity, fast-motion frame generation (measured)

### V4.1 Right-click camera lock (REA)
`Lossless_ori.dll` runs a cursor thread (`FUN_18002cc70`) that every 100 ms, when "Clip Cursor" is on (`ApplySettings` arg 15 → `DAT_18004d301`) and the game is foreground, calls `GetClipCursor` and re-applies `ClipCursor(&scaled_rect)` whenever the current clip differs. The system has a single clip rectangle, so a game's point lock (held right mouse button) is replaced within 100 ms. V4 hooks `USER32!ClipCursor` in `Lossless_ori.dll`'s IAT and skips the call when the current clip is a point lock (≤ 16×16 px) inside the requested rect (`[Cursor] PreserveGameLock=1`). Larger clips behave exactly as before.

### V4.2 Integrated GPU crash
Windows Error Reporting: `LosslessScaling.exe` access violation (0xc0000005) inside `igd10um64xe.DLL` 31.0.101.4502 (Intel driver); `Lossless.dll` is not on the faulting stack. Not addressed (user request).

### V4.3 LS2 V4 (WARP, 8×8-supersampled ground truth; scene now includes saturated colours and fine texture)

| | staircase | ΔE edges | ΔE saturated | texture corr | texture energy |
|---|---|---|---|---|---|
| bilinear | 0.259 | 7.25 | 1.71 | 0.970 | 0.83 |
| LS1 | 0.281 | 8.60 | 1.82 | 0.903 | 1.36 |
| LS2 V3 | 0.154 | 7.91 | 1.82 | 0.794 | 1.05 |
| **LS2 V4** | **0.151** | **6.58** | 1.74 | **0.977** | **1.06** |

Root causes found by sweeps: the V3 directional kernel took its orientation from a vector sum of gradients (random in texture) and clamped every pixel to the 2×2 hull (flattening texture peaks). V4 uses a structure tensor (coherence) × monotonicity ("stepness") to decide step edge vs texture: step edges get the stretched windowed-sinc kernel and the 2×2 anti-ringing clamp; texture gets a linear Gaussian/windowed-sinc mix with no clamp (real detail, contrast ≈ ground truth). EdgeAA skips "edges" shorter than 3.5 texels (texture). CNN detail strength default 0.30.

### V4.4 LSFG 4 in fast motion (racing test: road panning 8/16/24 px per real frame, static car, noisy flow candidates)

| speed | Shader 256 | LSFG 4 V3 | **LSFG 4 V4 (flow smoothing)** | car-edge band 256 → V4 |
|---|---|---|---|---|
| 8 px | 0.0403 | 0.0400 | **0.0297** | 0.0955 → 0.0874 |
| 16 px | 0.0585 | 0.0586 | **0.0502** | 0.1179 → 0.1127 |
| 24 px | 0.0663 | 0.0662 | **0.0618** | 0.1336 → 0.1286 |

Edge-preserving (bilateral, 8 taps at 4 px, tolerance scaled with speed) smoothing of both candidate flows removes per-pixel vector noise without smearing motion boundaries. Logit smoothing was measured at ~1% and is off by default.

### V4.5 Cost (median ms, 1280×720 → 1920×1080)
GTX 1650: LS1 Balanced 0.76–0.97, LS2 V4 Balanced 1.14; Shader 256 0.45, LSFG 4 V4 synthesis 1.00 per generated frame.

### V4.6 Telemetry
Every `ApplySettings` now logs the decoded settings (scaling, sharpness, frame gen mode/multiplier/target, flow scale, sync, max frame latency, capture API, queue target, GPU, clip cursor) to `mod.log` and as a `# settings:` line in `telemetry.csv`.

---

## V3 — LS2 renewal, LSFG 4 artefacts, latency and pacing (measured)

### V3.1 Measured environment (user machine)

- `LosslessScaling.exe` has Windows `GpuPreference=1` (power saving) and runs on the **Intel Iris Xe** (LUID `0x10326`, verified with GPU engine counters); the GTX 1650 has no display output and was idle.
- Profile "Padrão": LS1 Balanced, `LS1Sharpness=4` (strongest CNN preset), scale 1.5, LSFG3 X2 fixed, flow scale 100, `SyncMode=DEFAULT`, **`MaxFrameLatency=3`**, `CaptureApi=DXGI`, `QueueTarget=1`.

### V3.2 GPU cost (median ms, 1280×720 → 1920×1080, `ls2_lsfg4_bench`)

| Pass | Iris Xe | GTX 1650 |
|---|---|---|
| LS1 Balanced (147–149 + 146) | 1.15 | 0.97 |
| LS2 Balanced (EdgeAA + LS1 CNN + reconstruct) | 1.94 | 1.10 |
| LS2 Performance (EdgeAA + fused + reconstruct) | 1.53 | 0.70 |
| LSFG 3.1 synthesis (256) / LSFG 4 synthesis + scene cut | 1.83 / 1.77 | 0.32 / 0.63 |

Iris Xe timings vary run to run (iGPU power states shared with the CPU). The LSFG 3.1 CNN flow passes (257–302) dominate frame-generation cost and are untouched.

### V3.3 LS2 renewal (objective, WARP vs 8×8-supersampled ground truth)

Pipeline: `CS_LS2_EdgeAA` (input-resolution morphological AA with edge-end search) runs **before** LS1's CNN, so the detail network sees an anti-aliased image; `CS_LS2_Reconstruct` uses an edge-adaptive directional 4×4 kernel (stretched 2.5× along edges, flat areas early-exit to bilinear), hull-clamped, plus luma detail and LS1's exact colour recomposition. `Upscaler=bilinear` keeps the LS1-exact path (still bit-identical to 146 with extras off).

| | staircase (edge wobble) | edge width | edge PSNR |
|---|---|---|---|
| ground truth | 0.053 px | 1.35 px | — |
| bilinear | 0.259 px | 1.91 px | 18.58 dB |
| LS1 (real shaders) | 0.281 px | 1.06 px | 17.01 dB |
| **LS2 V3** | **0.154 px** | **1.16 px** | **19.08 dB** |

### V3.4 LSFG 4 artefacts

- Consistency penalty now compares low-passed endpoint patches and penalises only the **excess** error over the better candidate (relative), so texture and occlusions stay neutral. Synthetic pan with a wrong-but-preferred candidate: RMSE vs true mid-frame 0.220 (Shader 256) → **0.067**.
- Scene-cut detector rebuilt on 16 coarse blocks + global luma statistics: the old 256-cell version fired on an 8 px pan over fine texture (false cut = visible hitch); now pans → no cut, unrelated frames → cut.

### V3.5 Latency / pacing

- HLSL bytecode cache (memory + `%LOCALAPPDATA%\LS2LSFG4\shadercache`): removes ~0.9 s of `D3DCompile` from every activation / device re-bind.
- Telemetry (`telemetry.csv`, every 2 s): Present cadence (avg/p50/p95/p99/max, hitches), time blocked inside `Present`, GPU ms per LS frame (non-stalling timestamp queries), LS2/LSFG4 activity. `mod.log` records the adapter in use.
- The mod's own added GPU cost is ≤ 0.8 ms/frame on the Iris Xe and ≤ 0.3 ms on the GTX 1650; the dominant latency terms are configuration: interpolation needs the next real frame (≈ 1 base frame = 33 ms at 30 fps), `MaxFrameLatency=3` allows up to 3 queued frames (≈ 50 ms at 60 Hz when GPU-bound), and `SyncMode=DEFAULT` adds up to one refresh.

---

## V2 — LS2 / LSFG 4 as Separate Options (supersedes conflicting V1 text below)

V2 was re-verified with REA (`rea-agents@6.7.0`, Ghidra 12.1.4) on `Lossless_ori.dll` (SHA-256 `626b196d…`) and `LosslessScaling.dll` (MVID `55e3bf6f…`, IL-only, **no strong-name signature**), plus `D3DDisassemble` of the shipped DXBC. Where the V1 pillars below disagree with this section, this section is authoritative.

### V2.1 Separate options without touching `LosslessScaling.dll`

| Fact (REA / IL) | Consequence |
| :--- | :--- |
| `ProfilePage` maps every ComboBox as `SelectedIndex == (int)enum` (`set_ScalingType(SelectedIndex)`, ~40 literal comparisons; `ApplyProfileToCore` special-cases `ScalingType == 1` and `FrameGeneration == 1`). | Inserting an item at position 1 shifts every enum value; this is what broke the previous UI attempt. |
| Profiles are persisted with `XmlSerializer` (enum **names**). | An undefined enum value (e.g. `(ScalingTypeEnum)11`) throws on save. |
| `ApplySettings` (33 cdecl args: `i4,i4,i4,i4,r4,bool,i4,bool,i4,…`) only stores globals (`scalingType → DAT_1800505c0`, `frameGenerationType → DAT_180050578`). | The variant can be chosen in the proxy right before forwarding the call. |
| `ActivateCore` applies `FindProfileForWindow(hwnd) ?? GetSelectedProfile()` and only afterwards sets `ActivatedProfile`; `ProfileChanged` re-applies `ActivatedProfile`. | The UI hook can tell which profile is being applied without touching any DependencyProperty. |
| `configProperties.STARTUP_HOOKS` in `LosslessScaling.runtimeconfig.json` is honoured by the self-contained 9.0.5 host (absolute path required; a missing file prevents startup). | A managed startup hook can change the UI with no IL/BAML edit. |

Design: `LS2LSFG4.UiHook.dll` (startup hook) waits for the app's `Application`, connects only if `Lossless.dll!LsModGetApiVersion() >= 2`, hides the original `ScalingType`/`FrameGeneration` ComboBoxes and shows overlays `[Off, LS2, LS1, …]` / `[Off, LSFG 4, LSFG 3.1, …]`. Picking LS2/LSFG 4 sets the original to LS1/LSFG3 (so LS1's Performance/Sharpness and LSFG3's multiplier/target UI keep working) and records a per-profile bit in `%LOCALAPPDATA%\LS2LSFG4\profiles.txt`. The proxy's `ApplySettings` thunk calls the hook's resolver and enables LS2 only on `scalingType == LS1`, LSFG 4 only on `frameGenerationType == LSFG3`. LS1 and LSFG 3.1 stay vanilla. INI `Mode=replace` restores V1 behaviour; `Mode=off` disables.

### V2.2 Corrections to V1 findings

1. **Shader 256 binding contract** (V1 Pillar 2 was wrong): `t0` = frame at phase 0 (weight `1-ts`), `t1` = frame at phase 1 (weight `ts`), `t2`/`t3` = two *candidate* flows (`.xy` → t0, `.zw` → t1, scaled `×2·ts` / `×2·(1-ts)`), `t4` = four softmax logits, `s0` colour / `s1` flow sampler. V1's `CS_LSFG4_QuadraticSynthesis` treated `t3` as previous-frame flow and `t4` as a UI mask, which pasted the unwarped previous frame wherever logit A > ~0.75 (the "teleporting" artefact). `CS_LSFG4_Synthesis` reproduces 256 exactly (`ConsistencyWeight = 0`), then adds a bidirectional endpoint-consistency penalty and a scene-cut guard (`CS_LSFG4_SceneCut`).
2. **Shader 146 colour math**: `G = Y' − 0.509082·(R−Y) − 0.194016·(B−Y)`. V1's LS2 swapped the two coefficients (green/magenta tint) and used a different crop mapping. `CS_LS2_Reconstruct` is LS1-exact plus edge-tangent AA, deringing and opt-in sharpening.
3. **48-byte CB descriptors are identical** for `LS1::CreateConstantBuffer` (`0x18001dd80`) and `LSFG3::InterpolateFrame` (`0x180021940`): `0x30`, `DYNAMIC`, CB, CPU write, with initial data. The V2 ring only reuses a slot whose last reference is the mod's, and only while LSFG 4 is active.
4. **D3D11 resets context vtable hooks**: after a CPU↔GPU sync (blocking `Map(READ)` with pending work; DD cross-adapter capture does this every frame) the runtime installs a one-shot trampoline that rewrites the `Dispatch`/`CSSetShader` slots. Verified on WARP and hardware. V2 re-arms after every original call and re-asserts from `Present`/`CreateBuffer`/`CreateShaderResourceView`.
5. **Waitable swapchain**: V1 blocked up to 50 ms after every `Present`, on top of `Effect::WaitFramePacingTimer` (`0x180014b80`), causing cadence hitches and drifting latency. V2 defaults `EnableWaitableSwapchain=0` (LS keeps its own MaxFrameLatency); when enabled, it waits non-alertably before `Present` for at most 8 ms.

### V2.3 Verification (`ctest --test-dir build`)

- `ls2_lsfg4_core_tests`: LS2 vs real LS1 chain `147→148→149→146` on WARP (max |diff| = 0 with extras off, with and without crop); flat-colour neutrality; LSFG 4 vs real Shader 256 at `t = 0.25/0.5/0.75` (max |diff| = 0); scene-cut detection (identical/pan → 0, unrelated → 1); CB ring never aliases a referenced buffer; vtable re-arm after a real GPU sync; proxy `ApplySettings` forwards all 33 arguments bit-exactly.
- `ls2_lsfg4_ui_end_to_end`: WPF harness mimicking the hooked `LosslessScaling.dll` members, loaded via `STARTUP_HOOKS` next to the real proxy: order, per-profile flags, profile switching, resolver, native activation.
- Manual check on a copy of the real 3.2.2.0 folder: lists render `Desativado | LS2 | LS1 | …` and `Desativado | LSFG 4 | LSFG 3.1 | …`; selecting LS2/LSFG 4 stores the flag while `Settings.xml` stays byte-identical (`LS1` / `LSFG3`).
- Not yet measured: in-game image quality, pacing and latency on real content (needs the user's 30 Hz Roblox test).

### V2.4 Install

`tools\install.ps1` (backs up into `ls2_lsfg4_backup\<timestamp>`, ensures `Lossless_ori.dll` is the original, writes `STARTUP_HOOKS`) and `tools\uninstall.ps1` (`STARTUP_HOOKS` removed first; restores the latest backup, or the original engine with `-RestoreOriginal`).

---

## Executive Summary & Architecture Overview

Static and decompiler analysis (Ghidra 12.1.4 via REA, PE resource extraction, and `D3DDisassemble` via `D3DCompiler_47_cor3.dll`) shows that **Lossless Scaling 3.2.2.0** runs natively on **Direct3D 11 (`cs_5_0`)** inside `Lossless.dll` (zero imports or occurrences of `D3D12CreateDevice`). The native C++ runtime exposes 11 exported `cdecl` functions P/Invoked by `LosslessScaling.dll`, dispatches effect/upscaler pipelines through `CreateEffectInstance` (`0x180010590`), and drives frame generation (`LSFG`, `LSFG2`, `LSFG3`) and screen capture (`DD`, `WGC`) on dedicated threads.

Across the four subsystems, reverse engineering exposes five structural bottlenecks that directly motivate the **LS2 + LSFG 4 optimization mod**:

1. **Multi-Pass VRAM Round-Trips in LS1 & Forced `min16f` Disablement on NVIDIA**: `LS1` (`Balanced`) dispatches **4 separate compute passes** over 3 intermediate textures (`2× R8G8B8A8_UNORM`, `1× R8_SNORM` 2×) instead of tiling `3×3 → Conv → CReLU` into TGSM, while `Effect::InitD3D11Device` (`0x1800123d0`) explicitly clears the FP16 capability flag (`*(effect + 0x41c) = 0`) whenever `DXGI_ADAPTER_DESC.VendorId == 0x10de` or `"NVIDIA"` appears in the adapter name (harming `FSR`/`NIS` `min16f` dispatch selection and preventing half-precision paths from being chosen deliberately).
2. **`skipOptimization` Flag Across All `LSFG3` CNN Shaders (`257..302`)**: Every convolutional optical-flow and UI-mask shader in `LSFG 3.1` was compiled with `dcl_globalFlags refactoringAllowed | skipOptimization | enableMinimumPrecision`, leaving suboptimal DXBC register packing, redundant `8×8` thread-group dispatches (only 2 warps per CTA on NVIDIA/Intel, 1 wavefront on AMD), and high global VRAM traffic across a 7-level pyramid.
3. **Per-Frame `ID3D11Buffer` Thrashing Inside `LSFG3::InterpolateFrame` (`0x180021940`)**: On every generated frame and every pyramid level `0..(pyramidLevels - 1)`, `LSFG3::InterpolateFrame` releases the existing `ID3D11Buffer*` at `lsfg3 + 0x298 + level * 8` and calls `ID3D11Device::CreateBuffer(0x30 bytes)` solely to update the 4-byte float `Timestamp` (`+0x1c`), rather than using a single `D3D11_USAGE_DYNAMIC` (`CPU_ACCESS_WRITE`) buffer with `Map(D3D11_MAP_WRITE_DISCARD)`.
4. **Unilateral Luma-Only Flow Pyramid (`R8_SNORM`)**: `LSFG3` Pass 0 (`Shader 255`, `0xff`) downsamples frames into 7 `DXGI_FORMAT_R8_SNORM` (`0x3d`) textures, discarding chrominance gradients (`Co`/`Cg`) and relying on 4-candidate softmax blending (`Shader 256`) at `[16,16,1]`, causing color-bleed/ghosting on isoluminant edges and temporal HUD shimmer under `ui_detection_threshold = 0.5`.
5. **Unnecessary Per-Frame Object Churn & CPU Synchronizations in Capture/Pacing**:
   - `WGC::AcquireFrame` (`0x180033c30`) creates a fresh `ID3D11ShaderResourceView` per frame and releases it in `Effect::RenderTick` (`0x180014c90`);
   - `DD::AcquireFrame` (`0x18000dd80`) calls `OpenSharedResource1` + `QueryInterface(ID3D11Texture2D / IDXGIKeyedMutex)` + `CreateShaderResourceView` + `Release` on *every* frame;
   - `DD::CaptureLoopThread` (`0x18000d080`) on cross-adapter setups calls `CopySubresourceRegion` → `STAGING Map(READ)` → `scalingDevice->CreateTexture2D(pInitialData)` every frame;
   - `Effect::InitSwapChainAndD2DFpsOverlay` (`0x180012770`) never sets `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (`0x40`), relying on `SetWaitableTimerEx(-2 ms)` + tight un-paused `QueryPerformanceCounter` spin-wait in `Effect::WaitFramePacingTimer` (`0x180014b80`);
   - `LosslessScaling.dll` retains a legacy `GDI` member inside `CaptureApiEnum`, whereas `Lossless.dll` `Effect::InitCaptureBackend` (`0x180013e20`) implements **only `DD` (`0`) and `WGC` (`1`)** (`BitBlt`/`PrintWindow`/`GetDC` = 0 hits; `Gdi32.dll` is loaded solely for `D3DKMT*` priority APIs).

```mermaid
flowchart LR
    subgraph Capture["Capture Subsystem (DD=0, WGC=1, GDI=Absent)"]
        DD["DD::CaptureLoopThread 0x18000d080<br/>AcquireNextFrame + SharedNT/StagingCopy"]
        WGC["WGC::OnFrameArrived 0x180033790<br/>TryGetNextFrame + CopySubresourceRegion"]
    end

    subgraph EffectTick["Effect::RenderTick 0x180014c90"]
        Acq["DD/WGC::AcquireFrame<br/>(Rebuilds SRV every frame!)"]
        FG["LSFG3 FrameGen 0x180020260..0x180021940<br/>Push -> UI Mask -> Coarse-to-Fine CNN -> Warp 256<br/>(Recreates 48B ID3D11Buffer per level!)"]
        Up["LS1 / LS1_P Upscaler<br/>0x18001d9b0 / 0x18001e410<br/>3-4 CNN passes + Inverse BT.601 Pass 146"]
        Pace["WaitFramePacingTimer 0x180014b80<br/>SetWaitableTimerEx(-2ms) + Tight QPC Spin"]
        Pres["IDXGISwapChain::Present"]
    end

    DD --> Acq
    WGC --> Acq
    Acq --> FG --> Up --> Pace --> Pres
```

---

## Pillar 1: LS1 Upscaling Pipeline & LS2 Proposal

### 1.1 Binary Evidence & Control Flow in `Lossless.dll`

| Component | Address / Resource ID | Evidence |
| :--- | :--- | :--- |
| Effect Factory | `CreateEffectInstance` (`0x180010590`) | Dispatches upscaler IDs `[0x1800505c0]` (`LS1` Balanced `0x490` bytes, vtable `0x180044258`; `LS1_P` Performance `0x460` bytes, vtable `0x180044288`; `FSR` `0x470`, vtable `0x180044228`; `NIS` `0x700`, vtable `0x1800442b8`; `SinglePass` `0x450`, vtable `0x1800442e8`; `Bicubic_CAS` `0x470`, vtable `0x180043e88`). |
| Shader Loader | `InitShaderFromResource` (`0x180028730`) | `FindResourceW(hMod, MAKEINTRESOURCEW(id), RT_RCDATA [10])` -> `LoadResource` -> `SizeofResource` -> `LockResource` -> `ID3D11Device::CreateComputeShader` (`device+0x90`). |
| `LS1` Resource Init | `LS1::InitIntermediateResources` (`0x18001de90`) | Creates 3 `D3D11_USAGE_DEFAULT` textures (`BindFlags = 0x88` = `SHADER_RESOURCE \| UNORDERED_ACCESS`): **(1)** `InW × InH` `DXGI_FORMAT_R8G8B8A8_UNORM` (`0x1c`, UAV `+0x458`, SRV `+0x440`), **(2)** `InW × InH` `DXGI_FORMAT_R8G8B8A8_UNORM` (`0x1c`, UAV `+0x460`, SRV `+0x448`), **(3)** `(InW*2) × (InH*2)` `DXGI_FORMAT_R8_SNORM` (`0x3f`, UAV `+0x468`, SRV `+0x450`). |
| `LS1_P` Resource Init | `LS1_P::InitIntermediateResources` (`0x18001e680`) | Allocates only 1 texture: `(InW*2) × (InH*2)` `DXGI_FORMAT_R8_SNORM` (`0x3f`, UAV `+0x448`, SRV `+0x440`). |
| `LS1` Shader Init | `LS1::InitShaders` (`0x18001d610`) | Calls `InitIntermediateResources`, `CreateConstantBuffer`, then selects 3-pass CNN triplet by preset `*(int*)(this + 0x430)` (`0..4` -> IDs `147..149`, `150..152`, `153..155`, `156..158`, `159..161`), plus final Pass 4 `146` (`0x92`). |
| `LS1_P` Shader Init | `LS1_P::InitShaders` (`0x18001e240`) | Calls `0x18001e680`, `0x18001dd80`, selects single-pass CNN (`141..145` for preset `0..4`), plus final Pass 2 `146` (`0x92`). |
| `LS1` Execution | `LS1::Process` (`0x18001d9b0`) | Dispatches 3 passes at `ceil(InW/16) × ceil(InH/16)` (`s0 = +0x30` linear, `b0 = +0x438`) and Pass 4 at `ceil(OutW/16) × ceil(OutH/16)` writing swapchain UAV `+0x70`. |
| `LS1_P` Execution | `LS1_P::Process` (`0x18001e410`) | Dispatches Pass 1 at `ceil(InW/16) × ceil(InH/16)` and Pass 2 (`146`) at `ceil(OutW/16) × ceil(OutH/16)`. |
| NVIDIA MinPrecision Lockout | `Effect::InitD3D11Device` (`0x1800123d0`) | Queries `CheckFeatureSupport(D3D11_FEATURE_SHADER_MIN_PRECISION_SUPPORT [8])` into `*(effect+0x41c)`, then forces `*(effect+0x41c) = 0` if `wcsstr(desc.Description, L"NVIDIA")` or `desc.VendorId == 0x10de` (disabling `FSR` FP16 shaders `138/140/248`). |

### 1.2 Exact Constant Buffer Layout (`LS1::CreateConstantBuffer` `0x18001dd80`)

Buffer size: `0x30` (48 bytes), `D3D11_USAGE_DYNAMIC` (`2`), `D3D11_BIND_CONSTANT_BUFFER` (`4`), `D3D11_CPU_ACCESS_WRITE` (`0x10000`).

```cpp
struct alignas(16) LS1_CB {
    uint32_t InputWidth;       // +0x00 (+0x3c0) -> cb0[0].x
    uint32_t InputHeight;      // +0x04 (+0x3c4) -> cb0[0].y
    uint32_t CropWidth;        // +0x08 (+0x3b8, or InputWidth when param_2!=0) -> cb0[0].z
    uint32_t CropHeight;       // +0x0C (+0x3bc, or InputHeight when param_2!=0) -> cb0[0].w
    uint32_t CropOffsetX;      // +0x10 (+0x3b0, or 0 when param_2!=0) -> cb0[1].x
    uint32_t CropOffsetY;      // +0x14 (+0x3b4, or 0 when param_2!=0) -> cb0[1].y
    uint32_t HdrSupport;       // +0x18 (byte +0x409 zero-extended) -> cb0[1].z
    uint32_t Reserved0;        // +0x1C (0) -> cb0[1].w
    uint32_t OutputWidth;      // +0x20 (+0x3e0) -> cb0[2].x
    uint32_t OutputHeight;     // +0x24 (+0x3e4) -> cb0[2].y
    uint32_t OutOffsetX;       // +0x28 (+0x3d8) -> cb0[2].z
    uint32_t OutOffsetY;       // +0x2C (+0x3dc) -> cb0[2].w
};
```

### 1.3 Verified `LS1` / `LS1_P` Shader Inventory (`RT_RCDATA`)

| ID (Hex) | Pipeline / Pass | Size (B) | RVA | SHA-256 | `[numthreads]` / Temps / Slots | Flags / Bindings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `141` (`0x8d`) | `LS1_P` P1 (Preset 0) | 8,468 | `0x000f6f40` | `d82efb0cff85c01c43b3d6f192993732f47cfeb04d2fb9727d8b7e88b60e2130` | `(16,16,1)`, `r0..r5`, 171 slots | `refactoringAllowed \| enableMinimumPrecision`, `t0`, `u0` |
| `142` (`0x8e`) | `LS1_P` P1 (Preset 1) | 8,468 | `0x000f9058` | `827add1e6cd0e5bd9a3d0ccf994225f152860a522f331643ac4f243cfa516035` | *(Same architecture, weight set 1)* | *(Weight variant)* |
| `143` (`0x8f`) | `LS1_P` P1 (Preset 2) | 8,468 | `0x000fb170` | `001829fd14faca2248e4ccd3c2aab5f0811e78cf75f22b1900a8cbb15953ea16` | *(Weight variant)* | *(Weight variant)* |
| `144` (`0x90`) | `LS1_P` P1 (Preset 3) | 8,468 | `0x000fd288` | `922f7fe23c875ffea97507f155a99f97126e289f44340db20906bc8ec05ffee6` | *(Weight variant)* | *(Weight variant)* |
| `145` (`0x91`) | `LS1_P` P1 (Preset 4) | 8,468 | `0x000ff3a0` | `68e6527d3b34f39fa5ba0131929873d2d0d382f0649855f47b4ac64d627ec9e1` | *(Weight variant)* | *(Weight variant)* |
| `146` (`0x92`) | Shared Final Reconstruct | 1,720 | `0x001014b8` | `f8fdce19dd6de617b72f5ea04111f09e69df1203bbf35824fde15481a73b7b52` | `(16,16,1)`, `r0..r2`, 28 slots | `refactoringAllowed`, `s0`, `t0`, `t1`, `u0` |
| `147` (`0x93`) | `LS1` P1 (Preset 0) | 5,856 | `0x00101b70` | `6fa23d9f36684b514e3e0075e9d81d1ec23a69201528cf16cf56b1d6cbff1f58` | `(16,16,1)`, `r0..r5`, 111 slots | `refactoringAllowed \| enableMinimumPrecision`, `t0`, `u0` |
| `148` (`0x94`) | `LS1` P2 (Preset 0) | 6,228 | `0x00103250` | `1d9ec8ad4d1760a816a0802a7e7d088170ebf2333fafeb6cd09e082776ad337e` | `(16,16,1)`, `r0..r10`, 124 slots | `refactoringAllowed \| enableMinimumPrecision`, `t0`, `u0` |
| `149` (`0x95`) | `LS1` P3 (Preset 0) | 7,056 | `0x00104aa8` | `6abb738297b5e33518879ce4ba79ae33db72cfb4b599410886bab5174f002715` | `(16,16,1)`, `r0..r9`, 140 slots | `refactoringAllowed \| enableMinimumPrecision`, `t0`, `u0` |
| `150..161` | `LS1` P1..3 (Presets 1..4) | 5,856 / 6,228 / 7,056 | `0x00106638..0x001175c8` | *(Listed in full PE resource dump)* | *(Same structure, preset weights `1..4`)* | `0x96..0xa1` |

*Exact Preset `1..4` SHA-256 hashes from `Lossless.dll` `RT_RCDATA`:* `150`: `d633300506dfcb62c9e84f1318d08742f1425e28006118483fd5646b931d1473`, `151`: `ad3766aad226c3a6669afc75b86d2bd550a527465902fa5b8783ecfcc36f06f0`, `152`: `e1385c900e936584f3d265687ec9ac08658b084ee4b9ef8bbfc1112ca4c00d4a`, `153`: `463a4212b2d13238a30efe54c6d37a5922da23a636282e451fd29d6a3ee12e1a`, `154`: `2868d084135e5c0735021afddfaee926694cf929492d8fdb1490b42d1c1eaae0`, `155`: `8dbd1fc602b422ab4b84f586c30203134a4e8abca9fb54b43e486a52e24cc6f9`, `156`: `b09799ffcd2ec886a073de49bb39fbd909d14a28a5b7d7aec5a6d591ab2fbbf1`, `157`: `49d20439c3e2cdb434c4259db5cd0a75cf2209e7eae32e13e099941d4aa56d64`, `158`: `234b0d523856ad33cee780ec7b36f0e514c0f36fb4332765ec35aafa86d1cf90`, `159`: `98c341dd650b578ab1709190763680a366d9f3549ec031a4145282b088a986a6`, `160`: `66e2ef6a3411ea2271097454dd4acf40cca6d428445888f1c25859885ca89612`, `161`: `cc7acfd3b54eacd768f8726016c725d41b453a45e2bb7256a6ae9b78406749f8`.

### 1.4 Recovered Mathematical Pipeline of `LS1`

1. **Pass 1 (`Shader 147`) — `3×3` Spatial Conv + CReLU + 8->4 Bottleneck**:
   - Reads **9 neighbors** of `t0` (`(-1,-1)` to `(+1,+1)`) via `ld_aoffimmi` with zero TGSM reuse (9× global texture fetches per thread, 8.2× redundant L1/TEX requests across each `16×16` CTA).
   - If `cb0[1].z != 0` (`HdrSupport`), applies perceptual transfer `pow(abs(rgb * 0.133333), 1/2.2)` (`exp(0.454545 * log(...))`).
   - Extracts **BT.601 luma** `Y = dot(rgb, float3(0.299, 0.587, 0.114))` (`cb0` preset `0` weights only operate on luma!).
   - Evaluates an 8-channel `3×3` conv projected through CReLU (`concat(max(x, 0), max(-x, 0))` -> 16 activations) and reduced to 4 `min16f` channels + bias `(0.526199, 0.536072, 0.562960, 0.350855)` packed into `R8G8B8A8_UNORM` (`+0.5`-centered quantization).
2. **Pass 2 (`Shader 148`) — `2×2` Spatial Conv + CReLU**:
   - Reads `2×2` texels `(0,0),(0,1),(1,0),(1,1)` per pixel, subtracts `0.5`, runs CReLU `8×2 -> 4`, adds bias `(0.511644, 0.488488, 0.501866, 0.509123)`, stores into second `R8G8B8A8_UNORM`.
3. **Pass 3 (`Shader 149`) — `2×2` Conv + Asymmetric Slope + 2×2 Pixel-Shuffle Luma Residual**:
   - Early returns when `vThreadID.xy >= cb0[0].xy - 2` (leaves a 2-px boundary uncomputed).
   - Evaluates `2×2 -> 8 -> CReLU(16) -> 4` subpixel residuals, shapes with per-quadrant asymmetric output slopes `(1.047496, 0.871192, 0.955910, 1.037004)`, and executes **4 separate `store_uav_typed` writes** to `2*tid + {(0,0),(1,0),(0,1),(1,1)}` into the `(2·InW) × (2·InH)` `R8_SNORM` texture.
4. **Pass 4 (`Shader 146`) — Arbitrary Output Scaling & Inverse BT.601 Reconstruction**:
   - Maps `OutputCoord = vThreadID.xy` into cropped input UV (`InputConsts1`, `InputConsts2`), bilinearly samples `t1` (`InputTexture`, `s0` = linear sampler), extracts base luma `Y_in = dot(rgb, (0.299, 0.587, 0.114))` and chroma differences `Cr = R - Y_in`, `Cb = B - Y_in`.
   - Bilinearly samples `t0` (`EffectTexture` `R8_SNORM` 2× luma residual), adds `Y_out = Y_in + deltaY`, and reconstructs RGB using inverse BT.601 coefficients:
     - `G = Y_out - 0.509082 * Cb - 0.194016 * Cr`
     - `R = Y_out + 1.000339 * Cr`
     - `B = Y_out + 0.999972 * Cb`
     - `A = 1.0`.

### 1.5 `LS2` Optimization Proposal (`shaders/ls2_upscale.hlsl` & `src/ls2_pipeline.cpp`)

| Bottleneck in LS1 | Evidence | LS2 Solution & Expected Effect |
| :--- | :--- | :--- |
| 9 global `ld` fetches per thread per CTA + 2 intermediate RGBA8 VRAM barriers | `Shader 147`/`148`/`149` + `LS1::Process` (`0x18001d9b0`) 4 dispatches | **TGSM Halos (`shared min16float tileY[18][18]`) + Fused Multi-Layer Evaluation (`CS_LS2_FusedFeatureSubpixel`)**: `[numthreads(16,16,1)]` cooperatively loads an `18×18` padded luma+edge tile into 648 bytes of LDS/TGSM (`~1.26` scalar loads/thread instead of `9` + `4` + `4` = `17` global reads), runs Layers 1->2->3 entirely in registers/`min16float`, and eliminates the two `R8G8B8A8_UNORM` intermediate textures (`~66%` VRAM footprint & barrier reduction vs Balanced `LS1`). |
| Bilinear chromaticity bleed & CNN ringing during Pass 4 scaling | `Shader 146` (`sample_l t1` + additive CNN residual without neighborhood clamping or anti-ringing) | **Edge-Directed Lanczos-2 with Soft Derining + Adaptive RCAS (`CS_LS2_Lanczos2AntiRinging`)**: Uses structure-tensor gradient anisotropy `(gx, gy)` to orient filter weights along edges, clamps Lanczos-2 reconstructed luma/chroma against the local `2×2` min/max convex hull (`deringingStrength`), and replaces bilinear `t0`/`t1` fetch blur with tunable CAS-style contrast-adaptive sharpening (`sharpness`). Also removes `tid >= InDim - 2` black-border exclusion by clamping coordinates cleanly. |
| NVIDIA FP16 artificially disabled in device setup | `Effect::InitD3D11Device` (`0x1800123d0`) clearing `+0x41c` on `VendorId == 0x10de` | **FP16 (`min16float`) Forced/Opt-In Toggle**: Mod patches `+0x41c = 1` when `CheckFeatureSupport(D3D11_FEATURE_SHADER_MIN_PRECISION_SUPPORT)` reports `16-bit`, and `LS2` shaders natively declare `min16float`/`min16float4` across all hidden weights (`dcl_globalFlags enableMinimumPrecision`) + wave-friendly math (`rcp`/`mad`/`dot`). |
| *(Optional SM 6.x Path)* Wave intrinsics unavailable in D3D11 `cs_5_0` | `InitShaderFromResource` (`0x180028730`) compiles CS 5.0 DXBC only | Under D3D11 baseline, `[16,16,1]` TGSM + `min16float` delivers peak compatibility; a D3D11on12/D3D12 DXIL backend (SM 6.6 `WaveReadLaneAt` / `float16_t`) is documented as the modular upgrade path (`UNKNOWN` exact speedup on D3D11-only driver without benchmarking, so both paths are scoped cleanly). |

---

## Pillar 2: LSFG 3.1 Pipeline & LSFG 4 Proposal

### 2.1 Binary Evidence & Control Flow in `Lossless.dll`

| Stage | Function & Address | Evidence & Details |
| :--- | :--- | :--- |
| Config & Variant Alloc | `Effect::InitializeSession` (`0x180010f70`) | Parses `config.ini` `[lsfg]` (`ui_detection_rate`, `ui_detection_threshold` default `0.5f` / `0x3f000000`, `ui_detection_debug`, `iteration_delta`, `flow_scale`). Allocates `LSFG3` (`0x11f8` bytes, ctor `0x180011e00`) when `framegen == 1`, or `LSFG` (`0xf40` bytes, ctor `0x1800120d0`) when `framegen == 2` or `3`. |
| Shader Binding | `LSFG3::InitShaders` (`0x18001fe10`) | Balanced (`+8 == 0`): `267..270` (`+0x1138..0x1150`), `259..262` (`+0x1158..0x1170`), `263..266` (`+0x1178..0x1190`), `271..274` (`+0x1198..0x11b0`), `257` (`+0x11b8`), `258` (`+0x11c0`), plus UI mask (`+0x1c != 0`): `275..279` (`+0x11c8..0x11e8`). Performance (`+8 == 1`): `290..293`, `282..285`, `286..289`, `294..297`, `280`, `281`, UI mask `298..302`. Shared: `254` (`+0x1128`), `255` (`+0x1130`), `256` (`+0x11f0`). |
| Pyramid & CB Init | `LSFG3::InitResources` (`0x18001e890`) | Selects `pyramidLevels = (flowH > 512.0f) ? 7 : 6` (`+0x14`), sets `iterLevels = flowScaleDiv? (+0x3c) + 3` (`+0x18`), clamps flow scale so min pyramid dim >= `32 px` (`2^5`), creates 2× ring input textures (`param_6`), **7× `DXGI_FORMAT_R8_SNORM` (`0x3d`) luma pyramid levels**, feature tensors (`0x1c` `R8G8B8A8_UNORM`), flow/confidence tensors (`0xa` `R16G16B16A16_FLOAT`), 6 UI mask mips (`0x3d` `R8_SNORM`), and **7× 48-byte (`0x30`) CBs** at `lsfg3 + 0x298 + lvl * 8` backed by CPU structs at `lsfg3 + 600 + lvl * 8`. |
| Frame Push & Features | `LSFG3::PushFrameAndBuildFeatures` (`0x180020260`) | Executes `254` (crop copy) -> `255` (7-mip luma pyramid in 1 dispatch via `TGSM g0`) -> Balanced/Performance feature encoder pyramid (`267..270` or `290..293`). |
| UI Mask & Scene Cut | `LSFG3::RunUIAndSceneChangeMasks` (`0x180020d90`) | When `+0x1c != 0`, runs UI detection CNN (`275..279` / `298..302`) producing 6-mip static UI/HUD probability mask using `UiThreshold` (`cb0[2].x`). |
| Optical Flow & Synthesis | `LSFG3::InterpolateFrame` (`0x180021940`) | **Hot-path defect**: Inside `do { ... } while (local_b8 < iVar8)` over pyramid levels, writes `Timestamp` at `+0x1c` in `*(lsfg3 + 600 + lvl * 8)`, calls **`Release()`** on `+0x298 + lvl * 8`, and calls **`ID3D11Device::CreateBuffer(0x30)`** (`vtable + 0x18`) *every single generated frame* before running coarse-to-fine flow (`271..274`, `259..266`, `257`, `258`) and final `256` synthesis! |

### 2.2 Verified `LSFG3` Constant Buffer (`0x30` = 48 bytes)

| Byte Offset | Shader `cb0` Slot | Type & Name | Populated By (`0x18001e890` / `0x180021940`) | Used By Shaders |
| :--- | :--- | :--- | :--- | :--- |
| `0x00..0x07` | `cb0[0].xy` | `uint2 InputOffset` | Crop top-left `(offsetX, offsetY)` | `254` |
| `0x08..0x0B` | `cb0[0].z` | `uint FirstIter` | `lvl == pyramidLevels - 1 ? 1 : 0` | `257`, `262`, `280` |
| `0x0C..0x0F` | `cb0[0].w` | `uint FirstIterS` | `lvl == iterLevels - 1 ? 1 : 0` | `258`, `274` |
| `0x10..0x13` | `cb0[1].x` | `uint AdvancedColorKind` | Effect color mode | `255` |
| `0x14..0x17` | `cb0[1].y` | `uint HdrSupport` | `(uint)*(byte*)(effect+0x409)` | `255` |
| `0x18..0x1B` | `cb0[1].z` | `float ResolutionInvScale` | `1.0f / flow_scale` | `255`, `256` |
| `0x1C..0x1F` | `cb0[1].w` | `float Timestamp` | Temporal phase `t ∈ (0, 1)` updated per interpolated frame | `256`, `257`, `258`, `262`, `280` |
| `0x20..0x23` | `cb0[2].x` | `float UiThreshold` | `config.ini [lsfg] ui_detection_threshold` (default `0.5f`) | `279`, `302` |
| `0x24..0x2F` | `cb0[2].yzw` | `float3 _Pad` | Zeroed | — |

### 2.3 Verified `LSFG 3.1` Shader Architecture (`RT_RCDATA 254..302`)

- **Shared Helpers (Compiled WITHOUT `skipOptimization`)**:
  - `254` (`0xfe`, 1,216 B, SHA-256 `214a8ad496c0ffff58e9739d4be085a450d82eaaf23e2ad21dea8b251872880f`): `[8,8,1]`, 5 slots, crop copy.
  - `255` (`0xff`, 6,012 B, SHA-256 `17d069a52fb2b438ceddaa0c118edd78cccb6925215fc12e23e787f3ae78169c`): `[32,32,1]`, `dcl_tgsm_structured g0, 128, 32`, `t=1, u=7`, 153 slots — SPD downsampler into 7 `R8_SNORM` luma mips.
  - `256` (`0x100`, 3,132 B, SHA-256 `3af0031e97f43a9372c23749ebbbe91506119268d84e869ba715ffe71bb9d45a`): `[16,16,1]`, `t=5, u=1`, 49 slots — 4-candidate softmax confidence (`exp2(logit * log2(e))` with `1.442695`) warp/blend synthesis.
- **Balanced Flow & UI CNNs (`257..279`) — ALL compiled WITH `skipOptimization | enableMinimumPrecision`**:
  - `257` (`0x101`, 10,048 B, SHA-256 `24eb1c9f7bcedce5b16596682385e23ba5721d1ff5cef8b369ab025a01241132`): `[8,8,1]`, `r0..r9`, 243 slots, `t=9, u=3` (`FirstIter`, `Timestamp`).
  - `258` (`0x102`, 34,528 B, SHA-256 `aed7dae0845755397e6c9185a1a0488efe7daadfd4bbff088b1e6190e3ca51c3`): `[8,8,1]`, `r0..r21`, 914 slots, `t=10, u=2` (`FirstIterS`, `Timestamp`).
  - `259..261` / `263..265` / `268..273`: `[8,8,1]` encoder & residual blocks (`33,752` B / `55,292` B / `28,688` B / `15,592` B).
  - `262` (`0x106`, 13,848 B, SHA-256 `2617086cc03e57cc9149a2bcc36450675e2c69d792b21ab631a7f39cf2d0f989`): `[8,8,1]`, 350 slots, `t=6, u=1` — explicitly samples `t5` (UI mask) at source and warped UVs, applies `1.0 - mask` attenuation to candidate flow vectors to freeze static HUD elements.
  - `267` (`0x10b`, 6,388 B, SHA-256 `106cb82e5a5cc9343b7acf20a27d3e507c3d849169bb433056dd0af8cb6c61ed`): `[8,8,1]`, 170 slots, `t=1, u=2` — Level feature extractor entry.
  - `274` (`0x112`, 9,780 B, SHA-256 `34ba265e1e3689878fc04c64df2ecc0edf6deeee5db865849bfbdc45d25ec7b9`): `[8,8,1]`, 234 slots, `t=3, u=1` (`FirstIterS`).
  - `275` (`0x113`, 16,904 B, SHA-256 `0570693ada6c8db8fb14ce0f8f96ee429e27954c085ae2c98c4a0490efdc19b6`): `[8,8,1]`, `r0..r17`, 432 slots, `t=12, u=2` — UI detection entry.
  - `279` (`0x117`, 11,076 B, SHA-256 `aee86e86c2e1af6f94e64a62a1f787b109711a4865412f104eabf9c55178200a`): `[32,32,1]`, `dcl_tgsm_structured g0, 128, 32`, `t=2, u=6`, 312 slots — thresholds `UiThreshold` (`cb0[2].x`) and builds 6-level UI mask mip pyramid in TGSM.
- **Performance Flow & UI CNNs (`280..302`) — ALL compiled WITH `skipOptimization | enableMinimumPrecision`**:
  - Reduced channel capacity (`4` feature channels / `5` pyramid depths vs `8`/`7`, `280` is 6,404 B 147 slots, `290` is 5,020 B 135 slots, `298` is 11,516 B 294 slots, `302` is 11,076 B 312 slots).

### 2.4 `LSFG 4` Optimization Proposal (`shaders/lsfg4_interpolate.hlsl` & `src/lsfg4_pipeline.cpp`)

| Bottleneck in LSFG 3.1 | Evidence | LSFG 4 Solution & Expected Effect |
| :--- | :--- | :--- |
| **`ID3D11Device::CreateBuffer` per level per frame** | `LSFG3::InterpolateFrame` (`0x180021940`) destroys `+0x298+lvl*8` and allocates a fresh `0x30`-byte CB on every tick | **Persistent Dynamic CB Ring (`D3D11_USAGE_DYNAMIC` + `MAP_WRITE_DISCARD`)**: Hooks `InterpolateFrame` / `CreateBuffer` calls inside `LSFG3` and replaces per-frame allocation with in-place `Map(WRITE_DISCARD)` updates to pre-allocated level CBs, eliminating kernel/UMD heap allocation jitter. |
| **Shader compilation with `skipOptimization` & `[8,8,1]` CTAs** | `D3DDisassemble` on `257..302`: all show `skipOptimization` + `[8,8,1]` | **Full Optimizing Recompilation (`fxc`/`D3DCompile` flags without `SKIP_OPTIMIZATION`) + `[16,16,1]` / `[32,8,1]` Occupancy Tuning**: Re-optimizes DXBC instruction scheduling, register lifetime overlap, and latency hiding (doubling/quadrupling active warps per threadgroup). |
| **Pure Luma (`R8_SNORM`) flow pyramid misses isoluminant chroma edges** | `LSFG3::InitResources` (`0x18001e890`) creates 7× format `0x3d` (`R8_SNORM`) pyramid textures consumed by `255` | **`Y + Edge/ChromaGradient` Packed Pyramid (`DXGI_FORMAT_R16G16_FLOAT` or `R8G8_SNORM` in `CS_LSFG4_PyramidWaveSPD`)**: Retains both BT.601 luma `Y` and chrominance contrast `C_mag = length(R - Y, B - Y)` during SPD downsampling, allowing flow matching to lock onto red/green/blue HUD/foliage boundaries of equal luminance. |
| **Linear MV assumption & binary UI flicker (`UiThreshold = 0.5f`)** | `Shader 256` (`0x100`) only warps with linear `(t, 1-t)` from `frame[0]` and `frame[-1]`; `Shader 279` uses single-frame threshold | **Quadratic Acceleration Flow + Bidirectional Disocclusion Symmetry Check + Hysteresis Temporal UI Mask (`CS_LSFG4_TemporalUIMask`, `CS_LSFG4_CoarseToFineFlow`, `CS_LSFG4_QuadraticSynthesis`)**: Combines `MV(t-1 -> t)` and `MV(t-2 -> t-1)` into second-order quadratic spline extrapolation, weights disoccluded regions via forward-backward flow divergence `\|v_fwd + v_bwd(x + v_fwd)\|`, and smooths UI mask probability via EMA hysteresis `(alpha_rise, alpha_decay)` to prevent UI ghosting on scrolling backgrounds. |

---

## Pillar 3: Capture & Presentation Subsystem

### 3.1 Capture Backends Found in `Lossless.dll` 3.2.2.0

| Capture Mode (`effect+0x400`) | Managed UI (`LosslessScaling.dll`) | Native Implementation (`Lossless.dll`) | Verified Key Findings |
| :--- | :--- | :--- | :--- |
| **`0` (`DXGI` / `DD`)** | `CaptureApiEnum::DXGI` | `DD` (`0x228` B), `DD::Init` (`0x18000c300`), `DD::CreatePool` (`0x18000e410`), `DD::CaptureLoopThread` (`0x18000d080`), `DD::AcquireFrame` (`0x18000dd80`), `DD::InitStaging` (`0x18000c040`) | Enumerates DXGI adapters/outputs matching `MonitorFromWindow`; compares `DXGI_ADAPTER_DESC.AdapterLuid` (`local_50 != iVar8`, offset `0x128` of struct) to set `crossAdapter` (`+0x1c8`). Same-GPU uses `SHARED_KEYEDMUTEX \| SHARED_NTHANDLE` (`0x900`) pool; cross-GPU falls back to per-frame `USAGE_STAGING` (`3`, `CPU_ACCESS_READ = 0x20000`) `Map`/`Unmap` + per-frame `scalingDevice->CreateTexture2D(pInitialData)`. |
| **`1` (`WGC`)** | `CaptureApiEnum::WGC` | `WGC` (`0x1d8` B), `WGC::Init` (`0x180032ba0`), `WGC::InitPoolTextures` (`0x180033e80`), `WGC::OnFrameArrived` (`0x180033790`), `WGC::AcquireFrame` (`0x180033c30`) | Creates `Direct3D11CaptureFramePool` via `CreateDirect3D11DeviceFromDXGIDevice` + `TypedEventHandler` delegate. `OnFrameArrived` extracts DXGI surface (`0x180033b80`), pops free pool slot from `ThreadsafeQueue<CaptureFrame*>`, executes `CopySubresourceRegion` (`vtable+0x170`) with crop `RECT`, pushes to ready queue. `AcquireFrame` creates a fresh SRV every frame. |
| **`GDI`** | `CaptureApiEnum::GDI` exists in .NET enum metadata | **NOT IMPLEMENTED in `Lossless.dll` `3.2.2.0`** | `Effect::InitCaptureBackend` (`0x180013e20`) only branches on `0` (`DXGI`) and `1` (`WGC`); `BitBlt`, `PrintWindow`, `GetDC`, `StretchBlt` have **0 references** in `Lossless.dll`; RTTI has only `DD` and `WGC`. `"Gdi32.dll"` (`L"Failed to open GDI32"`) is opened exclusively for `D3DKMTEnumAdapters2`, `D3DKMTQueryAdapterInfo`, and `D3DKMTSetProcessSchedulingPriorityClass`. |

### 3.2 Presentation, Swapchain Sync, & Frame Pacing Timers

| Subsystem | Address / Evidence | Current Behavior & Latency Cost |
| :--- | :--- | :--- |
| Queue Depth Mapping | `0x180013e20` (`+0x404`) | `0` -> `(uVar6=1, uVar7=1)`, `1` -> `(2, 1)`, `2` -> `(3, 2)`. |
| Swapchain & Latency | `Effect::InitSwapChainAndD2DFpsOverlay` (`0x180012770`) | Sets `DXGI_SWAP_CHAIN_DESC1`: `BufferUsage = 0x430` (`SHADER_INPUT \| RENDER_TARGET_OUTPUT \| UAV`), `BufferCount = MaxFrameLatency + 1`, `SwapEffect = 4` (`FLIP_DISCARD`), `Flags = 0x800` (`ALLOW_TEARING` when `vsync == 0 && tearingSupported`). **Does NOT set `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (`0x40`)**, calling legacy `IDXGIDevice1::SetMaximumFrameLatency` (`vtable+0x60`) instead of `IDXGISwapChain2::GetFrameLatencyWaitableObject()`. |
| GPU Scheduling Priority | `Effect::InitializeSession` (`0x180010f70`) | Requests `SeIncreaseBasePriorityPrivilege` and calls `IDXGIDevice::SetGPUThreadPriority(7)`. |
| Pacing Timer & Busy Spin | `Effect::WaitFramePacingTimer` (`0x180014b80`) | Sets `SetWaitableTimerEx` to `-2.0 ms` (`*(double*)(effect+0x40)` = QPC ticks/ms) before target QPC timestamp, then spins in a tight `do { QueryPerformanceCounter(...); } while (...)` loop with **no `_mm_pause()`** (higher CPU power & SMT contention). |
| Capture `config.ini` Knobs | `0x18000c300` / `0x180032ba0` & `config.ini` | `[rendering] flush = 1`; `[capture] frametime_buffer_size = 15`, `frametime_buffer_reset_multiplier = 6`, `queue_draining_momentum = 0.01`, `dedup` (optional); `[lsfg] real_timestamp_tolerance = 0.05`, `base_framerate_threshold = 10`. |

### 3.3 Capture & Sync Optimization Proposal (`src/capture_opt.cpp`)

1. **Zero-Reallocation SRV/KeyedMutex Slot Cache (`DD` & `WGC`)**: Cache `(ID3D11Texture2D*, IDXGIKeyedMutex*, ID3D11ShaderResourceView*)` keyed by the underlying `HANDLE` / pooled `ID3D11Texture2D*` pointer inside `CaptureOptimizer`, cutting per-frame `OpenSharedResource1`, `QueryInterface`, and `CreateShaderResourceView` overhead to zero after warmup.
2. **Waitable Swapchain Sync + `_mm_pause()` Micro-Spin (`0x180012770` & `0x180014b80`)**: Inject `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (`0x40`) at `CreateSwapChainForHwnd`, acquire `GetFrameLatencyWaitableObject()`, set `SetMaximumFrameLatency(1)`, wait on the DXGI waitable handle directly (`WaitForSingleObjectEx`), and insert `_mm_pause()` (`YieldProcessor()`) + adaptive OS timer slack compensation (`timeBeginPeriod(1)` / `WaitForSingleObject` / high-res waitable timer `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) in the final spin window.
3. **Cross-Adapter Persistent Staging Ring (`DD` Cross-GPU Path)**: Replace per-frame `Map(READ)` -> `scalingDevice->CreateTexture2D(pInitialData)` with a pre-allocated triple-buffered ring of `D3D11_USAGE_STAGING` (capture GPU) + `D3D11_USAGE_DYNAMIC` (scaling GPU, updated via `Map(WRITE_DISCARD)`) or `D3D12` cross-adapter shared heap interop (`D3D11_RESOURCE_MISC_SHARED_NTHANDLE` + `ID3D11Device5`), eliminating kernel texture creation from the hot capture thread.

---

## Pillar 4: Mod Implementation & Hooking Strategy

### 4.1 Injection, Hooking Surface, & Priority Ordering

Because **Lossless Scaling 3.2.2.0** uses **D3D11 exclusively** (`D3D11CreateDevice` in `0x1800123d0`), clean interception operates cleanly at two complementary layers without requiring Fragile inline-hooking of stripped internal helpers when COM vtables suffice (with surgical IAT/vtable fallback for internal `Lossless.dll` routines):

1. **Primary Export / COM Interception (`Lossless.dll` IAT + COM Vtable Proxy)**:
   - **Device Creation Hook (`D3D11CreateDevice` IAT in `Lossless.dll`)**:
     - Wraps the returned `ID3D11Device*` and `ID3D11DeviceContext*` immediately inside `0x1800123d0` (no post-init miss!).
     - Patches NVIDIA `min16f` artificially cleared at `effect + 0x41c` via optional DXGI/D3D11 feature reporting or direct flag override in `LS2`/`LSFG4` dispatch.
   - **DXGI Factory Hook (`IDXGIFactory2::CreateSwapChainForHwnd` COM Vtable)**:
     - Upgrades `DXGI_SWAP_CHAIN_DESC1` before swapchain creation at `0x180012770`: injects `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (`0x40`) alongside `0x800` (`ALLOW_TEARING`), binds `IDXGISwapChain2::GetFrameLatencyWaitableObject()` cleanly.
   - **Shader Bytecode Interception (`ID3D11Device::CreateComputeShader` COM Vtable)**:
     - Computes **FNV-1a / SHA-256 hash** of incoming DXBC `(pShaderBytecode, BytecodeLength)` inside `InitShaderFromResource` (`0x180028730`)!
     - Matches exact verified `RT_RCDATA` SHA-256 digests:
       - `LS1` (`147..161`), `LS1_P` (`141..145`), and shared `146` -> routes to `LS2Pipeline` (`CS_LS2_FusedFeatureSubpixel` + `CS_LS2_Lanczos2AntiRinging`);
       - `LSFG3` (`254..302`) -> strips `skipOptimization`, injects `LSFG4Pipeline` shaders (`CS_LSFG4_PyramidWaveSPD`, `CS_LSFG4_TemporalUIMask`, `CS_LSFG4_CoarseToFineFlow`, `CS_LSFG4_QuadraticSynthesis`), and caches persistent `D3D11_USAGE_DYNAMIC` constant buffers (`Map(WRITE_DISCARD)` instead of per-frame `CreateBuffer(0x30)`!).
   - **Compute Dispatch Intercept (`ID3D11DeviceContext::CSSetShader` + `Dispatch`)**:
     - Identifies tracked shader roles via hash-tagged `ID3D11ComputeShader*` map, intercepts redundant intermediate passes (e.g., skipping legacy `LS1` Pass 2 & Pass 3 when fused `LS2` runs Pass 1), binds `LS2` / `LSFG4` UAVs/SRVs/samplers, and calls optimized `Dispatch(ceil(W/16), ceil(H/16), 1)`.
   - **Capture & Sync Intercepts (`OpenSharedResource1`, `CreateShaderResourceView`, `CreateTexture2D`, `Present`)**:
     - `CaptureOptimizer` deduplicates `OpenSharedResource1` and `CreateShaderResourceView` handles per pooled resource, reuses cross-adapter `DYNAMIC`/`STAGING` textures, and drives low-jitter `Present` pacing.

```mermaid
sequenceDiagram
    participant App as Lossless.dll (3.2.2.0)
    participant Mod as ls2_lsfg4_mod.dll
    participant D3D as d3d11.dll / dxgi.dll

    App->>Mod: D3D11CreateDevice (IAT Hook)
    Mod->>D3D: Real D3D11CreateDevice
    Mod-->>App: Wrapped ID3D11Device + ID3D11DeviceContext
    App->>Mod: IDXGIFactory2::CreateSwapChainForHwnd
    Note over Mod: Inject FLAG_FRAME_LATENCY_WAITABLE_OBJECT (0x40)
    Mod->>D3D: CreateSwapChainForHwnd
    App->>Mod: CreateComputeShader(DXBC 141..161 / 254..302)
    Mod->>Mod: SHA-256 Match -> Compile/Bind LS2 & LSFG4 CS
    App->>Mod: LSFG3::InterpolateFrame -> CreateBuffer(0x30)
    Note over Mod: Bypass kernel alloc; recycle D3D11_USAGE_DYNAMIC CB ring
    App->>Mod: CSSetShader + Dispatch(...)
    Mod->>D3D: Fused LS2 / Re-optimized LSFG4 Dispatch
```

### 4.2 Edge Cases & Fallback Behavior

1. **DX11 Feature Level / Driver Compatibility**: If a GPU lacks `D3D11_FEATURE_SHADER_MIN_PRECISION_SUPPORT` (`16-bit`), `D3D11` drivers automatically promote `min16float` DXBC instructions to FP32 with zero shader breakage. If `LS2`/`LSFG4` shader compilation fails at startup, `ModHooks` logs the `ID3DBlob` diagnostic and cleanly passes through the original `Lossless.dll` DXBC pointer and `Dispatch` call (100% vanilla fallback).
2. **Swapchain Window Resize / HDR Toggle**: Changing `InputW/H`, `OutputW/H`, or `HdrSupport` invokes `0x18001d8c0` (`LS1`) / `0x18001e890` (`LSFG3`), invalidating cached intermediate textures/SRVs inside `LS2Pipeline::OnResize()` and `LSFG4Pipeline::OnResize()`.
3. **Cross-Adapter KeyedMutex Contention & Timeout (`0x102` `WAIT_TIMEOUT`)**: Notice `DD::CaptureLoopThread` (`0x18000d080`) handles `AcquireSync(0, 1000) == WAIT_TIMEOUT (0x102)` by returning the buffer to the free queue; `CaptureOptimizer` preserves exact mutex ownership semantics on cache hit.
4. **Thread-Safety**: `DD::CaptureLoopThread`, `WGC::OnFrameArrived`, and `Effect::RenderTick` run concurrently on separate threads. All hook hash maps (`ShaderRegistry`, `CaptureCache`, `DynamicCBRing`) guard mutations with `std::shared_mutex` (shared read lock on the hot `Dispatch`/`Acquire` path, exclusive lock only during `Init`/`Resize`/`CreateComputeShader`).
5. **Steam / EAC / External Game AC**: Because `Lossless.dll` executes **out-of-process** inside the `LosslessScaling.exe` host rather than injecting into protected game processes, hooking `Lossless.dll` does not trigger in-game anti-cheat modules.
6. **Optional D3D12 / Shader Model 6.x Interop**: Since `Lossless.dll` has no D3D12 device (`0` imports), wave intrinsics (`WaveReadLaneAt` / SM 6.6 `float16_t`) require explicitly standing up an interop `ID3D12Device` + `ID3D11On12Device` + shared NT fence; this spec marks SM 6.x wave intrinsics as a gated opt-in backend while implementing verified `cs_5_0` `enableMinimumPrecision` + TGSM intrinsics as the universal D3D11 fast path.

---

## Explicit `UNKNOWN` & Unconfirmed-Detail Ledger

- **Offline Neural Training Dataset & Optimizer Hyperparameters**: Weights embedded in DXBC `141..161` (`LS1`/`LS1_P`) and `257..302` (`LSFG 3.1`) are compiled constants in `cs_5_0`; exact training datasets, loss functions, learning rates, and PyTorch/ONNX exporter scripts are **`UNKNOWN`** (not shipped in binary artifacts).
- **Exact In-Game / Hardware Benchmark Deltas**: Real-world millisecond frametime reductions (`LS2` vs `LS1`, `LSFG 4` vs `LSFG 3.1`) and VMAF/PSNR scores are hardware- and scene-dependent and have not yet been benchmarked on a live GPU under profiling (`UNKNOWN` until runtime telemetry is collected).
- **Legacy `LSFG 1.1` / `LSFG 2.3` (`0xf40` bytes, `0x1800176b0`) Exact Shader Subset Differences**: Analysis focused on `LSFG 3.1` (`LSFG3`, `0x11f8` bytes, `254..302`) and `LS1`/`LS1_P` (`141..161`); full per-pass instruction disassembly of `LSFG2`/`Anime4K`/`SGSR`/`NIS` shaders (`1..136`, `162..246`) was not performed (`UNKNOWN`).
- **Complete Layout of `Effect` Struct Beyond Observed Offsets**: Fields `+0x10..+0x38` (D3D/DXGI/Samplers), `+0x60..+0x80` (Cursor/RTV/UAV/D2D), `+0x338..+0x3fc` (Capture/LSFG/Crop/Output/Latency), `+0x400..+0x420` (CaptureApi/Buffering/Hdr/D3DKMT/NVIDIA-FP16/INI), `+0x430..+0x488` (`LS1`/`LS1_P`/`FSR` subclass fields) are observed verbatim; unreferenced padding/members between these offsets are **`UNKNOWN`**.
