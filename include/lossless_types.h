#pragma once

#include <windows.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace lsmod {

// Verified PE metadata & function offsets in Lossless.dll v3.2.2.0
// (SHA-256: 626b196d799606cd4250b7b29e04228692ab70cf56a5d1bbb56d748c8219f0eb)
namespace binary {
inline constexpr uint64_t kImageBase = 0x180000000ULL;

namespace exports {
inline constexpr uint32_t kGetForegroundWindowEx  = 0x0002b9d0;
inline constexpr uint32_t kGetAdapterNames        = 0x0002b9e0;
inline constexpr uint32_t kGetDisplayNames        = 0x0002ba10;
inline constexpr uint32_t kSetDriverSettings      = 0x0002ba40;
inline constexpr uint32_t kIsWindowsBuildAtLeast  = 0x0002ba70;
inline constexpr uint32_t kGetDwmRefreshRate      = 0x0002ba80;
inline constexpr uint32_t kSetWindowsSettings     = 0x0002bb00;
inline constexpr uint32_t kApplySettings          = 0x0002be80;
inline constexpr uint32_t kInit                   = 0x0002c020;
inline constexpr uint32_t kUnInit                 = 0x0002c2b0;
inline constexpr uint32_t kActivate               = 0x0002c350;
} // namespace exports

namespace functions {
inline constexpr uint64_t kCreateEffectInstance               = 0x180010590ULL;
inline constexpr uint64_t kEffectInitializeSession            = 0x180010f70ULL;
inline constexpr uint64_t kEffectInitD3D11Device              = 0x1800123d0ULL;
inline constexpr uint64_t kEffectInitSwapChainAndD2DOverlay   = 0x180012770ULL;
inline constexpr uint64_t kEffectInitCaptureBackend           = 0x180013e20ULL;
inline constexpr uint64_t kEffectWaitFramePacingTimer         = 0x180014b80ULL;
inline constexpr uint64_t kEffectRenderTick                   = 0x180014c90ULL;
inline constexpr uint64_t kInitShaderFromResource             = 0x180028730ULL;

inline constexpr uint64_t kLS1InitShaders                     = 0x18001d610ULL;
inline constexpr uint64_t kLS1ResizeRelease                   = 0x18001d8c0ULL;
inline constexpr uint64_t kLS1Process                         = 0x18001d9b0ULL;
inline constexpr uint64_t kLS1CreateConstantBuffer            = 0x18001dd80ULL;
inline constexpr uint64_t kLS1InitIntermediateResources       = 0x18001de90ULL;

inline constexpr uint64_t kLS1PInitShaders                    = 0x18001e240ULL;
inline constexpr uint64_t kLS1PProcess                        = 0x18001e410ULL;
inline constexpr uint64_t kLS1PInitIntermediateResources      = 0x18001e680ULL;

inline constexpr uint64_t kLSFG3InitResources                 = 0x18001e890ULL;
inline constexpr uint64_t kLSFG3InitShaders                   = 0x18001fe10ULL;
inline constexpr uint64_t kLSFG3PushFrameAndBuildFeatures     = 0x180020260ULL;
inline constexpr uint64_t kLSFG3RunUIAndSceneChangeMasks      = 0x180020d90ULL;
inline constexpr uint64_t kLSFG3InterpolateFrame              = 0x180021940ULL;

inline constexpr uint64_t kDDInit                             = 0x18000c300ULL;
inline constexpr uint64_t kDDCaptureLoopThread                = 0x18000d080ULL;
inline constexpr uint64_t kDDAcquireFrame                     = 0x18000dd80ULL;
inline constexpr uint64_t kDDCreatePool                       = 0x18000e410ULL;

inline constexpr uint64_t kWGCInit                            = 0x180032ba0ULL;
inline constexpr uint64_t kWGCOnFrameArrived                  = 0x180033790ULL;
inline constexpr uint64_t kWGCAcquireFrame                    = 0x180033c30ULL;
inline constexpr uint64_t kWGCInitPoolTextures                = 0x180033e80ULL;
} // namespace functions

namespace offsets {
inline constexpr uint32_t kEffectCaptureApi            = 0x400; // 0=DD, 1=WGC
inline constexpr uint32_t kEffectQueueMode             = 0x404; // 0->(1,1), 1->(2,1), 2->(3,2)
inline constexpr uint32_t kEffectHdrSupport            = 0x409;
inline constexpr uint32_t kEffectMinPrecisionSupport   = 0x41c; // Forced 0 on NVIDIA in 0x1800123d0

inline constexpr uint32_t kLS1Preset                   = 0x430; // 0..4
inline constexpr uint32_t kLS1ConstantBuffer           = 0x438;

inline constexpr uint32_t kLSFG3PerformanceMode        = 0x008; // 0=Balanced, 1=Performance
inline constexpr uint32_t kLSFG3PyramidLevels          = 0x014; // 7 if flowH > 512 else 6
inline constexpr uint32_t kLSFG3IterLevels             = 0x018;
inline constexpr uint32_t kLSFG3UiDetectionEnabled     = 0x01c;
inline constexpr uint32_t kLSFG3FlowScale              = 0x03c;
inline constexpr uint32_t kLSFG3CpuCbMirrorBase        = 0x258; // +600 + level*8
inline constexpr uint32_t kLSFG3LevelCbBase            = 0x298; // +0x298 + level*8

inline constexpr uint32_t kDDCrossAdapterFlag          = 0x1c8;
inline constexpr uint32_t kDDStructSize                = 0x228;
inline constexpr uint32_t kWGCStructSize               = 0x1d8;
} // namespace offsets
} // namespace binary

// Exact b0 constant buffer created by LS1::CreateConstantBuffer (0x18001dd80)
struct alignas(16) LS1_CB {
    uint32_t InputWidth;    // cb0[0].x (+0x00)
    uint32_t InputHeight;   // cb0[0].y (+0x04)
    uint32_t CropWidth;     // cb0[0].z (+0x08)
    uint32_t CropHeight;    // cb0[0].w (+0x0C)
    uint32_t CropOffsetX;   // cb0[1].x (+0x10)
    uint32_t CropOffsetY;   // cb0[1].y (+0x14)
    uint32_t HdrSupport;    // cb0[1].z (+0x18)
    uint32_t Reserved0;     // cb0[1].w (+0x1C)
    uint32_t OutputWidth;   // cb0[2].x (+0x20)
    uint32_t OutputHeight;  // cb0[2].y (+0x24)
    uint32_t OutOffsetX;    // cb0[2].z (+0x28)
    uint32_t OutOffsetY;    // cb0[2].w (+0x2C)
};
static_assert(sizeof(LS1_CB) == 48, "LS1_CB must match 0x30 bytes in 0x18001dd80");

// Extended b1 parameter block injected by LS2Pipeline (CS_LS2_Reconstruct)
struct alignas(16) LS2ParamsCB {
    float Sharpness;         // Hull-limited (RCAS-style) sharpening on top of LS1 detail [0..1] (default 0)
    float DeringingStrength; // Clamp final luma to the local 2x2 input hull [0..1]
    float AntiAliasing;      // Input-resolution morphological AA strength (CS_LS2_EdgeAA) [0..1]
    float DetailStrength;    // Gain applied to the luma detail residual [0..2]
    float HdrPeakScale;      // 1.0 SDR
    float UpscaleMode;       // 0 = LS1-exact bilinear base, 1 = edge-adaptive directional base
    float ColorEdges;        // 0..1: edges between colours of the same brightness also get AA and the edge kernel
    float Pad2;
};
static_assert(sizeof(LS2ParamsCB) == 32, "LS2ParamsCB must be 32 bytes");

// Exact b0 constant buffer populated by LSFG3::InitResources (0x18001e890)
// and mutated per frame in LSFG3::InterpolateFrame (0x180021940)
struct alignas(16) LSFG3_CB {
    uint32_t InputOffsetX;       // cb0[0].x (+0x00)
    uint32_t InputOffsetY;       // cb0[0].y (+0x04)
    uint32_t FirstIter;          // cb0[0].z (+0x08)
    uint32_t FirstIterS;         // cb0[0].w (+0x0C)
    uint32_t AdvancedColorKind;  // cb0[1].x (+0x10)
    uint32_t HdrSupport;         // cb0[1].y (+0x14)
    float    ResolutionInvScale; // cb0[1].z (+0x18) = 1.0f / flow_scale
    float    Timestamp;          // cb0[1].w (+0x1C) in (0, 1)
    float    UiThreshold;        // cb0[2].x (+0x20) config.ini ui_detection_threshold (0.5f)
    float    Reserved[3];        // cb0[2].yzw (+0x24..+0x2F)
};
static_assert(sizeof(LSFG3_CB) == 48, "LSFG3_CB must match 0x30 bytes in 0x18001e890");

// Extended b1 parameter block injected by LSFG4Pipeline (CS_LSFG4_Synthesis / CS_LSFG4_SceneCut)
struct alignas(16) LSFG4ParamsCB {
    float ConsistencyWeight;  // Penalise candidate flows whose t0/t1 endpoints disagree (0 = bit-faithful to Shader 256)
    float SceneCutThreshold;  // Mean block colour difference that marks a scene cut / camera teleport
    float OcclusionFallback;  // Blend toward nearest real frame where BOTH candidate flows are inconsistent [0..1]
    float LogitSmoothing;     // Spatial smoothing of candidate confidence [0..1]
    float FlowSmoothing;      // Edge-preserving (bilateral) smoothing of the flow vectors [0..1]
    float PreSmoothed;        // 1.0 when CS_LSFG4_SmoothFlow already filtered t2/t3 this frame
    float HudGuard;           // >0: unchanged pixels (centre + 4 neighbours) are shown unwarped whatever the flow (static HUD/text)
    float OcclusionStart;     // Endpoint error where OcclusionFallback starts; full effect at +0.18 (default 0.12)
    float GhostFree;          // [0..1] one source per pixel (winning candidate, nearer endpoint when its ends disagree): no double images
    float EdgeSnap;           // [0..1] reserved: the current shader ignores it (EdgeSnap was removed)
    float Pad1;
    float Pad2;
};
static_assert(sizeof(LSFG4ParamsCB) == 48, "LSFG4ParamsCB must be 48 bytes");

enum class ShaderRole : uint8_t {
    Unknown = 0,
    LS1_Balanced_P1,
    LS1_Balanced_P2,
    LS1_Balanced_P3,
    LS1_Perf_P1,
    LS1_Shared_Reconstruct,
    LSFG3_Shared_Crop,
    LSFG3_Shared_LumaPyramid,
    LSFG3_Shared_WarpSynth,
    LSFG3_Feat_Entry,
    LSFG3_Flow_Init,
    LSFG3_Flow_Refine,
    LSFG3_Flow_UIAtten,
    LSFG3_UI_Entry,
    LSFG3_UI_ThresholdPyramid,
};

struct KnownShaderEntry {
    uint16_t resource_id;
    ShaderRole role;
    uint8_t variant; // LS1/LS1_P preset (0..4) or LSFG3 mode (0=Shared/Balanced, 1=Performance)
    const char* sha256_hex;
    const char* label;
};

struct TrackedShader {
    const KnownShaderEntry* entry = nullptr;
    std::string sha256;
};

// How a pipeline is activated.
//  Option  : only when the profile selected the new "LS2" / "LSFG 4" entry in the UI (startup hook bridge).
//  Replace : always replace LS1 / LSFG 3.1 (legacy V1 behaviour).
//  Off     : never; LS1 / LSFG 3.1 run vanilla.
enum class PipelineMode : uint8_t { Option = 0, Replace = 1, Off = 2 };

// Where LS2 takes its luma detail residual from.
//  Auto  : LS1 Balanced preset -> trained LS1 CNN residual; LS1 Performance toggle -> fused TGSM pass.
//  Cnn   : always the trained LS1/LS1_P CNN residual (highest fidelity, LS1 cost).
//  Fused : always the single fused TGSM pass (fastest).
enum class Ls2DetailSource : uint8_t { Auto = 0, Cnn = 1, Fused = 2 };

struct ModConfig {
    PipelineMode ls2_mode = PipelineMode::Option;
    PipelineMode lsfg4_mode = PipelineMode::Option;
    PipelineMode lsfg5_mode = PipelineMode::Option; // LSFG 5 = the LSFG 4 pipeline with C_T + learned selector
    bool enable_capture_opt = true;
    bool enable_waitable_swapchain = false; // Off by default: LS keeps its own MaxFrameLatency control
    bool force_min16f_nvidia = true;
    uint32_t max_frame_latency = 1;

    Ls2DetailSource ls2_detail_source = Ls2DetailSource::Auto;
    float ls2_sharpness = 0.0f;
    float ls2_deringing = 0.90f;
    float ls2_antialiasing = 0.80f;
    float ls2_detail_strength = 0.30f;
    uint32_t ls2_upscale_mode = 1; // 0 = LS1 bilinear base, 1 = edge-adaptive
    float ls2_color_edges = 0.0f;  // 1: luma-flat colour edges (red next to a blue of the same brightness) are treated as edges

    // [LS3] (spec 7.2). Block 1 reads Mode, Tier and DetailStrength; the temporal/chroma keys and
    // WeightsFile are parsed and logged now and used from Blocks 2-3 on.
    PipelineMode ls3_mode = PipelineMode::Option;
    uint32_t ls3_tier = 0; // 0 auto, 1 eco, 2 ultra
    bool ls3_expose_tier_entries = false;
    float ls3_detail_strength = 1.0f;
    float ls3_temporal_strength = 0.85f;
    float ls3_anti_pump_strength = 0.45f;
    float ls3_chroma_clarity = 0.06f;
    std::wstring ls3_weights_file;

    float lsfg4_consistency_weight = 1.0f;
    float lsfg4_scene_cut_threshold = 0.30f;
    float lsfg4_occlusion_fallback = 0.0f;
    float lsfg4_logit_smoothing = 0.0f; // measured: ~1% gain for 16 extra samples; flow smoothing does the work
    float lsfg4_flow_smoothing = 1.0f;
    float lsfg4_hud_guard = 0.0f;
    float lsfg4_occlusion_start = 0.12f; // lower = fallback to the nearest real frame acts on smaller errors (less halo, more judder)
    float lsfg4_edge_snap = 0.0f;        // 1: pixels at a motion edge follow the object or the background, not a mix (less halo)
    float lsfg4_ghost_free = 0.0f;       // 1: never mix the two frames in one pixel (no ghosting; wrong flow shows as a shifted edge instead)
    int lsfg4_flow_capture_seconds = 0; // >0: dump one generated frame every N s (debug, no hotkey needed)
    int lsfg4_flow_capture_max = 40;    // timed captures per game (FlowCaptureMax)
    int lsfg4_flow_capture_burst = 1;   // 2: also hold back f3, so the (f0, f2) pair is dumped as fNN_prev_ (temporal truth)
    int lsfg4_temporal_prior = 0;       // 1: C_T, previous pair's winning flow as a third candidate; 2: + learned selector (LSFG5.md)

    bool telemetry_enabled = true;
    bool preserve_game_cursor_lock = true; // keep a game's point lock (right-drag camera) when LS ClipCursor is on
    // Intel iGPU (panel on Optimus laptops), applied before ApplySettings is forwarded:
    bool lsfg4_intel_performance_flow = false; // true: LSFG 4 forces LSFG 3.1's cheaper Performance flow (280..302) on Intel
    bool intel_clamp_latency = true;          // clamp LS's MaxFrameLatency to Capture.MaxFrameLatency
    std::wstring shader_directory;

    bool Ls2Possible() const { return ls2_mode != PipelineMode::Off; }
    bool Ls3Possible() const { return ls3_mode != PipelineMode::Off; }
    bool Lsfg4Possible() const { return lsfg4_mode != PipelineMode::Off || lsfg5_mode != PipelineMode::Off; }
};

// Known RT_RCDATA SHA-256 inventory verified from Lossless.dll 3.2.2.0
inline constexpr std::array<KnownShaderEntry, 36> kKnownShaders = {{
    // LS1_P Presets 0..4 (IDs 141..145)
    {141, ShaderRole::LS1_Perf_P1, 0, "d82efb0cff85c01c43b3d6f192993732f47cfeb04d2fb9727d8b7e88b60e2130", "LS1_P_P1_Preset0"},
    {142, ShaderRole::LS1_Perf_P1, 1, "827add1e6cd0e5bd9a3d0ccf994225f152860a522f331643ac4f243cfa516035", "LS1_P_P1_Preset1"},
    {143, ShaderRole::LS1_Perf_P1, 2, "001829fd14faca2248e4ccd3c2aab5f0811e78cf75f22b1900a8cbb15953ea16", "LS1_P_P1_Preset2"},
    {144, ShaderRole::LS1_Perf_P1, 3, "922f7fe23c875ffea97507f155a99f97126e289f44340db20906bc8ec05ffee6", "LS1_P_P1_Preset3"},
    {145, ShaderRole::LS1_Perf_P1, 4, "68e6527d3b34f39fa5ba0131929873d2d0d382f0649855f47b4ac64d627ec9e1", "LS1_P_P1_Preset4"},

    // LS1 Shared Final Reconstruction Pass (ID 146)
    {146, ShaderRole::LS1_Shared_Reconstruct, 0, "f8fdce19dd6de617b72f5ea04111f09e69df1203bbf35824fde15481a73b7b52", "LS1_Shared_Pass4"},

    // LS1 Balanced Presets 0..4 (IDs 147..161)
    {147, ShaderRole::LS1_Balanced_P1, 0, "6fa23d9f36684b514e3e0075e9d81d1ec23a69201528cf16cf56b1d6cbff1f58", "LS1_P1_Preset0"},
    {148, ShaderRole::LS1_Balanced_P2, 0, "1d9ec8ad4d1760a816a0802a7e7d088170ebf2333fafeb6cd09e082776ad337e", "LS1_P2_Preset0"},
    {149, ShaderRole::LS1_Balanced_P3, 0, "6abb738297b5e33518879ce4ba79ae33db72cfb4b599410886bab5174f002715", "LS1_P3_Preset0"},
    {150, ShaderRole::LS1_Balanced_P1, 1, "d633300506dfcb62c9e84f1318d08742f1425e28006118483fd5646b931d1473", "LS1_P1_Preset1"},
    {151, ShaderRole::LS1_Balanced_P2, 1, "ad3766aad226c3a6669afc75b86d2bd550a527465902fa5b8783ecfcc36f06f0", "LS1_P2_Preset1"},
    {152, ShaderRole::LS1_Balanced_P3, 1, "e1385c900e936584f3d265687ec9ac08658b084ee4b9ef8bbfc1112ca4c00d4a", "LS1_P3_Preset1"},
    {153, ShaderRole::LS1_Balanced_P1, 2, "463a4212b2d13238a30efe54c6d37a5922da23a636282e451fd29d6a3ee12e1a", "LS1_P1_Preset2"},
    {154, ShaderRole::LS1_Balanced_P2, 2, "2868d084135e5c0735021afddfaee926694cf929492d8fdb1490b42d1c1eaae0", "LS1_P2_Preset2"},
    {155, ShaderRole::LS1_Balanced_P3, 2, "8dbd1fc602b422ab4b84f586c30203134a4e8abca9fb54b43e486a52e24cc6f9", "LS1_P3_Preset2"},
    {156, ShaderRole::LS1_Balanced_P1, 3, "b09799ffcd2ec886a073de49bb39fbd909d14a28a5b7d7aec5a6d591ab2fbbf1", "LS1_P1_Preset3"},
    {157, ShaderRole::LS1_Balanced_P2, 3, "49d20439c3e2cdb434c4259db5cd0a75cf2209e7eae32e13e099941d4aa56d64", "LS1_P2_Preset3"},
    {158, ShaderRole::LS1_Balanced_P3, 3, "234b0d523856ad33cee780ec7b36f0e514c0f36fb4332765ec35aafa86d1cf90", "LS1_P3_Preset3"},
    {159, ShaderRole::LS1_Balanced_P1, 4, "98c341dd650b578ab1709190763680a366d9f3549ec031a4145282b088a986a6", "LS1_P1_Preset4"},
    {160, ShaderRole::LS1_Balanced_P2, 4, "66e2ef6a3411ea2271097454dd4acf40cca6d428445888f1c25859885ca89612", "LS1_P2_Preset4"},
    {161, ShaderRole::LS1_Balanced_P3, 4, "cc7acfd3b54eacd768f8726016c725d41b453a45e2bb7256a6ae9b78406749f8", "LS1_P3_Preset4"},

    // LSFG3 Shared Helpers (254..256)
    {254, ShaderRole::LSFG3_Shared_Crop,        0, "214a8ad496c0ffff58e9739d4be085a450d82eaaf23e2ad21dea8b251872880f", "LSFG3_CropCopy"},
    {255, ShaderRole::LSFG3_Shared_LumaPyramid, 0, "17d069a52fb2b438ceddaa0c118edd78cccb6925215fc12e23e787f3ae78169c", "LSFG3_LumaPyramidSPD"},
    {256, ShaderRole::LSFG3_Shared_WarpSynth,   0, "3af0031e97f43a9372c23749ebbbe91506119268d84e869ba715ffe71bb9d45a", "LSFG3_SoftmaxWarp"},

    // LSFG3 Balanced verified key CNN shaders
    {257, ShaderRole::LSFG3_Flow_Init,           0, "24eb1c9f7bcedce5b16596682385e23ba5721d1ff5cef8b369ab025a01241132", "LSFG3_Bal_FlowInit"},
    {258, ShaderRole::LSFG3_Flow_Refine,         0, "aed7dae0845755397e6c9185a1a0488efe7daadfd4bbff088b1e6190e3ca51c3", "LSFG3_Bal_FlowRefine"},
    {262, ShaderRole::LSFG3_Flow_UIAtten,        0, "2617086cc03e57cc9149a2bcc36450675e2c69d792b21ab631a7f39cf2d0f989", "LSFG3_Bal_FlowUIAtten"},
    {267, ShaderRole::LSFG3_Feat_Entry,          0, "106cb82e5a5cc9343b7acf20a27d3e507c3d849169bb433056dd0af8cb6c61ed", "LSFG3_Bal_FeatEntry"},
    {274, ShaderRole::LSFG3_Flow_Refine,         0, "34ba265e1e3689878fc04c64df2ecc0edf6deeee5db865849bfbdc45d25ec7b9", "LSFG3_Bal_FlowOut"},
    {275, ShaderRole::LSFG3_UI_Entry,            0, "0570693ada6c8db8fb14ce0f8f96ee429e27954c085ae2c98c4a0490efdc19b6", "LSFG3_Bal_UIEntry"},
    {279, ShaderRole::LSFG3_UI_ThresholdPyramid, 0, "aee86e86c2e1af6f94e64a62a1f787b109711a4865412f104eabf9c55178200a", "LSFG3_Bal_UIPyramid"},

    // LSFG3 Performance key CNN entries (hashes verified via runtime RT_RCDATA scan when Lossless.dll is loaded)
    {280, ShaderRole::LSFG3_Flow_Init,           1, nullptr, "LSFG3_Perf_FlowInit"},
    {290, ShaderRole::LSFG3_Feat_Entry,          1, nullptr, "LSFG3_Perf_FeatEntry"},
    {298, ShaderRole::LSFG3_UI_Entry,            1, nullptr, "LSFG3_Perf_UIEntry"},
    {302, ShaderRole::LSFG3_UI_ThresholdPyramid, 1, nullptr, "LSFG3_Perf_UIPyramid"},
    {0,   ShaderRole::Unknown,                   0, nullptr, nullptr}
}};

// Implemented in src/mod_hooks.cpp
std::array<uint8_t, 32> ComputeSha256(std::span<const uint8_t> bytes);
std::string Sha256ToHex(const std::array<uint8_t, 32>& digest);
const KnownShaderEntry* ClassifyDxbcShader(std::span<const uint8_t> bytecode);
bool IsValidDxbcHeader(std::span<const uint8_t> bytecode);
ModConfig LoadModConfigFromIni(std::wstring_view ini_path);
void LogMessage(const wchar_t* level, const wchar_t* fmt, ...);
// %LOCALAPPDATA%\LS2LSFG4 (or LS2LSFG4_DATA_DIR): logs, telemetry, shader cache.
std::wstring ModDataDirectory();

// Lossless_ori.dll's cursor thread (FUN_18002cc70, REA/Ghidra) re-applies ClipCursor(&scaled_rect)
// every 100 ms when "Clip Cursor" is enabled, overwriting a game's own cursor lock (e.g. the 1x1
// clip used while holding the right mouse button to rotate the camera). Returns true when the
// current clip is such a point lock lying inside the rect Lossless Scaling wants to apply.
bool IsGamePointCursorLock(const RECT& current_clip, const RECT& requested_clip, const RECT& virtual_screen);

} // namespace lsmod
