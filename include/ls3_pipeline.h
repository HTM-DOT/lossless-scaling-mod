#pragma once

#include <d3d11_1.h>
#include <wrl/client.h>

#include <cstdint>
#include <mutex>
#include <string>

#include "lossless_types.h"
#include "ls3_weights.h"

namespace lsmod {

// [LS3] settings, filled from ModConfig by ModHooks.
struct Ls3Config {
    float detail_strength = 1.0f;    // [LS3] DetailStrength (0..2)
    uint32_t tier = 0;               // [LS3] Tier: 0 auto, 1 eco, 2 ultra
    bool neutral_bilinear = false;   // [LS3] DebugMode=ls1_bilinear
    float temporal_strength = 0.85f; // [LS3] TemporalStrength (0..1, history weight on real frames)
    float anti_pump_strength = 0.45f; // [LS3] AntiPumpStrength (0..1, read-only history on sub-frames)
    float chroma_clarity = 0.06f;    // [LS3] ChromaClarity (0..0.25)
    std::wstring weights_file;       // [LS3] WeightsFile, relative to the shader directory (empty = built-in)
};

// b1 parameter block (spec 7.1).
struct alignas(16) LS3ParamsCB {
    float InvScaleX;
    float InvScaleY;
    float PsfSigmaSq;
    float PresetDetailGain;
    float TemporalStrength;
    float AntiPumpStrength;
    float ChromaClarity;
    float HdrPeakScale;
    uint32_t FrameIndex;
    uint32_t ModeFlags; // see kLs3Flag*
    uint32_t HalfWidth;
    uint32_t HalfHeight;
};
static_assert(sizeof(LS3ParamsCB) == 48, "LS3ParamsCB must be 48 bytes");

// ModeFlags bits (spec 7.1 bits 0..5, then this implementation's additions).
constexpr uint32_t kLs3FlagReal = 1u;
constexpr uint32_t kLs3FlagUltra = 2u;
constexpr uint32_t kLs3FlagNeutral = 4u;
constexpr uint32_t kLs3FlagResetHistory = 8u;
constexpr uint32_t kLs3FlagNeural = 64u;       // a valid weight pack for the active tier is bound at b2
constexpr uint32_t kLs3FlagHistory = 128u;     // history textures bound (temporal or anti-pump > 0)
constexpr uint32_t kLs3PhaseShift = 8u;        // bits 8..15: sub-frame phase * 255

// LS3 (NGK-TSR) upscaler: skips LS1's CNN passes and replaces Shader 146 with
//   real frame: A0 CoarsePyramid -> A1 ContextAndMotion -> [ContextNet] -> B PredictKernelField -> C TSR
//   sub-frame : B PredictKernelField -> C TSR (last real motion x phase, history read-only)
// Skipping is latched per frame at P1 (spec 5.1): a frame that skipped P1 never reaches the
// original 146; a late failure at 146 falls back to CS_LS3_NeutralBilinear and resets history.
class LS3Pipeline {
public:
    explicit LS3Pipeline(const Ls3Config& config = {});

    bool InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir);
    // Records the shader directory only. Shaders and textures are then built on the first LS1 P1 of the
    // device that actually dispatches it, so a device Lossless.dll merely creates never rebuilds them.
    void SetShaderDirectory(const std::wstring& shader_dir);
    void OnResize();
    void Shutdown();

    // ModHooks calls this for every LSFG synthesis dispatch (Shader 256, one per generated frame) seen
    // while LS3 is active: the next upscaled frame is then an LSFG sub-frame. lsfg4 = the mod's LSFG 4 /
    // LSFG 5 pipeline runs (vanilla LSFG 3.1 sub-frames get no anti-pump history, per spec).
    void NoteSynthesisDispatch(bool lsfg4);

    bool TryInterceptDispatch(ID3D11DeviceContext* ctx, const TrackedShader& shader_info, UINT tg_x, UINT tg_y,
                              UINT tg_z);

    bool IsReady() const { return shaders_compiled_; }
    bool LastFrameSkippedLs1() const { return last_skipped_; }
    bool LastFrameUsedNeutral() const { return last_neutral_; }
    bool LastFrameWasSynthetic() const { return last_synth_; }
    uint32_t LastModeFlags() const { return last_flags_; }
    bool NeuralLoaded() const { return weights_cb_ != nullptr; }
    ID3D11Texture2D* KernelField0ForTesting() const { return kf0_tex_.Get(); }
    ID3D11Texture2D* KernelField1ForTesting() const { return kf1_tex_.Get(); }
    ID3D11Texture2D* MotionForTesting() const { return motion_[last_real_idx()].tex.Get(); }
    ID3D11Texture2D* HistoryForTesting() const { return hist_[last_real_idx()].tex.Get(); }

    void SetConfigForTesting(const Ls3Config& config);
    void ForceLateFailureForTesting(bool fail);
    // Replaces the loaded weight pack (nullptr = none) on the current device.
    bool SetWeightsForTesting(const Ls3WeightPack* pack);
    // Bench only: timestamp queries ended before A0 and after A0, A1, ContextNet, B and C of the
    // next full frames (null entries and skipped passes are not ended). nullptr turns it off.
    void SetPassTimestampsForTesting(ID3D11Query* const* q6);

private:
    struct Tex {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> uav;
        void Reset() { uav.Reset(); srv.Reset(); tex.Reset(); }
    };

    bool InitializeDeviceUnlocked(ID3D11Device* device);
    bool MakeTexUnlocked(uint32_t w, uint32_t h, DXGI_FORMAT fmt, Tex& t);
    bool EnsureResourcesUnlocked(uint32_t w, uint32_t h);
    bool EnsureHistoryUnlocked(uint32_t w, uint32_t h, uint32_t hdr_mode);
    void ResetResourcesUnlocked();
    void ShutdownUnlocked();
    void LoadWeightsUnlocked();
    bool UploadWeightsUnlocked(const Ls3WeightPack& pack);
    bool UpdateParamsUnlocked(ID3D11DeviceContext* ctx, uint32_t flags, float temporal, float anti_pump);
    uint32_t last_real_idx() const { return idx_ ^ 1u; }

    Ls3Config config_{};
    std::wstring shader_dir_;
    mutable std::mutex mutex_;

    bool shaders_compiled_ = false;
    // Device whose shader compile failed: never retried from the per-frame path (a failed D3DCompile
    // of the whole file every frame took the game to ~2 fps). InitializeDevice clears it.
    ID3D11Device* compile_failed_device_ = nullptr;
    bool is_intel_ = false;
    bool skip_ls1_ = false;  // latched at P1 for the current frame
    bool perf_hint_ = false; // native Performance toggle -> Eco under Tier=auto
    bool last_skipped_ = false;
    bool last_neutral_ = false;
    bool last_synth_ = false;
    uint32_t last_flags_ = 0;
    bool force_late_failure_ = false;
    ID3D11Query* pass_ts_[6] = {};
    uint8_t frame_preset_ = 0;
    uint32_t frame_index_ = 0;
    uint32_t res_w_ = 0;
    uint32_t res_h_ = 0;

    // Real / sub-frame classification (spec 5.3.3).
    uint32_t pending_synth_ = 0;       // synthesis dispatches not yet matched to an upscaled frame
    bool pending_lsfg4_ = false;
    bool frame_synth_ = false;         // latched at P1
    bool frame_synth_lsfg4_ = false;
    uint32_t synth_since_real_ = 0;    // k of the current sub-frame
    uint32_t last_interval_synth_ = 1; // sub-frames between the last two real frames (N - 1)
    uint32_t consecutive_synth_ = 0;
    bool adaptive_guard_ = false;      // >= 4 consecutive sub-frames: pure spatial until a real frame

    // Ping-pong state: real frames write [idx_] and read [idx_ ^ 1], then flip.
    uint32_t idx_ = 0;
    bool history_valid_ = false; // [idx_ ^ 1] holds a real frame of this size
    uint32_t hist_w_ = 0;
    uint32_t hist_h_ = 0;
    uint32_t hist_mode_ = 0xFFFFFFFFu;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_neutral_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_coarse_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_motion_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_context_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_predict_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_reconstruct_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> params_cb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> weights_cb_;
    uint32_t weights_tier_ = 0; // 1 Eco, 2 Ultra, 0 none
    Microsoft::WRL::ComPtr<ID3D11SamplerState> linear_clamp_sampler_;

    // Input-resolution kernel field (spec 5.4): R10G10B10A2_UNORM + R8G8B8A8_SNORM.
    Microsoft::WRL::ComPtr<ID3D11Texture2D> kf0_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> kf0_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> kf0_uav_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> kf1_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> kf1_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> kf1_uav_;
    Tex coarse_[2];  // RGBA16F 1/4: offset to prev (quarter px), residual, quarter luma
    Tex half_[2];    // R16F 1/2 luma
    Tex motion_[2];  // RGBA16F 1/2: v (input px), conf, h_static
    Tex context_[4]; // RGBA8_SNORM 1/2 (Eco uses 2)
    Tex hist_[2];    // output-texture-sized history (R10G10B10A2 sqrt SDR, RGBA16F HDR)
};

} // namespace lsmod
