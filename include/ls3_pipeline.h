#pragma once

#include <d3d11_1.h>
#include <wrl/client.h>

#include <cstdint>
#include <mutex>
#include <string>

#include "lossless_types.h"

namespace lsmod {

// [LS3] settings. Kept here (not in ModConfig) until the Phase 3 hookup wires the INI and UI.
struct Ls3Config {
    float detail_strength = 1.0f;  // [LS3] DetailStrength (0..2)
    uint32_t tier = 0;             // [LS3] Tier: 0 auto, 1 eco, 2 ultra
    bool neutral_bilinear = false; // [LS3] DebugMode=ls1_bilinear
};

// b1 parameter block (spec 7.1). Fields the spatial slice does not read stay zero.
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
    uint32_t ModeFlags; // bit0 real frame, bit1 Ultra, bit2 neutral, bit3 reset history, bits4..5 HdrMode
    uint32_t HalfWidth;
    uint32_t HalfHeight;
};
static_assert(sizeof(LS3ParamsCB) == 48, "LS3ParamsCB must be 48 bytes");

// LS3 spatial upscaler (spec slice 1): skips LS1's CNN passes and replaces Shader 146 with
// CS_LS3_PredictKernelField (input res) + CS_LS3_ContinuousReconstruct (output res).
// Skipping is latched per frame at P1 (spec 5.1): a frame that skipped P1 never reaches the
// original 146; a late failure at 146 falls back to CS_LS3_NeutralBilinear.
class LS3Pipeline {
public:
    explicit LS3Pipeline(const Ls3Config& config = {});

    bool InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir);
    // Records the shader directory only. Shaders and textures are then built on the first LS1 P1 of the
    // device that actually dispatches it, so a device Lossless.dll merely creates never rebuilds them.
    void SetShaderDirectory(const std::wstring& shader_dir);
    void OnResize();
    void Shutdown();

    bool TryInterceptDispatch(ID3D11DeviceContext* ctx, const TrackedShader& shader_info, UINT tg_x, UINT tg_y,
                              UINT tg_z);

    bool IsReady() const { return shaders_compiled_; }
    bool LastFrameSkippedLs1() const { return last_skipped_; }
    bool LastFrameUsedNeutral() const { return last_neutral_; }
    ID3D11Texture2D* KernelField0ForTesting() const { return kf0_tex_.Get(); }

    void SetConfigForTesting(const Ls3Config& config);
    void ForceLateFailureForTesting(bool fail);

private:
    bool InitializeDeviceUnlocked(ID3D11Device* device);
    bool EnsureResourcesUnlocked(uint32_t w, uint32_t h);
    void ResetResourcesUnlocked();
    void ShutdownUnlocked();
    bool UpdateParamsUnlocked(ID3D11DeviceContext* ctx, uint32_t hdr_mode);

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
    bool force_late_failure_ = false;
    uint8_t frame_preset_ = 0;
    uint32_t frame_index_ = 0;
    uint32_t res_w_ = 0;
    uint32_t res_h_ = 0;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_neutral_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_predict_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_reconstruct_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> params_cb_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> linear_clamp_sampler_;

    // Input-resolution kernel field (spec 5.4): R10G10B10A2_UNORM + R8G8B8A8_SNORM.
    Microsoft::WRL::ComPtr<ID3D11Texture2D> kf0_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> kf0_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> kf0_uav_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> kf1_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> kf1_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> kf1_uav_;
};

} // namespace lsmod
