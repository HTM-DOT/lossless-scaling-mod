#pragma once

#include <d3d11_1.h>
#include <wrl/client.h>

#include <cstdint>
#include <mutex>
#include <string>

#include "lossless_types.h"

namespace lsmod {

// LS2 Upscaling Pipeline (active only when the profile selects "LS2", or Mode=replace).
// - Detail residual: either LS1's own trained CNN passes run untouched (Balanced: 147..161,
//   Performance: 141..145) or the single fused TGSM pass CS_LS2_FusedDetail replaces them.
// - Shader 146 is replaced by CS_LS2_Reconstruct: LS1-exact colour/geometry reconstruction plus
//   edge-tangent anti-aliasing, deringing and optional sharpening.
class LS2Pipeline {
public:
    explicit LS2Pipeline(const ModConfig& config);
    ~LS2Pipeline() = default;

    bool InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir);
    bool EnsureResources(ID3D11Device* device, uint32_t in_width, uint32_t in_height);
    void OnResize();
    void Shutdown();

    bool TryInterceptDispatch(
        ID3D11DeviceContext* ctx,
        const TrackedShader& shader_info,
        UINT tg_x,
        UINT tg_y,
        UINT tg_z);

    bool IsReady() const { return shaders_compiled_; }
    bool LastFrameUsedFusedDetail() const { return frame_uses_fused_; }
    ID3D11ShaderResourceView* ResidualSrv() const { return residual_srv_.Get(); }

    // Test hook: override the shader parameters (AA, deringing, ...) without an INI file.
    void SetParamsForTesting(float sharpness, float deringing, float antialiasing, float detail_strength);
    void SetDetailSourceForTesting(Ls2DetailSource source);
    void SetUpscaleModeForTesting(uint32_t mode);
    uint64_t ReconstructCount() const { return reconstruct_count_; }

private:
    bool InitializeDeviceUnlocked(ID3D11Device* device);
    bool EnsureResourcesUnlocked(ID3D11Device* device, uint32_t in_width, uint32_t in_height);
    bool EnsureAaResourcesUnlocked(uint32_t w, uint32_t h, bool hdr);
    bool RunEdgeAaUnlocked(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* input, uint32_t w, uint32_t h);
    void ResetAaResourcesUnlocked();
    void ResetResourcesUnlocked();
    void ShutdownUnlocked();
    bool UpdateParamsBuffer(ID3D11DeviceContext* ctx, float detail_gain);
    bool UseFusedFor(ShaderRole role) const;

    ModConfig config_{};
    std::wstring shader_dir_;
    mutable std::mutex mutex_;

    bool shaders_compiled_ = false;
    bool has_fresh_residual_ = false;
    bool frame_uses_fused_ = false;
    bool frame_aa_ran_ = false;
    uint64_t reconstruct_count_ = 0;
    uint8_t frame_preset_ = 0;
    uint32_t cached_in_w_ = 0;
    uint32_t cached_in_h_ = 0;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_fused_detail_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_reconstruct_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_edge_aa_;

    // Input-resolution anti-aliased copy of LS's input (CS_LS2_EdgeAA output).
    Microsoft::WRL::ComPtr<ID3D11Texture2D> aa_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> aa_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> aa_uav_;
    uint32_t aa_w_ = 0;
    uint32_t aa_h_ = 0;
    DXGI_FORMAT aa_fmt_ = DXGI_FORMAT_UNKNOWN;
    Microsoft::WRL::ComPtr<ID3D11Buffer> params_cb_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> linear_clamp_sampler_;

    // (2*InW) x (2*InH) R16G16_FLOAT fused residual (.x luma delta, .y edge magnitude)
    Microsoft::WRL::ComPtr<ID3D11Texture2D> residual_tex_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> residual_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> residual_uav_;
};

} // namespace lsmod
