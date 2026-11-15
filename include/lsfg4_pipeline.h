#pragma once

#include <d3d11_1.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

#include "lossless_types.h"

namespace lsmod {

// LSFG 4 Frame Generation (active only when the profile selects "LSFG 4", or Mode=replace):
// 1. Replaces LSFG 3.1 Shader 256 with CS_LSFG4_Synthesis, which keeps Shader 256's exact
//    binding contract and softmax warp but adds a bidirectional consistency penalty and a
//    scene-cut guard (CS_LSFG4_SceneCut) against "teleporting" interpolations.
// 2. Replaces LSFG3::InterpolateFrame's (0x180021940) per-frame CreateBuffer(0x30) churn with a
//    ring of D3D11_USAGE_DYNAMIC buffers updated via MAP_WRITE_DISCARD. A slot is only reused when
//    the mod holds its last reference, so long-lived 48-byte CBs (e.g. LS1::CreateConstantBuffer,
//    0x18001dd80, which has the identical descriptor) are never overwritten.
class LSFG4Pipeline {
public:
    explicit LSFG4Pipeline(const ModConfig& config);
    ~LSFG4Pipeline() = default;

    bool InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir);
    void OnResize() {}
    void Shutdown();

    bool TryReuseDynamicConstantBuffer(
        ID3D11Device* device,
        const D3D11_BUFFER_DESC* desc,
        const D3D11_SUBRESOURCE_DATA* initial_data,
        ID3D11Buffer** out_buffer);

    bool TryInterceptDispatch(
        ID3D11DeviceContext* ctx,
        const TrackedShader& shader_info,
        UINT tg_x,
        UINT tg_y,
        UINT tg_z);

    bool IsReady() const { return shaders_compiled_; }
    uint64_t RecycledBufferCount() const { return recycled_cb_count_; }
    uint64_t SynthesisDispatchCount() const { return synth_dispatch_count_; }

    // Test helpers: run the passes directly with caller-bound t0..t4 / s0 / s1 / u0 / b0 state.
    bool RunSceneCutForTesting(ID3D11DeviceContext* ctx, float* out_cut);
    void SetParamsForTesting(float consistency_weight, float scene_cut_threshold, float occlusion_fallback, float logit_smoothing = 0.0f, float flow_smoothing = 0.0f);

private:
    bool InitializeDeviceUnlocked(ID3D11Device* device);
    void ShutdownUnlocked();
    bool UpdateParamsBuffer(ID3D11DeviceContext* ctx);
    void DispatchSceneCut(ID3D11DeviceContext* ctx);

    ModConfig config_{};
    std::wstring shader_dir_;
    mutable std::mutex mutex_;

    bool shaders_compiled_ = false;
    bool params_dirty_ = true;

    static constexpr size_t kRingSize = 32;
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> dynamic_cb_ring_;
    Microsoft::WRL::ComPtr<ID3D11Device> ring_device_;
    size_t ring_cursor_ = 0;
    uint64_t recycled_cb_count_ = 0;
    uint64_t synth_dispatch_count_ = 0;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_synthesis_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_scene_cut_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> params_cb_;

    // 1-element R32_FLOAT scene-cut flag written by CS_LSFG4_SceneCut, read by CS_LSFG4_Synthesis.
    Microsoft::WRL::ComPtr<ID3D11Buffer> scene_cut_buf_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> scene_cut_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> scene_cut_uav_;
};

} // namespace lsmod
