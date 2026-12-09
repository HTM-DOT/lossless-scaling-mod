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
//    Variants (Steam build): CS_LSFG4_SmoothFlow pre-filters the flow pair (t2/t3) once per frame,
//    CS_LSFG4_SynthesisFast skips the per-pixel extras when they are off, and
//    CS_LSFG4_SynthesisFastHalf reads half-res luma copied from LSFG 3.1's luma pyramid
//    (Shader role LSFG3_Shared_LumaPyramid, replaced by CS_LSFG4_LumaPyramid off Intel).
// 2. Replaces LSFG3::InterpolateFrame's (0x180021940) per-frame CreateBuffer(0x30) churn with a
//    ring of D3D11_USAGE_DYNAMIC buffers updated via MAP_WRITE_DISCARD. A slot is only reused when
//    the mod holds its last reference, so long-lived 48-byte CBs (e.g. LS1::CreateConstantBuffer,
//    0x18001dd80, which has the identical descriptor) are never overwritten.
class LSFG4Pipeline {
public:
    explicit LSFG4Pipeline(const ModConfig& config);
    ~LSFG4Pipeline() = default;

    bool InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir);
    void OnResize();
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
    uint64_t SceneCutDispatchCount() const { return scene_cut_dispatch_count_; }
    uint64_t LumaPyramidDispatchCount() const { return luma_pyramid_count_; }
    uint64_t FastHalfDispatchCount() const { return fast_half_count_; }

    // Test helpers: run the passes directly with caller-bound t0..t4 / s0 / s1 / u0 / b0 state.
    bool RunSceneCutForTesting(ID3D11DeviceContext* ctx, float* out_cut);
    // Dumps the next `frames` synthesis dispatches into `dir` (what Ctrl+Shift+F10 does in game).
    void RequestTruthCaptureForTesting(const std::wstring& dir);
    void RequestDumpForTesting(const std::wstring& dir, int frames);
    void SetParamsForTesting(float consistency_weight, float scene_cut_threshold, float occlusion_fallback, float logit_smoothing = 0.0f, float flow_smoothing = 0.0f);

private:
    bool InitializeDeviceUnlocked(ID3D11Device* device);
    void ShutdownUnlocked();
    bool UpdateParamsBuffer(ID3D11DeviceContext* ctx, bool pre_smoothed);
    void DispatchSceneCut(ID3D11DeviceContext* ctx);
    bool InterceptLumaPyramidUnlocked(ID3D11DeviceContext* ctx, UINT tg_x, UINT tg_y, UINT tg_z);
    bool EnsureSmoothFlowResourcesUnlocked(ID3D11Device* device, UINT width, UINT height);
    void ResetSmoothFlowResourcesUnlocked();
    void ResetLumaHalfCacheUnlocked();
    void PollDumpHotkeyUnlocked();
    void DumpSynthesisUnlocked(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* raw_flow_a,
                               ID3D11ShaderResourceView* raw_flow_b, bool smoothed);

    // Half-res R8 copy of one luma pyramid level, keyed by the frame it was built from.
    struct LumaHalfSlot {
        ID3D11Resource* source = nullptr; // identity only, never dereferenced
        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        UINT width = 0;
        UINT height = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    };
    ID3D11ShaderResourceView* FindLumaHalf(ID3D11Resource* frame, UINT width, UINT height) const;

    ModConfig config_{};
    std::wstring shader_dir_;
    mutable std::mutex mutex_;

    bool shaders_compiled_ = false;
    bool params_dirty_ = true;
    bool params_pre_smoothed_ = false;
    bool luma_pyramid_replace_ = false; // CS_LSFG4_LumaPyramid only off Intel
    bool luma_pyramid_seen_ = false;
    bool scene_cut_dirty_ = true;
    ID3D11Resource* last_cut_frame0_ = nullptr; // identity only
    ID3D11Resource* last_cut_frame1_ = nullptr;

    static constexpr size_t kRingSize = 32;
    std::array<Microsoft::WRL::ComPtr<ID3D11Buffer>, kRingSize> dynamic_cb_ring_;
    Microsoft::WRL::ComPtr<ID3D11Device> ring_device_;
    size_t ring_cursor_ = 0;
    uint64_t recycled_cb_count_ = 0;
    uint64_t synth_dispatch_count_ = 0;
    uint64_t scene_cut_dispatch_count_ = 0;
    uint64_t luma_pyramid_count_ = 0;
    uint64_t fast_half_count_ = 0;

    // Flow capture (Ctrl+Shift+F10): inputs/outputs of the next kDumpFrames synthesis dispatches.
    static constexpr int kDumpFrames = 8;
    bool dump_key_down_ = false;
    int dump_left_ = 0;
    int dump_index_ = 0;
    static constexpr int kMaxAutoDumps = 40;
    // Ground-truth capture (timed FlowCapture): the Crop (254) of real frame f1 is overwritten with
    // f0, so LS interpolates f0 -> f2 and the held-back f1 is the true mid frame (truth.dds).
    enum class Truth { Idle, Arm, Hold, Wait, Dump };
    Truth truth_ = Truth::Idle;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> truth_prev_, truth_mid_;
    DXGI_FORMAT truth_format_ = DXGI_FORMAT_UNKNOWN;
    UINT truth_mip_ = 0;
    bool InterceptCropUnlocked(ID3D11DeviceContext* ctx, UINT tg_x, UINT tg_y, UINT tg_z);
    void DumpTruthMidUnlocked(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs256, ID3D11ShaderResourceView* raw_flow_a,
                              ID3D11ShaderResourceView* raw_flow_b, UINT tg_x, UINT tg_y, UINT tg_z);
    int auto_dumps_ = 0;
    ULONGLONG next_auto_dump_ms_ = 0;
    void StartDumpUnlocked(int frames);
    std::wstring dump_dir_;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_synthesis_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_synthesis_fast_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_synthesis_fast_half_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_luma_pyramid_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_scene_cut_;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> cs_smooth_flow_;

    std::array<LumaHalfSlot, 2> luma_half_{};
    size_t luma_half_cursor_ = 0;

    // Smoothed flow pair written by CS_LSFG4_SmoothFlow (u0/u1), then bound as t2/t3.
    std::array<Microsoft::WRL::ComPtr<ID3D11Texture2D>, 2> smooth_tex_;
    std::array<Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>, 2> smooth_srv_;
    std::array<Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView>, 2> smooth_uav_;
    UINT smooth_width_ = 0;
    UINT smooth_height_ = 0;
    Microsoft::WRL::ComPtr<ID3D11Buffer> params_cb_;

    // 1-element R32_FLOAT scene-cut flag written by CS_LSFG4_SceneCut, read by CS_LSFG4_Synthesis.
    Microsoft::WRL::ComPtr<ID3D11Buffer> scene_cut_buf_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> scene_cut_srv_;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> scene_cut_uav_;
};

} // namespace lsmod
