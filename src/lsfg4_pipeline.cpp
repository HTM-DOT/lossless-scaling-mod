#include "lsfg4_pipeline.h"

#include "mod_hooks.h"

#include <algorithm>
#include <cstring>

namespace lsmod {

extern HRESULT CallOrigCreateBuffer(
    ID3D11Device* device,
    const D3D11_BUFFER_DESC* desc,
    const D3D11_SUBRESOURCE_DATA* init,
    ID3D11Buffer** out_buf);

extern void CallOrigDispatch(
    ID3D11DeviceContext* ctx,
    UINT x,
    UINT y,
    UINT z);

namespace {

// Reference count of a COM object without changing it (AddRef + Release).
ULONG PeekRefCount(IUnknown* obj) {
    obj->AddRef();
    return obj->Release();
}

} // namespace

LSFG4Pipeline::LSFG4Pipeline(const ModConfig& config)
    : config_(config) {}

bool LSFG4Pipeline::InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir) {
    if (!device) {
        return false;
    }
    std::lock_guard lock(mutex_);
    shader_dir_ = shader_dir;
    if (shaders_compiled_ && device_.Get() == device) {
        return true;
    }
    return InitializeDeviceUnlocked(device);
}

bool LSFG4Pipeline::InitializeDeviceUnlocked(ID3D11Device* device) {
    ShutdownUnlocked();
    device_ = device;

    const std::wstring hlsl_path = shader_dir_ + L"\\lsfg4_interpolate.hlsl";
    HRESULT hr = ModHooks::CompileComputeShaderFromFile(
        device, hlsl_path.c_str(), "CS_LSFG4_Synthesis", nullptr, cs_synthesis_.GetAddressOf());
    if (FAILED(hr)) {
        LogMessage(L"WARN", L"LSFG4: failed compiling CS_LSFG4_Synthesis (0x%08X); LSFG 3.1 fallback.", hr);
        return false;
    }
    hr = ModHooks::CompileComputeShaderFromFile(
        device, hlsl_path.c_str(), "CS_LSFG4_SceneCut", nullptr, cs_scene_cut_.GetAddressOf());
    if (FAILED(hr)) {
        LogMessage(L"WARN", L"LSFG4: failed compiling CS_LSFG4_SceneCut (0x%08X); LSFG 3.1 fallback.", hr);
        cs_synthesis_.Reset();
        return false;
    }

    D3D11_BUFFER_DESC params_desc{};
    params_desc.ByteWidth = sizeof(LSFG4ParamsCB);
    params_desc.Usage = D3D11_USAGE_DYNAMIC;
    params_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    params_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(CallOrigCreateBuffer(device, &params_desc, nullptr, params_cb_.GetAddressOf()))) {
        return false;
    }

    D3D11_BUFFER_DESC cut_desc{};
    cut_desc.ByteWidth = 16;
    cut_desc.Usage = D3D11_USAGE_DEFAULT;
    cut_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    const float zeros[4] = {};
    D3D11_SUBRESOURCE_DATA cut_init{zeros, 0, 0};
    if (FAILED(CallOrigCreateBuffer(device, &cut_desc, &cut_init, scene_cut_buf_.GetAddressOf()))) {
        return false;
    }
    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
    srvd.Format = DXGI_FORMAT_R32_FLOAT;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    srvd.Buffer.FirstElement = 0;
    srvd.Buffer.NumElements = 1;
    D3D11_UNORDERED_ACCESS_VIEW_DESC uavd{};
    uavd.Format = DXGI_FORMAT_R32_FLOAT;
    uavd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uavd.Buffer.FirstElement = 0;
    uavd.Buffer.NumElements = 1;
    if (FAILED(device->CreateShaderResourceView(scene_cut_buf_.Get(), &srvd, scene_cut_srv_.GetAddressOf())) ||
        FAILED(device->CreateUnorderedAccessView(scene_cut_buf_.Get(), &uavd, scene_cut_uav_.GetAddressOf()))) {
        return false;
    }

    params_dirty_ = true;
    shaders_compiled_ = true;
    LogMessage(L"INFO", L"LSFG4: synthesis (Shader 256 contract) + scene-cut guard ready.");
    return true;
}

void LSFG4Pipeline::ShutdownUnlocked() {
    scene_cut_uav_.Reset();
    scene_cut_srv_.Reset();
    scene_cut_buf_.Reset();
    params_cb_.Reset();
    cs_scene_cut_.Reset();
    cs_synthesis_.Reset();
    device_.Reset();
    shaders_compiled_ = false;
}

void LSFG4Pipeline::Shutdown() {
    std::lock_guard lock(mutex_);
    ShutdownUnlocked();
    for (auto& slot : dynamic_cb_ring_) {
        slot.Reset();
    }
    ring_device_.Reset();
}

bool LSFG4Pipeline::TryReuseDynamicConstantBuffer(
    ID3D11Device* device,
    const D3D11_BUFFER_DESC* desc,
    const D3D11_SUBRESOURCE_DATA* initial_data,
    ID3D11Buffer** out_buffer) {
    if (!config_.Lsfg4Possible() || !device || !desc || !initial_data || !initial_data->pSysMem || !out_buffer) {
        return false;
    }
    // LSFG3::InterpolateFrame (0x180021940): ByteWidth 0x30, Usage 2 (DYNAMIC), BindFlags 4, CPU write.
    if (desc->ByteWidth != sizeof(LSFG3_CB) ||
        desc->BindFlags != D3D11_BIND_CONSTANT_BUFFER ||
        desc->Usage == D3D11_USAGE_STAGING ||
        desc->MiscFlags != 0) {
        return false;
    }

    std::lock_guard lock(mutex_);
    if (ring_device_.Get() != device) {
        // Never hand a buffer from another device to this device's context.
        for (auto& slot : dynamic_cb_ring_) {
            slot.Reset();
        }
        ring_device_ = device;
        ring_cursor_ = 0;
    }

    // Find a slot that nobody but the ring references any more (refcount == 1) or an empty slot.
    Microsoft::WRL::ComPtr<ID3D11Buffer>* chosen = nullptr;
    for (size_t probe = 0; probe < kRingSize; ++probe) {
        auto& slot = dynamic_cb_ring_[(ring_cursor_ + probe) % kRingSize];
        if (!slot || PeekRefCount(slot.Get()) == 1) {
            chosen = &slot;
            ring_cursor_ = (ring_cursor_ + probe + 1) % kRingSize;
            break;
        }
    }
    if (!chosen) {
        return false; // Every slot still in use: let Lossless.dll allocate normally.
    }

    if (!*chosen) {
        D3D11_BUFFER_DESC dyn_desc{};
        dyn_desc.ByteWidth = sizeof(LSFG3_CB);
        dyn_desc.Usage = D3D11_USAGE_DYNAMIC;
        dyn_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        dyn_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(CallOrigCreateBuffer(device, &dyn_desc, initial_data, chosen->GetAddressOf()))) {
            return false;
        }
    } else {
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> imm;
        device->GetImmediateContext(imm.GetAddressOf());
        if (!imm) {
            return false;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(imm->Map(chosen->Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            return false;
        }
        std::memcpy(mapped.pData, initial_data->pSysMem, sizeof(LSFG3_CB));
        imm->Unmap(chosen->Get(), 0);
    }

    ++recycled_cb_count_;
    return SUCCEEDED(chosen->CopyTo(out_buffer));
}

bool LSFG4Pipeline::UpdateParamsBuffer(ID3D11DeviceContext* ctx) {
    if (!params_dirty_) {
        return true;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!ctx || !params_cb_ || FAILED(ctx->Map(params_cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    LSFG4ParamsCB p{};
    p.ConsistencyWeight = config_.lsfg4_consistency_weight;
    p.SceneCutThreshold = config_.lsfg4_scene_cut_threshold;
    p.OcclusionFallback = config_.lsfg4_occlusion_fallback;
    p.LogitSmoothing = config_.lsfg4_logit_smoothing;
    p.FlowSmoothing = config_.lsfg4_flow_smoothing;
    std::memcpy(mapped.pData, &p, sizeof(p));
    ctx->Unmap(params_cb_.Get(), 0);
    params_dirty_ = false;
    return true;
}

void LSFG4Pipeline::DispatchSceneCut(ID3D11DeviceContext* ctx) {
    // CS_LSFG4_SceneCut reads the already-bound t0/t1/b0 and our b1; writes u0 = scene-cut flag.
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u0;
    ctx->CSGetUnorderedAccessViews(0, 1, orig_u0.GetAddressOf());
    // The flag buffer may still be bound as SRV t5 from the previous frame: unbind first.
    ID3D11ShaderResourceView* null_srv[] = {nullptr};
    ctx->CSSetShaderResources(5, 1, null_srv);

    ID3D11UnorderedAccessView* uav[] = {scene_cut_uav_.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, uav, nullptr);
    ctx->CSSetShader(cs_scene_cut_.Get(), nullptr, 0);
    CallOrigDispatch(ctx, 1, 1, 1);

    ID3D11UnorderedAccessView* restore_u0[] = {orig_u0.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, restore_u0, nullptr);
}

bool LSFG4Pipeline::TryInterceptDispatch(
    ID3D11DeviceContext* ctx,
    const TrackedShader& shader_info,
    UINT tg_x,
    UINT tg_y,
    UINT tg_z) {
    if (!ctx || !shader_info.entry || shader_info.entry->role != ShaderRole::LSFG3_Shared_WarpSynth) {
        return false;
    }

    std::lock_guard lock(mutex_);
    Microsoft::WRL::ComPtr<ID3D11Device> ctx_device;
    ctx->GetDevice(ctx_device.GetAddressOf());
    if (!ctx_device) {
        return false;
    }
    if (!shaders_compiled_ || device_.Get() != ctx_device.Get()) {
        if (shader_dir_.empty() || !InitializeDeviceUnlocked(ctx_device.Get())) {
            return false; // Vanilla Shader 256 runs.
        }
    }
    if (!UpdateParamsBuffer(ctx)) {
        return false;
    }

    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t5;
    ctx->CSGetShaderResources(5, 1, orig_t5.GetAddressOf());

    ID3D11Buffer* b1[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, b1);

    if (config_.lsfg4_scene_cut_threshold > 0.0f) {
        DispatchSceneCut(ctx);
    }

    ID3D11ShaderResourceView* t5[] = {scene_cut_srv_.Get()};
    ctx->CSSetShaderResources(5, 1, t5);
    ctx->CSSetShader(cs_synthesis_.Get(), nullptr, 0);
    CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    ++synth_dispatch_count_;

    // Restore Lossless.dll's state exactly.
    ID3D11ShaderResourceView* rest_t5[] = {orig_t5.Get()};
    ctx->CSSetShaderResources(5, 1, rest_t5);
    ID3D11Buffer* rest_b1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, rest_b1);
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    return true;
}

void LSFG4Pipeline::SetParamsForTesting(float consistency_weight, float scene_cut_threshold, float occlusion_fallback, float logit_smoothing, float flow_smoothing) {
    std::lock_guard lock(mutex_);
    config_.lsfg4_logit_smoothing = logit_smoothing;
    config_.lsfg4_flow_smoothing = flow_smoothing;
    config_.lsfg4_consistency_weight = consistency_weight;
    config_.lsfg4_scene_cut_threshold = scene_cut_threshold;
    config_.lsfg4_occlusion_fallback = occlusion_fallback;
    params_dirty_ = true;
}

bool LSFG4Pipeline::RunSceneCutForTesting(ID3D11DeviceContext* ctx, float* out_cut) {
    std::lock_guard lock(mutex_);
    if (!ctx || !out_cut || !shaders_compiled_) {
        return false;
    }
    params_dirty_ = true;
    if (!UpdateParamsBuffer(ctx)) {
        return false;
    }
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    ID3D11Buffer* b1[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, b1);
    DispatchSceneCut(ctx);
    ID3D11Buffer* rest_b1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, rest_b1);

    D3D11_BUFFER_DESC sd{};
    sd.ByteWidth = 16;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Microsoft::WRL::ComPtr<ID3D11Buffer> staging;
    if (FAILED(CallOrigCreateBuffer(device_.Get(), &sd, nullptr, staging.GetAddressOf()))) {
        return false;
    }
    ctx->CopyResource(staging.Get(), scene_cut_buf_.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        return false;
    }
    std::memcpy(out_cut, m.pData, sizeof(float));
    ctx->Unmap(staging.Get(), 0);
    return true;
}

} // namespace lsmod
