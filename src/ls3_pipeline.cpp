#include "ls3_pipeline.h"

#include "mod_hooks.h"

#include <cstring>

namespace lsmod {

extern HRESULT CallOrigCreateBuffer(ID3D11Device* device, const D3D11_BUFFER_DESC* desc,
                                    const D3D11_SUBRESOURCE_DATA* init, ID3D11Buffer** out_buf);
extern void CallOrigDispatch(ID3D11DeviceContext* ctx, UINT x, UINT y, UINT z);

namespace {

// Size and view format of the texture behind an SRV (false if it is not a 2D texture).
bool DescribeSrv(ID3D11ShaderResourceView* srv, uint32_t& w, uint32_t& h, DXGI_FORMAT& fmt) {
    if (!srv) {
        return false;
    }
    Microsoft::WRL::ComPtr<ID3D11Resource> res;
    srv->GetResource(res.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res.As(&tex))) {
        return false;
    }
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    srv->GetDesc(&sd);
    w = td.Width;
    h = td.Height;
    fmt = sd.Format != DXGI_FORMAT_UNKNOWN ? sd.Format : td.Format;
    return w != 0 && h != 0;
}

} // namespace

LS3Pipeline::LS3Pipeline(const Ls3Config& config) : config_(config) {}

bool LS3Pipeline::InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir) {
    if (!device) {
        return false;
    }
    std::lock_guard lock(mutex_);
    shader_dir_ = shader_dir;
    compile_failed_device_ = nullptr; // an explicit init (new settings, new shaders) may try again
    if (shaders_compiled_ && device_.Get() == device) {
        return true;
    }
    return InitializeDeviceUnlocked(device);
}

void LS3Pipeline::SetShaderDirectory(const std::wstring& shader_dir) {
    std::lock_guard lock(mutex_);
    shader_dir_ = shader_dir;
}

bool LS3Pipeline::InitializeDeviceUnlocked(ID3D11Device* device) {
    ShutdownUnlocked();
    device_ = device;
    is_intel_ = ModHooks::DeviceVendorId(device) == 0x8086;

    const std::wstring hlsl_path = shader_dir_ + L"\\ls3_upscale.hlsl";
    struct Entry { const char* name; Microsoft::WRL::ComPtr<ID3D11ComputeShader>* cs; };
    const Entry entries[] = {
        {"CS_LS3_NeutralBilinear", &cs_neutral_},
        {"CS_LS3_PredictKernelField", &cs_predict_},
        {"CS_LS3_ContinuousReconstruct", &cs_reconstruct_},
    };
    for (const Entry& e : entries) {
        const HRESULT hr =
            ModHooks::CompileComputeShaderFromFile(device, hlsl_path.c_str(), e.name, nullptr, e.cs->GetAddressOf());
        if (FAILED(hr)) {
            LogMessage(L"WARN", L"LS3: failed compiling %S (0x%08X); LS1 runs.", e.name, hr);
            ShutdownUnlocked();
            device_ = device;
            compile_failed_device_ = device;
            return false;
        }
    }

    // Initial contents make the neutral fallback valid even if a later Map fails.
    LS3ParamsCB init{};
    init.HdrPeakScale = 1.0f;
    init.ModeFlags = 1u;
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = sizeof(LS3ParamsCB);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    D3D11_SUBRESOURCE_DATA sd{&init, 0, 0};
    if (FAILED(CallOrigCreateBuffer(device, &bd, &sd, params_cb_.GetAddressOf()))) {
        ShutdownUnlocked();
        device_ = device;
        return false;
    }

    D3D11_SAMPLER_DESC samp{};
    samp.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    samp.AddressU = samp.AddressV = samp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    samp.MaxLOD = D3D11_FLOAT32_MAX;
    device->CreateSamplerState(&samp, linear_clamp_sampler_.GetAddressOf());

    shaders_compiled_ = true;
    LogMessage(L"INFO", L"LS3: spatial NGK reconstruction ready (%s tier default).", is_intel_ ? L"Eco" : L"Ultra");
    return true;
}

bool LS3Pipeline::EnsureResourcesUnlocked(uint32_t w, uint32_t h) {
    if (!device_ || w == 0 || h == 0) {
        return false;
    }
    if (kf0_tex_ && res_w_ == w && res_h_ == h) {
        return true;
    }
    ResetResourcesUnlocked();
    auto make = [&](DXGI_FORMAT fmt, Microsoft::WRL::ComPtr<ID3D11Texture2D>& tex,
                    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>& srv,
                    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = w;
        td.Height = h;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = fmt;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        return SUCCEEDED(device_->CreateTexture2D(&td, nullptr, tex.GetAddressOf())) &&
               SUCCEEDED(device_->CreateShaderResourceView(tex.Get(), nullptr, srv.GetAddressOf())) &&
               SUCCEEDED(device_->CreateUnorderedAccessView(tex.Get(), nullptr, uav.GetAddressOf()));
    };
    if (!make(DXGI_FORMAT_R10G10B10A2_UNORM, kf0_tex_, kf0_srv_, kf0_uav_) ||
        !make(DXGI_FORMAT_R8G8B8A8_SNORM, kf1_tex_, kf1_srv_, kf1_uav_)) {
        ResetResourcesUnlocked();
        return false;
    }
    res_w_ = w;
    res_h_ = h;
    return true;
}

void LS3Pipeline::ResetResourcesUnlocked() {
    kf0_uav_.Reset();
    kf0_srv_.Reset();
    kf0_tex_.Reset();
    kf1_uav_.Reset();
    kf1_srv_.Reset();
    kf1_tex_.Reset();
    res_w_ = 0;
    res_h_ = 0;
}

void LS3Pipeline::ShutdownUnlocked() {
    ResetResourcesUnlocked();
    params_cb_.Reset();
    linear_clamp_sampler_.Reset();
    cs_reconstruct_.Reset();
    cs_predict_.Reset();
    cs_neutral_.Reset();
    device_.Reset();
    shaders_compiled_ = false;
    skip_ls1_ = false;
}

void LS3Pipeline::OnResize() {
    std::lock_guard lock(mutex_);
    ResetResourcesUnlocked();
}

void LS3Pipeline::Shutdown() {
    std::lock_guard lock(mutex_);
    ShutdownUnlocked();
}

void LS3Pipeline::SetConfigForTesting(const Ls3Config& config) {
    std::lock_guard lock(mutex_);
    config_ = config;
}

void LS3Pipeline::ForceLateFailureForTesting(bool fail) {
    std::lock_guard lock(mutex_);
    force_late_failure_ = fail;
}

bool LS3Pipeline::UpdateParamsUnlocked(ID3D11DeviceContext* ctx, uint32_t hdr_mode) {
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!params_cb_ || FAILED(ctx->Map(params_cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    const bool ultra = config_.tier == 2 || (config_.tier == 0 && !is_intel_ && !perf_hint_);
    LS3ParamsCB p{};
    // Same preset curve as LS2's fused residual: UI Sharpness 0..4 -> 0.6..1.4.
    p.PresetDetailGain = config_.detail_strength * (0.6f + 0.2f * static_cast<float>(frame_preset_));
    p.HdrPeakScale = 1.0f;
    p.FrameIndex = frame_index_++;
    p.ModeFlags = 1u | (ultra ? 2u : 0u) | ((hdr_mode & 3u) << 4);
    std::memcpy(mapped.pData, &p, sizeof(p));
    ctx->Unmap(params_cb_.Get(), 0);
    return true;
}

bool LS3Pipeline::TryInterceptDispatch(ID3D11DeviceContext* ctx, const TrackedShader& shader_info, UINT tg_x,
                                       UINT tg_y, UINT tg_z) {
    if (!ctx || !shader_info.entry) {
        return false;
    }
    const ShaderRole role = shader_info.entry->role;
    if (role != ShaderRole::LS1_Balanced_P1 && role != ShaderRole::LS1_Balanced_P2 &&
        role != ShaderRole::LS1_Balanced_P3 && role != ShaderRole::LS1_Perf_P1 &&
        role != ShaderRole::LS1_Shared_Reconstruct) {
        return false;
    }

    std::lock_guard lock(mutex_);

    // ---- P1: latch the per-frame skip decision (spec 5.1) ----
    if (role == ShaderRole::LS1_Balanced_P1 || role == ShaderRole::LS1_Perf_P1) {
        skip_ls1_ = false;
        Microsoft::WRL::ComPtr<ID3D11Device> ctx_device;
        ctx->GetDevice(ctx_device.GetAddressOf());
        if (!ctx_device) {
            return false;
        }
        if ((!shaders_compiled_ || device_.Get() != ctx_device.Get()) &&
            (compile_failed_device_ == ctx_device.Get() || shader_dir_.empty() || !InitializeDeviceUnlocked(ctx_device.Get()))) {
            return false; // not ready: P1..P3 and the original 146 run (pure LS1 frame)
        }
        frame_preset_ = shader_info.entry->variant;
        perf_hint_ = role == ShaderRole::LS1_Perf_P1;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> input;
        ctx->CSGetShaderResources(0, 1, input.GetAddressOf());
        uint32_t w = 0, h = 0;
        DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
        skip_ls1_ = DescribeSrv(input.Get(), w, h, fmt) && EnsureResourcesUnlocked(w, h);
        return skip_ls1_;
    }

    if (role == ShaderRole::LS1_Balanced_P2 || role == ShaderRole::LS1_Balanced_P3) {
        return skip_ls1_;
    }

    // ---- Shader 146 ----
    if (!skip_ls1_) {
        last_skipped_ = false;
        last_neutral_ = false;
        return false; // LS1's passes ran this frame, so its own 146 must finish it
    }
    skip_ls1_ = false;
    last_skipped_ = true;

    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> input;
    ctx->CSGetShaderResources(1, 1, input.GetAddressOf());
    uint32_t w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    const bool described = DescribeSrv(input.Get(), w, h, fmt);
    const uint32_t hdr_mode =
        fmt == DXGI_FORMAT_R16G16B16A16_FLOAT ? 2u : (fmt == DXGI_FORMAT_R10G10B10A2_UNORM ? 1u : 0u);
    const bool params_ok = UpdateParamsUnlocked(ctx, hdr_mode);
    // Late failure (size changed since P1, Map failed, test hook): neutral bilinear, never the original 146.
    const bool full = params_ok && described && w == res_w_ && h == res_h_ && !force_late_failure_ &&
                      !config_.neutral_bilinear;
    last_neutral_ = !full;

    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    ID3D11ShaderResourceView* orig_t23[2] = {};
    ctx->CSGetShaderResources(2, 2, orig_t23);
    ID3D11UnorderedAccessView* orig_u01[2] = {};
    ctx->CSGetUnorderedAccessViews(0, 2, orig_u01);
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11SamplerState> orig_s0;
    ctx->CSGetSamplers(0, 1, orig_s0.GetAddressOf());

    ID3D11Buffer* b1[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, b1);
    const bool bound_own_sampler = !orig_s0 && linear_clamp_sampler_;
    if (bound_own_sampler) {
        ID3D11SamplerState* s0[] = {linear_clamp_sampler_.Get()};
        ctx->CSSetSamplers(0, 1, s0);
    }

    if (full) {
        ID3D11ShaderResourceView* null_t23[2] = {};
        ctx->CSSetShaderResources(2, 2, null_t23);
        ID3D11UnorderedAccessView* kf_uavs[] = {kf0_uav_.Get(), kf1_uav_.Get()};
        ctx->CSSetUnorderedAccessViews(0, 2, kf_uavs, nullptr);
        ctx->CSSetShader(cs_predict_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, (w + 15u) / 16u, (h + 15u) / 16u, 1u);

        // Unbind the kernel field UAVs before reading it as SRVs (no SRV+UAV hazard).
        ID3D11UnorderedAccessView* out_uavs[] = {orig_u01[0], nullptr};
        ctx->CSSetUnorderedAccessViews(0, 2, out_uavs, nullptr);
        ID3D11ShaderResourceView* kf_srvs[] = {kf0_srv_.Get(), kf1_srv_.Get()};
        ctx->CSSetShaderResources(2, 2, kf_srvs);
        ctx->CSSetShader(cs_reconstruct_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    } else {
        ctx->CSSetShader(cs_neutral_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    }

    // Restore Lossless.dll's bindings exactly (null slots included).
    ctx->CSSetUnorderedAccessViews(0, 2, orig_u01, nullptr);
    ctx->CSSetShaderResources(2, 2, orig_t23);
    for (auto* p : orig_u01) if (p) p->Release();
    for (auto* p : orig_t23) if (p) p->Release();
    ID3D11Buffer* rb1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, rb1);
    if (bound_own_sampler) {
        ID3D11SamplerState* rs0[] = {nullptr};
        ctx->CSSetSamplers(0, 1, rs0);
    }
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    return true;
}

} // namespace lsmod
