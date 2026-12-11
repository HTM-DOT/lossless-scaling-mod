#include "ls2_pipeline.h"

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

LS2Pipeline::LS2Pipeline(const ModConfig& config)
    : config_(config) {}

bool LS2Pipeline::InitializeDevice(ID3D11Device* device, const std::wstring& shader_dir) {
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

bool LS2Pipeline::InitializeDeviceUnlocked(ID3D11Device* device) {
    ShutdownUnlocked();
    device_ = device;
    is_intel_ = ModHooks::DeviceVendorId(device) == 0x8086;

    const std::wstring hlsl_path = shader_dir_ + L"\\ls2_upscale.hlsl";
    struct Entry { const char* name; Microsoft::WRL::ComPtr<ID3D11ComputeShader>* cs; };
    const Entry entries[] = {
        {"CS_LS2_EdgeAA", &cs_edge_aa_},
        {"CS_LS2_FusedDetail", &cs_fused_detail_},
        {"CS_LS2_Reconstruct", &cs_reconstruct_},
        {"CS_LS2_ReconstructBilinear", &cs_reconstruct_bilinear_},
        {"CS_LS2_ReconstructFlat", &cs_reconstruct_flat_},
        {"CS_LS2_ReconstructEdge", &cs_reconstruct_edge_},
        {"CS_LS2_ReconstructEdgeXe", &cs_reconstruct_edge_xe_},
    };
    for (const Entry& e : entries) {
        const HRESULT hr = ModHooks::CompileComputeShaderFromFile(device, hlsl_path.c_str(), e.name, nullptr,
                                                                  e.cs->GetAddressOf());
        if (FAILED(hr)) {
            LogMessage(L"WARN", L"LS2: failed compiling %S (0x%08X); LS1 fallback.", e.name, hr);
            ShutdownUnlocked();
            device_ = device;
            compile_failed_device_ = device;
            return false;
        }
    }

    D3D11_BUFFER_DESC params_desc{};
    params_desc.ByteWidth = sizeof(LS2ParamsCB);
    params_desc.Usage = D3D11_USAGE_DYNAMIC;
    params_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    params_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(CallOrigCreateBuffer(device, &params_desc, nullptr, params_cb_.GetAddressOf()))) {
        return false;
    }

    D3D11_SAMPLER_DESC samp{};
    samp.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    samp.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    samp.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    samp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    samp.MaxLOD = D3D11_FLOAT32_MAX;
    device->CreateSamplerState(&samp, linear_clamp_sampler_.GetAddressOf());

    params_dirty_ = true;
    last_detail_gain_ = -1.0f;
    shaders_compiled_ = true;
    LogMessage(L"INFO", L"LS2: input AA + detail + edge-adaptive reconstruction ready.");
    return true;
}

bool LS2Pipeline::EnsureResources(ID3D11Device* device, uint32_t in_width, uint32_t in_height) {
    std::lock_guard lock(mutex_);
    return EnsureResourcesUnlocked(device, in_width, in_height);
}

bool LS2Pipeline::EnsureResourcesUnlocked(ID3D11Device* device, uint32_t in_width, uint32_t in_height) {
    if (!device || in_width == 0 || in_height == 0) {
        return false;
    }
    if (residual_tex_ && cached_in_w_ == in_width && cached_in_h_ == in_height) {
        return true;
    }
    ResetResourcesUnlocked();

    D3D11_TEXTURE2D_DESC td{};
    td.Width = in_width * 2u;
    td.Height = in_height * 2u;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(device->CreateTexture2D(&td, nullptr, residual_tex_.GetAddressOf())) ||
        FAILED(device->CreateShaderResourceView(residual_tex_.Get(), nullptr, residual_srv_.GetAddressOf())) ||
        FAILED(device->CreateUnorderedAccessView(residual_tex_.Get(), nullptr, residual_uav_.GetAddressOf()))) {
        ResetResourcesUnlocked();
        return false;
    }
    cached_in_w_ = in_width;
    cached_in_h_ = in_height;
    return true;
}

// Releases only the fused-residual texture (the AA texture has its own lifetime).
void LS2Pipeline::ResetResourcesUnlocked() {
    residual_srv_.Reset();
    residual_uav_.Reset();
    residual_tex_.Reset();
    cached_in_w_ = 0;
    cached_in_h_ = 0;
    has_fresh_residual_ = false;
}

void LS2Pipeline::ResetAaResourcesUnlocked() {
    aa_srv_.Reset();
    aa_uav_.Reset();
    aa_tex_.Reset();
    aa_w_ = 0;
    aa_h_ = 0;
    aa_fmt_ = DXGI_FORMAT_UNKNOWN;
    frame_aa_ran_ = false;
}

bool LS2Pipeline::EnsureEdgeCompactResourcesUnlocked(uint32_t max_pixels) {
    if (max_pixels == 0 || !device_) {
        return false;
    }
    auto make = [&](UINT elements, UINT misc, Microsoft::WRL::ComPtr<ID3D11Buffer>& buf,
                    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>& srv,
                    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = elements * 4u;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = misc;
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R32_UINT;
        sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        sd.Buffer.NumElements = elements;
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R32_UINT;
        ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        ud.Buffer.NumElements = elements;
        return SUCCEEDED(CallOrigCreateBuffer(device_.Get(), &bd, nullptr, buf.GetAddressOf())) &&
               SUCCEEDED(device_->CreateShaderResourceView(buf.Get(), &sd, srv.GetAddressOf())) &&
               SUCCEEDED(device_->CreateUnorderedAccessView(buf.Get(), &ud, uav.GetAddressOf()));
    };
    if (!edge_args_buf_ &&
        !make(4, D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS, edge_args_buf_, edge_args_srv_, edge_args_uav_)) {
        ResetEdgeCompactResourcesUnlocked();
        return false;
    }
    if (edge_coords_buf_ && max_pixels <= edge_coords_capacity_) {
        return true;
    }
    edge_coords_srv_.Reset();
    edge_coords_uav_.Reset();
    edge_coords_buf_.Reset();
    edge_coords_capacity_ = 0;
    if (!make(max_pixels, 0, edge_coords_buf_, edge_coords_srv_, edge_coords_uav_)) {
        ResetEdgeCompactResourcesUnlocked();
        return false;
    }
    edge_coords_capacity_ = max_pixels;
    return true;
}

void LS2Pipeline::ResetEdgeCompactResourcesUnlocked() {
    edge_coords_srv_.Reset();
    edge_coords_uav_.Reset();
    edge_coords_buf_.Reset();
    edge_args_srv_.Reset();
    edge_args_uav_.Reset();
    edge_args_buf_.Reset();
    edge_coords_capacity_ = 0;
}

void LS2Pipeline::ShutdownUnlocked() {
    ResetResourcesUnlocked();
    ResetAaResourcesUnlocked();
    ResetEdgeCompactResourcesUnlocked();
    params_cb_.Reset();
    linear_clamp_sampler_.Reset();
    cs_edge_aa_.Reset();
    cs_reconstruct_edge_xe_.Reset();
    cs_reconstruct_edge_.Reset();
    cs_reconstruct_flat_.Reset();
    cs_reconstruct_bilinear_.Reset();
    cs_reconstruct_.Reset();
    cs_fused_detail_.Reset();
    device_.Reset();
    shaders_compiled_ = false;
}

void LS2Pipeline::OnResize() {
    std::lock_guard lock(mutex_);
    ResetResourcesUnlocked();
    ResetAaResourcesUnlocked();
    ResetEdgeCompactResourcesUnlocked();
}

void LS2Pipeline::Shutdown() {
    std::lock_guard lock(mutex_);
    ShutdownUnlocked();
}

void LS2Pipeline::SetParamsForTesting(float sharpness, float deringing, float antialiasing, float detail_strength) {
    std::lock_guard lock(mutex_);
    config_.ls2_sharpness = sharpness;
    config_.ls2_deringing = deringing;
    config_.ls2_antialiasing = antialiasing;
    config_.ls2_detail_strength = detail_strength;
    params_dirty_ = true;
}

void LS2Pipeline::SetUpscaleModeForTesting(uint32_t mode) {
    std::lock_guard lock(mutex_);
    config_.ls2_upscale_mode = mode;
    params_dirty_ = true;
}

void LS2Pipeline::SetColorEdgesForTesting(float color_edges) {
    std::lock_guard lock(mutex_);
    config_.ls2_color_edges = color_edges;
    params_dirty_ = true;
}

void LS2Pipeline::SetDetailSourceForTesting(Ls2DetailSource source) {
    std::lock_guard lock(mutex_);
    config_.ls2_detail_source = source;
}

bool LS2Pipeline::UpdateParamsBuffer(ID3D11DeviceContext* ctx, float detail_gain) {
    if (!params_dirty_ && last_detail_gain_ == detail_gain) {
        return true;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!ctx || !params_cb_ || FAILED(ctx->Map(params_cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    LS2ParamsCB params{};
    params.Sharpness = config_.ls2_sharpness;
    params.DeringingStrength = config_.ls2_deringing;
    params.AntiAliasing = config_.ls2_antialiasing;
    params.DetailStrength = config_.ls2_detail_strength * detail_gain;
    params.HdrPeakScale = 1.0f;
    params.UpscaleMode = static_cast<float>(config_.ls2_upscale_mode);
    params.ColorEdges = config_.ls2_color_edges;
    std::memcpy(mapped.pData, &params, sizeof(params));
    ctx->Unmap(params_cb_.Get(), 0);
    params_dirty_ = false;
    last_detail_gain_ = detail_gain;
    return true;
}

bool LS2Pipeline::UseFusedFor(ShaderRole role) const {
    switch (config_.ls2_detail_source) {
    case Ls2DetailSource::Cnn: return false;
    case Ls2DetailSource::Fused: return true;
    case Ls2DetailSource::Auto:
    default:
        // LS1 Performance toggle -> fast fused pass; Balanced -> LS1's trained CNN (fidelity).
        return role == ShaderRole::LS1_Perf_P1;
    }
}

bool LS2Pipeline::EnsureAaResourcesUnlocked(uint32_t w, uint32_t h, bool hdr) {
    const DXGI_FORMAT fmt = hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    if (aa_tex_ && aa_w_ == w && aa_h_ == h && aa_fmt_ == fmt) {
        return true;
    }
    ResetAaResourcesUnlocked();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, aa_tex_.GetAddressOf())) ||
        FAILED(device_->CreateShaderResourceView(aa_tex_.Get(), nullptr, aa_srv_.GetAddressOf())) ||
        FAILED(device_->CreateUnorderedAccessView(aa_tex_.Get(), nullptr, aa_uav_.GetAddressOf()))) {
        ResetAaResourcesUnlocked();
        return false;
    }
    aa_w_ = w;
    aa_h_ = h;
    aa_fmt_ = fmt;
    return true;
}

// Runs CS_LS2_EdgeAA on `input` (the texture LS1 pass 1 reads) into aa_tex_, restoring all state.
bool LS2Pipeline::RunEdgeAaUnlocked(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* input, uint32_t w, uint32_t h) {
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t0;
    ctx->CSGetShaderResources(0, 1, orig_t0.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u0;
    ctx->CSGetUnorderedAccessViews(0, 1, orig_u0.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11SamplerState> orig_s0;
    ctx->CSGetSamplers(0, 1, orig_s0.GetAddressOf());

    ID3D11ShaderResourceView* t0[] = {input};
    ctx->CSSetShaderResources(0, 1, t0);
    ID3D11UnorderedAccessView* u0[] = {aa_uav_.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, u0, nullptr);
    ID3D11Buffer* b1[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, b1);
    ID3D11SamplerState* s0[] = {linear_clamp_sampler_.Get()};
    ctx->CSSetSamplers(0, 1, s0);
    ctx->CSSetShader(cs_edge_aa_.Get(), nullptr, 0);
    CallOrigDispatch(ctx, (w + 15u) / 16u, (h + 15u) / 16u, 1u);

    ID3D11UnorderedAccessView* ru0[] = {orig_u0.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, ru0, nullptr);
    ID3D11ShaderResourceView* rt0[] = {orig_t0.Get()};
    ctx->CSSetShaderResources(0, 1, rt0);
    ID3D11Buffer* rb1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, rb1);
    ID3D11SamplerState* rs0[] = {orig_s0.Get()};
    ctx->CSSetSamplers(0, 1, rs0);
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    return true;
}

namespace {

bool IsHdrFormat(DXGI_FORMAT f) {
    return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R10G10B10A2_UNORM ||
           f == DXGI_FORMAT_R32G32B32A32_FLOAT || f == DXGI_FORMAT_R11G11B10_FLOAT;
}

} // namespace

bool LS2Pipeline::TryInterceptDispatch(
    ID3D11DeviceContext* ctx,
    const TrackedShader& shader_info,
    UINT tg_x,
    UINT tg_y,
    UINT tg_z) {
    if (!ctx || !shader_info.entry) {
        return false;
    }
    const ShaderRole role = shader_info.entry->role;
    if (role != ShaderRole::LS1_Balanced_P1 &&
        role != ShaderRole::LS1_Balanced_P2 &&
        role != ShaderRole::LS1_Balanced_P3 &&
        role != ShaderRole::LS1_Perf_P1 &&
        role != ShaderRole::LS1_Shared_Reconstruct) {
        return false;
    }

    std::lock_guard lock(mutex_);
    Microsoft::WRL::ComPtr<ID3D11Device> ctx_device;
    ctx->GetDevice(ctx_device.GetAddressOf());
    if (!ctx_device) {
        return false;
    }
    if (!shaders_compiled_ || device_.Get() != ctx_device.Get()) {
        if (compile_failed_device_ == ctx_device.Get() || shader_dir_.empty() || !InitializeDeviceUnlocked(ctx_device.Get())) {
            return false; // Vanilla LS1 runs.
        }
    }

    // ---- Pass 1 (start of an LS1 frame) ----
    if (role == ShaderRole::LS1_Balanced_P1 || role == ShaderRole::LS1_Perf_P1) {
        frame_preset_ = shader_info.entry->variant;
        frame_uses_fused_ = UseFusedFor(role);
        frame_aa_ran_ = false;
        has_fresh_residual_ = false;

        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> input;
        ctx->CSGetShaderResources(0, 1, input.GetAddressOf());
        uint32_t in_w = tg_x * 16u;
        uint32_t in_h = tg_y * 16u;
        bool hdr = false;
        if (input) {
            Microsoft::WRL::ComPtr<ID3D11Resource> res;
            input->GetResource(res.GetAddressOf());
            Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
            if (res && SUCCEEDED(res.As(&tex))) {
                D3D11_TEXTURE2D_DESC td{};
                tex->GetDesc(&td);
                in_w = td.Width;
                in_h = td.Height;
                hdr = IsHdrFormat(td.Format);
            }
        }
        if (!UpdateParamsBuffer(ctx, 1.0f)) {
            return false;
        }

        // 1. Anti-alias the input once. LS1's CNN (or the fused pass) and the final
        //    reconstruction both consume the AA'd image, so detail is never rebuilt on jaggies.
        if (input && config_.ls2_antialiasing > 0.0f && EnsureAaResourcesUnlocked(in_w, in_h, hdr)) {
            frame_aa_ran_ = RunEdgeAaUnlocked(ctx, input.Get(), in_w, in_h);
        }

        auto run_ls1_pass1_on_aa = [&]() {
            ID3D11ShaderResourceView* t0[] = {aa_srv_.Get()};
            ctx->CSSetShaderResources(0, 1, t0);
            CallOrigDispatch(ctx, tg_x, tg_y, tg_z); // LS1's own trained pass 1 (still bound)
            ID3D11ShaderResourceView* rt0[] = {input.Get()};
            ctx->CSSetShaderResources(0, 1, rt0);
        };

        if (frame_uses_fused_ && !EnsureResourcesUnlocked(device_.Get(), in_w, in_h)) {
            frame_uses_fused_ = false;
        }
        if (!frame_uses_fused_) {
            if (!frame_aa_ran_) {
                return false; // vanilla LS1 pass 1 on the original input
            }
            run_ls1_pass1_on_aa();
            return true;
        }

        // 2. Fast fused detail pass replaces LS1 passes 1..3.
        Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
        ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u0;
        ctx->CSGetUnorderedAccessViews(0, 1, orig_u0.GetAddressOf());
        Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
        ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());

        ID3D11ShaderResourceView* t0[] = {frame_aa_ran_ ? aa_srv_.Get() : input.Get()};
        ctx->CSSetShaderResources(0, 1, t0);
        ID3D11UnorderedAccessView* uavs[] = {residual_uav_.Get()};
        ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ID3D11Buffer* b1[] = {params_cb_.Get()};
        ctx->CSSetConstantBuffers(1, 1, b1);
        ctx->CSSetShader(cs_fused_detail_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, (in_w + 15u) / 16u, (in_h + 15u) / 16u, 1u);

        ID3D11UnorderedAccessView* restore_u0[] = {orig_u0.Get()};
        ctx->CSSetUnorderedAccessViews(0, 1, restore_u0, nullptr);
        ID3D11ShaderResourceView* rt0[] = {input.Get()};
        ctx->CSSetShaderResources(0, 1, rt0);
        ID3D11Buffer* rb1[] = {orig_b1.Get()};
        ctx->CSSetConstantBuffers(1, 1, rb1);
        ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
        has_fresh_residual_ = true;
        return true;
    }

    // ---- Balanced passes 2/3: redundant when the fused residual was produced ----
    if (role == ShaderRole::LS1_Balanced_P2 || role == ShaderRole::LS1_Balanced_P3) {
        return frame_uses_fused_ && has_fresh_residual_;
    }

    // ---- Shader 146 -> CS_LS2_Reconstruct ----
    const bool use_fused_residual = frame_uses_fused_ && has_fresh_residual_ && residual_srv_;
    const bool use_aa_input = frame_aa_ran_ && aa_srv_;
    has_fresh_residual_ = false;
    frame_aa_ran_ = false;
    // The fused residual is preset-agnostic, so LS1's sharpness preset (0..4) scales it.
    // LS1's CNN residual already encodes the preset in its weights.
    const float detail_gain = use_fused_residual ? (0.6f + 0.2f * static_cast<float>(frame_preset_)) : 1.0f;
    if (!UpdateParamsBuffer(ctx, detail_gain)) {
        return false;
    }

    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t0, orig_t1;
    ctx->CSGetShaderResources(0, 1, orig_t0.GetAddressOf());
    ctx->CSGetShaderResources(1, 1, orig_t1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11SamplerState> orig_s0;
    ctx->CSGetSamplers(0, 1, orig_s0.GetAddressOf());

    if (use_fused_residual) {
        ID3D11ShaderResourceView* srvs[] = {residual_srv_.Get()};
        ctx->CSSetShaderResources(0, 1, srvs);
    }
    if (use_aa_input) {
        ID3D11ShaderResourceView* srvs[] = {aa_srv_.Get()};
        ctx->CSSetShaderResources(1, 1, srvs);
    }
    ID3D11Buffer* cbs[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, cbs);
    const bool bound_own_sampler = !orig_s0 && linear_clamp_sampler_;
    if (bound_own_sampler) {
        ID3D11SamplerState* samps[] = {linear_clamp_sampler_.Get()};
        ctx->CSSetSamplers(0, 1, samps);
    }
    // Edge mode: flat pixels in one pass, edge pixels compacted and shaded via DispatchIndirect.
    const uint64_t max_pixels = static_cast<uint64_t>(tg_x) * tg_y * 256u;
    if (config_.ls2_upscale_mode != 0 && cs_reconstruct_flat_ && cs_reconstruct_edge_ &&
        max_pixels - 1u < 0x0FFFFFFFu && EnsureEdgeCompactResourcesUnlocked(static_cast<uint32_t>(max_pixels))) {
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t2, orig_t3;
        ctx->CSGetShaderResources(2, 1, orig_t2.GetAddressOf());
        ctx->CSGetShaderResources(3, 1, orig_t3.GetAddressOf());
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u1, orig_u2;
        ctx->CSGetUnorderedAccessViews(1, 1, orig_u1.GetAddressOf());
        ctx->CSGetUnorderedAccessViews(2, 1, orig_u2.GetAddressOf());

        ID3D11ShaderResourceView* null_t23[] = {nullptr, nullptr};
        ctx->CSSetShaderResources(2, 2, null_t23);
        const UINT zeros[4] = {};
        ctx->ClearUnorderedAccessViewUint(edge_args_uav_.Get(), zeros);
        ID3D11UnorderedAccessView* list_uavs[] = {edge_args_uav_.Get(), edge_coords_uav_.Get()};
        ctx->CSSetUnorderedAccessViews(1, 2, list_uavs, nullptr);
        ctx->CSSetShader(cs_reconstruct_flat_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);

        ID3D11UnorderedAccessView* null_u12[] = {nullptr, nullptr};
        ctx->CSSetUnorderedAccessViews(1, 2, null_u12, nullptr);
        ID3D11ShaderResourceView* list_srvs[] = {edge_args_srv_.Get(), edge_coords_srv_.Get()};
        ctx->CSSetShaderResources(2, 2, list_srvs);
        ctx->CSSetShader(is_intel_ && cs_reconstruct_edge_xe_ ? cs_reconstruct_edge_xe_.Get() : cs_reconstruct_edge_.Get(),
                         nullptr, 0);
        ctx->DispatchIndirect(edge_args_buf_.Get(), 0);

        ID3D11ShaderResourceView* restore_t[] = {orig_t0.Get(), orig_t1.Get(), orig_t2.Get(), orig_t3.Get()};
        ctx->CSSetShaderResources(0, 4, restore_t);
        ID3D11UnorderedAccessView* restore_u12[] = {orig_u1.Get(), orig_u2.Get()};
        ctx->CSSetUnorderedAccessViews(1, 2, restore_u12, nullptr);
    } else {
        ID3D11ComputeShader* cs = cs_reconstruct_.Get();
        if (config_.ls2_upscale_mode == 0 && cs_reconstruct_bilinear_) {
            cs = cs_reconstruct_bilinear_.Get();
        }
        ctx->CSSetShader(cs, nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
        ID3D11ShaderResourceView* restore_t[] = {orig_t0.Get(), orig_t1.Get()};
        ctx->CSSetShaderResources(0, 2, restore_t);
    }

    // Restore Lossless.dll's bindings exactly (including a null s0).
    ID3D11Buffer* restore_b1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, restore_b1);
    if (bound_own_sampler) {
        ID3D11SamplerState* restore_s0[] = {nullptr};
        ctx->CSSetSamplers(0, 1, restore_s0);
    }
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    ++reconstruct_count_;
    return true;
}

} // namespace lsmod
