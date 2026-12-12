#include "ls3_pipeline.h"

#include "mod_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lsmod {

extern HRESULT CallOrigCreateBuffer(ID3D11Device* device, const D3D11_BUFFER_DESC* desc,
                                    const D3D11_SUBRESOURCE_DATA* init, ID3D11Buffer** out_buf);
extern void CallOrigDispatch(ID3D11DeviceContext* ctx, UINT x, UINT y, UINT z);

namespace {

constexpr UINT kSrvFirst = 2;   // t2..t13 are LS3's (t1 = LS's input stays bound)
constexpr UINT kSrvCount = 12;
constexpr UINT kUavCount = 4;   // u0..u3 used; u0..u5 saved and restored
constexpr UINT kUavSaved = 6;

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

bool DescribeUav(ID3D11UnorderedAccessView* uav, uint32_t& w, uint32_t& h) {
    if (!uav) {
        return false;
    }
    Microsoft::WRL::ComPtr<ID3D11Resource> res;
    uav->GetResource(res.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res.As(&tex))) {
        return false;
    }
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    w = td.Width;
    h = td.Height;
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
        {"CS_LS3_CoarsePyramid", &cs_coarse_},
        {"CS_LS3_ContextAndMotion", &cs_motion_},
        {"CS_LS3_ContextNet", &cs_context_},
        {"CS_LS3_PredictKernelField", &cs_predict_},
        {"CS_LS3_ContinuousReconstructTSR", &cs_reconstruct_},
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
    init.ModeFlags = kLs3FlagReal;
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
    if (FAILED(device->CreateSamplerState(&samp, linear_clamp_sampler_.GetAddressOf()))) {
        ShutdownUnlocked();
        device_ = device;
        return false;
    }

    LoadWeightsUnlocked();
    shaders_compiled_ = true;
    LogMessage(L"INFO", L"LS3: NGK-TSR ready (%s tier default, %s kernel predictor).", is_intel_ ? L"Eco" : L"Ultra",
               weights_cb_ ? (weights_tier_ == 2 ? L"Ultra learned" : L"Eco learned") : L"analytic");
    return true;
}

bool LS3Pipeline::UploadWeightsUnlocked(const Ls3WeightPack& pack) {
    weights_cb_.Reset();
    weights_tier_ = 0;
    if (!device_ || pack.values.empty() || pack.values.size() > kLs3WeightsCbFloats) {
        return false;
    }
    std::vector<float> data(kLs3WeightsCbFloats, 0.0f);
    std::copy(pack.values.begin(), pack.values.end(), data.begin());
    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = kLs3WeightsCbFloats * sizeof(float);
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA sd{data.data(), 0, 0};
    if (FAILED(CallOrigCreateBuffer(device_.Get(), &bd, &sd, weights_cb_.GetAddressOf()))) {
        weights_cb_.Reset();
        return false;
    }
    weights_tier_ = pack.tier_id;
    return true;
}

void LS3Pipeline::LoadWeightsUnlocked() {
    Ls3WeightPack pack;
    if (!config_.weights_file.empty()) {
        const std::wstring path = shader_dir_ + L"\\" + config_.weights_file;
        std::string err;
        if (LoadLs3WeightsFile(path, pack, &err) && UploadWeightsUnlocked(pack)) {
            LogMessage(L"INFO", L"LS3: loaded weight pack %ls (%s tier).", path.c_str(),
                       pack.tier_id == 2 ? L"Ultra" : L"Eco");
            return;
        }
        LogMessage(L"WARN", L"LS3: weight pack %ls rejected (%S); using built-in weights.", path.c_str(), err.c_str());
    }
    const uint32_t tier = config_.tier != 0 ? config_.tier : (is_intel_ ? 1u : 2u);
    if (Ls3BuiltinWeights(tier, pack)) {
        UploadWeightsUnlocked(pack);
    } else {
        weights_cb_.Reset();
        weights_tier_ = 0;
    }
}

bool LS3Pipeline::MakeTexUnlocked(uint32_t w, uint32_t h, DXGI_FORMAT fmt, Tex& t) {
    t.Reset();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = std::max(w, 1u);
    td.Height = std::max(h, 1u);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    return SUCCEEDED(device_->CreateTexture2D(&td, nullptr, t.tex.GetAddressOf())) &&
           SUCCEEDED(device_->CreateShaderResourceView(t.tex.Get(), nullptr, t.srv.GetAddressOf())) &&
           SUCCEEDED(device_->CreateUnorderedAccessView(t.tex.Get(), nullptr, t.uav.GetAddressOf()));
}

bool LS3Pipeline::EnsureResourcesUnlocked(uint32_t w, uint32_t h) {
    if (!device_ || w == 0 || h == 0) {
        return false;
    }
    if (kf0_tex_ && res_w_ == w && res_h_ == h) {
        return true;
    }
    ResetResourcesUnlocked();
    Tex kf0, kf1;
    bool ok = MakeTexUnlocked(w, h, DXGI_FORMAT_R10G10B10A2_UNORM, kf0) &&
              MakeTexUnlocked(w, h, DXGI_FORMAT_R8G8B8A8_SNORM, kf1);
    const uint32_t qw = (w + 3u) / 4u, qh = (h + 3u) / 4u;
    const uint32_t hw = (w + 1u) / 2u, hh = (h + 1u) / 2u;
    for (int i = 0; i < 2 && ok; ++i) {
        ok = MakeTexUnlocked(qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, coarse_[i]) &&
             MakeTexUnlocked(hw, hh, DXGI_FORMAT_R16_FLOAT, half_[i]) &&
             MakeTexUnlocked(hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, motion_[i]);
    }
    for (int i = 0; i < 4 && ok; ++i) {
        ok = MakeTexUnlocked(hw, hh, DXGI_FORMAT_R8G8B8A8_SNORM, context_[i]);
    }
    if (!ok) {
        ResetResourcesUnlocked();
        return false;
    }
    kf0_tex_ = kf0.tex;
    kf0_srv_ = kf0.srv;
    kf0_uav_ = kf0.uav;
    kf1_tex_ = kf1.tex;
    kf1_srv_ = kf1.srv;
    kf1_uav_ = kf1.uav;
    res_w_ = w;
    res_h_ = h;
    history_valid_ = false;
    return true;
}

bool LS3Pipeline::EnsureHistoryUnlocked(uint32_t w, uint32_t h, uint32_t hdr_mode) {
    if (hist_[0].tex && hist_w_ == w && hist_h_ == h && hist_mode_ == hdr_mode) {
        return true;
    }
    hist_[0].Reset();
    hist_[1].Reset();
    hist_w_ = hist_h_ = 0;
    hist_mode_ = 0xFFFFFFFFu;
    history_valid_ = false;
    const DXGI_FORMAT fmt = hdr_mode == 0 ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R16G16B16A16_FLOAT;
    if (!MakeTexUnlocked(w, h, fmt, hist_[0]) || !MakeTexUnlocked(w, h, fmt, hist_[1])) {
        hist_[0].Reset();
        hist_[1].Reset();
        return false;
    }
    hist_w_ = w;
    hist_h_ = h;
    hist_mode_ = hdr_mode;
    return true;
}

void LS3Pipeline::ResetResourcesUnlocked() {
    kf0_uav_.Reset();
    kf0_srv_.Reset();
    kf0_tex_.Reset();
    kf1_uav_.Reset();
    kf1_srv_.Reset();
    kf1_tex_.Reset();
    for (Tex& t : coarse_) t.Reset();
    for (Tex& t : half_) t.Reset();
    for (Tex& t : motion_) t.Reset();
    for (Tex& t : context_) t.Reset();
    for (Tex& t : hist_) t.Reset();
    hist_w_ = hist_h_ = 0;
    hist_mode_ = 0xFFFFFFFFu;
    res_w_ = 0;
    res_h_ = 0;
    history_valid_ = false;
}

void LS3Pipeline::ShutdownUnlocked() {
    ResetResourcesUnlocked();
    params_cb_.Reset();
    weights_cb_.Reset();
    weights_tier_ = 0;
    linear_clamp_sampler_.Reset();
    cs_reconstruct_.Reset();
    cs_predict_.Reset();
    cs_context_.Reset();
    cs_motion_.Reset();
    cs_coarse_.Reset();
    cs_neutral_.Reset();
    device_.Reset();
    shaders_compiled_ = false;
    skip_ls1_ = false;
    pending_synth_ = 0;
    synth_since_real_ = 0;
    consecutive_synth_ = 0;
    adaptive_guard_ = false;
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
    history_valid_ = false;
}

void LS3Pipeline::SetPassTimestampsForTesting(ID3D11Query* const* q6) {
    std::lock_guard lock(mutex_);
    for (int i = 0; i < 6; ++i) pass_ts_[i] = q6 ? q6[i] : nullptr;
}

void LS3Pipeline::ForceLateFailureForTesting(bool fail) {
    std::lock_guard lock(mutex_);
    force_late_failure_ = fail;
}

bool LS3Pipeline::SetWeightsForTesting(const Ls3WeightPack* pack) {
    std::lock_guard lock(mutex_);
    if (!pack) {
        weights_cb_.Reset();
        weights_tier_ = 0;
        return true;
    }
    return UploadWeightsUnlocked(*pack);
}

void LS3Pipeline::NoteSynthesisDispatch(bool lsfg4) {
    std::lock_guard lock(mutex_);
    // Capped: if no upscaled frame follows (upscaler off, LS3 not ready), stale hints must not pile up.
    pending_synth_ = std::min(pending_synth_ + 1u, 8u);
    pending_lsfg4_ = lsfg4;
}

bool LS3Pipeline::UpdateParamsUnlocked(ID3D11DeviceContext* ctx, uint32_t flags, float temporal, float anti_pump) {
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!params_cb_ || FAILED(ctx->Map(params_cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    LS3ParamsCB p{};
    // Same preset curve as LS2's fused residual: UI Sharpness 0..4 -> 0.6..1.4.
    p.PresetDetailGain = config_.detail_strength * (0.6f + 0.2f * static_cast<float>(frame_preset_));
    p.TemporalStrength = temporal;
    p.AntiPumpStrength = anti_pump;
    p.ChromaClarity = std::clamp(config_.chroma_clarity, 0.0f, 0.25f);
    p.HdrPeakScale = 1.0f;
    p.FrameIndex = frame_index_++;
    p.ModeFlags = flags;
    p.HalfWidth = (res_w_ + 1u) / 2u;
    p.HalfHeight = (res_h_ + 1u) / 2u;
    std::memcpy(mapped.pData, &p, sizeof(p));
    ctx->Unmap(params_cb_.Get(), 0);
    last_flags_ = flags;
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

    // ---- P1: classify the frame and latch the per-frame skip decision (spec 5.1, 5.3.3) ----
    if (role == ShaderRole::LS1_Balanced_P1 || role == ShaderRole::LS1_Perf_P1) {
        skip_ls1_ = false;
        frame_synth_ = pending_synth_ > 0;
        if (frame_synth_) {
            --pending_synth_;
            frame_synth_lsfg4_ = pending_lsfg4_;
            ++synth_since_real_;
            if (++consecutive_synth_ >= 4) {
                adaptive_guard_ = true; // LSFG Adaptive synthesizing every frame: pure spatial
            }
        } else {
            last_interval_synth_ = synth_since_real_;
            synth_since_real_ = 0;
            consecutive_synth_ = 0;
            if (adaptive_guard_) {
                adaptive_guard_ = false;
                history_valid_ = false; // never resume from a stale history
            }
        }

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
    const bool synth = frame_synth_;
    last_synth_ = synth;

    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> input;
    ctx->CSGetShaderResources(1, 1, input.GetAddressOf());
    uint32_t w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    const bool described = DescribeSrv(input.Get(), w, h, fmt);
    const uint32_t hdr_mode =
        fmt == DXGI_FORMAT_R16G16B16A16_FLOAT ? 2u : (fmt == DXGI_FORMAT_R10G10B10A2_UNORM ? 1u : 0u);

    // Save Lossless.dll's bindings (restored verbatim, null slots included).
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    ID3D11ShaderResourceView* orig_srv[kSrvCount] = {};
    ctx->CSGetShaderResources(kSrvFirst, kSrvCount, orig_srv);
    ID3D11UnorderedAccessView* orig_uav[kUavSaved] = {};
    ctx->CSGetUnorderedAccessViews(0, kUavSaved, orig_uav);
    ID3D11Buffer* orig_cb[2] = {};
    ctx->CSGetConstantBuffers(1, 2, orig_cb);
    ID3D11SamplerState* orig_samp[2] = {};
    ctx->CSGetSamplers(0, 2, orig_samp);

    const bool ultra = config_.tier == 2 || (config_.tier == 0 && !is_intel_ && !perf_hint_);
    const bool neural = weights_cb_ && weights_tier_ == (ultra ? 2u : 1u);
    uint32_t out_w = 0, out_h = 0;
    const bool want_hist = config_.temporal_strength > 0.0f || config_.anti_pump_strength > 0.0f;
    // Sub-frames only read history; they never (re)create it.
    const bool hist_ok = want_hist && DescribeUav(orig_uav[0], out_w, out_h) &&
                         (synth ? (hist_[0].tex && hist_w_ == out_w && hist_h_ == out_h && hist_mode_ == hdr_mode)
                                : EnsureHistoryUnlocked(out_w, out_h, hdr_mode));
    float temporal = synth ? 0.0f : std::clamp(config_.temporal_strength, 0.0f, 1.0f);
    float anti_pump = synth && frame_synth_lsfg4_ ? std::clamp(config_.anti_pump_strength, 0.0f, 1.0f) : 0.0f;
    if (adaptive_guard_) {
        temporal = anti_pump = 0.0f;
    }
    const float phase = std::clamp(static_cast<float>(synth_since_real_) /
                                       static_cast<float>(std::max(last_interval_synth_, synth_since_real_) + 1u),
                                   0.0f, 1.0f);
    uint32_t flags = (synth ? 0u : kLs3FlagReal) | (ultra ? kLs3FlagUltra : 0u) | ((hdr_mode & 3u) << 4) |
                     (neural ? kLs3FlagNeural : 0u) | (hist_ok ? kLs3FlagHistory : 0u) |
                     (static_cast<uint32_t>(std::lround(phase * 255.0f)) << kLs3PhaseShift);
    if (!history_valid_ || !hist_ok) {
        flags |= kLs3FlagResetHistory;
    }

    const bool params_ok = UpdateParamsUnlocked(ctx, flags, temporal, anti_pump);
    // Late failure (size changed since P1, Map failed, test hook): neutral bilinear, never the original 146.
    const bool full = params_ok && described && w == res_w_ && h == res_h_ && !force_late_failure_ &&
                      !config_.neutral_bilinear;
    last_neutral_ = !full;

    ID3D11Buffer* cbs[2] = {params_cb_.Get(), neural ? weights_cb_.Get() : orig_cb[1]};
    ctx->CSSetConstantBuffers(1, 2, cbs);
    ID3D11SamplerState* samps[2] = {orig_samp[0] ? orig_samp[0] : linear_clamp_sampler_.Get(),
                                    linear_clamp_sampler_.Get()};
    ctx->CSSetSamplers(0, 2, samps);

    auto bind = [&](std::initializer_list<std::pair<UINT, ID3D11ShaderResourceView*>> srvs,
                    std::initializer_list<ID3D11UnorderedAccessView*> uavs) {
        ID3D11ShaderResourceView* s[kSrvCount] = {};
        ctx->CSSetShaderResources(kSrvFirst, kSrvCount, s); // clear first: no SRV+UAV hazard
        ID3D11UnorderedAccessView* u[kUavCount] = {};
        UINT i = 0;
        for (ID3D11UnorderedAccessView* v : uavs) u[i++] = v;
        ctx->CSSetUnorderedAccessViews(0, kUavCount, u, nullptr);
        for (const auto& [slot, v] : srvs) s[slot - kSrvFirst] = v;
        ctx->CSSetShaderResources(kSrvFirst, kSrvCount, s);
    };

    if (full) {
        const uint32_t cur = idx_;
        const uint32_t prev = idx_ ^ 1u;
        const uint32_t hw = (w + 1u) / 2u, hh = (h + 1u) / 2u;
        const bool run_motion = !synth && hist_ok;
        auto mark = [&](int i) { if (pass_ts_[i]) ctx->End(pass_ts_[i]); };
        mark(0);
        if (run_motion) {
            bind({{6, coarse_[prev].srv.Get()}}, {coarse_[cur].uav.Get()});
            ctx->CSSetShader(cs_coarse_.Get(), nullptr, 0);
            CallOrigDispatch(ctx, ((w + 3u) / 4u + 15u) / 16u, ((h + 3u) / 4u + 15u) / 16u, 1u);
            mark(1);

            bind({{7, coarse_[cur].srv.Get()}, {8, half_[prev].srv.Get()}, {9, motion_[prev].srv.Get()}},
                 {half_[cur].uav.Get(), motion_[cur].uav.Get()});
            ctx->CSSetShader(cs_motion_.Get(), nullptr, 0);
            CallOrigDispatch(ctx, (hw + 15u) / 16u, (hh + 15u) / 16u, 1u);
            mark(2);
        }
        if (!run_motion) { mark(1); mark(2); } // skipped passes: zero-length, every query is ended
        if (neural) {
            bind({}, {context_[0].uav.Get(), context_[1].uav.Get(), ultra ? context_[2].uav.Get() : nullptr,
                      ultra ? context_[3].uav.Get() : nullptr});
            ctx->CSSetShader(cs_context_.Get(), nullptr, 0);
            CallOrigDispatch(ctx, (hw + 15u) / 16u, (hh + 15u) / 16u, 1u);
            mark(3);
            bind({{10, context_[0].srv.Get()}, {11, context_[1].srv.Get()}, {12, context_[2].srv.Get()},
                  {13, context_[3].srv.Get()}},
                 {kf0_uav_.Get(), kf1_uav_.Get()});
        } else {
            mark(3);
            bind({}, {kf0_uav_.Get(), kf1_uav_.Get()});
        }
        ctx->CSSetShader(cs_predict_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, (w + 15u) / 16u, (h + 15u) / 16u, 1u);
        mark(4);

        // Pass C: motion and history of the last real frame (this frame's on a real frame).
        const uint32_t mot = run_motion ? cur : last_real_idx();
        const uint32_t hist_read = run_motion ? prev : last_real_idx();
        bind({{2, kf0_srv_.Get()}, {3, kf1_srv_.Get()}, {4, hist_ok ? motion_[mot].srv.Get() : nullptr},
              {5, hist_ok ? hist_[hist_read].srv.Get() : nullptr}},
             {orig_uav[0], run_motion ? hist_[cur].uav.Get() : nullptr});
        ctx->CSSetShader(cs_reconstruct_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
        mark(5);

        if (run_motion) {
            idx_ ^= 1u;
            history_valid_ = true;
        } else if (!synth) {
            history_valid_ = false;
        }
    } else {
        bind({}, {orig_uav[0]});
        ctx->CSSetShader(cs_neutral_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
        history_valid_ = false; // spec 9(b): a late failure resets history
    }

    // Restore Lossless.dll's bindings exactly (null slots included).
    ctx->CSSetShaderResources(kSrvFirst, kSrvCount, orig_srv); // SRVs first: u0..u5 may alias nothing of ours
    ctx->CSSetUnorderedAccessViews(0, kUavSaved, orig_uav, nullptr);
    ctx->CSSetConstantBuffers(1, 2, orig_cb);
    ctx->CSSetSamplers(0, 2, orig_samp);
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    for (auto* p : orig_srv) if (p) p->Release();
    for (auto* p : orig_uav) if (p) p->Release();
    for (auto* p : orig_cb) if (p) p->Release();
    for (auto* p : orig_samp) if (p) p->Release();
    return true;
}

} // namespace lsmod
