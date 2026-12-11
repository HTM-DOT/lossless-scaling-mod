#include "lsfg4_pipeline.h"

#include "mod_hooks.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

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

// Bits per pixel of the formats Lossless binds to Shader 256 (0 = not dumped).
UINT DumpBitsPerPixel(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return 128;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R32G32_FLOAT: return 64;
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R11G11B10_FLOAT: case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R32_FLOAT: return 32;
    case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R16_UNORM: return 16;
    case DXGI_FORMAT_R8_UNORM: return 8;
    default: return 0;
    }
}

// Dump files are written on a background thread: synchronous ~70 MB bursts stalled the game. A file is
// dropped (false) while more than 1 GiB waits for the disk.
std::atomic<size_t> g_dump_pending_bytes{0};

bool WriteFileAsync(std::wstring path, std::vector<uint8_t> bytes) {
    const size_t n = bytes.size();
    if (g_dump_pending_bytes.fetch_add(n) + n > (size_t(1) << 30)) {
        g_dump_pending_bytes -= n;
        return false;
    }
    std::thread([path = std::move(path), bytes = std::move(bytes)] {
        bool ok = false;
        if (FILE* f = _wfopen(path.c_str(), L"wb")) {
            ok = std::fwrite(bytes.data(), bytes.size(), 1, f) == 1;
            ok = (std::fclose(f) == 0) && ok;
        }
        if (!ok) LogMessage(L"WARN", L"LSFG4 flow capture: %s not written", path.c_str());
        g_dump_pending_bytes -= bytes.size();
    }).detach();
    return true;
}

// Map waits for the GPU, and ~20 waits per burst froze the source for over a second (the held truth frame then
// came from much later). A dump only queues its staging copy; FlushDumpReadbacks maps it on a later frame without
// waiting. Guarded by LSFG4Pipeline::mutex_ (every dump runs inside TryInterceptDispatch).
struct PendingReadback {
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> ctx;
    Microsoft::WRL::ComPtr<ID3D11Resource> staging;
    std::vector<uint8_t> header;
    UINT row = 0, rows = 0;
    std::wstring path;
};
std::vector<PendingReadback> g_readbacks;

void FlushDumpReadbacks(ID3D11DeviceContext* ctx, bool wait) {
    for (auto it = g_readbacks.begin(); it != g_readbacks.end();) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (it->ctx.Get() != ctx ||
            FAILED(ctx->Map(it->staging.Get(), 0, D3D11_MAP_READ, wait ? 0 : D3D11_MAP_FLAG_DO_NOT_WAIT, &m))) {
            ++it;
            continue;
        }
        std::vector<uint8_t> bytes(it->header);
        bytes.resize(it->header.size() + size_t(it->row) * it->rows);
        for (UINT y = 0; y < it->rows; ++y) {
            std::memcpy(bytes.data() + it->header.size() + size_t(y) * it->row,
                        static_cast<const uint8_t*>(m.pData) + size_t(y) * m.RowPitch, it->row);
        }
        ctx->Unmap(it->staging.Get(), 0);
        WriteFileAsync(std::move(it->path), std::move(bytes));
        it = g_readbacks.erase(it);
    }
}

// Copies mip `mip` of a Texture2D to the CPU and writes it as a DX10 DDS tagged with `format`
// (the view's typed format; the resource may be typeless), once FlushDumpReadbacks finds the copy done.
bool DumpTexture2D(ID3D11DeviceContext* ctx, ID3D11Resource* res, DXGI_FORMAT format, UINT mip, const std::wstring& path) {
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    if (!res || FAILED(res->QueryInterface(IID_PPV_ARGS(tex.GetAddressOf())))) return false;
    D3D11_TEXTURE2D_DESC d{};
    tex->GetDesc(&d);
    const UINT bpp = DumpBitsPerPixel(format);
    if (bpp == 0 || mip >= d.MipLevels || d.SampleDesc.Count != 1) return false;
    D3D11_TEXTURE2D_DESC sd = d;
    sd.Width = std::max(1u, d.Width >> mip);
    sd.Height = std::max(1u, d.Height >> mip);
    sd.MipLevels = 1;
    sd.ArraySize = 1;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    sd.MiscFlags = 0;
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    ctx->GetDevice(dev.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
    if (FAILED(dev->CreateTexture2D(&sd, nullptr, staging.GetAddressOf()))) return false;
    ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, tex.Get(), D3D11CalcSubresource(mip, 0, d.MipLevels), nullptr);
    const UINT row = sd.Width * bpp / 8;
    uint32_t hdr[1 + 31 + 5] = {};
    hdr[0] = 0x20534444;           // "DDS "
    hdr[1] = 124;                  // header size
    hdr[2] = 0x100F;               // CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT
    hdr[3] = sd.Height;
    hdr[4] = sd.Width;
    hdr[5] = row;
    hdr[7] = 1;                    // mip count
    hdr[19] = 32;                  // pixel format size
    hdr[20] = 0x4;                 // DDPF_FOURCC
    hdr[21] = 0x30315844;          // "DX10"
    hdr[27] = 0x1000;              // DDSCAPS_TEXTURE
    hdr[32] = static_cast<uint32_t>(format);
    hdr[33] = 3;                   // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    hdr[35] = 1;                   // array size
    const auto* h = reinterpret_cast<const uint8_t*>(hdr);
    g_readbacks.push_back({ctx, staging, std::vector<uint8_t>(h, h + sizeof(hdr)), row, sd.Height, path});
    return true;
}

bool DumpSrv(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* srv, const std::wstring& path) {
    if (!srv) return false;
    D3D11_SHADER_RESOURCE_VIEW_DESC vd{};
    srv->GetDesc(&vd);
    Microsoft::WRL::ComPtr<ID3D11Resource> res;
    srv->GetResource(res.GetAddressOf());
    const UINT mip = vd.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2D ? vd.Texture2D.MostDetailedMip : 0;
    return DumpTexture2D(ctx, res.Get(), vd.Format, mip, path);
}

bool DumpConstantBuffer(ID3D11DeviceContext* ctx, ID3D11Buffer* cb, const std::wstring& path) {
    if (!cb) return false;
    D3D11_BUFFER_DESC d{};
    cb->GetDesc(&d);
    D3D11_BUFFER_DESC sd{};
    sd.ByteWidth = d.ByteWidth;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    ctx->GetDevice(dev.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Buffer> staging;
    if (FAILED(dev->CreateBuffer(&sd, nullptr, staging.GetAddressOf()))) return false;
    ctx->CopyResource(staging.Get(), cb);
    g_readbacks.push_back({ctx, staging, {}, d.ByteWidth, 1, path});
    return true;
}

// Resource behind an SRV plus its Texture2D size (0 x 0 when it is not a Texture2D).
Microsoft::WRL::ComPtr<ID3D11Resource> TextureOf(ID3D11ShaderResourceView* srv, UINT* width, UINT* height) {
    *width = 0;
    *height = 0;
    Microsoft::WRL::ComPtr<ID3D11Resource> res;
    if (!srv) {
        return res;
    }
    srv->GetResource(res.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    if (res && SUCCEEDED(res.As(&tex))) {
        D3D11_TEXTURE2D_DESC d{};
        tex->GetDesc(&d);
        *width = d.Width;
        *height = d.Height;
    }
    return res;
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
    compile_failed_device_ = nullptr; // an explicit init (new settings, new shaders) may try again
    if (shaders_compiled_ && device_.Get() == device) {
        return true;
    }
    return InitializeDeviceUnlocked(device);
}

bool LSFG4Pipeline::InitializeDeviceUnlocked(ID3D11Device* device) {
    ShutdownUnlocked();
    device_ = device;

    const std::wstring hlsl_path = shader_dir_ + L"\\lsfg4_interpolate.hlsl";
    const struct {
        const char* entry;
        Microsoft::WRL::ComPtr<ID3D11ComputeShader>* cs;
    } passes[] = {
        {"CS_LSFG4_Synthesis", &cs_synthesis_},
        {"CS_LSFG4_SceneCut", &cs_scene_cut_},
        {"CS_LSFG4_SmoothFlow", &cs_smooth_flow_},
        {"CS_LSFG4_SynthesisFast", &cs_synthesis_fast_},
        {"CS_LSFG4_SynthesisFastHalf", &cs_synthesis_fast_half_},
        {"CS_LSFG4_LumaPyramid", &cs_luma_pyramid_},
        {"CS_LSFG5_SplatPrior", &cs_splat_prior_},
        {"CS_LSFG5_ResolvePrior", &cs_resolve_prior_},
        {"CS_LSFG5_SynthesisTemporal", &cs_synthesis_temporal_},
        {"CS_LSFG5_SynthesisSelect", &cs_synthesis_select_},
    };
    for (const auto& pass : passes) {
        const HRESULT hr = ModHooks::CompileComputeShaderFromFile(
            device, hlsl_path.c_str(), pass.entry, nullptr, pass.cs->GetAddressOf());
        if (FAILED(hr)) {
            LogMessage(L"WARN", L"LSFG4: failed compiling %S (0x%08X); LSFG 3.1 fallback.", pass.entry, hr);
            ShutdownUnlocked();
            device_ = device;
            compile_failed_device_ = device;
            return false;
        }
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

    luma_pyramid_replace_ = ModHooks::DeviceVendorId(device) != 0x8086;
    params_pre_smoothed_ = false;
    params_dirty_ = true;
    shaders_compiled_ = true;
    LogMessage(L"INFO", L"LSFG4: synthesis (Shader 256 contract) + flow smooth + scene-cut guard ready.");
    return true;
}

void LSFG4Pipeline::ResetSmoothFlowResourcesUnlocked() {
    for (size_t i = 0; i < smooth_tex_.size(); ++i) {
        smooth_srv_[i].Reset();
        smooth_uav_[i].Reset();
        smooth_tex_[i].Reset();
    }
    smooth_width_ = 0;
    smooth_height_ = 0;
}

void LSFG4Pipeline::ResetLumaHalfCacheUnlocked() {
    luma_half_ = {};
    luma_half_cursor_ = 0;
    last_cut_frame0_ = nullptr;
    last_cut_frame1_ = nullptr;
    luma_pyramid_seen_ = false;
    scene_cut_dirty_ = true;
}

bool LSFG4Pipeline::EnsureSmoothFlowResourcesUnlocked(ID3D11Device* device, UINT width, UINT height) {
    if (!device || width == 0 || height == 0) {
        return false;
    }
    if (smooth_tex_[0] && smooth_tex_[1] && smooth_width_ == width && smooth_height_ == height) {
        return true;
    }
    ResetSmoothFlowResourcesUnlocked();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    for (size_t i = 0; i < smooth_tex_.size(); ++i) {
        if (FAILED(device->CreateTexture2D(&td, nullptr, smooth_tex_[i].GetAddressOf())) ||
            FAILED(device->CreateShaderResourceView(smooth_tex_[i].Get(), nullptr, smooth_srv_[i].GetAddressOf())) ||
            FAILED(device->CreateUnorderedAccessView(smooth_tex_[i].Get(), nullptr, smooth_uav_[i].GetAddressOf()))) {
            ResetSmoothFlowResourcesUnlocked();
            return false;
        }
    }
    smooth_width_ = width;
    smooth_height_ = height;
    return true;
}

void LSFG4Pipeline::OnResize() {
    std::lock_guard lock(mutex_);
    ResetSmoothFlowResourcesUnlocked();
    ResetTemporalResourcesUnlocked();
    ResetLumaHalfCacheUnlocked();
}

void LSFG4Pipeline::ResetTemporalResourcesUnlocked() {
    for (size_t i = 0; i < history_tex_.size(); ++i) {
        history_uav_[i].Reset();
        history_srv_[i].Reset();
        history_tex_[i].Reset();
    }
    prior_uav_.Reset();
    prior_srv_.Reset();
    prior_tex_.Reset();
    splat_key_uav_.Reset();
    splat_key_tex_.Reset();
    temporal_width_ = temporal_height_ = 0;
    history_valid_ = winner_written_ = false;
}

bool LSFG4Pipeline::EnsureTemporalResourcesUnlocked(UINT width, UINT height) {
    if (!device_ || width == 0 || height == 0 || width * height > (1u << 20)) return false; // 20-bit splat index
    if (prior_tex_ && temporal_width_ == width && temporal_height_ == height) return true;
    ResetTemporalResourcesUnlocked();
    D3D11_TEXTURE2D_DESC td{};
    td.Width = width;
    td.Height = height;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    const std::vector<uint16_t> zeros(static_cast<size_t>(width) * height * 4, 0); // valid = 0
    D3D11_SUBRESOURCE_DATA init{zeros.data(), width * 8, 0};
    bool ok = true;
    for (size_t i = 0; i < history_tex_.size() && ok; ++i) {
        ok = SUCCEEDED(device_->CreateTexture2D(&td, &init, history_tex_[i].GetAddressOf())) &&
             SUCCEEDED(device_->CreateShaderResourceView(history_tex_[i].Get(), nullptr, history_srv_[i].GetAddressOf())) &&
             SUCCEEDED(device_->CreateUnorderedAccessView(history_tex_[i].Get(), nullptr, history_uav_[i].GetAddressOf()));
    }
    ok = ok && SUCCEEDED(device_->CreateTexture2D(&td, &init, prior_tex_.GetAddressOf())) &&
         SUCCEEDED(device_->CreateShaderResourceView(prior_tex_.Get(), nullptr, prior_srv_.GetAddressOf())) &&
         SUCCEEDED(device_->CreateUnorderedAccessView(prior_tex_.Get(), nullptr, prior_uav_.GetAddressOf()));
    td.Format = DXGI_FORMAT_R32_UINT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    ok = ok && SUCCEEDED(device_->CreateTexture2D(&td, nullptr, splat_key_tex_.GetAddressOf())) &&
         SUCCEEDED(device_->CreateUnorderedAccessView(splat_key_tex_.Get(), nullptr, splat_key_uav_.GetAddressOf()));
    if (!ok) {
        ResetTemporalResourcesUnlocked();
        return false;
    }
    temporal_width_ = width;
    temporal_height_ = height;
    return true;
}

// Splat + resolve at flow res: C_T for this sub-frame into prior_tex_ and this pair's winner into
// history_[cur ^ 1]. Returns true when C_T is usable (a previous real pair exists).
bool LSFG4Pipeline::RunTemporalPriorUnlocked(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* flow_a, bool write_winner) {
    UINT fw = 0, fh = 0;
    TextureOf(flow_a, &fw, &fh);
    if (!EnsureTemporalResourcesUnlocked(fw, fh)) return false;
    write_winner = write_winner && !dup_pair_;
    if (pair_dirty_ && write_winner) { // first synthesis of a new source pair: the last real pair's winner becomes the history
        history_cur_ ^= 1;
        history_valid_ = winner_written_;
        winner_written_ = false;
        pair_dirty_ = false;
    }
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u[3];
    for (UINT i = 0; i < 3; ++i) ctx->CSGetUnorderedAccessViews(i, 1, orig_u[i].GetAddressOf());
    ID3D11ShaderResourceView* t8[] = {history_srv_[history_cur_].Get()};
    ctx->CSSetShaderResources(8, 1, t8);
    const UINT gx = (fw + 15) >> 4, gy = (fh + 15) >> 4;
    const UINT zero[4] = {};
    ctx->ClearUnorderedAccessViewUint(splat_key_uav_.Get(), zero);
    ID3D11UnorderedAccessView* key[] = {splat_key_uav_.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, key, nullptr);
    ctx->CSSetShader(cs_splat_prior_.Get(), nullptr, 0);
    CallOrigDispatch(ctx, gx, gy, 1);
    // A duplicate pair (f0, f0) of a ground-truth capture writes no winner: the history skips over it.
    ID3D11UnorderedAccessView* uavs[] = {prior_uav_.Get(), write_winner ? history_uav_[history_cur_ ^ 1].Get() : nullptr,
                                         splat_key_uav_.Get()};
    ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    ctx->CSSetShader(cs_resolve_prior_.Get(), nullptr, 0);
    CallOrigDispatch(ctx, gx, gy, 1);
    if (write_winner) winner_written_ = true;
    ID3D11UnorderedAccessView* rest[] = {orig_u[0].Get(), orig_u[1].Get(), orig_u[2].Get()};
    ctx->CSSetUnorderedAccessViews(0, 3, rest, nullptr);
    return history_valid_;
}

void LSFG4Pipeline::ShutdownUnlocked() {
    ResetSmoothFlowResourcesUnlocked();
    ResetTemporalResourcesUnlocked();
    cs_splat_prior_.Reset();
    cs_resolve_prior_.Reset();
    cs_synthesis_temporal_.Reset();
    cs_synthesis_select_.Reset();
    ResetLumaHalfCacheUnlocked();
    scene_cut_uav_.Reset();
    scene_cut_srv_.Reset();
    scene_cut_buf_.Reset();
    params_cb_.Reset();
    cs_smooth_flow_.Reset();
    cs_scene_cut_.Reset();
    cs_luma_pyramid_.Reset();
    cs_synthesis_fast_half_.Reset();
    cs_synthesis_fast_.Reset();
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

bool LSFG4Pipeline::UpdateParamsBuffer(ID3D11DeviceContext* ctx, bool pre_smoothed) {
    if (!params_dirty_ && params_pre_smoothed_ == pre_smoothed) {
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
    p.PreSmoothed = pre_smoothed ? 1.0f : 0.0f;
    p.HudGuard = config_.lsfg4_hud_guard;
    p.OcclusionStart = config_.lsfg4_occlusion_start;
    p.GhostFree = config_.lsfg4_ghost_free;
    p.EdgeSnap = config_.lsfg4_edge_snap;
    std::memcpy(mapped.pData, &p, sizeof(p));
    ctx->Unmap(params_cb_.Get(), 0);
    params_dirty_ = false;
    params_pre_smoothed_ = pre_smoothed;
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

bool LSFG4Pipeline::InterceptLumaPyramidUnlocked(ID3D11DeviceContext* ctx, UINT tg_x, UINT tg_y, UINT tg_z) {
    if (luma_pyramid_replace_ && cs_luma_pyramid_) {
        Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
        ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
        ctx->CSSetShader(cs_luma_pyramid_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
        ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    } else {
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    }
    ++luma_pyramid_count_;
    luma_pyramid_seen_ = true;
    scene_cut_dirty_ = true;

    // Keep a copy of the pyramid level written to u1 when it is about half the source frame
    // (t0), for CS_LSFG4_SynthesisFastHalf.
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> t0;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> u1;
    ctx->CSGetShaderResources(0, 1, t0.GetAddressOf());
    ctx->CSGetUnorderedAccessViews(1, 1, u1.GetAddressOf());
    if (!t0 || !u1) {
        return true;
    }
    Microsoft::WRL::ComPtr<ID3D11Resource> src_res, dst_res;
    t0->GetResource(src_res.GetAddressOf());
    u1->GetResource(dst_res.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Texture2D> src_tex, dst_tex;
    if (!src_res || !dst_res || FAILED(src_res.As(&src_tex)) || FAILED(dst_res.As(&dst_tex))) {
        return true;
    }
    D3D11_UNORDERED_ACCESS_VIEW_DESC uavd{};
    u1->GetDesc(&uavd);
    if (uavd.ViewDimension != D3D11_UAV_DIMENSION_TEXTURE2D) {
        return true;
    }
    D3D11_TEXTURE2D_DESC sd{}, dd{};
    src_tex->GetDesc(&sd);
    dst_tex->GetDesc(&dd);
    const UINT mip = uavd.Texture2D.MipSlice;
    if (mip >= dd.MipLevels || dd.Format != DXGI_FORMAT_R8_UNORM) {
        return true;
    }
    const UINT mw = std::max(1u, dd.Width >> mip);
    const UINT mh = std::max(1u, dd.Height >> mip);
    if (sd.Width * 2 > mw * 5 || sd.Height * 2 > mh * 5) {
        return true;
    }

    LumaHalfSlot* slot = nullptr;
    for (auto& s : luma_half_) {
        if (s.source == src_res.Get()) {
            slot = &s;
            break;
        }
    }
    if (!slot) {
        slot = &luma_half_[luma_half_cursor_];
        luma_half_cursor_ ^= 1;
    }
    if (!slot->texture || !slot->srv || slot->width != mw || slot->height != mh || slot->format != dd.Format) {
        *slot = {};
        D3D11_TEXTURE2D_DESC td{};
        td.Width = mw;
        td.Height = mh;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = dd.Format;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(device_->CreateTexture2D(&td, nullptr, slot->texture.GetAddressOf())) ||
            FAILED(device_->CreateShaderResourceView(slot->texture.Get(), nullptr, slot->srv.GetAddressOf()))) {
            *slot = {};
            return true;
        }
        slot->width = mw;
        slot->height = mh;
        slot->format = dd.Format;
    }
    ctx->CopySubresourceRegion(slot->texture.Get(), 0, 0, 0, 0, dst_res.Get(), mip, nullptr);
    slot->source = src_res.Get();
    return true;
}

ID3D11ShaderResourceView* LSFG4Pipeline::FindLumaHalf(ID3D11Resource* frame, UINT width, UINT height) const {
    if (!frame || width == 0 || height == 0) {
        return nullptr;
    }
    for (const auto& s : luma_half_) {
        if (s.source == frame && s.srv && width * 2 <= s.width * 5 && height * 2 <= s.height * 5) {
            return s.srv.Get();
        }
    }
    return nullptr;
}

bool LSFG4Pipeline::TryInterceptDispatch(
    ID3D11DeviceContext* ctx,
    const TrackedShader& shader_info,
    UINT tg_x,
    UINT tg_y,
    UINT tg_z) {
    if (!ctx || !shader_info.entry) {
        return false;
    }
    const ShaderRole role = shader_info.entry->role;
    if (role == ShaderRole::LSFG3_Shared_Crop) {
        // A new source frame is being prepared: the scene-cut flag must be recomputed.
        std::lock_guard lock(mutex_);
        scene_cut_dirty_ = true;
        pair_dirty_ = true;
        dup_pair_ = false; // InterceptCropUnlocked sets it when it repeats f0
        if (truth_ == Truth::Idle || truth_ == Truth::Dump) return false;
        return InterceptCropUnlocked(ctx, tg_x, tg_y, tg_z);
    }
    if (role != ShaderRole::LSFG3_Shared_LumaPyramid && role != ShaderRole::LSFG3_Shared_WarpSynth) {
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
            return false; // Vanilla LSFG 3.1 runs.
        }
    }
    if (role == ShaderRole::LSFG3_Shared_LumaPyramid) {
        return InterceptLumaPyramidUnlocked(ctx, tg_x, tg_y, tg_z);
    }

    Microsoft::WRL::ComPtr<ID3D11ComputeShader> orig_cs;
    ctx->CSGetShader(orig_cs.GetAddressOf(), nullptr, nullptr);
    Microsoft::WRL::ComPtr<ID3D11Buffer> orig_b1;
    ctx->CSGetConstantBuffers(1, 1, orig_b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t[4], orig_t5;
    for (UINT i = 0; i < 4; ++i) {
        ctx->CSGetShaderResources(i, 1, orig_t[i].GetAddressOf());
    }
    ctx->CSGetShaderResources(5, 1, orig_t5.GetAddressOf());

    UINT w0 = 0, h0 = 0, w1 = 0, h1 = 0;
    const auto frame0 = TextureOf(orig_t[0].Get(), &w0, &h0);
    const auto frame1 = TextureOf(orig_t[1].Get(), &w1, &h1);

    // Smooth the flow pair once (CS_LSFG4_SmoothFlow) when both flows have the same size.
    bool smooth = false;
    UINT smooth_gx = 0, smooth_gy = 0;
    if (config_.lsfg4_flow_smoothing > 0.0f && cs_smooth_flow_ && orig_t[2] && orig_t[3]) {
        UINT wa = 0, ha = 0, wb = 0, hb = 0;
        TextureOf(orig_t[2].Get(), &wa, &ha);
        TextureOf(orig_t[3].Get(), &wb, &hb);
        if (wa != 0 && ha != 0 && wa == wb && ha == hb && EnsureSmoothFlowResourcesUnlocked(device_.Get(), wa, ha)) {
            smooth = true;
            smooth_gx = (wa + 15) >> 4;
            smooth_gy = (ha + 15) >> 4;
        }
    }
    if (!UpdateParamsBuffer(ctx, smooth)) {
        return false;
    }

    ID3D11Buffer* b1[] = {params_cb_.Get()};
    ctx->CSSetConstantBuffers(1, 1, b1);

    if (config_.lsfg4_scene_cut_threshold > 0.0f &&
        (!luma_pyramid_seen_ || scene_cut_dirty_ || !frame0 || !frame1 ||
         frame0.Get() != last_cut_frame0_ || frame1.Get() != last_cut_frame1_)) {
        DispatchSceneCut(ctx);
        last_cut_frame0_ = frame0.Get();
        last_cut_frame1_ = frame1.Get();
        scene_cut_dirty_ = false;
        ++scene_cut_dispatch_count_;
    }

    if (smooth) {
        Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> orig_u0, orig_u1;
        ctx->CSGetUnorderedAccessViews(0, 1, orig_u0.GetAddressOf());
        ctx->CSGetUnorderedAccessViews(1, 1, orig_u1.GetAddressOf());
        ID3D11UnorderedAccessView* uavs[] = {smooth_uav_[0].Get(), smooth_uav_[1].Get()};
        ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
        ctx->CSSetShader(cs_smooth_flow_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, smooth_gx, smooth_gy, 1);
        ID3D11UnorderedAccessView* rest_uavs[] = {orig_u0.Get(), orig_u1.Get()};
        ctx->CSSetUnorderedAccessViews(0, 2, rest_uavs, nullptr);
        ID3D11ShaderResourceView* flows[] = {smooth_srv_[0].Get(), smooth_srv_[1].Get()};
        ctx->CSSetShaderResources(2, 2, flows);
    }

    ID3D11ShaderResourceView* t5[] = {scene_cut_srv_.Get()};
    ctx->CSSetShaderResources(5, 1, t5);

    // Full synthesis only when an extra the fast variants lack is on.
    ID3D11ComputeShader* synth = cs_synthesis_.Get();
    bool half = false;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t6, orig_t7;
    if (cs_synthesis_fast_ && config_.lsfg4_logit_smoothing <= 0.0f && config_.lsfg4_occlusion_fallback <= 0.0f &&
        config_.lsfg4_ghost_free <= 0.0f && config_.lsfg4_edge_snap <= 0.0f && (smooth || config_.lsfg4_flow_smoothing <= 0.0f)) {
        synth = cs_synthesis_fast_.Get();
        if (cs_synthesis_fast_half_ && config_.lsfg4_consistency_weight > 0.0f) {
            ID3D11ShaderResourceView* luma0 = FindLumaHalf(frame0.Get(), w0, h0);
            ID3D11ShaderResourceView* luma1 = FindLumaHalf(frame1.Get(), w1, h1);
            if (luma0 && luma1) {
                ctx->CSGetShaderResources(6, 1, orig_t6.GetAddressOf());
                ctx->CSGetShaderResources(7, 1, orig_t7.GetAddressOf());
                ID3D11ShaderResourceView* lumas[] = {luma0, luma1};
                ctx->CSSetShaderResources(6, 2, lumas);
                synth = cs_synthesis_fast_half_.Get();
                half = true;
            }
        }
    }
    // TemporalPrior: C_T joins as a third candidate (full-res luma path, like the emulator it was scored on).
    bool temporal = false, temporal_tried = false;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> orig_t8, orig_t9;
    const int temporal_mode = lsfg5_.load(std::memory_order_acquire) ? 2 : config_.lsfg4_temporal_prior;
    if (temporal_mode && synth != cs_synthesis_.Get() && config_.lsfg4_consistency_weight > 0.0f &&
        cs_synthesis_temporal_ && orig_t[2]) {
        temporal_tried = true;
        ctx->CSGetShaderResources(8, 1, orig_t8.GetAddressOf());
        ctx->CSGetShaderResources(9, 1, orig_t9.GetAddressOf());
        ID3D11ShaderResourceView* flow_a = nullptr;
        ctx->CSGetShaderResources(2, 1, &flow_a); // smoothed or raw, whichever the synthesis reads
        temporal = RunTemporalPriorUnlocked(ctx, flow_a);
        if (flow_a) flow_a->Release();
        if (temporal) {
            ID3D11ShaderResourceView* t9[] = {prior_srv_.Get()};
            ctx->CSSetShaderResources(9, 1, t9);
            synth = (temporal_mode == 2 ? cs_synthesis_select_ : cs_synthesis_temporal_).Get();
            ++temporal_synth_count_;
        }
    }
    ctx->CSSetShader(synth, nullptr, 0);
    CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    ++synth_dispatch_count_;
    FlushDumpReadbacks(ctx, false); // earlier frames' dumps
    PollDumpHotkeyUnlocked();
    const bool truth = truth_ == Truth::Dump && dump_left_ == 0;
    const bool prev_pair = truth && truth_next_;
    if (truth) {
        truth_ = Truth::Idle; // first synthesis of the (f0, f2) pair
        dump_tag_ = prev_pair ? L"prev_" : L"";
        StartDumpUnlocked(1);
    }
    if (dump_left_ > 0) {
        if (truth) DumpTruthMidUnlocked(ctx, orig_cs.Get(), orig_t[2].Get(), orig_t[3].Get(), tg_x, tg_y, tg_z);
        DumpSynthesisUnlocked(ctx, orig_t[2].Get(), orig_t[3].Get(), smooth);
        if (prev_pair) {
            truth_prev_ = std::move(truth_next_); // f2: hold back f3 next
            truth_ = Truth::Hold;
        }
    }
    if (truth) {
        truth_next_.Reset(); // already moved, or dropped when the dump could not start
        dump_tag_ = L"";
    }

    // Restore Lossless.dll's state exactly.
    if (temporal_tried) {
        ID3D11ShaderResourceView* rest_t89[] = {orig_t8.Get(), orig_t9.Get()};
        ctx->CSSetShaderResources(8, 2, rest_t89);
    }
    if (half) {
        ++fast_half_count_;
        ID3D11ShaderResourceView* rest_t67[] = {orig_t6.Get(), orig_t7.Get()};
        ctx->CSSetShaderResources(6, 2, rest_t67);
    }
    if (smooth) {
        ID3D11ShaderResourceView* rest_t23[] = {orig_t[2].Get(), orig_t[3].Get()};
        ctx->CSSetShaderResources(2, 2, rest_t23);
    }
    ID3D11ShaderResourceView* rest_t5[] = {orig_t5.Get()};
    ctx->CSSetShaderResources(5, 1, rest_t5);
    ID3D11Buffer* rest_b1[] = {orig_b1.Get()};
    ctx->CSSetConstantBuffers(1, 1, rest_b1);
    ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
    return true;
}

void LSFG4Pipeline::SetParamsForTesting(float consistency_weight, float scene_cut_threshold, float occlusion_fallback, float logit_smoothing, float flow_smoothing, float hud_guard) {
    std::lock_guard lock(mutex_);
    config_.lsfg4_hud_guard = hud_guard;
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
    if (!UpdateParamsBuffer(ctx, params_pre_smoothed_)) {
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

void LSFG4Pipeline::SetTemporalPriorForTesting(int mode) {
    std::lock_guard lock(mutex_);
    config_.lsfg4_temporal_prior = mode;
}

void LSFG4Pipeline::RequestDumpForTesting(const std::wstring& dir, int frames) {
    std::lock_guard lock(mutex_);
    dump_dir_ = dir;
    dump_left_ = frames;
    dump_index_ = 0;
}

void LSFG4Pipeline::FlushDumpsForTesting(ID3D11DeviceContext* ctx) {
    {
        std::lock_guard lock(mutex_);
        FlushDumpReadbacks(ctx, true);
    }
    while (g_dump_pending_bytes.load() != 0) Sleep(1);
}

void LSFG4Pipeline::RequestTruthCaptureForTesting(const std::wstring& dir, int pairs) {
    std::lock_guard lock(mutex_);
    dump_dir_ = dir;
    dump_index_ = 0;
    truth_ = Truth::Arm;
    truth_pairs_left_ = pairs;
}

bool LSFG4Pipeline::InterceptCropUnlocked(ID3D11DeviceContext* ctx, UINT tg_x, UINT tg_y, UINT tg_z) {
    CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> u0;
    ctx->CSGetUnorderedAccessViews(0, 1, u0.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Resource> res;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> tex;
    if (u0) u0->GetResource(res.GetAddressOf());
    if (!res || FAILED(res.As(&tex))) {
        truth_ = Truth::Idle;
        return true;
    }
    D3D11_TEXTURE2D_DESC d{};
    tex->GetDesc(&d);
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    ctx->GetDevice(dev.GetAddressOf());
    auto copy_of = [&](Microsoft::WRL::ComPtr<ID3D11Texture2D>& dst) {
        D3D11_TEXTURE2D_DESC c = d;
        c.Usage = D3D11_USAGE_DEFAULT;
        c.BindFlags = 0;
        c.CPUAccessFlags = 0;
        c.MiscFlags = 0;
        dst.Reset();
        return SUCCEEDED(dev->CreateTexture2D(&c, nullptr, dst.GetAddressOf()));
    };
    if (truth_ == Truth::Arm) { // f0: keep a copy
        truth_next_.Reset();
        truth_ = copy_of(truth_prev_) ? Truth::Hold : Truth::Idle;
        if (truth_ == Truth::Hold) ctx->CopyResource(truth_prev_.Get(), tex.Get());
    } else if (truth_ == Truth::Hold) { // f1: keep it as the truth, LS gets f0 again
        D3D11_TEXTURE2D_DESC p{};
        truth_prev_->GetDesc(&p);
        if (p.Width != d.Width || p.Height != d.Height || p.Format != d.Format || p.MipLevels != d.MipLevels ||
            p.ArraySize != d.ArraySize || !copy_of(truth_mid_)) {
            truth_ = Truth::Idle;
            return true;
        }
        ctx->CopyResource(truth_mid_.Get(), tex.Get());
        ctx->CopyResource(tex.Get(), truth_prev_.Get());
        dup_pair_ = true;
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        u0->GetDesc(&ud);
        truth_format_ = ud.Format;
        truth_mip_ = ud.ViewDimension == D3D11_UAV_DIMENSION_TEXTURE2D ? ud.Texture2D.MipSlice : 0;
        truth_ = Truth::Wait;
    } else if (truth_ == Truth::Wait) { // f2: the next synthesis interpolates f0 -> f2
        truth_ = Truth::Dump;
        if (--truth_pairs_left_ > 0 && copy_of(truth_next_)) ctx->CopyResource(truth_next_.Get(), tex.Get());
    }
    return true;
}

// truth.dds plus the t = 0.5 frame of the same (f0, f2) pair from LSFG 4 (the bound shader) and
// from Shader 256 on the raw flows, so both can be scored against the real mid frame.
void LSFG4Pipeline::DumpTruthMidUnlocked(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs256, ID3D11ShaderResourceView* raw_flow_a,
                                         ID3D11ShaderResourceView* raw_flow_b, UINT tg_x, UINT tg_y, UINT tg_z) {
    CreateDirectoryW(dump_dir_.c_str(), nullptr);
    wchar_t prefix[16]{};
    swprintf(prefix, 16, L"\\f%02d_%ls", dump_index_, dump_tag_);
    const std::wstring p = dump_dir_ + prefix;
    if (!DumpTexture2D(ctx, truth_mid_.Get(), truth_format_, truth_mip_, p + L"truth.dds")) {
        LogMessage(L"WARN", L"LSFG4 truth capture: truth frame not written");
    }
    truth_prev_.Reset();
    truth_mid_.Reset();
    Microsoft::WRL::ComPtr<ID3D11Buffer> b0;
    ctx->CSGetConstantBuffers(0, 1, b0.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> u0;
    ctx->CSGetUnorderedAccessViews(0, 1, u0.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> lsfg4;
    ctx->CSGetShader(lsfg4.GetAddressOf(), nullptr, nullptr);
    Microsoft::WRL::ComPtr<ID3D11Resource> out_res;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> out_tex;
    if (u0) u0->GetResource(out_res.GetAddressOf());
    if (!b0 || !cs256 || !lsfg4 || !out_res || FAILED(out_res.As(&out_tex))) return;

    // LS's constants with Timestamp = 0.5.
    D3D11_BUFFER_DESC bd{};
    b0->GetDesc(&bd);
    D3D11_BUFFER_DESC sd{};
    sd.ByteWidth = bd.ByteWidth;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Microsoft::WRL::ComPtr<ID3D11Buffer> staging, mid_cb;
    if (bd.ByteWidth < sizeof(LSFG3_CB) || FAILED(CallOrigCreateBuffer(device_.Get(), &sd, nullptr, staging.GetAddressOf()))) return;
    ctx->CopyResource(staging.Get(), b0.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m))) return;
    std::vector<uint8_t> bytes(static_cast<const uint8_t*>(m.pData), static_cast<const uint8_t*>(m.pData) + bd.ByteWidth);
    ctx->Unmap(staging.Get(), 0);
    reinterpret_cast<LSFG3_CB*>(bytes.data())->Timestamp = 0.5f;
    D3D11_BUFFER_DESC cd{};
    cd.ByteWidth = bd.ByteWidth;
    cd.Usage = D3D11_USAGE_DEFAULT;
    cd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    D3D11_SUBRESOURCE_DATA init{bytes.data(), 0, 0};
    if (FAILED(CallOrigCreateBuffer(device_.Get(), &cd, &init, mid_cb.GetAddressOf()))) return;

    D3D11_TEXTURE2D_DESC td{};
    out_tex->GetDesc(&td);
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    td.CPUAccessFlags = 0;
    td.MiscFlags = 0;
    D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
    u0->GetDesc(&ud);
    const UINT mip = ud.ViewDimension == D3D11_UAV_DIMENSION_TEXTURE2D ? ud.Texture2D.MipSlice : 0;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> mid_tex;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> mid_uav;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, mid_tex.GetAddressOf())) ||
        FAILED(device_->CreateUnorderedAccessView(mid_tex.Get(), &ud, mid_uav.GetAddressOf()))) return;

    ID3D11Buffer* cbs[] = {mid_cb.Get()};
    ctx->CSSetConstantBuffers(0, 1, cbs);
    const bool temporal = lsfg4.Get() == cs_synthesis_temporal_.Get() || lsfg4.Get() == cs_synthesis_select_.Get();
    if (temporal) { // C_T carried to t = 0.5 too (the frame itself used its own sub-frame phase)
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> flow_a;
        ctx->CSGetShaderResources(2, 1, flow_a.GetAddressOf());
        RunTemporalPriorUnlocked(ctx, flow_a.Get(), false);
        // Binding prior_tex_ as the resolve's UAV made the runtime unbind it from t9: bind it again.
        ID3D11ShaderResourceView* t9[] = {prior_srv_.Get()};
        ctx->CSSetShaderResources(9, 1, t9);
        ctx->CSSetShader(lsfg4.Get(), nullptr, 0);
        // The GPU's own C_T inputs, so the emulator checks the carry and the synthesis ports separately.
        DumpTexture2D(ctx, history_tex_[history_cur_].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, p + L"history.dds");
        DumpTexture2D(ctx, prior_tex_.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, 0, p + L"prior.dds");
    }
    ID3D11UnorderedAccessView* uavs[] = {mid_uav.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    DumpTexture2D(ctx, mid_tex.Get(), ud.Format, mip, p + (temporal ? L"mid_lsfg5.dds" : L"mid_lsfg4.dds"));
    if (temporal && cs_synthesis_fast_) { // LSFG 4 on the same pair, so C_T is scored against it
        ctx->CSSetShader(cs_synthesis_fast_.Get(), nullptr, 0);
        CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
        DumpTexture2D(ctx, mid_tex.Get(), ud.Format, mip, p + L"mid_lsfg4.dds");
    }
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> cur_t23[2];
    ctx->CSGetShaderResources(2, 2, reinterpret_cast<ID3D11ShaderResourceView**>(cur_t23));
    ID3D11ShaderResourceView* raw[] = {raw_flow_a, raw_flow_b};
    ctx->CSSetShaderResources(2, 2, raw);
    ctx->CSSetShader(cs256, nullptr, 0);
    CallOrigDispatch(ctx, tg_x, tg_y, tg_z);
    DumpTexture2D(ctx, mid_tex.Get(), ud.Format, mip, p + L"mid_256.dds");

    ID3D11ShaderResourceView* rest_t23[] = {cur_t23[0].Get(), cur_t23[1].Get()};
    ctx->CSSetShaderResources(2, 2, rest_t23);
    ctx->CSSetShader(lsfg4.Get(), nullptr, 0);
    ID3D11Buffer* rest_cb[] = {b0.Get()};
    ctx->CSSetConstantBuffers(0, 1, rest_cb);
    ID3D11UnorderedAccessView* rest_u0[] = {u0.Get()};
    ctx->CSSetUnorderedAccessViews(0, 1, rest_u0, nullptr);
}

void LSFG4Pipeline::StartDumpUnlocked(int frames) {
    // fNN prefix full: a long session (video replay) continues in a new folder.
    const bool full = dump_index_ + frames > 99 && dump_dir_.rfind(L"\\dumps\\") != std::wstring::npos;
    if (full || dump_dir_.empty() || dump_dir_.rfind(L"\\dumps\\") == std::wstring::npos) {
        // One folder per game (timed captures, see PollDumpHotkeyUnlocked); hotkey bursts continue its fNN numbering.
        const std::wstring base = ModDataDirectory();
        if (base.empty()) return;
        SYSTEMTIME st{};
        GetLocalTime(&st);
        wchar_t name[32]{};
        swprintf(name, 32, L"%04u%02u%02u_%02u%02u%02u", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
        CreateDirectoryW(base.c_str(), nullptr);
        CreateDirectoryW((base + L"\\dumps").c_str(), nullptr);
        dump_dir_ = base + L"\\dumps\\" + name + (dump_game_.empty() ? L"" : L"_" + dump_game_);
        dump_index_ = 0;
    }
    if (dump_index_ + frames > 99) return; // fNN prefix
    dump_left_ = frames;
    LogMessage(L"INFO", L"LSFG4 flow capture: dumping %d generated frame(s) to %s", frames, dump_dir_.c_str());
}

// Exe name (no extension) of the foreground window's process; L"" when it is Lossless Scaling itself.
static std::wstring ForegroundGameName() {
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    if (!pid || pid == GetCurrentProcessId()) return L"";
    std::wstring name = L"game";
    if (HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
        wchar_t path[MAX_PATH];
        DWORD n = MAX_PATH;
        if (QueryFullProcessImageNameW(h, 0, path, &n)) {
            const std::wstring p(path, n);
            const std::wstring file = p.substr(p.find_last_of(L'\\') + 1);
            name = file.substr(0, file.rfind(L'.'));
        }
        CloseHandle(h);
    }
    return name;
}

void LSFG4Pipeline::PollDumpHotkeyUnlocked() {
    // shortcut: GetAsyncKeyState sees nothing while an elevated (admin / anti-cheat) game has focus;
    // FlowCapture=N in the INI is the reliable path.
    const bool down = (GetAsyncKeyState(VK_F10) & 0x8000) && (GetAsyncKeyState(VK_CONTROL) & 0x8000) &&
                      (GetAsyncKeyState(VK_SHIFT) & 0x8000);
    if (down && !dump_key_down_ && dump_left_ == 0) StartDumpUnlocked(kDumpFrames);
    dump_key_down_ = down;
    if (config_.lsfg4_flow_capture_seconds > 0 && dump_left_ == 0 && truth_ == Truth::Idle) {
        const ULONGLONG now = GetTickCount64();
        const ULONGLONG every = ULONGLONG(config_.lsfg4_flow_capture_seconds) * 1000;
        if (next_auto_dump_ms_ == 0) {
            next_auto_dump_ms_ = now + every; // skip start-up frames
        } else if (now >= next_auto_dump_ms_) {
            next_auto_dump_ms_ = now + every;
            const std::wstring game = ForegroundGameName();
            if (game.empty()) return; // Lossless Scaling itself in front: not game frames
            if (game != dump_game_) { // one folder (and FlowCaptureMax budget) per game: scenarios never mix
                dump_game_ = game;
                dump_dir_.clear();
                auto_dumps_ = 0;
            }
            if (auto_dumps_ >= config_.lsfg4_flow_capture_max) return;
            ++auto_dumps_;
            truth_ = Truth::Arm; // ground-truth capture over the next 3 (burst: 5) source frames
            truth_pairs_left_ = config_.lsfg4_flow_capture_burst;
        }
    }
}

void LSFG4Pipeline::DumpSynthesisUnlocked(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* raw_flow_a,
                                          ID3D11ShaderResourceView* raw_flow_b, bool smoothed) {
    CreateDirectoryW(dump_dir_.c_str(), nullptr);
    wchar_t prefix[16]{};
    swprintf(prefix, 16, L"\\f%02d_%ls", dump_index_, dump_tag_);
    const std::wstring p = dump_dir_ + prefix;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> t[5];
    for (UINT i = 0; i < 5; ++i) ctx->CSGetShaderResources(i, 1, t[i].GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11Buffer> b0, b1;
    ctx->CSGetConstantBuffers(0, 1, b0.GetAddressOf());
    ctx->CSGetConstantBuffers(1, 1, b1.GetAddressOf());
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> u0;
    ctx->CSGetUnorderedAccessViews(0, 1, u0.GetAddressOf());

    bool ok = DumpSrv(ctx, t[0].Get(), p + L"frame0.dds");
    ok = DumpSrv(ctx, t[1].Get(), p + L"frame1.dds") && ok;
    ok = DumpSrv(ctx, raw_flow_a, p + L"flowA.dds") && ok;
    ok = DumpSrv(ctx, raw_flow_b, p + L"flowB.dds") && ok;
    if (smoothed) {
        DumpSrv(ctx, t[2].Get(), p + L"flowA_smooth.dds");
        DumpSrv(ctx, t[3].Get(), p + L"flowB_smooth.dds");
    }
    ok = DumpSrv(ctx, t[4].Get(), p + L"logits.dds") && ok;
    if (u0) {
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        u0->GetDesc(&ud);
        Microsoft::WRL::ComPtr<ID3D11Resource> res;
        u0->GetResource(res.GetAddressOf());
        ok = DumpTexture2D(ctx, res.Get(), ud.Format, ud.ViewDimension == D3D11_UAV_DIMENSION_TEXTURE2D ? ud.Texture2D.MipSlice : 0,
                           p + L"output.dds") && ok;
    }
    ok = DumpConstantBuffer(ctx, b0.Get(), p + L"cb0.bin") && ok;
    DumpConstantBuffer(ctx, b1.Get(), p + L"cb1.bin");
    if (!ok) {
        LogMessage(L"WARN", L"LSFG4 flow capture: frame %d incomplete (unsupported format or copy failure)", dump_index_);
    }
    if (!*dump_tag_) ++dump_index_; // fNN_prev_ shares NN with the pair that follows it
    if (--dump_left_ == 0) {
        LogMessage(L"INFO", L"LSFG4 flow capture: done (%d frames)", dump_index_);
    }
}

} // namespace lsmod
