// LS3 hardware benchmark and headless eval runner.
//
// Timing mode (D3D11 timestamp queries, median of 100 runs after warmup, every hardware adapter):
//   ls3_bench <Lossless_ori.dll> <shader_dir> [inW inH outW outH] [--warp]
//   prints: Adapter,InRes,OutRes,LS1_ms,LS2_ms,LS3_Eco_ms,LS3_Ultra_ms
//   (default sizes: 1280x720->1920x1080 and 678x376->1017x564; -1 means the path could not run)
//
// Eval mode (writes <out_dir>/<method>/frame_XXXX.ppm for bilinear, ls1, ls2, ls3_eco, ls3_ultra):
//   ls3_bench --eval-dir <Lossless_ori.dll> <shader_dir> <in_dir> <out_dir> <outW> <outH> [--warp]
//   reads <in_dir>/frame_0000.ppm, frame_0001.ppm, ... (binary P6, maxval 255, all the same size).
//
// Each method runs the real LS1 Balanced chain (147 -> 148 -> 149 -> 146 from Lossless_ori.dll)
// with the mod's pipeline standing in for the Dispatch hook, exactly as in the game.
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lossless_types.h"
#include "ls2_pipeline.h"
#include "ls3_pipeline.h"

using Microsoft::WRL::ComPtr;

namespace {

using Intercept = std::function<bool(ID3D11DeviceContext*, const lsmod::TrackedShader&, UINT, UINT)>;

std::vector<uint8_t> LoadRc(HMODULE m, int id) {
    HRSRC r = FindResourceW(m, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!r) return {};
    auto* p = static_cast<const uint8_t*>(LockResource(LoadResource(m, r)));
    return std::vector<uint8_t>(p, p + SizeofResource(m, r));
}

lsmod::TrackedShader Tracked(uint16_t id) {
    lsmod::TrackedShader t;
    for (const auto& e : lsmod::kKnownShaders)
        if (e.resource_id == id) t.entry = &e;
    return t;
}

bool FileExists(const std::wstring& p) {
    const DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

struct Tex {
    ComPtr<ID3D11Texture2D> t;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

struct Gpu {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::wstring name;

    Tex MakeTex(uint32_t w, uint32_t h, DXGI_FORMAT f, const void* init = nullptr, UINT pitch = 0) {
        Tex x;
        D3D11_TEXTURE2D_DESC d{w, h, 1, 1, f, {1, 0}, D3D11_USAGE_DEFAULT,
                               D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, 0, 0};
        D3D11_SUBRESOURCE_DATA sd{init, pitch, 0};
        dev->CreateTexture2D(&d, init ? &sd : nullptr, x.t.GetAddressOf());
        if (!x.t) return x;
        dev->CreateShaderResourceView(x.t.Get(), nullptr, x.srv.GetAddressOf());
        dev->CreateUnorderedAccessView(x.t.Get(), nullptr, x.uav.GetAddressOf());
        return x;
    }

    // Median GPU milliseconds of `body` over `runs` timed runs after `warmup` untimed ones.
    double Time(const std::function<void()>& body, int runs = 100, int warmup = 10) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, qt{D3D11_QUERY_TIMESTAMP, 0};
        for (int i = 0; i < warmup; ++i) body();
        std::vector<double> ms;
        for (int i = 0; i < runs; ++i) {
            ComPtr<ID3D11Query> dj, a, b;
            dev->CreateQuery(&qd, dj.GetAddressOf());
            dev->CreateQuery(&qt, a.GetAddressOf());
            dev->CreateQuery(&qt, b.GetAddressOf());
            ctx->Begin(dj.Get());
            ctx->End(a.Get());
            body();
            ctx->End(b.Get());
            ctx->End(dj.Get());
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dd{};
            UINT64 t0 = 0, t1 = 0;
            while (ctx->GetData(dj.Get(), &dd, sizeof(dd), 0) == S_FALSE) {}
            while (ctx->GetData(a.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
            while (ctx->GetData(b.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
            if (!dd.Disjoint && dd.Frequency) ms.push_back(double(t1 - t0) * 1000.0 / double(dd.Frequency));
        }
        if (ms.empty()) return -1.0;
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    }
};

// LS1 Balanced chain wired like LS1::Process; `ic` stands in for the mod's Dispatch hook.
struct Rig {
    Gpu* g = nullptr;
    uint32_t iw = 0, ih = 0, ow = 0, oh = 0;
    Tex in, fa, fb, res, out;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> samp;
    ComPtr<ID3D11ComputeShader> cs[4];
    const uint16_t ids[4] = {147, 148, 149, 146};

    bool Setup(Gpu& gpu, HMODULE ori, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
        g = &gpu;
        iw = in_w; ih = in_h; ow = out_w; oh = out_h;
        for (int i = 0; i < 4; ++i) {
            const auto b = LoadRc(ori, ids[i]);
            if (b.empty() || FAILED(g->dev->CreateComputeShader(b.data(), b.size(), nullptr, cs[i].GetAddressOf())))
                return false;
        }
        in = g->MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        fa = g->MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        fb = g->MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        res = g->MakeTex(iw * 2, ih * 2, DXGI_FORMAT_R8_SNORM);
        out = g->MakeTex(ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM);
        lsmod::LS1_CB c{iw, ih, iw, ih, 0, 0, 0, 0, ow, oh, 0, 0};
        D3D11_BUFFER_DESC bd{(sizeof(c) + 15) & ~15u, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        uint8_t buf[64] = {};
        std::memcpy(buf, &c, sizeof(c));
        D3D11_SUBRESOURCE_DATA sd{buf, 0, 0};
        g->dev->CreateBuffer(&bd, &sd, cb.GetAddressOf());
        D3D11_SAMPLER_DESC sm{};
        sm.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sm.AddressU = sm.AddressV = sm.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        g->dev->CreateSamplerState(&sm, samp.GetAddressOf());
        return in.t && fa.t && fb.t && res.t && out.t && cb && samp;
    }
    void Upload(const std::vector<uint32_t>& px) {
        g->ctx->UpdateSubresource(in.t.Get(), 0, nullptr, px.data(), iw * 4, 0);
    }
    static void Clear(ID3D11DeviceContext* c) {
        ID3D11UnorderedAccessView* u[2] = {};
        ID3D11ShaderResourceView* s[8] = {};
        c->CSSetUnorderedAccessViews(0, 2, u, nullptr); // UAVs first, then SRVs
        c->CSSetShaderResources(0, 8, s);
    }
    void Run(ID3D11DeviceContext* c, const Intercept& ic, int pass, uint32_t w, uint32_t h) {
        c->CSSetShader(cs[pass].Get(), nullptr, 0);
        const UINT gx = (w + 15) / 16, gy = (h + 15) / 16;
        if (!ic || !ic(c, Tracked(ids[pass]), gx, gy)) c->Dispatch(gx, gy, 1);
    }
    void Frame(const Intercept& ic) {
        ID3D11DeviceContext* c = g->ctx.Get();
        ID3D11Buffer* cbs[] = {cb.Get()};
        ID3D11SamplerState* ss[] = {samp.Get()};
        c->CSSetConstantBuffers(0, 1, cbs);
        c->CSSetSamplers(0, 1, ss);
        const struct { ID3D11ShaderResourceView* t; ID3D11UnorderedAccessView* u; } p[3] = {
            {in.srv.Get(), fa.uav.Get()}, {fa.srv.Get(), fb.uav.Get()}, {fb.srv.Get(), res.uav.Get()}};
        for (int i = 0; i < 3; ++i) {
            Clear(c);
            c->CSSetShaderResources(0, 1, &p[i].t);
            c->CSSetUnorderedAccessViews(0, 1, &p[i].u, nullptr);
            Run(c, ic, i, iw, ih);
        }
        Clear(c);
        ID3D11ShaderResourceView* srvs[] = {res.srv.Get(), in.srv.Get()};
        ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
        c->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        c->CSSetShaderResources(0, 2, srvs);
        Run(c, ic, 3, ow, oh);
        Clear(c);
    }
    // RGBA8 output read back row by row (RowPitch may be wider than ow * 4).
    std::vector<uint8_t> ReadRgb() {
        D3D11_TEXTURE2D_DESC d{};
        out.t->GetDesc(&d);
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> st;
        std::vector<uint8_t> rgb;
        if (FAILED(g->dev->CreateTexture2D(&d, nullptr, st.GetAddressOf()))) return rgb;
        g->ctx->CopyResource(st.Get(), out.t.Get());
        D3D11_MAPPED_SUBRESOURCE m{};
        if (FAILED(g->ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) return rgb;
        rgb.resize(static_cast<size_t>(ow) * oh * 3);
        for (uint32_t y = 0; y < oh; ++y) {
            const uint8_t* row = static_cast<const uint8_t*>(m.pData) + static_cast<size_t>(y) * m.RowPitch;
            for (uint32_t x = 0; x < ow; ++x)
                for (int k = 0; k < 3; ++k) rgb[(static_cast<size_t>(y) * ow + x) * 3 + k] = row[x * 4 + k];
        }
        g->ctx->Unmap(st.Get(), 0);
        return rgb;
    }
};

// One upscaling method: owns its pipeline and exposes the Dispatch stand-in.
struct Method {
    std::string name;
    std::unique_ptr<lsmod::LS2Pipeline> ls2;
    std::unique_ptr<lsmod::LS3Pipeline> ls3;
    bool ok = true;
    Intercept ic;
};

Method MakeMethod(const std::string& name, ID3D11Device* dev, const std::wstring& sdir) {
    Method m;
    m.name = name;
    if (name == "ls2") {
        m.ls2 = std::make_unique<lsmod::LS2Pipeline>(lsmod::ModConfig{});
        m.ok = m.ls2->InitializeDevice(dev, sdir);
        auto* p = m.ls2.get();
        m.ic = [p](ID3D11DeviceContext* c, const lsmod::TrackedShader& t, UINT x, UINT y) {
            return p->TryInterceptDispatch(c, t, x, y, 1);
        };
    } else if (name != "ls1") {
        lsmod::Ls3Config cfg;
        cfg.tier = name == "ls3_ultra" ? 2u : 1u;
        cfg.neutral_bilinear = name == "bilinear";
        m.ls3 = std::make_unique<lsmod::LS3Pipeline>(cfg);
        m.ok = m.ls3->InitializeDevice(dev, sdir);
        auto* p = m.ls3.get();
        m.ic = [p](ID3D11DeviceContext* c, const lsmod::TrackedShader& t, UINT x, UINT y) {
            return p->TryInterceptDispatch(c, t, x, y, 1);
        };
    }
    return m;
}

// The plan's strict flags (OPTIMIZATION_LEVEL3 | WARNINGS_ARE_ERRORS). The runtime keeps a
// retry without WARNINGS_ARE_ERRORS, so this check reports whether that retry would be needed.
void StrictCompileCheck(const std::wstring& sdir) {
    const std::wstring file = sdir + L"\\ls3_upscale.hlsl";
    for (const char* e : {"CS_LS3_NeutralBilinear", "CS_LS3_CoarsePyramid", "CS_LS3_ContextAndMotion", "CS_LS3_ContextNet",
                          "CS_LS3_PredictKernelField", "CS_LS3_ContinuousReconstructTSR"}) {
        ComPtr<ID3DBlob> code, err;
        const HRESULT hr = D3DCompileFromFile(file.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, e, "cs_5_0",
                                              D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS, 0,
                                              code.GetAddressOf(), err.GetAddressOf());
        std::printf("# strict compile %s: %s%s\n", e, SUCCEEDED(hr) ? "OK" : "FAILED ",
                    SUCCEEDED(hr) ? "" : (err ? static_cast<const char*>(err->GetBufferPointer()) : "?"));
        // Register footprint of the build the mod actually runs (no warnings-as-errors).
        ComPtr<ID3DBlob> rc, re, dis;
        if (FAILED(D3DCompileFromFile(file.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, e, "cs_5_0",
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, rc.GetAddressOf(), re.GetAddressOf())) ||
            FAILED(D3DDisassemble(rc->GetBufferPointer(), rc->GetBufferSize(), 0, nullptr, dis.GetAddressOf())))
            continue;
        const std::string asm_text(static_cast<const char*>(dis->GetBufferPointer()), dis->GetBufferSize());
        unsigned temps = 0, indexable = 0, tgsm = 0, n = 0, stride = 0, count = 0;
        for (size_t at = 0; (at = asm_text.find("dcl_", at)) != std::string::npos; ++at) {
            const char* l = asm_text.c_str() + at;
            if (std::sscanf(l, "dcl_temps %u", &n) == 1) temps = n;
            else if (std::sscanf(l, "dcl_indexableTemp x%*u[%u]", &n) == 1) indexable += n;
            else if (std::sscanf(l, "dcl_tgsm_structured g%*u, %u, %u", &stride, &count) == 2) tgsm += stride * count;
            else if (std::sscanf(l, "dcl_tgsm_raw g%*u, %u", &n) == 1) tgsm += n;
        }
        std::printf("# registers %s: temps=%u indexable=%u groupshared_bytes=%u\n", e, temps, indexable, tgsm);
    }
}

// Median GPU ms of each LS3 pass of one `frame` (A0, A1, ContextNet, B, C; a skipped pass reads 0).
// `before` runs untimed ahead of every timed frame (e.g. the LSFG sub-frame hint).
void PassTimes(Gpu& g, lsmod::LS3Pipeline* p, const std::function<void()>& before,
               const std::function<void()>& frame, double out[5], int runs = 50) {
    for (int i = 0; i < 5; ++i) out[i] = -1.0;
    D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, qt{D3D11_QUERY_TIMESTAMP, 0};
    for (int i = 0; i < 10; ++i) { before(); frame(); }
    std::vector<double> v[5];
    for (int r = 0; r < runs; ++r) {
        ComPtr<ID3D11Query> dj, q[6];
        ID3D11Query* raw[6];
        g.dev->CreateQuery(&qd, dj.GetAddressOf());
        for (int i = 0; i < 6; ++i) { g.dev->CreateQuery(&qt, q[i].GetAddressOf()); raw[i] = q[i].Get(); }
        before();
        g.ctx->Begin(dj.Get());
        p->SetPassTimestampsForTesting(raw);
        frame();
        p->SetPassTimestampsForTesting(nullptr);
        g.ctx->End(dj.Get());
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dd{};
        while (g.ctx->GetData(dj.Get(), &dd, sizeof(dd), 0) == S_FALSE) {}
        UINT64 t[6] = {};
        bool ok = !dd.Disjoint && dd.Frequency;
        for (int i = 0; i < 6 && ok; ++i) {
            HRESULT hr = S_FALSE;
            for (int spin = 0; spin < 10000000 && hr == S_FALSE; ++spin) hr = g.ctx->GetData(q[i].Get(), &t[i], sizeof(t[i]), 0);
            ok = hr == S_OK;
        }
        if (!ok) continue; // frame fell back to neutral bilinear: no pass timestamps
        for (int i = 0; i < 5; ++i) v[i].push_back(double(t[i + 1] - t[i]) * 1000.0 / double(dd.Frequency));
    }
    for (int i = 0; i < 5; ++i) {
        if (v[i].empty()) continue;
        std::sort(v[i].begin(), v[i].end());
        out[i] = v[i][v[i].size() / 2];
    }
}

std::vector<uint32_t> Pattern(uint32_t w, uint32_t h) { // 8x8 colour blocks, ~25% edge pixels
    std::vector<uint32_t> px(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            px[static_cast<size_t>(y) * w + x] =
                0xFF000000u | ((((x / 8) * 73856093u) ^ ((y / 8) * 19349663u)) & 0x00FFFFFFu);
    return px;
}

std::vector<Gpu> Devices(bool warp) {
    std::vector<Gpu> out;
    ComPtr<IDXGIFactory1> f;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(f.GetAddressOf())))) {
        ComPtr<IDXGIAdapter1> ad;
        for (UINT i = 0; f->EnumAdapters1(i, ad.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d;
            ad->GetDesc1(&d);
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            Gpu g;
            g.name = d.Description;
            D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
            if (SUCCEEDED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION,
                                            g.dev.GetAddressOf(), nullptr, g.ctx.GetAddressOf())))
                out.push_back(g);
        }
    }
    if (warp) {
        Gpu g;
        g.name = L"WARP";
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &fl, 1, D3D11_SDK_VERSION,
                                        g.dev.GetAddressOf(), nullptr, g.ctx.GetAddressOf())))
            out.push_back(g);
    }
    return out;
}

bool ReadPpm(const std::wstring& path, uint32_t& w, uint32_t& h, std::vector<uint32_t>& px) {
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return false;
    auto token = [&]() {
        std::string t;
        int c;
        while ((c = std::fgetc(f)) != EOF) {
            if (c == '#') { while ((c = std::fgetc(f)) != EOF && c != '\n') {} continue; }
            if (std::isspace(c)) { if (!t.empty()) break; continue; }
            t.push_back(static_cast<char>(c));
        }
        return t;
    };
    bool ok = token() == "P6";
    const std::string ws = ok ? token() : "", hs = ok ? token() : "", ms = ok ? token() : "";
    w = ok ? static_cast<uint32_t>(std::atoi(ws.c_str())) : 0;
    h = ok ? static_cast<uint32_t>(std::atoi(hs.c_str())) : 0;
    ok = ok && w > 0 && h > 0 && ms == "255";
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    ok = ok && std::fread(rgb.data(), 1, rgb.size(), f) == rgb.size();
    std::fclose(f);
    if (!ok) return false;
    px.resize(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < px.size(); ++i)
        px[i] = 0xFF000000u | rgb[i * 3] | (uint32_t(rgb[i * 3 + 1]) << 8) | (uint32_t(rgb[i * 3 + 2]) << 16);
    return true;
}

bool WritePpm(const std::wstring& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb) {
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    const bool ok = std::fwrite(rgb.data(), 1, rgb.size(), f) == rgb.size();
    return std::fclose(f) == 0 && ok;
}

std::wstring FrameName(int i) {
    wchar_t b[32];
    swprintf(b, 32, L"frame_%04d.ppm", i);
    return b;
}

int EvalMode(HMODULE ori, const std::wstring& sdir, const std::wstring& in_dir, const std::wstring& out_dir,
             uint32_t ow, uint32_t oh, bool warp) {
    std::vector<std::vector<uint32_t>> frames;
    uint32_t iw = 0, ih = 0;
    for (int i = 0;; ++i) {
        const std::wstring p = in_dir + L"\\" + FrameName(i);
        if (!FileExists(p)) break;
        uint32_t w = 0, h = 0;
        std::vector<uint32_t> px;
        if (!ReadPpm(p, w, h, px)) { std::fwprintf(stderr, L"error: %ls is not a binary P6 PPM (maxval 255)\n", p.c_str()); return 2; }
        if (i > 0 && (w != iw || h != ih)) { std::fwprintf(stderr, L"error: %ls is %ux%u, expected %ux%u\n", p.c_str(), w, h, iw, ih); return 2; }
        iw = w; ih = h;
        frames.push_back(std::move(px));
    }
    if (frames.empty()) { std::fwprintf(stderr, L"error: no %ls\\frame_0000.ppm\n", in_dir.c_str()); return 2; }

    auto devs = Devices(warp);
    if (devs.empty()) { std::fprintf(stderr, "error: no D3D11 hardware adapter (pass --warp for WARP)\n"); return 3; }
    Gpu& g = warp ? devs.back() : devs.front();
    std::printf("# eval on %ls: %zu frames %ux%u -> %ux%u\n", g.name.c_str(), frames.size(), iw, ih, ow, oh);
    StrictCompileCheck(sdir);
    CreateDirectoryW(out_dir.c_str(), nullptr);
    int failed = 0;
    for (const char* name : {"bilinear", "ls1", "ls2", "ls3_eco", "ls3_ultra"}) {
        Rig rig;
        if (!rig.Setup(g, ori, iw, ih, ow, oh)) { std::fprintf(stderr, "error: cannot build the LS1 chain\n"); return 3; }
        Method m = MakeMethod(name, g.dev.Get(), sdir);
        if (!m.ok) { std::fprintf(stderr, "warning: %s pipeline failed to initialise, skipped\n", name); ++failed; continue; }
        const std::wstring dir = out_dir + L"\\" + std::wstring(name, name + std::strlen(name));
        CreateDirectoryW(dir.c_str(), nullptr);
        for (size_t i = 0; i < frames.size(); ++i) {
            rig.Upload(frames[i]);
            rig.Frame(m.ic);
            const auto rgb = rig.ReadRgb();
            if (rgb.empty() || !WritePpm(dir + L"\\" + FrameName(static_cast<int>(i)), ow, oh, rgb)) {
                std::fprintf(stderr, "error: readback or write failed for %s frame %zu\n", name, i);
                return 4;
            }
        }
        std::printf("%s: %zu frames written\n", name, frames.size());
    }
    return failed ? 5 : 0;
}

int BenchMode(HMODULE ori, const std::wstring& sdir, const std::vector<uint32_t>& sizes, bool warp) {
    auto devs = Devices(warp);
    if (devs.empty()) { std::fprintf(stderr, "error: no D3D11 hardware adapter (pass --warp for WARP)\n"); return 3; }
    StrictCompileCheck(sdir);
    // LS3 *_ms = real frame (A0 + A1 + B + C, history write); *_X2_ms = mean of one LSFG sub-frame (B + C,
    // read-only history) and one real frame, i.e. the per-presented-frame cost under LSFG X2.
    std::printf("Adapter,InRes,OutRes,LS1_ms,LS2_ms,LS3_Eco_ms,LS3_Ultra_ms,LS3_Eco_X2_ms,LS3_Ultra_X2_ms\n");
    std::vector<std::string> pass_rows;
    for (Gpu& g : devs) {
        for (size_t s = 0; s + 3 < sizes.size(); s += 4) {
            const uint32_t iw = sizes[s], ih = sizes[s + 1], ow = sizes[s + 2], oh = sizes[s + 3];
            double ms[6] = {-1, -1, -1, -1, -1, -1};
            const char* names[4] = {"ls1", "ls2", "ls3_eco", "ls3_ultra"};
            for (int k = 0; k < 4; ++k) {
                Rig rig;
                if (!rig.Setup(g, ori, iw, ih, ow, oh)) break;
                rig.Upload(Pattern(iw, ih));
                Method m = MakeMethod(names[k], g.dev.Get(), sdir);
                if (!m.ok) continue;
                ms[k] = g.Time([&] { rig.Frame(m.ic); });
                if (m.ls3) {
                    lsmod::LS3Pipeline* p = m.ls3.get();
                    ms[k + 2] = 0.5 * g.Time([&] {
                        p->NoteSynthesisDispatch(true); // next frame = LSFG 4/5 sub-frame
                        rig.Frame(m.ic);
                        rig.Frame(m.ic);
                    });
                    double real_p[5], sub_p[5];
                    PassTimes(g, p, [] {}, [&] { rig.Frame(m.ic); }, real_p);
                    PassTimes(g, p, [&] { rig.Frame(m.ic); p->NoteSynthesisDispatch(true); }, [&] { rig.Frame(m.ic); }, sub_p);
                    for (int f = 0; f < 2; ++f) {
                        const double* t = f ? sub_p : real_p;
                        char row[256];
                        std::snprintf(row, sizeof(row), "%ls,%ux%u,%ux%u,%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f", g.name.c_str(),
                                      iw, ih, ow, oh, k == 2 ? "Eco" : "Ultra", f ? "sub" : "real", t[0], t[1], t[2], t[3], t[4]);
                        pass_rows.push_back(row);
                    }
                }
            }
            std::printf("%ls,%ux%u,%ux%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", g.name.c_str(), iw, ih, ow, oh, ms[0], ms[1],
                        ms[2], ms[3], ms[4], ms[5]);
        }
    }
    // Per-pass split of the LS3 rows above (median of each pass, so the sum can differ slightly).
    std::printf("\nAdapter,InRes,OutRes,Tier,Frame,A0_Coarse_ms,A1_Motion_ms,ContextNet_ms,B_Kernel_ms,C_Reconstruct_ms\n");
    for (const std::string& r : pass_rows) std::printf("%s\n", r.c_str());
    return 0;
}

void Usage() {
    std::fprintf(stderr,
                 "usage: ls3_bench <Lossless_ori.dll> <shader_dir> [inW inH outW outH] [--warp]\n"
                 "       ls3_bench --eval-dir <Lossless_ori.dll> <shader_dir> <in_dir> <out_dir> <outW> <outH> [--warp]\n");
}

bool ParseSize(const std::wstring& s, uint32_t& v) {
    wchar_t* end = nullptr;
    const unsigned long n = std::wcstoul(s.c_str(), &end, 10);
    if (!end || *end || n == 0 || n > 16384) return false;
    v = static_cast<uint32_t>(n);
    return true;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    bool warp = false, eval = false;
    std::vector<std::wstring> a;
    for (int i = 1; i < argc; ++i) {
        const std::wstring s = argv[i];
        if (s == L"--warp") warp = true;
        else if (s == L"--eval-dir") eval = true;
        else a.push_back(s);
    }
    if ((eval && a.size() != 6) || (!eval && a.size() != 2 && a.size() != 6)) { Usage(); return 1; }
    std::vector<uint32_t> sizes(4);
    const size_t first_size = eval ? 4 : 2;
    if (eval) sizes.resize(2);
    for (size_t i = first_size; i < a.size(); ++i)
        if (!ParseSize(a[i], sizes[i - first_size])) { std::fwprintf(stderr, L"error: invalid size '%ls'\n", a[i].c_str()); Usage(); return 1; }
    if (!eval && a.size() == 2) sizes = {1280, 720, 1920, 1080, 678, 376, 1017, 564};

    if (!FileExists(a[0])) { std::fwprintf(stderr, L"error: Lossless_ori.dll not found: %ls\n", a[0].c_str()); return 1; }
    HMODULE ori = LoadLibraryExW(a[0].c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if (!ori || LoadRc(ori, 146).empty()) { std::fwprintf(stderr, L"error: %ls has no LS1 shader resources\n", a[0].c_str()); return 1; }
    if (!FileExists(a[1] + L"\\ls3_upscale.hlsl")) {
        std::fwprintf(stderr, L"error: %ls\\ls3_upscale.hlsl not found\n", a[1].c_str());
        return 1;
    }
    return eval ? EvalMode(ori, a[1], a[2], a[3], sizes[0], sizes[1], warp) : BenchMode(ori, a[1], sizes, warp);
}
