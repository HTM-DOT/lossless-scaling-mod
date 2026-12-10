// GPU cost benchmark for the LS1 / LS2 / LSFG 3.1 / LSFG 4 passes on every hardware adapter.
// Uses the real DXBC from Lossless_ori.dll and the mod's HLSL, timed with D3D11 timestamp
// queries (median of N runs). Inputs are synthetic; costs do not depend on image content.
//
// usage: ls2_lsfg4_bench [path\to\Lossless_ori.dll] [shader_dir] [in_w in_h out_w out_h]
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

struct Ls1Cb { uint32_t v[12]; };
struct Lsfg3Cb { uint32_t off[2], first, firstS, colorKind, hdr; float invScale, ts, uiThr, pad[3]; };
struct Ls2Params { float sharp, dering, aa, detail, hdrScale, mode, p1, p2; };
struct Lsfg4Params { float consistency, cut, occl, logit, flow, pad[3]; };

std::vector<uint8_t> LoadRc(HMODULE m, int id) {
    HRSRC r = FindResourceW(m, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!r) return {};
    auto* p = static_cast<const uint8_t*>(LockResource(LoadResource(m, r)));
    return std::vector<uint8_t>(p, p + SizeofResource(m, r));
}

struct Gpu {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::wstring name;

    ComPtr<ID3D11ComputeShader> FromBytes(const std::vector<uint8_t>& b) {
        ComPtr<ID3D11ComputeShader> cs;
        if (!b.empty()) dev->CreateComputeShader(b.data(), b.size(), nullptr, cs.GetAddressOf());
        return cs;
    }
    ComPtr<ID3D11ComputeShader> FromHlsl(const std::wstring& file, const char* entry) {
        ComPtr<ID3DBlob> code, err;
        if (FAILED(D3DCompileFromFile(file.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, "cs_5_0",
                                      D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.GetAddressOf(), err.GetAddressOf()))) {
            std::printf("  compile %s failed: %s\n", entry, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
            return nullptr;
        }
        ComPtr<ID3D11ComputeShader> cs;
        dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, cs.GetAddressOf());
        return cs;
    }
    struct Tex { ComPtr<ID3D11Texture2D> t; ComPtr<ID3D11ShaderResourceView> srv; ComPtr<ID3D11UnorderedAccessView> uav; };
    Tex MakeTex(uint32_t w, uint32_t h, DXGI_FORMAT f) {
        Tex x;
        D3D11_TEXTURE2D_DESC d{w, h, 1, 1, f, {1, 0}, D3D11_USAGE_DEFAULT,
                               D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, 0, 0};
        std::vector<uint32_t> init(static_cast<size_t>(w) * h * 4, 0x3C003C00u); // ~1.0h / mid-grey bytes
        D3D11_SUBRESOURCE_DATA sd{init.data(), w * 16, 0};
        dev->CreateTexture2D(&d, &sd, x.t.GetAddressOf());
        dev->CreateShaderResourceView(x.t.Get(), nullptr, x.srv.GetAddressOf());
        dev->CreateUnorderedAccessView(x.t.Get(), nullptr, x.uav.GetAddressOf());
        return x;
    }
    ComPtr<ID3D11Buffer> MakeCb(const void* data, UINT size) {
        D3D11_BUFFER_DESC d{(size + 15) & ~15u, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        std::vector<uint8_t> tmp(d.ByteWidth, 0);
        std::memcpy(tmp.data(), data, size);
        D3D11_SUBRESOURCE_DATA sd{tmp.data(), 0, 0};
        ComPtr<ID3D11Buffer> b;
        dev->CreateBuffer(&d, &sd, b.GetAddressOf());
        return b;
    }

    // Median GPU milliseconds of `body` over `runs` iterations.
    double Time(const std::function<void()>& body, int runs = 60) {
        D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        D3D11_QUERY_DESC qt{D3D11_QUERY_TIMESTAMP, 0};
        std::vector<double> ms;
        for (int i = 0; i < runs + 5; ++i) {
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
            while (ctx->GetData(dj.Get(), &dd, sizeof(dd), 0) == S_FALSE) {}
            UINT64 t0 = 0, t1 = 0;
            while (ctx->GetData(a.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
            while (ctx->GetData(b.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
            if (i >= 5 && !dd.Disjoint && dd.Frequency) ms.push_back(double(t1 - t0) * 1000.0 / double(dd.Frequency));
        }
        if (ms.empty()) return -1.0;
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    }
};

void Unbind(ID3D11DeviceContext* c) {
    ID3D11ShaderResourceView* s[8] = {};
    ID3D11UnorderedAccessView* u[2] = {};
    c->CSSetShaderResources(0, 8, s);
    c->CSSetUnorderedAccessViews(0, 2, u, nullptr);
}

void Dispatch(ID3D11DeviceContext* c, ID3D11ComputeShader* cs, std::initializer_list<ID3D11ShaderResourceView*> srvs,
              std::initializer_list<ID3D11UnorderedAccessView*> uavs, uint32_t w, uint32_t h, uint32_t group = 16) {
    Unbind(c);
    std::vector<ID3D11ShaderResourceView*> s(srvs);
    std::vector<ID3D11UnorderedAccessView*> u(uavs);
    if (!s.empty()) c->CSSetShaderResources(0, static_cast<UINT>(s.size()), s.data());
    if (!u.empty()) c->CSSetUnorderedAccessViews(0, static_cast<UINT>(u.size()), u.data(), nullptr);
    c->CSSetShader(cs, nullptr, 0);
    c->Dispatch((w + group - 1) / group, (h + group - 1) / group, 1);
}

float HalfToFloat(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(m), -24);
    uint32_t bits = e == 31 ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Phase 1 go/no-go: original DXBC of CNN shader <id> vs its lifted HLSL (tools/bench/dxbc_lift_proto.py),
// <dir>\<id>.hlsl (fp32) and <dir>\<id>_m16.hlsl (min16float hints kept), recompiled with O3. Same device,
// same synthetic inputs (R16G16B16A16_FLOAT, as the CNN feature maps), so the output diff checks the lift.
int CnnMode(int argc, wchar_t** argv) {
    if (argc < 7) { std::printf("usage: ls2_lsfg4_bench cnn <Lossless_ori.dll> <lifted dir> <w> <h> <id> [id ...]\n"); return 1; }
    HMODULE m = LoadLibraryExW(argv[2], nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if (!m) { std::printf("cannot open %ls\n", argv[2]); return 1; }
    const std::wstring dir = argv[3];
    const uint32_t w = _wtoi(argv[4]), h = _wtoi(argv[5]);
    ComPtr<IDXGIFactory1> f;
    CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(f.GetAddressOf()));
    ComPtr<IDXGIAdapter1> ad;
    std::printf("CNN shaders at %ux%u (median GPU ms; diff = max |lifted - original| over all UAV texels)\n", w, h);
    for (UINT i = 0; f->EnumAdapters1(i, ad.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d;
        ad->GetDesc1(&d);
        if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        Gpu g;
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION,
                                     g.dev.GetAddressOf(), nullptr, g.ctx.GetAddressOf()))) continue;
        std::printf("\n== %ls\n", d.Description);
        ID3D11DeviceContext* c = g.ctx.Get();
        std::vector<Gpu::Tex> srv, uav;
        uint32_t seed = 12345u;
        std::vector<uint16_t> px(static_cast<size_t>(w) * h * 4);
        for (int k = 0; k < 16; ++k) {
            auto t = g.MakeTex(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            for (auto& v : px) {  // random sign, |v| in [0.25, 2): keeps every conv layer in range
                seed = seed * 1664525u + 1013904223u;
                v = static_cast<uint16_t>(((seed >> 31) << 15) | ((13u + (seed >> 8) % 3u) << 10) | ((seed >> 12) & 0x3FFu));
            }
            c->UpdateSubresource(t.t.Get(), 0, nullptr, px.data(), w * 8, 0);
            (k < 12 ? srv : uav).push_back(t);
        }
        const float cbv[8] = {0, 0, 0, 0, 0, 0, 0, 0.5f};  // cb0[0].w = 0 (int flag), cb0[1].w = 0.5 (phase)
        auto cb = g.MakeCb(cbv, sizeof(cbv));
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        ComPtr<ID3D11SamplerState> samp;
        g.dev->CreateSamplerState(&sd, samp.GetAddressOf());
        ID3D11SamplerState* ss[] = {samp.Get(), samp.Get()};
        ID3D11ShaderResourceView* sv[12];
        ID3D11UnorderedAccessView* uv[4];
        for (int k = 0; k < 12; ++k) sv[k] = srv[k].srv.Get();
        for (int k = 0; k < 4; ++k) uv[k] = uav[k].uav.Get();
        D3D11_TEXTURE2D_DESC td;
        uav[0].t->GetDesc(&td);
        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> stage;
        g.dev->CreateTexture2D(&td, nullptr, stage.GetAddressOf());
        auto run = [&](ID3D11ComputeShader* cs) {
            c->CSSetShaderResources(0, 12, sv);
            c->CSSetUnorderedAccessViews(0, 4, uv, nullptr);
            c->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
            c->CSSetSamplers(0, 2, ss);
            c->CSSetShader(cs, nullptr, 0);
            c->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
        };
        auto readback = [&](ID3D11ComputeShader* cs) {
            std::vector<float> out;
            for (auto& t : uav) {  // clear, so a UAV the shader never writes compares equal
                const float z[4] = {0, 0, 0, 0};
                c->ClearUnorderedAccessViewFloat(t.uav.Get(), z);
            }
            run(cs);
            for (auto& t : uav) {
                c->CopyResource(stage.Get(), t.t.Get());
                D3D11_MAPPED_SUBRESOURCE ms;
                if (FAILED(c->Map(stage.Get(), 0, D3D11_MAP_READ, 0, &ms))) return out;
                for (uint32_t y = 0; y < h; ++y) {
                    auto* row = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(ms.pData) + size_t(y) * ms.RowPitch);
                    for (uint32_t x = 0; x < w * 4; ++x) out.push_back(HalfToFloat(row[x]));
                }
                c->Unmap(stage.Get(), 0);
            }
            return out;
        };
        for (int a = 6; a < argc; ++a) {
            const int id = _wtoi(argv[a]);
            auto ori = g.FromBytes(LoadRc(m, id));
            auto l32 = g.FromHlsl(dir + L"\\" + argv[a] + L".hlsl", "main");
            auto l16 = g.FromHlsl(dir + L"\\" + argv[a] + L"_m16.hlsl", "main");
            if (!ori || !l32) { std::printf("  %d: shader missing\n", id); continue; }
            const auto ref = readback(ori.Get());
            const double t0 = g.Time([&] { run(ori.Get()); });
            std::printf("  %d original %.3f ms", id, t0);
            for (auto [name, cs] : {std::pair{"fp32", l32.Get()}, std::pair{"m16", l16.Get()}}) {
                if (!cs) continue;
                const auto o = readback(cs);
                double diff = 0;
                for (size_t k = 0; k < o.size() && k < ref.size(); ++k) diff = std::max(diff, double(std::fabs(o[k] - ref[k])));
                const double t = g.Time([&] { run(cs); });
                std::printf(" | %s %.3f ms (%.2fx, diff %.4f)", name, t, t0 / t, diff);
            }
            std::printf("\n");
        }
    }
    return 0;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc > 1 && std::wstring(argv[1]) == L"cnn") return CnnMode(argc, argv);
    std::wstring ori = argc > 1 ? argv[1] : L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless_ori.dll";
    std::wstring sdir = argc > 2 ? argv[2] : L"shaders";
    uint32_t iw = argc > 6 ? _wtoi(argv[3]) : 1280, ih = argc > 6 ? _wtoi(argv[4]) : 720;
    uint32_t ow = argc > 6 ? _wtoi(argv[5]) : 1920, oh = argc > 6 ? _wtoi(argv[6]) : 1080;

    HMODULE m = LoadLibraryExW(ori.c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if (!m) { std::printf("cannot open %ls\n", ori.c_str()); return 1; }
    const std::wstring ls2 = sdir + L"\\ls2_upscale.hlsl", fg4 = sdir + L"\\lsfg4_interpolate.hlsl";

    ComPtr<IDXGIFactory1> f;
    CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(f.GetAddressOf()));
    ComPtr<IDXGIAdapter1> ad;
    std::printf("Input %ux%u -> output %ux%u (median GPU ms)\n", iw, ih, ow, oh);
    for (UINT i = 0; f->EnumAdapters1(i, ad.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d;
        ad->GetDesc1(&d);
        if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        Gpu g;
        g.name = d.Description;
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (FAILED(D3D11CreateDevice(ad.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &fl, 1, D3D11_SDK_VERSION,
                                     g.dev.GetAddressOf(), nullptr, g.ctx.GetAddressOf()))) continue;
        std::printf("\n== %ls\n", g.name.c_str());
        ID3D11DeviceContext* c = g.ctx.Get();

        auto in = g.MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        {   // Realistic content: 8x8 colour blocks (~25% of pixels sit on an edge).
            std::vector<uint32_t> px(static_cast<size_t>(iw) * ih);
            for (uint32_t y = 0; y < ih; ++y)
                for (uint32_t x = 0; x < iw; ++x) {
                    const uint32_t h = ((x / 8) * 73856093u) ^ ((y / 8) * 19349663u);
                    px[static_cast<size_t>(y) * iw + x] = 0xFF000000u | (h & 0x00FFFFFFu);
                }
            g.ctx->UpdateSubresource(in.t.Get(), 0, nullptr, px.data(), iw * 4, 0);
        }
        auto fA = g.MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM), fB = g.MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        auto aa = g.MakeTex(iw, ih, DXGI_FORMAT_R8G8B8A8_UNORM);
        auto res = g.MakeTex(iw * 2, ih * 2, DXGI_FORMAT_R8_SNORM);
        auto res16 = g.MakeTex(iw * 2, ih * 2, DXGI_FORMAT_R16G16_FLOAT);
        auto out = g.MakeTex(ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM);
        Ls1Cb cb{{iw, ih, iw, ih, 0, 0, 0, 0, ow, oh, 0, 0}};
        auto b0 = g.MakeCb(&cb, sizeof(cb));
        Ls2Params lp{0.0f, 0.85f, 0.75f, 0.7f, 1.0f, 1.0f, 0, 0};
        auto b1 = g.MakeCb(&lp, sizeof(lp));
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        ComPtr<ID3D11SamplerState> samp;
        g.dev->CreateSamplerState(&sd, samp.GetAddressOf());
        ID3D11Buffer* cbs[] = {b0.Get(), b1.Get()};
        ID3D11SamplerState* ss[] = {samp.Get(), samp.Get()};

        auto p1 = g.FromBytes(LoadRc(m, 159)), p2 = g.FromBytes(LoadRc(m, 160)), p3 = g.FromBytes(LoadRc(m, 161));
        auto p1p = g.FromBytes(LoadRc(m, 145)), s146 = g.FromBytes(LoadRc(m, 146)), s256 = g.FromBytes(LoadRc(m, 256));
        auto fused = g.FromHlsl(ls2, "CS_LS2_FusedDetail"), recon = g.FromHlsl(ls2, "CS_LS2_Reconstruct");
        auto edgeaa = g.FromHlsl(ls2, "CS_LS2_EdgeAA");
        auto synth = g.FromHlsl(fg4, "CS_LSFG4_Synthesis"), cut = g.FromHlsl(fg4, "CS_LSFG4_SceneCut");

        auto setup = [&]() { c->CSSetConstantBuffers(0, 2, cbs); c->CSSetSamplers(0, 2, ss); };
        auto ls1_cnn = [&]() {
            Dispatch(c, p1.Get(), {in.srv.Get()}, {fA.uav.Get()}, iw, ih);
            Dispatch(c, p2.Get(), {fA.srv.Get()}, {fB.uav.Get()}, iw, ih);
            Dispatch(c, p3.Get(), {fB.srv.Get()}, {res.uav.Get()}, iw, ih);
        };
        setup();
        const double t_ls1 = g.Time([&] { ls1_cnn(); Dispatch(c, s146.Get(), {res.srv.Get(), in.srv.Get()}, {out.uav.Get()}, ow, oh); });
        const double t_ls1p = g.Time([&] {
            Dispatch(c, p1p.Get(), {in.srv.Get()}, {res.uav.Get()}, iw, ih);
            Dispatch(c, s146.Get(), {res.srv.Get(), in.srv.Get()}, {out.uav.Get()}, ow, oh); });
        std::printf("  LS1 Balanced (147-149 + 146)        : %6.3f ms\n", t_ls1);
        std::printf("  LS1 Performance (141-145 + 146)     : %6.3f ms\n", t_ls1p);
        if (recon) {
            const double t_recon = g.Time([&] { Dispatch(c, recon.Get(), {res.srv.Get(), in.srv.Get()}, {out.uav.Get()}, ow, oh); });
            const double t_146 = g.Time([&] { Dispatch(c, s146.Get(), {res.srv.Get(), in.srv.Get()}, {out.uav.Get()}, ow, oh); });
            std::printf("    146 alone %.3f ms | CS_LS2_Reconstruct alone %.3f ms\n", t_146, t_recon);
            double t_aa = 0.0;
            if (edgeaa) {
                t_aa = g.Time([&] { Dispatch(c, edgeaa.Get(), {in.srv.Get()}, {aa.uav.Get()}, iw, ih); });
                std::printf("    CS_LS2_EdgeAA alone %.3f ms\n", t_aa);
            }
            const double t_ls2 = g.Time([&] {
                if (edgeaa) Dispatch(c, edgeaa.Get(), {in.srv.Get()}, {aa.uav.Get()}, iw, ih);
                ls1_cnn();
                Dispatch(c, recon.Get(), {res.srv.Get(), aa.srv.Get()}, {out.uav.Get()}, ow, oh); });
            std::printf("  LS2 Balanced (AA + LS1 CNN + recon) : %6.3f ms\n", t_ls2);
            if (fused) {
                const double t_ls2f = g.Time([&] {
                    if (edgeaa) Dispatch(c, edgeaa.Get(), {in.srv.Get()}, {aa.uav.Get()}, iw, ih);
                    Dispatch(c, fused.Get(), {aa.srv.Get()}, {res16.uav.Get()}, iw, ih);
                    Dispatch(c, recon.Get(), {res16.srv.Get(), aa.srv.Get()}, {out.uav.Get()}, ow, oh); });
                std::printf("  LS2 Performance (AA + fused + recon): %6.3f ms\n", t_ls2f);
            }
        }

        // Frame generation synthesis at output resolution.
        auto c0 = g.MakeTex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT), c1 = g.MakeTex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto fl0 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT), fl1 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto lg = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT);
        auto fout = g.MakeTex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT);
        Lsfg3Cb fcb{{0, 0}, 0, 0, 0, 0, 1.0f, 0.5f, 0.5f, {0, 0, 0}};
        Lsfg4Params fp{1.0f, 0.3f, 0.0f, 0.0f, 1.0f, {0, 0, 0}};
        auto fb0 = g.MakeCb(&fcb, sizeof(fcb)), fb1 = g.MakeCb(&fp, sizeof(fp));
        D3D11_BUFFER_DESC bd{16, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, 0, 0, 0};
        ComPtr<ID3D11Buffer> cutBuf;
        g.dev->CreateBuffer(&bd, nullptr, cutBuf.GetAddressOf());
        D3D11_SHADER_RESOURCE_VIEW_DESC svd{};
        svd.Format = DXGI_FORMAT_R32_FLOAT; svd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER; svd.Buffer.NumElements = 1;
        D3D11_UNORDERED_ACCESS_VIEW_DESC uvd{};
        uvd.Format = DXGI_FORMAT_R32_FLOAT; uvd.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; uvd.Buffer.NumElements = 1;
        ComPtr<ID3D11ShaderResourceView> cutSrv;
        ComPtr<ID3D11UnorderedAccessView> cutUav;
        g.dev->CreateShaderResourceView(cutBuf.Get(), &svd, cutSrv.GetAddressOf());
        g.dev->CreateUnorderedAccessView(cutBuf.Get(), &uvd, cutUav.GetAddressOf());
        ID3D11Buffer* fcbs[] = {fb0.Get(), fb1.Get()};
        c->CSSetConstantBuffers(0, 2, fcbs);
        const double t_256 = g.Time([&] {
            Dispatch(c, s256.Get(), {c0.srv.Get(), c1.srv.Get(), fl0.srv.Get(), fl1.srv.Get(), lg.srv.Get()}, {fout.uav.Get()}, ow, oh); });
        std::printf("  LSFG 3.1 synthesis (Shader 256)     : %6.3f ms per generated frame\n", t_256);
        if (synth && cut) {
            const double t_fg4 = g.Time([&] {
                Dispatch(c, cut.Get(), {c0.srv.Get(), c1.srv.Get()}, {cutUav.Get()}, 1, 1, 1);
                Dispatch(c, synth.Get(), {c0.srv.Get(), c1.srv.Get(), fl0.srv.Get(), fl1.srv.Get(), lg.srv.Get(), cutSrv.Get()},
                         {fout.uav.Get()}, ow, oh); });
            std::printf("  LSFG 4 synthesis (+ scene cut)      : %6.3f ms per generated frame\n", t_fg4);
        }
        // The path the INI defaults take in-game: SceneCut + SmoothFlow + SynthesisFast(Half).
        auto smoothCs = g.FromHlsl(fg4, "CS_LSFG4_SmoothFlow");
        auto fastCs = g.FromHlsl(fg4, "CS_LSFG4_SynthesisFast"), halfCs = g.FromHlsl(fg4, "CS_LSFG4_SynthesisFastHalf");
        if (cut && smoothCs && fastCs && halfCs) {
            auto sf0 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT), sf1 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT);
            auto lh0 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R8_UNORM), lh1 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R8_UNORM);
            Lsfg4Params pp{1.0f, 0.3f, 0.0f, 0.0f, 1.0f, {1.0f, 0, 0}}; // pad[0] = PreSmoothed
            auto pb1 = g.MakeCb(&pp, sizeof(pp));
            ID3D11Buffer* pcbs[] = {fb0.Get(), pb1.Get()};
            c->CSSetConstantBuffers(0, 2, pcbs);
            auto smooth = [&] { Dispatch(c, smoothCs.Get(), {c0.srv.Get(), c1.srv.Get(), fl0.srv.Get(), fl1.srv.Get()}, {sf0.uav.Get(), sf1.uav.Get()}, ow / 2, oh / 2); };
            auto cutPass = [&] { Dispatch(c, cut.Get(), {c0.srv.Get(), c1.srv.Get()}, {cutUav.Get()}, 1, 1, 1); };
            auto fast = [&](ID3D11ComputeShader* cs) {
                Dispatch(c, cs, {c0.srv.Get(), c1.srv.Get(), sf0.srv.Get(), sf1.srv.Get(), lg.srv.Get(), cutSrv.Get(), lh0.srv.Get(), lh1.srv.Get()},
                         {fout.uav.Get()}, ow, oh); };
            const double t_smooth = g.Time(smooth), t_cut = g.Time(cutPass);
            const double t_fast = g.Time([&] { fast(fastCs.Get()); }), t_half = g.Time([&] { fast(halfCs.Get()); });
            const double t_path = g.Time([&] { cutPass(); smooth(); fast(halfCs.Get()); });
            std::printf("    SmoothFlow %.3f | SceneCut %.3f | SynthesisFast %.3f | SynthesisFastHalf %.3f ms\n", t_smooth, t_cut, t_fast, t_half);
            std::printf("  LSFG 4 in-game path (cut+smooth+half): %6.3f ms per generated frame\n", t_path);
            // TemporalPrior=1: splat + resolve at flow res, then the 3-candidate synthesis.
            auto splatCs = g.FromHlsl(fg4, "CS_LSFG5_SplatPrior"), resolveCs = g.FromHlsl(fg4, "CS_LSFG5_ResolvePrior");
            auto tempCs = g.FromHlsl(fg4, "CS_LSFG5_SynthesisTemporal"), selCs = g.FromHlsl(fg4, "CS_LSFG5_SynthesisSelect");
            if (splatCs && resolveCs && tempCs && selCs) {
                const uint32_t fw = ow / 4, fh = oh / 4; // in-game flow res
                // MakeTex's 1.0h fill: every history cell valid, moving (1, 1) px, so C_T = (-.5, -.5, .5, .5)
                // is 1.5 px off A = B = (1, 1, 1, 1): every pixel takes the 3-candidate path (worst case).
                auto hist = g.MakeTex(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT), win = g.MakeTex(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT);
                auto prior = g.MakeTex(fw, fh, DXGI_FORMAT_R16G16B16A16_FLOAT), key = g.MakeTex(fw, fh, DXGI_FORMAT_R32_UINT);
                auto carry = [&] {
                    const UINT z[4] = {};
                    c->ClearUnorderedAccessViewUint(key.uav.Get(), z);
                    Dispatch(c, splatCs.Get(), {c0.srv.Get(), c1.srv.Get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, hist.srv.Get()},
                             {key.uav.Get()}, fw, fh);
                    Dispatch(c, resolveCs.Get(), {c0.srv.Get(), c1.srv.Get(), sf0.srv.Get(), sf1.srv.Get(), lg.srv.Get(), cutSrv.Get(),
                                                  nullptr, nullptr, hist.srv.Get()}, {prior.uav.Get(), win.uav.Get(), key.uav.Get()}, fw, fh);
                };
                // Real pairs have A != B: the 2-candidate path (not the A == B 4-fetch shortcut) is the baseline.
                auto fa2 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT), fb2 = g.MakeTex(ow / 2, oh / 2, DXGI_FORMAT_R16G16B16A16_FLOAT);
                const float fbv[4] = {-2.0f, 1.0f, 3.0f, -1.0f};
                c->ClearUnorderedAccessViewFloat(fb2.uav.Get(), fbv);
                auto fast2 = [&] {
                    Dispatch(c, fastCs.Get(), {c0.srv.Get(), c1.srv.Get(), fa2.srv.Get(), fb2.srv.Get(), lg.srv.Get(), cutSrv.Get()}, {fout.uav.Get()}, ow, oh); };
                auto temporal = [&] {
                    Dispatch(c, tempCs.Get(), {c0.srv.Get(), c1.srv.Get(), fa2.srv.Get(), fb2.srv.Get(), lg.srv.Get(), cutSrv.Get(),
                                               nullptr, nullptr, nullptr, prior.srv.Get()}, {fout.uav.Get()}, ow, oh); };
                auto select = [&] {
                    Dispatch(c, selCs.Get(), {c0.srv.Get(), c1.srv.Get(), fa2.srv.Get(), fb2.srv.Get(), lg.srv.Get(), cutSrv.Get(),
                                              nullptr, nullptr, nullptr, prior.srv.Get()}, {fout.uav.Get()}, ow, oh); };
                const double t_carry = g.Time(carry), t_fast2 = g.Time(fast2), t_temp = g.Time(temporal), t_sel = g.Time(select);
                const float zf[4] = {};
                c->ClearUnorderedAccessViewFloat(prior.uav.Get(), zf); // C_T invalid everywhere: the skip path
                const double t_skip = g.Time(temporal);
                std::printf("  TemporalPrior (A != B): Splat+Resolve %.3f | SynthesisFast %.3f -> Temporal, C_T distinct "
                            "everywhere %.3f (+%.3f) / nowhere %.3f (+%.3f) ms\n",
                            t_carry, t_fast2, t_temp, t_temp - t_fast2, t_skip, t_skip - t_fast2);
                std::printf("  TemporalPrior=2 (selector, every pixel): %.3f ms (+%.3f vs SynthesisFast, +%.3f vs C_T) + Splat+Resolve\n",
                            t_sel, t_sel - t_fast2, t_sel - t_temp);
            }
        }
        Unbind(c);
    }
    return 0;
}
