#include "capture_opt.h"
#include "lossless_types.h"
#include "ls2_pipeline.h"
#include "lsfg4_pipeline.h"
#include "mod_hooks.h"

#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg)); \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
HMODULE LoadOriginalSteamLosslessDll(DWORD flags) {
    static constexpr const wchar_t* kCandidates[] = {
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless_orig.dll",
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless_ori.dll",
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless.dll",
    };
    for (const wchar_t* path : kCandidates) {
        HMODULE h = LoadLibraryExW(path, nullptr, flags);
        if (!h) {
            continue;
        }
        if (FindResourceW(h, MAKEINTRESOURCEW(146), RT_RCDATA) != nullptr) {
            return h;
        }
        FreeLibrary(h);
    }
    return nullptr;
}

bool LoadRcDataResource(HMODULE mod, uint16_t id, std::vector<uint8_t>& out_bytes) {
    HRSRC rsrc = FindResourceW(mod, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!rsrc) return false;
    DWORD sz = SizeofResource(mod, rsrc);
    HGLOBAL hg = LoadResource(mod, rsrc);
    if (!hg || sz == 0) return false;
    const void* ptr = LockResource(hg);
    if (!ptr) return false;
    out_bytes.assign(static_cast<const uint8_t*>(ptr), static_cast<const uint8_t*>(ptr) + sz);
    return true;
}

uint16_t FloatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) ++h; // round half up
    return static_cast<uint16_t>(h);
}

struct Tex {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
};

Tex MakeTex(ID3D11Device* dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt, const void* data, uint32_t pitch, bool uav) {
    Tex t;
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);
    D3D11_SUBRESOURCE_DATA sd{data, pitch, 0};
    CHECK(SUCCEEDED(dev->CreateTexture2D(&td, data ? &sd : nullptr, t.tex.GetAddressOf())), "CreateTexture2D");
    if (t.tex) {
        dev->CreateShaderResourceView(t.tex.Get(), nullptr, t.srv.GetAddressOf());
        if (uav) dev->CreateUnorderedAccessView(t.tex.Get(), nullptr, t.uav.GetAddressOf());
    }
    return t;
}

Tex MakeRgba16f(ID3D11Device* dev, uint32_t w, uint32_t h, const std::vector<float>& rgba) {
    std::vector<uint16_t> half(rgba.size());
    for (size_t i = 0; i < rgba.size(); ++i) half[i] = FloatToHalf(rgba[i]);
    return MakeTex(dev, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, half.data(), w * 8u, false);
}

Tex MakeOutF32(ID3D11Device* dev, uint32_t w, uint32_t h) {
    return MakeTex(dev, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0, true);
}

std::vector<float> ReadbackF32(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex) {
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> st;
    std::vector<float> out(static_cast<size_t>(td.Width) * td.Height * 4u, 0.0f);
    if (FAILED(dev->CreateTexture2D(&td, nullptr, st.GetAddressOf()))) return out;
    ctx->CopyResource(st.Get(), tex);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        for (uint32_t y = 0; y < td.Height; ++y) {
            std::memcpy(&out[static_cast<size_t>(y) * td.Width * 4u],
                        static_cast<const uint8_t*>(m.pData) + static_cast<size_t>(y) * m.RowPitch, td.Width * 16u);
        }
        ctx->Unmap(st.Get(), 0);
    }
    // The blocking Map(READ) above makes the D3D11 runtime restore its context dispatch table;
    // in Lossless.dll the next Present / CreateBuffer / CreateSRV hook re-asserts the hooks.
    lsmod::ModHooks::Instance().ReassertHooks();
    return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float MeanAbsDiffRgb(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    size_t n = 0;
    for (size_t i = 0; i + 3 < a.size() && i + 3 < b.size(); i += 4) {
        for (int c = 0; c < 3; ++c) { s += std::fabs(a[i + c] - b[i + c]); ++n; }
    }
    return n ? static_cast<float>(s / static_cast<double>(n)) : 0.0f;
}

bool AllFinite(const std::vector<float>& v) {
    for (float f : v) if (!std::isfinite(f)) return false;
    return true;
}

ComPtr<ID3D11Buffer> MakeCb(ID3D11Device* dev, const void* data, UINT size) {
    D3D11_BUFFER_DESC d{size, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    D3D11_SUBRESOURCE_DATA sd{data, 0, 0};
    ComPtr<ID3D11Buffer> b;
    CHECK(SUCCEEDED(dev->CreateBuffer(&d, &sd, b.GetAddressOf())), "CreateBuffer cb");
    return b;
}

ComPtr<ID3D11SamplerState> MakeLinearSampler(ID3D11Device* dev) {
    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    ComPtr<ID3D11SamplerState> s;
    dev->CreateSamplerState(&sd, s.GetAddressOf());
    return s;
}

void ClearCsState(ID3D11DeviceContext* ctx) {
    ID3D11ShaderResourceView* srvs[8] = {};
    ID3D11UnorderedAccessView* uavs[2] = {};
    ctx->CSSetShaderResources(0, 8, srvs);
    ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------
void TestAbiLayouts() {
    static_assert(sizeof(lsmod::LS1_CB) == 48);
    static_assert(offsetof(lsmod::LS1_CB, HdrSupport) == 0x18);
    static_assert(offsetof(lsmod::LS1_CB, OutputWidth) == 0x20);
    static_assert(sizeof(lsmod::LS2ParamsCB) == 32);
    static_assert(sizeof(lsmod::LSFG3_CB) == 48);
    static_assert(offsetof(lsmod::LSFG3_CB, ResolutionInvScale) == 0x18);
    static_assert(offsetof(lsmod::LSFG3_CB, Timestamp) == 0x1C);
    static_assert(offsetof(lsmod::LSFG3_CB, UiThreshold) == 0x20);
    static_assert(sizeof(lsmod::LSFG4ParamsCB) == 16);
    std::puts("[PASS] TestAbiLayouts");
}

void TestSha256AndIniConfig() {
    const uint8_t abc[] = {'a', 'b', 'c'};
    CHECK(lsmod::Sha256ToHex(lsmod::ComputeSha256(abc)) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "NIST SHA-256('abc') mismatch");

    wchar_t tmp_dir[MAX_PATH]{};
    wchar_t ini_file[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp_dir);
    GetTempFileNameW(tmp_dir, L"lsm", 0, ini_file);

    // Defaults: separate options, waitable swapchain off, LS2 sharpening off.
    lsmod::ModConfig def = lsmod::LoadModConfigFromIni(ini_file);
    CHECK(def.ls2_mode == lsmod::PipelineMode::Option, "LS2 default mode must be Option");
    CHECK(def.lsfg4_mode == lsmod::PipelineMode::Option, "LSFG4 default mode must be Option");
    CHECK(!def.enable_waitable_swapchain, "Waitable swapchain must default off");
    CHECK(def.ls2_sharpness == 0.0f, "LS2 sharpening must default off");

    WritePrivateProfileStringW(L"LS2", L"Mode", L"replace", ini_file);
    WritePrivateProfileStringW(L"LS2", L"AntiAliasing", L"0.4", ini_file);
    WritePrivateProfileStringW(L"LS2", L"DetailSource", L"fused", ini_file);
    WritePrivateProfileStringW(L"LSFG4", L"Enable", L"0", ini_file); // V1 key -> Off
    WritePrivateProfileStringW(L"LSFG4", L"ConsistencyWeight", L"9.0", ini_file); // clamped to 4
    WritePrivateProfileStringW(L"Capture", L"MaxFrameLatency", L"2", ini_file);
    const lsmod::ModConfig cfg = lsmod::LoadModConfigFromIni(ini_file);
    DeleteFileW(ini_file);
    CHECK(cfg.ls2_mode == lsmod::PipelineMode::Replace, "Mode=replace parse failed");
    CHECK(std::fabs(cfg.ls2_antialiasing - 0.4f) < 1e-4f, "AntiAliasing parse failed");
    CHECK(cfg.ls2_detail_source == lsmod::Ls2DetailSource::Fused, "DetailSource parse failed");
    CHECK(cfg.lsfg4_mode == lsmod::PipelineMode::Off, "V1 Enable=0 must map to Off");
    CHECK(cfg.lsfg4_consistency_weight == 4.0f, "ConsistencyWeight must clamp to 4");
    CHECK(cfg.max_frame_latency == 2u, "MaxFrameLatency parse failed");
    std::puts("[PASS] TestSha256AndIniConfig");
}

void TestRealLosslessDllClassification() {
    HMODULE dll = LoadOriginalSteamLosslessDll(LOAD_LIBRARY_AS_DATAFILE);
    if (!dll) {
        std::puts("[SKIP] TestRealLosslessDllClassification (Steam original Lossless.dll not found)");
        return;
    }
    int verified_static = 0;
    for (const auto& entry : lsmod::kKnownShaders) {
        if (entry.resource_id == 0 || !entry.sha256_hex) continue;
        std::vector<uint8_t> bytes;
        CHECK(LoadRcDataResource(dll, entry.resource_id, bytes), "Failed reading RT_RCDATA resource");
        const auto* hit = lsmod::ClassifyDxbcShader(bytes);
        CHECK(hit != nullptr && hit->resource_id == entry.resource_id && hit->role == entry.role,
              "ClassifyDxbcShader failed matching Lossless.dll resource");
        ++verified_static;
    }
    FreeLibrary(dll);
    CHECK(verified_static == 31, "Expected 31 statically verified SHA-256 entries");
    std::printf("[PASS] TestRealLosslessDllClassification (verified %d static RT_RCDATA DXBC hashes)\n", verified_static);
}

void TestCaptureOptimizerAndPacing() {
    lsmod::ModConfig cfg; // defaults: waitable off
    {
        lsmod::CaptureOptimizer opt(cfg);
        DXGI_SWAP_CHAIN_DESC1 sc{};
        sc.BufferCount = 2;
        sc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        opt.UpgradeSwapChainDesc(&sc);
        CHECK((sc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) == 0,
              "Waitable flag must NOT be injected by default (LS keeps its own latency control)");
    }
    cfg.enable_waitable_swapchain = true;
    lsmod::CaptureOptimizer opt(cfg);
    DXGI_SWAP_CHAIN_DESC1 sc{};
    sc.BufferCount = 2;
    sc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    opt.UpgradeSwapChainDesc(&sc);
    CHECK((sc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) != 0, "Opt-in waitable flag not injected");
    CHECK((sc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0, "Allow tearing flag lost");

    LARGE_INTEGER freq{}, t0{}, t1{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    const int64_t target = t0.QuadPart + (freq.QuadPart * 1500LL) / 1000000LL;
    opt.PaceUntilQpc(target);
    QueryPerformanceCounter(&t1);
    CHECK(t1.QuadPart >= target, "PaceUntilQpc returned before target timestamp");
    std::puts("[PASS] TestCaptureOptimizerAndPacing");
}

int g_resolver_bits = -1;
int __cdecl TestResolver() { return g_resolver_bits; }

void TestVariantGating() {
    auto& hooks = lsmod::ModHooks::Instance();
    lsmod::ModConfig cfg;
    hooks.Initialize(cfg, nullptr);
    hooks.SetVariantResolver(nullptr);

    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(!hooks.Ls2Active() && !hooks.Lsfg4Active(), "Without UI resolver, Option mode must stay vanilla");

    hooks.SetVariantResolver(&TestResolver);
    g_resolver_bits = lsmod::kVariantBitLs2 | lsmod::kVariantBitLsfg4;
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(hooks.Ls2Active() && hooks.Lsfg4Active(), "LS2+LSFG4 selected in UI must activate both");

    hooks.OnApplySettings(2 /*FSR*/, 2 /*LSFG2*/);
    CHECK(!hooks.Ls2Active() && !hooks.Lsfg4Active(), "Variants must not leak onto FSR / LSFG 2.3");

    g_resolver_bits = lsmod::kVariantBitLsfg4;
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(!hooks.Ls2Active() && hooks.Lsfg4Active(), "LS1 + LSFG 4 must keep LS1 vanilla");

    g_resolver_bits = -1;
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(!hooks.Ls2Active() && !hooks.Lsfg4Active(), "Unknown profile (-1) must fall back to vanilla");

    hooks.SetVariantResolver(nullptr);
    cfg.ls2_mode = lsmod::PipelineMode::Replace;
    cfg.lsfg4_mode = lsmod::PipelineMode::Off;
    hooks.Initialize(cfg, nullptr);
    hooks.OnApplySettings(2, lsmod::kFrameGenLSFG3);
    CHECK(hooks.Ls2Active() && !hooks.Lsfg4Active(), "Replace/Off modes ignore the UI selection");
    hooks.Shutdown();
    std::puts("[PASS] TestVariantGating");
}

// Loads the real built proxy as "Lossless.dll" next to a fake "Lossless_ori.dll" and verifies
// that the ApplySettings thunk forwards all 33 arguments bit-exactly and applies the variant.
using PFN_ApplySettings = void(__cdecl*)(
    int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, float,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);

void TestProxyApplySettingsAbi() {
#if defined(LSMOD_TEST_PROXY_DLL) && defined(LSMOD_TEST_FAKE_ORI_DLL)
    wchar_t tmp[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp);
    std::wstring dir = std::wstring(tmp) + L"lsmod_proxy_abi_" + std::to_wstring(GetCurrentProcessId());
    CreateDirectoryW(dir.c_str(), nullptr);
    const std::wstring proxy = dir + L"\\Lossless.dll";
    const std::wstring ori = dir + L"\\Lossless_ori.dll";
    CHECK(CopyFileW(LSMOD_TEST_PROXY_DLL, proxy.c_str(), FALSE), "copy proxy");
    CHECK(CopyFileW(LSMOD_TEST_FAKE_ORI_DLL, ori.c_str(), FALSE), "copy fake original");

    HMODULE h = LoadLibraryW(proxy.c_str());
    CHECK(h != nullptr, "LoadLibrary proxy Lossless.dll");
    if (h) {
        auto reg = reinterpret_cast<void(__cdecl*)(lsmod::VariantResolverFn)>(GetProcAddress(h, "LsModRegisterVariantResolver"));
        auto active = reinterpret_cast<int(__cdecl*)()>(GetProcAddress(h, "LsModGetActiveVariants"));
        auto version = reinterpret_cast<int(__cdecl*)()>(GetProcAddress(h, "LsModGetApiVersion"));
        auto apply = reinterpret_cast<PFN_ApplySettings>(GetProcAddress(h, "ApplySettings"));
        auto refresh = reinterpret_cast<float(__cdecl*)()>(GetProcAddress(h, "GetDwmRefreshRate"));
        auto build_at_least = reinterpret_cast<BOOL(__cdecl*)(uint32_t)>(GetProcAddress(h, "IsWindowsBuildAtLeast"));
        CHECK(reg && active && version && apply && refresh && build_at_least, "proxy exports missing");
        if (reg && active && version && apply && refresh && build_at_least) {
            CHECK(version() == 2, "LsModGetApiVersion");
            reg(&TestResolver);
            g_resolver_bits = 3;

            // Distinct values in every slot; arg3 = LS1 (1), arg9 = LSFG3 (1).
            const float f5 = 1.75f, f12 = 3.0f, f13 = 0.65f;
            for (int pass = 0; pass < 2; ++pass) { // pass 0: lazy-resolve slow path, pass 1: fast path
                apply(101, 102, 1, 104, f5, 1, 107, 0, 1, 110, 111, f12, f13, 114, 1, 0, 1, 0, 119, 120, 1, 0,
                      123, 124, 1, 126, 127, 128, 129, 130, 131, 1, 133 + pass);
                auto get = reinterpret_cast<int(__cdecl*)(int32_t*)>(
                    GetProcAddress(GetModuleHandleW(L"Lossless_ori.dll"), "FakeGetLastApply"));
                CHECK(get != nullptr, "fake original not loaded by proxy");
                if (get) {
                    int32_t got[33]{};
                    const int calls = get(got);
                    int32_t bits5, bits12, bits13;
                    std::memcpy(&bits5, &f5, 4);
                    std::memcpy(&bits12, &f12, 4);
                    std::memcpy(&bits13, &f13, 4);
                    const int32_t want[33] = {101, 102, 1, 104, bits5, 1, 107, 0, 1, 110, 111, bits12, bits13, 114, 1, 0, 1,
                                              0, 119, 120, 1, 0, 123, 124, 1, 126, 127, 128, 129, 130, 131, 1, 133 + pass};
                    CHECK(calls == pass + 1, "fake ApplySettings call count");
                    CHECK(std::memcmp(got, want, sizeof(want)) == 0, "ApplySettings arguments were not forwarded bit-exactly");
                }
                CHECK(active() == 3, "UI-selected LS2 + LSFG4 not activated by ApplySettings thunk");
            }
            g_resolver_bits = 1;
            apply(0, 0, 2 /*FSR*/, 0, 1.0f, 0, 0, 0, 1, 0, 0, 1.0f, 1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
            CHECK(active() == 0, "LS2 must not activate on a non-LS1 scaling type");
            CHECK(std::fabs(refresh() - 60.0f) < 1e-6f, "float return through proxy thunk");
            CHECK(build_at_least(100) == TRUE, "int arg/return through proxy thunk");
            reg(nullptr);
        }
        FreeLibrary(h);
    }
    DeleteFileW(proxy.c_str());
    DeleteFileW(ori.c_str());
    RemoveDirectoryW(dir.c_str());
    std::puts("[PASS] TestProxyApplySettingsAbi");
#else
    std::puts("[SKIP] TestProxyApplySettingsAbi (paths not configured)");
#endif
}

struct WarpEnv {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
};

bool CreateWarp(WarpEnv& env) {
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    const D3D_FEATURE_LEVEL req[] = {D3D_FEATURE_LEVEL_11_0};
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, req, 1, D3D11_SDK_VERSION,
                                   env.dev.GetAddressOf(), &fl, env.ctx.GetAddressOf());
    return SUCCEEDED(hr);
}

// Real LS1 Balanced pipeline (147 -> 148 -> 149 -> 146) wired exactly like LS1::Process.
struct Ls1Rig {
    Tex input, featA, featB, resid, out;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> samp;
    ComPtr<ID3D11ComputeShader> cs147, cs148, cs149, cs146;
    uint32_t in_w = 32, in_h = 32, out_w = 64, out_h = 64;

    void RunPass(ID3D11DeviceContext* ctx, ID3D11ComputeShader* cs, ID3D11ShaderResourceView* t0,
                 ID3D11UnorderedAccessView* u0, uint32_t w, uint32_t h) {
        ClearCsState(ctx);
        ID3D11Buffer* cbs[] = {cb.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 1, &t0);
        ctx->CSSetUnorderedAccessViews(0, 1, &u0, nullptr);
        ctx->CSSetShader(cs, nullptr, 0);
        ctx->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
    }
    void RunAll(ID3D11DeviceContext* ctx) {
        RunPass(ctx, cs147.Get(), input.srv.Get(), featA.uav.Get(), in_w, in_h);
        RunPass(ctx, cs148.Get(), featA.srv.Get(), featB.uav.Get(), in_w, in_h);
        RunPass(ctx, cs149.Get(), featB.srv.Get(), resid.uav.Get(), in_w, in_h);
        Run146(ctx, resid.srv.Get());
    }
    void Run146(ID3D11DeviceContext* ctx, ID3D11ShaderResourceView* residual) {
        ClearCsState(ctx);
        // Sentinel: proves the (vanilla or LS2) pass really wrote every pixel.
        const float sentinel[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        ctx->ClearUnorderedAccessViewFloat(out.uav.Get(), sentinel);
        ID3D11Buffer* cbs[] = {cb.Get()};
        ID3D11ShaderResourceView* srvs[] = {residual, input.srv.Get()};
        ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
        ID3D11SamplerState* samps[] = {samp.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 2, srvs);
        ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx->CSSetSamplers(0, 1, samps);
        ctx->CSSetShader(cs146.Get(), nullptr, 0);
        ctx->Dispatch((out_w + 15) / 16, (out_h + 15) / 16, 1);
        ClearCsState(ctx);
    }
};

void TestLs2AgainstRealLs1(WarpEnv& env, HMODULE ori) {
    auto& hooks = lsmod::ModHooks::Instance();
    lsmod::LS2Pipeline* ls2 = hooks.LS2();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();

    auto create_real_cs = [&](uint16_t id) {
        std::vector<uint8_t> bytes;
        ComPtr<ID3D11ComputeShader> cs;
        if (LoadRcDataResource(ori, id, bytes)) {
            CHECK(SUCCEEDED(dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs.GetAddressOf())),
                  "CreateComputeShader real DXBC");
        }
        return cs;
    };

    Ls1Rig rig;
    rig.cs147 = create_real_cs(147);
    rig.cs148 = create_real_cs(148);
    rig.cs149 = create_real_cs(149);
    rig.cs146 = create_real_cs(146);
    rig.samp = MakeLinearSampler(dev);

    std::vector<uint32_t> px(rig.in_w * rig.in_h);
    for (uint32_t y = 0; y < rig.in_h; ++y) {
        for (uint32_t x = 0; x < rig.in_w; ++x) {
            const uint8_t r = static_cast<uint8_t>(128 + 100 * std::sin(x * 0.45f + y * 0.1f));
            const uint8_t g = static_cast<uint8_t>((y * 255u) / (rig.in_h - 1));
            const uint8_t b = (x + y > 30) ? 210 : 30; // diagonal hard edge
            px[y * rig.in_w + x] = (255u << 24) | (static_cast<uint32_t>(b) << 16) | (static_cast<uint32_t>(g) << 8) | r;
        }
    }
    rig.input = MakeTex(dev, rig.in_w, rig.in_h, DXGI_FORMAT_R8G8B8A8_UNORM, px.data(), rig.in_w * 4, false);
    rig.featA = MakeTex(dev, rig.in_w, rig.in_h, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
    rig.featB = MakeTex(dev, rig.in_w, rig.in_h, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
    rig.resid = MakeTex(dev, rig.in_w * 2, rig.in_h * 2, DXGI_FORMAT_R8_SNORM, nullptr, 0, true);
    rig.out = MakeOutF32(dev, rig.out_w, rig.out_h);

    for (int crop = 0; crop < 2; ++crop) {
        lsmod::LS1_CB cb = crop ? lsmod::LS1_CB{32, 32, 24, 20, 4, 6, 0, 0, 64, 64, 0, 0}
                                : lsmod::LS1_CB{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
        rig.cb = MakeCb(dev, &cb, sizeof(cb));

        hooks.ForceVariantsForTesting(false, false);
        rig.RunAll(ctx);
        const auto vanilla = ReadbackF32(dev, ctx, rig.out.tex.Get());

        // LS2 (auto detail source, Balanced -> LS1 CNN residual) with all extras off == LS1.
        hooks.ForceVariantsForTesting(true, false);
        ls2->SetDetailSourceForTesting(lsmod::Ls2DetailSource::Auto);
        ls2->SetParamsForTesting(0.0f, 0.0f, 0.0f, 1.0f);
        rig.RunAll(ctx);
        const auto ls2_exact = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float d = MaxAbsDiff(vanilla, ls2_exact);
        std::printf("       LS2(extras off) vs real LS1 146%s: max |diff| = %.6f\n", crop ? " [crop]" : "", d);
        CHECK(d < 1e-4f, "LS2 reconstruction must be numerically equivalent to LS1 Shader 146");
        CHECK(!ls2->LastFrameUsedFusedDetail(), "Balanced + DetailSource=auto must use LS1's trained CNN");

        // Default LS2 (AA + deringing) stays close to LS1's composition.
        lsmod::ModConfig def;
        ls2->SetParamsForTesting(def.ls2_sharpness, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength);
        rig.RunAll(ctx);
        const auto ls2_default = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float mean_def = MeanAbsDiffRgb(vanilla, ls2_default);
        std::printf("       LS2(default AA/dering) vs LS1%s: mean |diff| = %.5f, max = %.4f\n",
                    crop ? " [crop]" : "", mean_def, MaxAbsDiff(vanilla, ls2_default));
        CHECK(AllFinite(ls2_default), "LS2 default output must be finite");
        CHECK(mean_def < 0.02f, "LS2 defaults must preserve LS1's composition/colours");
        CHECK(MaxAbsDiff(vanilla, ls2_default) > 1e-3f, "AA/deringing should actually modify edge pixels");

        // Fused detail path (fast): 147 replaced, 148/149 skipped, 146 replaced.
        ls2->SetDetailSourceForTesting(lsmod::Ls2DetailSource::Fused);
        rig.RunAll(ctx);
        const auto ls2_fused = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float mean_fused = MeanAbsDiffRgb(vanilla, ls2_fused);
        std::printf("       LS2(fused detail) vs LS1%s: mean |diff| = %.5f\n", crop ? " [crop]" : "", mean_fused);
        CHECK(ls2->LastFrameUsedFusedDetail(), "DetailSource=fused must run CS_LS2_FusedDetail");
        CHECK(AllFinite(ls2_fused), "Fused output must be finite");
        CHECK(mean_fused < 0.03f, "Fused LS2 must stay close to LS1's composition");
        CHECK(std::fabs(ls2_fused[3] - 1.0f) < 1e-6f, "Alpha must be 1");
    }

    // Flat colour must pass through untouched (catches any inverse-BT.601 coefficient swap).
    {
        std::vector<uint32_t> flat(32 * 32, (255u << 24) | (26u << 16) | (77u << 8) | 204u); // (0.8, 0.302, 0.102)
        Tex in = MakeTex(dev, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, flat.data(), 32 * 4, false);
        std::vector<int8_t> zero(64 * 64, 0);
        Tex resid0 = MakeTex(dev, 64, 64, DXGI_FORMAT_R8_SNORM, zero.data(), 64, false);
        lsmod::LS1_CB cb{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
        rig.cb = MakeCb(dev, &cb, sizeof(cb));
        rig.input = in;
        hooks.ForceVariantsForTesting(true, false);
        lsmod::ModConfig def;
        ls2->SetDetailSourceForTesting(lsmod::Ls2DetailSource::Auto);
        ls2->SetParamsForTesting(def.ls2_sharpness, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength);
        rig.Run146(ctx, resid0.srv.Get());
        const auto out = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float want[3] = {204.0f / 255.0f, 77.0f / 255.0f, 26.0f / 255.0f};
        float worst = 0.0f;
        for (size_t i = 0; i < out.size(); i += 4)
            for (int c = 0; c < 3; ++c) worst = std::max(worst, std::fabs(out[i + c] - want[c]));
        std::printf("       LS2 flat-colour max deviation = %.6f\n", worst);
        CHECK(worst < 2e-3f, "LS2 shifted a flat colour (inverse BT.601 coefficients wrong)");
    }
    hooks.ForceVariantsForTesting(false, false);
    std::puts("[PASS] TestLs2AgainstRealLs1");
}

void TestLsfg4AgainstRealShader256(WarpEnv& env, HMODULE ori) {
    auto& hooks = lsmod::ModHooks::Instance();
    lsmod::LSFG4Pipeline* fg = hooks.LSFG4();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();

    std::vector<uint8_t> bytes;
    ComPtr<ID3D11ComputeShader> cs256;
    CHECK(LoadRcDataResource(ori, 256, bytes), "load RT_RCDATA 256");
    CHECK(SUCCEEDED(dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs256.GetAddressOf())), "create 256");

    constexpr uint32_t W = 96, H = 64;
    auto fill = [&](auto fn) {
        std::vector<float> v(W * H * 4);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                float o[4];
                fn(x, y, o);
                std::memcpy(&v[(y * W + x) * 4], o, sizeof(o));
            }
        return v;
    };
    Tex f0 = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t y, float* o) {
        o[0] = 0.5f + 0.4f * std::sin(x * 0.21f); o[1] = 0.5f + 0.4f * std::cos(y * 0.17f + x * 0.05f);
        o[2] = (x > 40 && x < 60 && y > 20 && y < 40) ? 0.9f : 0.15f; o[3] = 1.0f; }));
    Tex f1 = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t y, float* o) {
        o[0] = 0.5f + 0.4f * std::sin((x - 4.0f) * 0.21f); o[1] = 0.5f + 0.4f * std::cos(y * 0.17f + (x - 4.0f) * 0.05f);
        o[2] = (x > 44 && x < 64 && y > 20 && y < 40) ? 0.9f : 0.15f; o[3] = 1.0f; }));
    Tex flowA = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t y, float* o) {
        o[0] = -1.0f + 0.3f * std::sin(y * 0.3f); o[1] = 0.2f * std::cos(x * 0.2f);
        o[2] = 1.0f + 0.3f * std::cos(y * 0.25f); o[3] = -0.1f; }));
    Tex flowB = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t y, float* o) {
        o[0] = 2.5f * std::sin(x * 0.11f); o[1] = -1.5f; o[2] = -2.0f * std::cos(y * 0.13f); o[3] = 1.0f; }));
    Tex logits = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t y, float* o) {
        o[0] = 1.5f * std::sin(x * 0.1f); o[1] = 1.2f * std::cos(y * 0.15f); o[2] = -0.5f + 0.01f * x; o[3] = 0.3f; }));
    Tex out = MakeOutF32(dev, W, H);
    auto samp = MakeLinearSampler(dev);

    auto run = [&](float ts) {
        lsmod::LSFG3_CB cb{};
        cb.ResolutionInvScale = 1.0f;
        cb.Timestamp = ts;
        cb.UiThreshold = 0.5f;
        auto b0 = MakeCb(dev, &cb, sizeof(cb));
        ClearCsState(ctx);
        ID3D11Buffer* cbs[] = {b0.Get()};
        ID3D11ShaderResourceView* srvs[] = {f0.srv.Get(), f1.srv.Get(), flowA.srv.Get(), flowB.srv.Get(), logits.srv.Get()};
        ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
        ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 5, srvs);
        ctx->CSSetSamplers(0, 2, samps);
        ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx->CSSetShader(cs256.Get(), nullptr, 0);
        ctx->Dispatch((W + 15) / 16, (H + 15) / 16, 1);
        ClearCsState(ctx);
        return ReadbackF32(dev, ctx, out.tex.Get());
    };

    for (float ts : {0.5f, 0.25f, 0.75f}) {
        hooks.ForceVariantsForTesting(false, false);
        const auto vanilla = run(ts);
        hooks.ForceVariantsForTesting(false, true);
        fg->SetParamsForTesting(0.0f, 0.30f, 0.0f);
        const uint64_t before = fg->SynthesisDispatchCount();
        const auto faithful = run(ts);
        CHECK(fg->SynthesisDispatchCount() == before + 1, "LSFG4 must intercept Shader 256");
        const float d = MaxAbsDiff(vanilla, faithful);
        std::printf("       LSFG4(consistency 0) vs real Shader 256 @t=%.2f: max |diff| = %.6f\n", ts, d);
        CHECK(d < 1e-3f, "LSFG4 synthesis must reproduce Shader 256 when ConsistencyWeight = 0");

        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f);
        const auto robust = run(ts);
        CHECK(AllFinite(robust), "LSFG4 robust output must be finite");
        std::printf("       LSFG4(consistency 1) vs Shader 256 @t=%.2f: mean |diff| = %.5f\n", ts, MeanAbsDiffRgb(vanilla, robust));
    }

    // Scene-cut detector: identical / panned frames -> no cut; unrelated frames -> cut.
    auto cut_for = [&](Tex& a, Tex& b) {
        lsmod::LSFG3_CB cb{};
        cb.ResolutionInvScale = 1.0f;
        auto b0 = MakeCb(dev, &cb, sizeof(cb));
        ClearCsState(ctx);
        ID3D11Buffer* cbs[] = {b0.Get()};
        ID3D11ShaderResourceView* srvs[] = {a.srv.Get(), b.srv.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 2, srvs);
        float cut = -1.0f;
        CHECK(fg->RunSceneCutForTesting(ctx, &cut), "RunSceneCutForTesting");
        ClearCsState(ctx);
        return cut;
    };
    fg->SetParamsForTesting(1.0f, 0.30f, 0.0f);
    constexpr uint32_t S = 128;
    auto scene = [&](float shift, bool dark) {
        std::vector<float> v(S * S * 4);
        for (uint32_t y = 0; y < S; ++y)
            for (uint32_t x = 0; x < S; ++x) {
                float* o = &v[(y * S + x) * 4];
                const float fx = (static_cast<float>(x) - shift) * 6.2832f / S;
                o[0] = dark ? 0.05f : 0.6f + 0.25f * std::sin(fx);
                o[1] = dark ? 0.05f : 0.6f + 0.25f * std::cos(fx + y * 0.03f);
                o[2] = dark ? 0.40f : 0.5f + 0.2f * std::sin(y * 0.05f);
                o[3] = 1.0f;
            }
        return MakeRgba16f(dev, S, S, v);
    };
    Tex a = scene(0.0f, false), a_same = scene(0.0f, false), a_pan = scene(6.0f, false), other = scene(0.0f, true);
    const float c_same = cut_for(a, a_same), c_pan = cut_for(a, a_pan), c_other = cut_for(a, other);
    std::printf("       scene-cut flags: identical=%.0f pan6px=%.0f unrelated=%.0f\n", c_same, c_pan, c_other);
    CHECK(c_same == 0.0f, "Identical frames must not be a scene cut");
    CHECK(c_pan == 0.0f, "A camera pan must not be a scene cut");
    CHECK(c_other == 1.0f, "Unrelated frames must be detected as a scene cut");

    hooks.ForceVariantsForTesting(false, false);
    std::puts("[PASS] TestLsfg4AgainstRealShader256");
}

void TestCbRingSafety(WarpEnv& env) {
    auto& hooks = lsmod::ModHooks::Instance();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();

    // Mark this thread as the render thread through a hooked Dispatch (as Lossless.dll would).
    {
        const char* src = "RWBuffer<float> o : register(u0); [numthreads(1,1,1)] void main(){ o[0] = 1; }";
        ComPtr<ID3DBlob> blob;
        D3DCompile(src, std::strlen(src), nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0, blob.GetAddressOf(), nullptr);
        ComPtr<ID3D11ComputeShader> cs;
        if (blob) dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, cs.GetAddressOf());
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);
    }

    // Exact LSFG3::InterpolateFrame / LS1::CreateConstantBuffer descriptor (REA/Ghidra).
    const D3D11_BUFFER_DESC desc{0x30, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
    auto create = [&](float marker) {
        lsmod::LSFG3_CB cb{};
        cb.Timestamp = marker;
        D3D11_SUBRESOURCE_DATA sd{&cb, 0, 0};
        ComPtr<ID3D11Buffer> b;
        CHECK(SUCCEEDED(dev->CreateBuffer(&desc, &sd, b.GetAddressOf())), "CreateBuffer 0x30");
        return b;
    };
    auto read_marker = [&](ID3D11Buffer* b) {
        D3D11_BUFFER_DESC sd{0x30, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
        ComPtr<ID3D11Buffer> st;
        dev->CreateBuffer(&sd, nullptr, st.GetAddressOf());
        ctx->CopyResource(st.Get(), b);
        D3D11_MAPPED_SUBRESOURCE m{};
        float v = -1.0f;
        if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) {
            v = static_cast<const lsmod::LSFG3_CB*>(m.pData)->Timestamp;
            ctx->Unmap(st.Get(), 0);
        }
        return v;
    };

    hooks.ForceVariantsForTesting(false, false);
    const uint64_t c0 = hooks.LSFG4()->RecycledBufferCount();
    { auto vanilla = create(0.1f); }
    CHECK(hooks.LSFG4()->RecycledBufferCount() == c0, "LSFG 3.1 (variant off) must keep vanilla CreateBuffer");

    hooks.ForceVariantsForTesting(false, true);
    auto long_lived = create(0.42f); // e.g. LS1's persistent CB with the identical descriptor
    auto held = create(0.5f);
    bool aliased = false;
    for (int i = 0; i < 100; ++i) {
        auto tmp = create(static_cast<float>(i));
        if (tmp.Get() == long_lived.Get() || tmp.Get() == held.Get()) aliased = true;
        CHECK(std::fabs(read_marker(tmp.Get()) - static_cast<float>(i)) < 1e-6f, "recycled CB content");
    }
    CHECK(!aliased, "CB ring handed out a buffer that is still referenced");
    CHECK(std::fabs(read_marker(long_lived.Get()) - 0.42f) < 1e-6f, "CB ring overwrote a long-lived buffer");
    CHECK(hooks.LSFG4()->RecycledBufferCount() >= c0 + 100, "Ring must recycle LSFG3 per-frame CBs");
    D3D11_BUFFER_DESC got{};
    held->GetDesc(&got);
    CHECK(got.Usage == D3D11_USAGE_DYNAMIC, "Recycled CB must be DYNAMIC");
    hooks.ForceVariantsForTesting(false, false);
    std::puts("[PASS] TestCbRingSafety");
}

// Regression: a blocking Map(READ) makes the D3D11 runtime restore the original context
// Dispatch slot (observed on WARP and real hardware). ReassertHooks must win it back.
void TestHookReassertAfterMapRead(WarpEnv& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    auto& hooks = lsmod::ModHooks::Instance();
    void* const hook = reinterpret_cast<void*>(&lsmod::ModHooks::Hooked_Dispatch);
    auto slot = [&]() { return (*reinterpret_cast<void***>(ctx))[41]; };

    hooks.ReassertHooks();
    CHECK(slot() == hook, "Dispatch hook not installed");

    // Real CPU<->GPU sync: GPU work -> CopyResource -> blocking Map(READ).
    const char* src = "RWTexture2D<float4> o : register(u0); [numthreads(8,8,1)] void main(uint3 t : SV_DispatchThreadID){ o[t.xy] = 0.5; }";
    ComPtr<ID3DBlob> blob;
    D3DCompile(src, std::strlen(src), nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0, blob.GetAddressOf(), nullptr);
    ComPtr<ID3D11ComputeShader> cs;
    if (blob) dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, cs.GetAddressOf());
    Tex target = MakeTex(dev, 256, 256, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
    D3D11_TEXTURE2D_DESC td{256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
    ComPtr<ID3D11Texture2D> st;
    dev->CreateTexture2D(&td, nullptr, st.GetAddressOf());

    auto sync_round_trip = [&]() {
        ID3D11UnorderedAccessView* u[] = {target.uav.Get()};
        ctx->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->Dispatch(32, 32, 1);
        ID3D11UnorderedAccessView* nu[] = {nullptr};
        ctx->CSSetUnorderedAccessViews(0, 1, nu, nullptr);
        ctx->CopyResource(st.Get(), target.tex.Get());
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) ctx->Unmap(st.Get(), 0);
    };

    sync_round_trip();
    const bool runtime_reset = slot() != hook;
    std::printf("       D3D11 runtime replaced the Dispatch slot after a GPU sync: %s\n", runtime_reset ? "yes" : "no");
    hooks.ReassertHooks();
    CHECK(slot() == hook, "ReassertHooks failed to restore the Dispatch hook");
    // The runtime's one-shot trampoline rewrites the slot on its first call; the re-arm logic
    // must keep the hook in place for every following dispatch.
    for (int i = 0; i < 4; ++i) {
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->Dispatch(1, 1, 1);
        CHECK(slot() == hook, "Dispatch hook lost after the first post-sync dispatch");
    }
    for (int round = 0; round < 3; ++round) {
        sync_round_trip();
        hooks.ReassertHooks();
        ctx->Dispatch(1, 1, 1);
        ctx->Dispatch(1, 1, 1);
        CHECK(slot() == hook, "Dispatch hook lost across repeated sync rounds");
    }
    ClearCsState(ctx);
    std::puts("[PASS] TestHookReassertAfterMapRead");
}

void TestSrvCache(WarpEnv& env) {
    ID3D11Device* dev = env.dev.Get();
    std::vector<uint32_t> px(16 * 16, 0xFF808080u);
    Tex t = MakeTex(dev, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, px.data(), 64, false);
    D3D11_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipLevels = 1;
    ComPtr<ID3D11ShaderResourceView> a, b, c;
    CHECK(SUCCEEDED(dev->CreateShaderResourceView(t.tex.Get(), &d, a.GetAddressOf())), "SRV a");
    d.Texture2D.MostDetailedMip = 0;
    CHECK(SUCCEEDED(dev->CreateShaderResourceView(t.tex.Get(), &d, b.GetAddressOf())), "SRV b");
    CHECK(a.Get() == b.Get(), "Identical SRV requests must be deduplicated");
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB; // different view of the same resource
    HRESULT hr = dev->CreateShaderResourceView(t.tex.Get(), &d, c.GetAddressOf());
    if (SUCCEEDED(hr)) CHECK(c.Get() != a.Get(), "Different view descriptors must not collide");
    std::puts("[PASS] TestSrvCache");
}

void TestWarpPipelines() {
    WarpEnv env;
    CHECK(CreateWarp(env), "WARP D3D11CreateDevice failed");
    if (!env.dev) return;

    lsmod::ModConfig cfg;
    auto& hooks = lsmod::ModHooks::Instance();
    CHECK(hooks.Initialize(cfg, nullptr), "ModHooks::Initialize failed");
    CHECK(hooks.AttachToDevice(env.dev.Get(), env.ctx.Get()), "AttachToDevice failed");
    CHECK(hooks.LS2()->IsReady(), "LS2 shaders failed compiling on WARP");
    CHECK(hooks.LSFG4()->IsReady(), "LSFG4 shaders failed compiling on WARP");

    TestHookReassertAfterMapRead(env);
    TestSrvCache(env);
    HMODULE ori = LoadOriginalSteamLosslessDll(LOAD_LIBRARY_AS_DATAFILE);
    if (ori) {
        TestLs2AgainstRealLs1(env, ori);
        TestLsfg4AgainstRealShader256(env, ori);
        FreeLibrary(ori);
    } else {
        std::puts("[SKIP] real-shader fidelity tests (Steam original Lossless.dll not found)");
    }
    TestCbRingSafety(env);
    hooks.Shutdown();
    std::puts("[PASS] TestWarpPipelines");
}

void TestDelayImportHookOnLosslessDll() {
    HMODULE dll = LoadOriginalSteamLosslessDll(DONT_RESOLVE_DLL_REFERENCES);
    if (!dll) {
        std::puts("[SKIP] TestDelayImportHookOnLosslessDll (Steam original Lossless.dll not found)");
        return;
    }
    void* orig_fn = nullptr;
    const bool hooked = lsmod::PatchDelayIatEntry(
        dll, "d3d11.dll", "D3D11CreateDevice",
        reinterpret_cast<void*>(&lsmod::ModHooks::Hooked_D3D11CreateDevice), &orig_fn);
    HMODULE d3d11 = GetModuleHandleW(L"d3d11.dll");
    void* real_create = d3d11 ? reinterpret_cast<void*>(GetProcAddress(d3d11, "D3D11CreateDevice")) : nullptr;
    CHECK(hooked, "PatchDelayIatEntry failed locating d3d11.dll!D3D11CreateDevice in Lossless.dll");
    CHECK(orig_fn != nullptr, "Original D3D11CreateDevice pointer was null");
    if (real_create) CHECK(orig_fn == real_create, "Saved original pointer must match real d3d11!D3D11CreateDevice");
    FreeLibrary(dll);
    std::puts("[PASS] TestDelayImportHookOnLosslessDll");
}

} // namespace

int main() {
    TestAbiLayouts();
    TestSha256AndIniConfig();
    TestRealLosslessDllClassification();
    TestCaptureOptimizerAndPacing();
    TestVariantGating();
    TestProxyApplySettingsAbi();
    TestWarpPipelines();
    TestDelayImportHookOnLosslessDll();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::puts("ALL TESTS PASSED.");
    return 0;
}
