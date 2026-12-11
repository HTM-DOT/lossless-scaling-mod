#include "capture_opt.h"
#include "lossless_types.h"
#include "ls2_pipeline.h"
#include "lsfg4_pipeline.h"
#include "mod_hooks.h"
#include "shader_rewriter.h"
#include "telemetry.h"

#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <utility>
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
    static_assert(sizeof(lsmod::LSFG4ParamsCB) == 48);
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
    CHECK(def.lsfg5_mode == lsmod::PipelineMode::Option, "LSFG5 default mode must be Option");
    CHECK(!def.enable_waitable_swapchain, "Waitable swapchain must default off");
    CHECK(def.ls2_sharpness == 0.0f, "LS2 sharpening must default off");
    CHECK(def.ls2_color_edges == 0.0f, "LS2 ColorEdges must default off when the INI omits it");
    CHECK(!lsmod::ModConfig{}.lsfg4_intel_performance_flow, "Intel must use LSFG 3.1's normal flow by default");
    CHECK(!def.lsfg4_intel_performance_flow, "IntelPerformanceFlow must default off when the INI omits it");
    CHECK(def.lsfg4_flow_capture_seconds == 0, "FlowCapture must default off when the INI omits it");
    CHECK(def.lsfg4_hud_guard == 0.0f, "HudGuard must default off (previous behaviour) when the INI omits it");
    CHECK(def.lsfg4_occlusion_start == 0.12f, "OcclusionStart must default to the previous fixed 0.12");
    CHECK(def.lsfg4_ghost_free == 0.0f, "GhostFree must default off (previous behaviour)");
    CHECK(def.lsfg4_edge_snap == 0.0f, "EdgeSnap must default off (previous behaviour)");

    WritePrivateProfileStringW(L"LS2", L"Mode", L"replace", ini_file);
    WritePrivateProfileStringW(L"LS2", L"AntiAliasing", L"0.4", ini_file);
    WritePrivateProfileStringW(L"LS2", L"DetailSource", L"fused", ini_file);
    WritePrivateProfileStringW(L"LSFG4", L"Enable", L"0", ini_file); // V1 key -> Off
    WritePrivateProfileStringW(L"LSFG4", L"ConsistencyWeight", L"9.0", ini_file); // clamped to 4
    WritePrivateProfileStringW(L"Capture", L"MaxFrameLatency", L"2", ini_file);
    WritePrivateProfileStringW(L"LSFG4", L"HudGuard", L"3.0", ini_file); // clamped to 1
    WritePrivateProfileStringW(L"LSFG4", L"OcclusionStart", L"0.0", ini_file); // clamped to 0.02
    WritePrivateProfileStringW(L"LSFG4", L"GhostFree", L"2.0", ini_file); // clamped to 1
    WritePrivateProfileStringW(L"LSFG4", L"EdgeSnap", L"-1.0", ini_file); // clamped to 0
    const lsmod::ModConfig cfg = lsmod::LoadModConfigFromIni(ini_file);
    DeleteFileW(ini_file);
    CHECK(cfg.ls2_mode == lsmod::PipelineMode::Replace, "Mode=replace parse failed");
    CHECK(std::fabs(cfg.ls2_antialiasing - 0.4f) < 1e-4f, "AntiAliasing parse failed");
    CHECK(cfg.ls2_detail_source == lsmod::Ls2DetailSource::Fused, "DetailSource parse failed");
    CHECK(cfg.lsfg4_mode == lsmod::PipelineMode::Off, "V1 Enable=0 must map to Off");
    CHECK(cfg.lsfg4_consistency_weight == 4.0f, "ConsistencyWeight must clamp to 4");
    CHECK(cfg.max_frame_latency == 2u, "MaxFrameLatency parse failed");
    CHECK(cfg.lsfg4_hud_guard == 1.0f, "HudGuard must clamp to 1");
    CHECK(cfg.lsfg4_occlusion_start == 0.02f, "OcclusionStart must clamp to 0.02");
    CHECK(cfg.lsfg4_ghost_free == 1.0f, "GhostFree must clamp to 1");
    CHECK(cfg.lsfg4_edge_snap == 0.0f, "EdgeSnap must clamp to 0");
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

    g_resolver_bits = lsmod::kVariantBitLs2 | lsmod::kVariantBitLsfg5;
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(hooks.Ls2Active() && hooks.Lsfg4Active() && hooks.Lsfg5Active() &&
              hooks.ActiveVariantBits() == (lsmod::kVariantBitLs2 | lsmod::kVariantBitLsfg5),
          "LS2 + LSFG 5 runs the LSFG pipeline as LSFG 5 and reports bit 4, not bit 2");
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, 2 /*LSFG2*/);
    CHECK(!hooks.Lsfg4Active() && !hooks.Lsfg5Active(), "LSFG 5 must not leak onto LSFG 2.3");

    g_resolver_bits = -1;
    hooks.OnApplySettings(lsmod::kScalingTypeLS1, lsmod::kFrameGenLSFG3);
    CHECK(!hooks.Ls2Active() && !hooks.Lsfg4Active() && !hooks.Lsfg5Active(), "Unknown profile (-1) must fall back to vanilla");

    hooks.SetVariantResolver(nullptr);
    cfg.ls2_mode = lsmod::PipelineMode::Replace;
    cfg.lsfg4_mode = lsmod::PipelineMode::Off;
    hooks.Initialize(cfg, nullptr);
    hooks.OnApplySettings(2, lsmod::kFrameGenLSFG3);
    CHECK(hooks.Ls2Active() && !hooks.Lsfg4Active(), "Replace/Off modes ignore the UI selection");
    cfg.lsfg5_mode = lsmod::PipelineMode::Replace;
    hooks.Initialize(cfg, nullptr);
    CHECK(hooks.Lsfg4Active() && hooks.Lsfg5Active(), "[LSFG5] Mode=replace is active from start-up, even with LSFG 4 off");
    hooks.OnApplySettings(2, lsmod::kFrameGenLSFG3);
    CHECK(hooks.Lsfg5Active() && cfg.Lsfg4Possible(), "[LSFG5] Mode=replace ignores the UI selection");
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
            CHECK(version() == 3, "LsModGetApiVersion (3 = LSFG 5 entry)");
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
        ls2->SetUpscaleModeForTesting(0); // LS1-exact bilinear base
        ls2->SetParamsForTesting(0.0f, 0.0f, 0.0f, 1.0f);
        rig.RunAll(ctx);
        const auto ls2_exact = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float d = MaxAbsDiff(vanilla, ls2_exact);
        std::printf("       LS2(extras off) vs real LS1 146%s: max |diff| = %.6f\n", crop ? " [crop]" : "", d);
        CHECK(d < 1e-4f, "LS2 reconstruction must be numerically equivalent to LS1 Shader 146");
        CHECK(!ls2->LastFrameUsedFusedDetail(), "Balanced + DetailSource=auto must use LS1's trained CNN");

        // Default LS2 (AA + deringing) stays close to LS1's composition.
        lsmod::ModConfig def;
        ls2->SetUpscaleModeForTesting(def.ls2_upscale_mode);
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

// ---------------------------------------------------------------------------------------------
// Objective image quality: aliased low-res render -> 1.5x, compared with a supersampled
// ground truth of the same analytic scene. Edge PSNR isolates staircase / ringing errors.
// ---------------------------------------------------------------------------------------------
void SceneColor(float u, float v, float* rgb) {
    rgb[0] = 0.20f + 0.15f * v; rgb[1] = 0.30f + 0.20f * v; rgb[2] = 0.45f + 0.15f * v; // sky gradient
    const float dx = u - 0.33f, dy = (v - 0.52f) * 0.5625f;
    if (dx * dx + dy * dy < 0.20f * 0.20f) { rgb[0] = 0.90f; rgb[1] = 0.75f; rgb[2] = 0.20f; } // disc
    const float ang = 0.44f, cs = std::cos(ang), sn = std::sin(ang);
    const float bx = (u - 0.70f) * cs + (v - 0.55f) * 0.5625f * sn, by = -(u - 0.70f) * sn + (v - 0.55f) * 0.5625f * cs;
    if (std::fabs(bx) < 0.20f && std::fabs(by) < 0.030f) { rgb[0] = 0.10f; rgb[1] = 0.08f; rgb[2] = 0.12f; } // rotated bar (dark, high contrast)
    const float lx = 0.90f, ly = -0.20f * 0.5625f, len = std::sqrt(lx * lx + ly * ly);
    const float dist = std::fabs(((u - 0.05f) * ly - (v - 0.90f) * 0.5625f * lx) / len);
    if (dist < 0.0045f && u > 0.05f && u < 0.95f) { rgb[0] = rgb[1] = rgb[2] = 0.95f; } // thin diagonal line
    if (u > 0.04f && u < 0.30f && v > 0.62f && v < 0.95f) {                             // saturated: green field
        rgb[0] = 0.10f; rgb[1] = 0.65f; rgb[2] = 0.15f;
        const float rx = u - 0.17f, ry = (v - 0.78f) * 0.5625f;
        if (rx * rx + ry * ry < 0.07f * 0.07f) { rgb[0] = 0.85f; rgb[1] = 0.12f; rgb[2] = 0.10f; } // red disc
        if (std::fabs(u - 0.26f) < 0.012f) { rgb[0] = 0.10f; rgb[1] = 0.20f; rgb[2] = 0.90f; }     // blue bar
    }
    if (u > 0.56f && u < 0.96f && v > 0.76f && v < 0.98f) {                             // fine texture
        const float tx = std::sin(u * 38.0f * 6.2832f) * std::sin(v * 21.0f * 6.2832f + 1.3f * std::sin(u * 9.0f));
        const float ty = std::sin((u + v) * 27.0f * 6.2832f);
        rgb[0] = 0.48f + 0.20f * tx + 0.06f * ty; rgb[1] = 0.40f + 0.16f * tx + 0.05f * ty; rgb[2] = 0.28f + 0.10f * tx;
    }
    if (v > 0.08f && v < 0.20f && u > 0.06f && u < 0.30f) {                             // HUD-like glyph bars
        const float cell = std::fmod((u - 0.06f) * 40.0f, 1.0f);
        if (cell < 0.30f) { rgb[0] = rgb[1] = rgb[2] = 1.0f; }
    }
}

struct QualityScore { float psnr; float edge_psnr; float jag_px = 0; float width_px = 0;
                      float de_edges = 0; float de_sat = 0; float tex_corr = 0; float tex_energy = 0; };

void ToLab(const float* rgb, float* lab) {
    float lin[3];
    for (int i = 0; i < 3; ++i) {
        const float c = std::clamp(rgb[i], 0.0f, 1.0f);
        lin[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    const float X = (0.4124f * lin[0] + 0.3576f * lin[1] + 0.1805f * lin[2]) / 0.9505f;
    const float Y = 0.2126f * lin[0] + 0.7152f * lin[1] + 0.0722f * lin[2];
    const float Z = (0.0193f * lin[0] + 0.1192f * lin[1] + 0.9505f * lin[2]) / 1.0890f;
    auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f; };
    lab[0] = 116.0f * f(Y) - 16.0f;
    lab[1] = 500.0f * (f(X) - f(Y));
    lab[2] = 200.0f * (f(Y) - f(Z));
}

float DeltaE(const float* a, const float* b) {
    float la[3], lb[3];
    ToLab(a, la);
    ToLab(b, lb);
    return std::sqrt((la[0] - lb[0]) * (la[0] - lb[0]) + (la[1] - lb[1]) * (la[1] - lb[1]) + (la[2] - lb[2]) * (la[2] - lb[2]));
}

// Fine-texture fidelity: correlation and energy ratio of the 3x3 high-pass (luma) vs ground truth.
void TextureFidelity(const std::vector<float>& img, const std::vector<float>& gt, uint32_t W, uint32_t H,
                     float* corr, float* energy) {
    auto L = [&](const std::vector<float>& v, uint32_t x, uint32_t y) {
        const float* p = &v[(static_cast<size_t>(y) * W + x) * 4];
        return 0.299f * std::clamp(p[0], 0.0f, 1.0f) + 0.587f * std::clamp(p[1], 0.0f, 1.0f) + 0.114f * std::clamp(p[2], 0.0f, 1.0f);
    };
    auto hp = [&](const std::vector<float>& v, uint32_t x, uint32_t y) {
        float m = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) m += L(v, x + dx, y + dy);
        return L(v, x, y) - m / 9.0f;
    };
    double sab = 0, saa = 0, sbb = 0;
    for (uint32_t y = static_cast<uint32_t>(0.80f * H); y < static_cast<uint32_t>(0.95f * H); ++y)
        for (uint32_t x = static_cast<uint32_t>(0.60f * W); x < static_cast<uint32_t>(0.92f * W); ++x) {
            const double a = hp(img, x, y), b = hp(gt, x, y);
            sab += a * b; saa += a * a; sbb += b * b;
        }
    *corr = static_cast<float>(sab / std::sqrt(std::max(saa * sbb, 1e-12)));
    *energy = static_cast<float>(std::sqrt(saa / std::max(sbb, 1e-12)));
}

QualityScore ScoreAgainst(const std::vector<float>& img, const std::vector<float>& gt, const std::vector<uint8_t>& edge_mask) {
    double se = 0.0, se_edge = 0.0;
    size_t n = 0, n_edge = 0;
    for (size_t p = 0; p < edge_mask.size(); ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = std::clamp(img[p * 4 + c], 0.0f, 1.0f) - gt[p * 4 + c];
            se += d * d; ++n;
            if (edge_mask[p]) { se_edge += d * d; ++n_edge; }
        }
    }
    auto psnr = [](double mse) { return static_cast<float>(10.0 * std::log10(1.0 / std::max(mse, 1e-12))); };
    return {psnr(se / std::max<size_t>(n, 1)), psnr(se_edge / std::max<size_t>(n_edge, 1))};
}

// Staircase / sharpness along the long edge of the rotated bar (pixel-exact geometry from
// SceneColor; output is 288x162 so the isotropic scale is OW pixels per unit).
struct EdgeGeometry { float jag_px; float width_px; };

EdgeGeometry MeasureBarEdge(const std::vector<float>& img, uint32_t W, uint32_t H) {
    auto L = [&](float x, float y) {
        x = std::clamp(x - 0.5f, 0.0f, W - 1.001f);
        y = std::clamp(y - 0.5f, 0.0f, H - 1.001f);
        const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
        const float fx = x - x0, fy = y - y0;
        auto l = [&](int xx, int yy) {
            const float* p = &img[(static_cast<size_t>(yy) * W + xx) * 4];
            return 0.299f * std::clamp(p[0], 0.0f, 1.0f) + 0.587f * std::clamp(p[1], 0.0f, 1.0f) + 0.114f * std::clamp(p[2], 0.0f, 1.0f);
        };
        return (l(x0, y0) * (1 - fx) + l(x0 + 1, y0) * fx) * (1 - fy) + (l(x0, y0 + 1) * (1 - fx) + l(x0 + 1, y0 + 1) * fx) * fy;
    };
    const float ang = 0.44f, cs = std::cos(ang), sn = std::sin(ang);
    const float cx = 0.70f * W, cy = 0.55f * H, half_w = 0.030f * W;
    const float nx = -sn, ny = cs; // across the edge
    std::vector<float> pos;
    double width_acc = 0.0;
    int width_n = 0;
    for (float t = -25.0f; t <= 25.0f; t += 0.5f) {
        const float ex = cx + t * cs + half_w * nx, ey = cy + t * sn + half_w * ny; // nominal edge point
        float prof[33];
        for (int k = 0; k < 33; ++k) {
            const float d = -4.0f + 0.25f * k;
            prof[k] = L(ex + d * nx, ey + d * ny);
        }
        const float inside = prof[0], outside = prof[32];
        const float span = outside - inside;
        if (std::fabs(span) < 0.05f) continue;
        auto cross = [&](float frac) {
            const float target = inside + frac * span;
            for (int k = 0; k < 32; ++k) {
                const float a = prof[k] - target, b = prof[k + 1] - target;
                if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) {
                    const float f = (std::fabs(b - a) > 1e-6f) ? a / (a - b) : 0.5f;
                    return -4.0f + 0.25f * (k + f);
                }
            }
            return 0.0f;
        };
        pos.push_back(cross(0.5f));
        width_acc += std::fabs(cross(0.9f) - cross(0.1f));
        ++width_n;
    }
    double mean = 0.0;
    for (float p : pos) mean += p;
    mean /= std::max<size_t>(pos.size(), 1);
    double var = 0.0;
    for (float p : pos) var += (p - mean) * (p - mean);
    return {static_cast<float>(std::sqrt(var / std::max<size_t>(pos.size(), 1))),
            static_cast<float>(width_acc / std::max(width_n, 1))};
}

void TestLs2QualityVsGroundTruth(WarpEnv& env, HMODULE ori) {
    auto& hooks = lsmod::ModHooks::Instance();
    lsmod::LS2Pipeline* ls2 = hooks.LS2();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t IW = 192, IH = 108, OW = 288, OH = 162;

    // Aliased input: one point sample per pixel centre (no AA, like a low-res game render).
    std::vector<uint32_t> px(IW * IH);
    for (uint32_t y = 0; y < IH; ++y)
        for (uint32_t x = 0; x < IW; ++x) {
            float c[3];
            SceneColor((x + 0.5f) / IW, (y + 0.5f) / IH, c);
            auto q = [](float f) { return static_cast<uint32_t>(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f)); };
            px[y * IW + x] = (255u << 24) | (q(c[2]) << 16) | (q(c[1]) << 8) | q(c[0]);
        }
    // Ground truth at output resolution: 8x8 supersampled box filter.
    std::vector<float> gt(OW * OH * 4, 1.0f);
    for (uint32_t y = 0; y < OH; ++y)
        for (uint32_t x = 0; x < OW; ++x) {
            float acc[3] = {0, 0, 0};
            for (int sy = 0; sy < 8; ++sy)
                for (int sx = 0; sx < 8; ++sx) {
                    float c[3];
                    SceneColor((x + (sx + 0.5f) / 8.0f) / OW, (y + (sy + 0.5f) / 8.0f) / OH, c);
                    for (int k = 0; k < 3; ++k) acc[k] += c[k];
                }
            for (int k = 0; k < 3; ++k) gt[(y * OW + x) * 4 + k] = acc[k] / 64.0f;
        }
    std::vector<uint8_t> edges(OW * OH, 0);
    size_t edge_count = 0;
    auto lum = [&](uint32_t x, uint32_t y) {
        const float* g = &gt[(y * OW + x) * 4];
        return 0.299f * g[0] + 0.587f * g[1] + 0.114f * g[2];
    };
    for (uint32_t y = 1; y + 1 < OH; ++y)
        for (uint32_t x = 1; x + 1 < OW; ++x)
            if (std::fabs(lum(x + 1, y) - lum(x - 1, y)) + std::fabs(lum(x, y + 1) - lum(x, y - 1)) > 0.08f) {
                edges[y * OW + x] = 1;
                ++edge_count;
            }

    auto create_real_cs = [&](uint16_t id) {
        std::vector<uint8_t> bytes;
        ComPtr<ID3D11ComputeShader> cs;
        if (LoadRcDataResource(ori, id, bytes)) dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs.GetAddressOf());
        return cs;
    };
    Ls1Rig rig;
    rig.in_w = IW; rig.in_h = IH; rig.out_w = OW; rig.out_h = OH;
    rig.cs147 = create_real_cs(153); // LS1 Balanced preset 2 (middle sharpness)
    rig.cs148 = create_real_cs(154);
    rig.cs149 = create_real_cs(155);
    rig.cs146 = create_real_cs(146);
    rig.samp = MakeLinearSampler(dev);
    rig.input = MakeTex(dev, IW, IH, DXGI_FORMAT_R8G8B8A8_UNORM, px.data(), IW * 4, false);
    rig.featA = MakeTex(dev, IW, IH, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
    rig.featB = MakeTex(dev, IW, IH, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
    rig.resid = MakeTex(dev, IW * 2, IH * 2, DXGI_FORMAT_R8_SNORM, nullptr, 0, true);
    rig.out = MakeOutF32(dev, OW, OH);
    lsmod::LS1_CB cb{IW, IH, IW, IH, 0, 0, 0, 0, OW, OH, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));

    lsmod::ModConfig def;
    auto run = [&](bool ls2_on, uint32_t mode, float sharp, float dering, float aa, float detail) {
        hooks.ForceVariantsForTesting(ls2_on, false);
        ls2->SetDetailSourceForTesting(lsmod::Ls2DetailSource::Auto);
        ls2->SetUpscaleModeForTesting(mode);
        ls2->SetParamsForTesting(sharp, dering, aa, detail);
        rig.RunAll(ctx);
        const auto img = ReadbackF32(dev, ctx, rig.out.tex.Get());
        QualityScore q = ScoreAgainst(img, gt, edges);
        const EdgeGeometry g = MeasureBarEdge(img, OW, OH);
        q.jag_px = g.jag_px;
        q.width_px = g.width_px;
        double de_e = 0, de_s = 0;
        size_t ne = 0, ns = 0;
        for (size_t px_i = 0; px_i < edges.size(); ++px_i) {
            const float* gp = &gt[px_i * 4];
            const float mx = std::max(gp[0], std::max(gp[1], gp[2])), mn = std::min(gp[0], std::min(gp[1], gp[2]));
            const float de = DeltaE(&img[px_i * 4], gp);
            if (edges[px_i]) { de_e += de; ++ne; }
            if (mx - mn > 0.45f) { de_s += de; ++ns; }
        }
        q.de_edges = static_cast<float>(de_e / std::max<size_t>(ne, 1));
        q.de_sat = static_cast<float>(de_s / std::max<size_t>(ns, 1));
        TextureFidelity(img, gt, OW, OH, &q.tex_corr, &q.tex_energy);
        return q;
    };
    const EdgeGeometry gt_geo = MeasureBarEdge(gt, OW, OH);
    const QualityScore bil = run(true, 0, 0.0f, 0.0f, 0.0f, 0.0f);
    const QualityScore ls1 = run(false, 0, 0.0f, 0.0f, 0.0f, 0.0f);
    const QualityScore ls2_noaa = run(true, 1, def.ls2_sharpness, def.ls2_deringing, 0.0f, def.ls2_detail_strength);
    const QualityScore q_ls2 = run(true, 1, def.ls2_sharpness, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength);
    const QualityScore q_sharp = run(true, 1, 0.30f, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength); // shipped INI
    if (std::getenv("LSMOD_SWEEP")) {
        for (uint32_t mode : {0u, 1u})
            for (float aa : {0.0f, 0.5f, 0.8f, 1.0f})
                for (float detail : {0.0f, 0.3f, 0.65f, 1.0f})
                    for (float dering : {0.0f, 0.9f}) {
                        const QualityScore q = run(true, mode, 0.0f, dering, aa, detail);
                        std::printf("SWEEP mode=%u aa=%.2f detail=%.2f dering=%.1f psnr=%.2f edge=%.2f jag=%.3f width=%.2f dEe=%.2f dEs=%.2f tcorr=%.3f tE=%.2f\n",
                                    mode, aa, detail, dering, q.psnr, q.edge_psnr, q.jag_px, q.width_px, q.de_edges, q.de_sat, q.tex_corr, q.tex_energy);
                    }
    }

    // [LS2] ColorEdges on this scene: its edges all carry a luma step, so the result must stay put.
    ls2->SetColorEdgesForTesting(1.0f);
    const QualityScore q_color = run(true, 1, 0.30f, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength);
    ls2->SetColorEdgesForTesting(0.0f);

    // [LS2] ColorEdges on a rotated edge between a red and a blue of the same luma: the luma-only
    // gates leave it to bilinear (staircase + blur); ColorEdges sends it through AA and the edge kernel.
    float iso_de_off = 0.0f, iso_de_on = 0.0f;
    {
        auto iso_color = [](float u, float v, float* rgb) {
            const float d = (u - 0.5f) * 0.94f + (v - 0.5f) * 0.5625f * 0.34f; // ~20 degrees off vertical
            if (d < 0.0f) { rgb[0] = 0.85f; rgb[1] = 0.15f; rgb[2] = 0.15f; }  // luma 0.359
            else          { rgb[0] = 0.25f; rgb[1] = 0.30f; rgb[2] = 0.95f; }  // luma 0.359
        };
        std::vector<uint32_t> iso_px(IW * IH);
        for (uint32_t y = 0; y < IH; ++y)
            for (uint32_t x = 0; x < IW; ++x) {
                float c[3];
                iso_color((x + 0.5f) / IW, (y + 0.5f) / IH, c);
                auto q8 = [](float f) { return static_cast<uint32_t>(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f)); };
                iso_px[y * IW + x] = (255u << 24) | (q8(c[2]) << 16) | (q8(c[1]) << 8) | q8(c[0]);
            }
        std::vector<float> iso_gt(OW * OH * 4, 1.0f);
        std::vector<uint8_t> band(OW * OH, 0);
        for (uint32_t y = 0; y < OH; ++y)
            for (uint32_t x = 0; x < OW; ++x) {
                float acc[3] = {0, 0, 0};
                for (int sy = 0; sy < 8; ++sy)
                    for (int sx = 0; sx < 8; ++sx) {
                        float c[3];
                        iso_color((x + (sx + 0.5f) / 8.0f) / OW, (y + (sy + 0.5f) / 8.0f) / OH, c);
                        for (int k = 0; k < 3; ++k) acc[k] += c[k];
                    }
                for (int k = 0; k < 3; ++k) iso_gt[(y * OW + x) * 4 + k] = acc[k] / 64.0f;
                const float r = iso_gt[(y * OW + x) * 4];
                band[y * OW + x] = (r > 0.27f && r < 0.83f) ? 1 : 0; // partly covered pixels
            }
        // Widen the band by 1 px so a blurred edge is scored too.
        std::vector<uint8_t> band2 = band;
        for (uint32_t y = 1; y + 1 < OH; ++y)
            for (uint32_t x = 1; x + 1 < OW; ++x)
                if (band[y * OW + x - 1] || band[y * OW + x + 1]) band2[y * OW + x] = 1;
        const Tex saved_input = rig.input;
        rig.input = MakeTex(dev, IW, IH, DXGI_FORMAT_R8G8B8A8_UNORM, iso_px.data(), IW * 4, false);
        auto iso_de = [&](float color_edges) {
            hooks.ForceVariantsForTesting(true, false);
            ls2->SetDetailSourceForTesting(lsmod::Ls2DetailSource::Auto);
            ls2->SetUpscaleModeForTesting(1);
            ls2->SetParamsForTesting(0.30f, def.ls2_deringing, def.ls2_antialiasing, def.ls2_detail_strength);
            ls2->SetColorEdgesForTesting(color_edges);
            rig.RunAll(ctx);
            const auto img = ReadbackF32(dev, ctx, rig.out.tex.Get());
            double de = 0.0;
            size_t n = 0;
            for (size_t i = 0; i < band2.size(); ++i)
                if (band2[i]) { de += DeltaE(&img[i * 4], &iso_gt[i * 4]); ++n; }
            return static_cast<float>(de / std::max<size_t>(n, 1));
        };
        iso_de_off = iso_de(0.0f);
        iso_de_on = iso_de(1.0f);
        ls2->SetColorEdgesForTesting(0.0f);
        rig.input = saved_input;
    }
    hooks.ForceVariantsForTesting(false, false);

    std::printf("       quality vs supersampled ground truth (%zu edge px)   PSNR   edge-PSNR  staircase  edge width\n", edge_count);
    auto row2 = [](const char* name, const QualityScore& q) {
        std::printf("         %-46s dE(edges) %5.2f  dE(saturated) %5.2f  texture corr %5.3f  energy %4.2f\n",
                    name, q.de_edges, q.de_sat, q.tex_corr, q.tex_energy);
    };
    auto row = [](const char* name, const QualityScore& q) {
        std::printf("         %-46s %6.2f  %6.2f dB  %5.3f px  %5.2f px\n", name, q.psnr, q.edge_psnr, q.jag_px, q.width_px);
    };
    std::printf("         %-46s    -       -      %5.3f px  %5.2f px\n", "ground truth (8x8 supersampled)", gt_geo.jag_px, gt_geo.width_px);
    row("bilinear", bil);
    row("LS1 Balanced (real shaders)", ls1);
    row("LS2 without AA", ls2_noaa);
    row("LS2 default (AA + edge-adaptive + dering)", q_ls2);
    row("LS2 + Sharpness 0.30 (shipped INI)", q_sharp);
    row2("bilinear", bil);
    row2("LS1 Balanced (real shaders)", ls1);
    row2("LS2 without AA", ls2_noaa);
    row2("LS2 default", q_ls2);
    row2("LS2 + Sharpness 0.30", q_sharp);
    row("LS2 + Sharpness 0.30 + ColorEdges 1", q_color);
    std::printf("         red/blue edge of equal luma, dE in the edge band: ColorEdges 0 %.2f, ColorEdges 1 %.2f\n", iso_de_off, iso_de_on);
    CHECK(q_color.psnr > q_sharp.psnr - 0.05f && q_color.jag_px < q_sharp.jag_px * 1.05f + 1e-3f,
          "ColorEdges must not change edges that already have a luma step");
    CHECK(iso_de_on < iso_de_off * 0.9f, "ColorEdges must cut the colour error on an equal-luma edge by > 10%");
    // Hull-limited sharpening: narrower edges, no new staircase, texture contrast still bounded.
    CHECK(q_sharp.width_px <= q_ls2.width_px + 1e-3f, "Sharpness must not widen edges");
    CHECK(q_sharp.jag_px < q_ls2.jag_px * 1.10f, "Sharpness must not bring the staircase back");
    CHECK(q_sharp.tex_energy < 1.65f, "Sharpness must keep texture contrast bounded (no halos)");
    CHECK(q_sharp.de_edges < ls1.de_edges, "Sharpness must keep edge colour error below LS1");
    CHECK(q_ls2.edge_psnr > ls1.edge_psnr + 0.5f, "LS2 must beat LS1 on edges by > 0.5 dB");
    // Steam ls2_upscale.hlsl (simpler edge metric, no texture-preserving kernel) measured here:
    // edge-PSNR 21.38 vs bilinear 21.46, texture corr 0.833 (bilinear 0.970, LS1 0.903),
    // energy 1.55, dE(edges) 7.91 (bilinear 7.25, LS1 8.60). The checks below guard those numbers.
    CHECK(q_ls2.edge_psnr > bil.edge_psnr - 0.3f, "LS2 must stay within 0.3 dB of bilinear on edges");
    CHECK(q_ls2.edge_psnr > ls2_noaa.edge_psnr, "Input AA must improve edges");
    CHECK(q_ls2.psnr > ls1.psnr, "LS2 must beat LS1 overall");
    CHECK(q_ls2.jag_px < ls1.jag_px * 0.7f, "LS2 must cut LS1's staircase by > 30%");
    CHECK(q_ls2.jag_px < bil.jag_px * 0.7f, "LS2 must cut bilinear's staircase by > 30%");
    CHECK(q_ls2.width_px < bil.width_px * 0.75f, "LS2 must stay sharper than bilinear");
    CHECK(q_ls2.tex_corr > 0.80f, "LS2 texture correlation must not regress below the Steam shader (0.83)");
    CHECK(q_ls2.tex_energy < 1.65f, "LS2 texture contrast must not regress beyond the Steam shader (1.55)");
    CHECK(q_ls2.de_edges < ls1.de_edges && q_ls2.de_edges < bil.de_edges + 1.0f,
          "LS2 edge colour error must beat LS1 and stay within 1 dE of bilinear");
    std::puts("[PASS] TestLs2QualityVsGroundTruth");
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

    // Artefact test: textured pan of +8 px between real frames; the true t=0.5 frame is known.
    // Candidate A = correct flow; candidate B = wrong flow that the logits PREFER in the left half
    // (simulating CNN mistakes). Error vs ground truth shows how often the wrong warp leaks out.
    {
        auto tex_at = [](float x, float y, float* o) {
            o[0] = 0.5f + 0.35f * std::sin(x * 0.9f) * std::cos(y * 0.7f);
            o[1] = 0.5f + 0.35f * std::sin(x * 0.37f + y * 0.21f);
            o[2] = ((static_cast<int>(std::floor(x / 3.0f)) + static_cast<int>(std::floor(y / 3.0f))) & 1) ? 0.8f : 0.2f;
            o[3] = 1.0f;
        };
        Tex p0 = MakeRgba16f(dev, W, H, fill([&](uint32_t x, uint32_t y, float* o) { tex_at(x + 0.5f, y + 0.5f, o); }));
        Tex p1 = MakeRgba16f(dev, W, H, fill([&](uint32_t x, uint32_t y, float* o) { tex_at(x + 0.5f - 8.0f, y + 0.5f, o); }));
        Tex fa = MakeRgba16f(dev, W, H, fill([](uint32_t, uint32_t, float* o) { o[0] = -4; o[1] = 0; o[2] = 4; o[3] = 0; }));
        Tex fb = MakeRgba16f(dev, W, H, fill([](uint32_t, uint32_t, float* o) { o[0] = 3; o[1] = 1; o[2] = -2; o[3] = -3; }));
        Tex lgt = MakeRgba16f(dev, W, H, fill([](uint32_t x, uint32_t, float* o) {
            const float wrong = (x < 48) ? 1.0f : -1.0f;
            o[0] = 0; o[1] = 0; o[2] = wrong; o[3] = wrong; }));
        std::vector<float> truth(W * H * 4);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) tex_at(x + 0.5f - 4.0f, y + 0.5f, &truth[(y * W + x) * 4]);
        auto run_pan = [&]() {
            lsmod::LSFG3_CB cb{};
            cb.ResolutionInvScale = 1.0f;
            cb.Timestamp = 0.5f;
            auto b0 = MakeCb(dev, &cb, sizeof(cb));
            ClearCsState(ctx);
            ID3D11Buffer* cbs[] = {b0.Get()};
            ID3D11ShaderResourceView* srvs[] = {p0.srv.Get(), p1.srv.Get(), fa.srv.Get(), fb.srv.Get(), lgt.srv.Get()};
            ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
            ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
            ctx->CSSetConstantBuffers(0, 1, cbs);
            ctx->CSSetShaderResources(0, 5, srvs);
            ctx->CSSetSamplers(0, 2, samps);
            ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            ctx->CSSetShader(cs256.Get(), nullptr, 0);
            ctx->Dispatch((W + 15) / 16, (H + 15) / 16, 1);
            ClearCsState(ctx);
            const auto img = ReadbackF32(dev, ctx, out.tex.Get());
            double se = 0.0;
            size_t n = 0;
            for (uint32_t y = 4; y + 4 < H; ++y)       // skip borders (clamped samples)
                for (uint32_t x = 12; x + 12 < W; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const double d = img[(y * W + x) * 4 + c] - truth[(y * W + x) * 4 + c];
                        se += d * d; ++n;
                    }
            return static_cast<float>(std::sqrt(se / std::max<size_t>(n, 1)));
        };
        hooks.ForceVariantsForTesting(false, false);
        const float e256 = run_pan();
        hooks.ForceVariantsForTesting(false, true);
        fg->SetParamsForTesting(0.0f, 0.30f, 0.0f);
        const float e_off = run_pan();
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f);
        const float e_on = run_pan();
        std::printf("       LSFG artefact test (RMSE vs true t=0.5 frame): Shader 256 %.4f | LSFG4 consistency 0 %.4f | LSFG4 default %.4f\n",
                    e256, e_off, e_on);
        CHECK(std::fabs(e_off - e256) < 1e-3f, "consistency 0 must equal Shader 256");
        CHECK(e_on < e256 * 0.45f, "LSFG4 consistency must remove most wrong-candidate artefacts");
        hooks.ForceVariantsForTesting(false, false);
    }

    // HUD test: static high-contrast "text" (1 px bars) over a background panning 6 px per real frame
    // (an odd half-shift of 3 px flips the bar phase, so a warped HUD is clearly wrong).
    // Both candidate flows carry the background's motion over the HUD too (the flow is low resolution),
    // so plain synthesis warps the text. HudGuard must keep it in place without hurting the background.
    {
        auto bg_at = [](float x, float y, float* o) {
            o[0] = 0.5f + 0.35f * std::sin(x * 0.9f) * std::cos(y * 0.7f);
            o[1] = 0.5f + 0.35f * std::sin(x * 0.37f + y * 0.21f);
            o[2] = ((static_cast<int>(std::floor(x / 3.0f)) + static_cast<int>(std::floor(y / 3.0f))) & 1) ? 0.8f : 0.2f;
            o[3] = 1.0f;
        };
        auto is_hud = [](uint32_t x, uint32_t y) { return x >= 30 && x < 62 && y >= 20 && y < 32; };
        auto hud_at = [](uint32_t x, uint32_t, float* o) {
            const float v = (x & 1) ? 0.95f : 0.05f;
            o[0] = v; o[1] = v; o[2] = v; o[3] = 1.0f;
        };
        auto frame = [&](float shift) {
            return MakeRgba16f(dev, W, H, fill([&](uint32_t x, uint32_t y, float* o) {
                if (is_hud(x, y)) hud_at(x, y, o); else bg_at(x + 0.5f - shift, y + 0.5f, o); }));
        };
        Tex h0 = frame(0.0f), h1 = frame(6.0f);
        Tex fa = MakeRgba16f(dev, W, H, fill([](uint32_t, uint32_t, float* o) { o[0] = -3; o[1] = 0; o[2] = 3; o[3] = 0; }));
        Tex lgt = MakeRgba16f(dev, W, H, fill([](uint32_t, uint32_t, float* o) { o[0] = 0; o[1] = 0; o[2] = 0; o[3] = 0; }));
        std::vector<float> truth(W * H * 4);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                float* o = &truth[(y * W + x) * 4];
                if (is_hud(x, y)) hud_at(x, y, o); else bg_at(x + 0.5f - 3.0f, y + 0.5f, o);
            }
        // Returns {RMSE inside the HUD (1 px margin), RMSE on the background away from the HUD and the borders}.
        auto run_hud = [&]() {
            lsmod::LSFG3_CB cb{};
            cb.ResolutionInvScale = 1.0f;
            cb.Timestamp = 0.5f;
            auto b0 = MakeCb(dev, &cb, sizeof(cb));
            ClearCsState(ctx);
            ID3D11Buffer* cbs[] = {b0.Get()};
            ID3D11ShaderResourceView* srvs[] = {h0.srv.Get(), h1.srv.Get(), fa.srv.Get(), fa.srv.Get(), lgt.srv.Get()};
            ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
            ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
            ctx->CSSetConstantBuffers(0, 1, cbs);
            ctx->CSSetShaderResources(0, 5, srvs);
            ctx->CSSetSamplers(0, 2, samps);
            ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            ctx->CSSetShader(cs256.Get(), nullptr, 0);
            ctx->Dispatch((W + 15) / 16, (H + 15) / 16, 1);
            ClearCsState(ctx);
            const auto img = ReadbackF32(dev, ctx, out.tex.Get());
            double se_hud = 0.0, se_bg = 0.0;
            size_t n_hud = 0, n_bg = 0;
            for (uint32_t y = 4; y + 4 < H; ++y)
                for (uint32_t x = 12; x + 12 < W; ++x) {
                    const bool inner = x >= 31 && x < 61 && y >= 21 && y < 31;
                    const bool far_bg = !(x >= 18 && x < 74 && y >= 14 && y < 38); // background warps never reach the HUD
                    if (!inner && !far_bg) continue;
                    for (int c = 0; c < 3; ++c) {
                        const double d = img[(y * W + x) * 4 + c] - truth[(y * W + x) * 4 + c];
                        if (inner) { se_hud += d * d; ++n_hud; } else { se_bg += d * d; ++n_bg; }
                    }
                }
            return std::pair<float, float>(static_cast<float>(std::sqrt(se_hud / std::max<size_t>(n_hud, 1))),
                                           static_cast<float>(std::sqrt(se_bg / std::max<size_t>(n_bg, 1))));
        };
        hooks.ForceVariantsForTesting(false, true);
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 0.0f, 0.0f);
        const auto off = run_hud();
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 0.0f, 1.0f);
        const auto on = run_hud();
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 1.0f, 1.0f); // INI defaults (flow smoothing on)
        const auto on_def = run_hud();
        std::printf("       HUD test RMSE (HUD | background): HudGuard 0 %.4f | %.4f, HudGuard 1 %.4f | %.4f, INI defaults %.4f | %.4f\n",
                    off.first, off.second, on.first, on.second, on_def.first, on_def.second);
        CHECK(off.first > 0.05f, "HUD test must reproduce the warped-HUD artefact without HudGuard");
        CHECK(on.first < off.first * 0.2f, "HudGuard must keep static HUD text in place");
        CHECK(on_def.first < off.first * 0.2f, "HudGuard must keep static HUD text in place with flow smoothing on");
        CHECK(on.second <= off.second * 1.02f + 1e-4f, "HudGuard must not hurt the moving background");
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f);
        hooks.ForceVariantsForTesting(false, false);
    }

    // Racing test: road texture panning S px per real frame, static car + HUD, two noisy flow
    // candidates (noise grows with speed) and per-pixel noisy confidence (choice flips between
    // neighbours). Error vs the true mid-frame, for Shader 256 and LSFG 4 variants.
    {
        constexpr uint32_t RW = 192, RH = 108;
        auto hash = [](uint32_t x, uint32_t y) {
            uint32_t h = x * 374761393u + y * 668265263u;
            h = (h ^ (h >> 13)) * 1274126177u;
            return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0f * 2.0f - 1.0f;
        };
        auto road = [](float x, float y, float* o) {
            const float stripe = (std::fmod(std::fabs(x) * 0.11f, 1.0f) < 0.18f && y > 70.0f && y < 76.0f) ? 0.35f : 0.0f;
            const float grain = 0.12f * std::sin(x * 0.83f + y * 0.37f) * std::sin(x * 0.29f - y * 0.61f);
            o[0] = 0.35f + grain + stripe; o[1] = 0.37f + grain * 0.9f + stripe; o[2] = 0.40f + grain * 0.7f + stripe * 0.6f;
            if (y < 40.0f) { o[0] = 0.45f + 0.1f * std::sin(x * 0.05f); o[1] = 0.60f; o[2] = 0.85f; } // sky
            o[3] = 1.0f;
        };
        auto is_car = [](uint32_t x, uint32_t y) { return x > 80 && x < 112 && y > 78 && y < 100; };
        auto car_col = [](uint32_t x, uint32_t y, float* o) {
            o[0] = 0.75f + 0.15f * ((x / 4 + y / 4) & 1); o[1] = 0.10f; o[2] = 0.12f; o[3] = 1.0f; };
        auto fill2 = [&](auto fn) {
            std::vector<float> v(RW * RH * 4);
            for (uint32_t y = 0; y < RH; ++y)
                for (uint32_t x = 0; x < RW; ++x) fn(x, y, &v[(y * RW + x) * 4]);
            return MakeRgba16f(dev, RW, RH, v);
        };
        Tex rout = MakeOutF32(dev, RW, RH);
        std::printf("       racing test RMSE vs true mid-frame (speed px/frame: 256 | LSFG4 | +logit smooth 0.5 | +logit smooth 1.0 | flow smooth 1.0 only)\n");
        float sum256 = 0, sumDef = 0, sumBest = 0;
        float band_err = 0.0f;
        for (float S : {8.0f, 16.0f, 24.0f}) {
            const float sigma = 0.30f * S * 0.5f;
            auto frame = [&](float shift) {
                return fill2([&](uint32_t x, uint32_t y, float* o) {
                    if (is_car(x, y)) car_col(x, y, o); else road(x + 0.5f - shift, y + 0.5f, o); });
            };
            Tex f0r = frame(0.0f), f1r = frame(S);
            std::vector<float> truth(RW * RH * 4);
            for (uint32_t y = 0; y < RH; ++y)
                for (uint32_t x = 0; x < RW; ++x) {
                    float* o = &truth[(y * RW + x) * 4];
                    if (is_car(x, y)) car_col(x, y, o); else road(x + 0.5f - S * 0.5f, y + 0.5f, o);
                }
            auto flow = [&](float noise_scale, uint32_t seed) {
                return fill2([&](uint32_t x, uint32_t y, float* o) {
                    const float tx = is_car(x, y) ? 0.0f : -S * 0.5f;
                    const float n0 = sigma * noise_scale * std::sin(x * 0.21f + seed) * std::cos(y * 0.17f + seed * 2);
                    const float n1 = sigma * noise_scale * hash(x + seed, y);
                    o[0] = tx + n0 + n1; o[1] = 0.5f * n1; o[2] = -tx - n0 + n1; o[3] = -0.5f * n1; });
            };
            Tex fA = flow(1.0f, 3), fB = flow(1.6f, 11);
            Tex lg = fill2([&](uint32_t x, uint32_t y, float* o) {
                const float pa = 0.4f + 1.2f * hash(x, y + 7), pb = 1.2f * hash(x + 5, y);
                o[0] = pa; o[1] = pa; o[2] = pb; o[3] = pb; });
            auto run_r = [&]() {
                lsmod::LSFG3_CB cb{};
                cb.ResolutionInvScale = 1.0f;
                cb.Timestamp = 0.5f;
                auto b0 = MakeCb(dev, &cb, sizeof(cb));
                ClearCsState(ctx);
                ID3D11Buffer* cbs[] = {b0.Get()};
                ID3D11ShaderResourceView* srvs[] = {f0r.srv.Get(), f1r.srv.Get(), fA.srv.Get(), fB.srv.Get(), lg.srv.Get()};
                ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
                ID3D11UnorderedAccessView* uavs[] = {rout.uav.Get()};
                ctx->CSSetConstantBuffers(0, 1, cbs);
                ctx->CSSetShaderResources(0, 5, srvs);
                ctx->CSSetSamplers(0, 2, samps);
                ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
                ctx->CSSetShader(cs256.Get(), nullptr, 0);
                ctx->Dispatch((RW + 15) / 16, (RH + 15) / 16, 1);
                ClearCsState(ctx);
                const auto img = ReadbackF32(dev, ctx, rout.tex.Get());
                double se = 0;
                size_t n = 0;
                for (uint32_t y = 2; y + 2 < RH; ++y)
                    for (uint32_t x = 16; x + 16 < RW; ++x)
                        for (int c = 0; c < 3; ++c) {
                            const double d = img[(y * RW + x) * 4 + c] - truth[(y * RW + x) * 4 + c];
                            se += d * d; ++n;
                        }
                double sb = 0;
                size_t nb = 0;
                for (uint32_t y = 74; y < 104; ++y)
                    for (uint32_t x = 76; x < 116; ++x) {
                        const bool inner = x > 84 && x < 108 && y > 82 && y < 96;
                        if (inner) continue; // 4 px band around the car silhouette
                        for (int c = 0; c < 3; ++c) {
                            const double d = img[(y * RW + x) * 4 + c] - truth[(y * RW + x) * 4 + c];
                            sb += d * d; ++nb;
                        }
                    }
                band_err = static_cast<float>(std::sqrt(sb / std::max<size_t>(nb, 1)));
                return static_cast<float>(std::sqrt(se / std::max<size_t>(n, 1)));
            };
            hooks.ForceVariantsForTesting(false, false);
            const float e256 = run_r();
            const float b256 = band_err;
            hooks.ForceVariantsForTesting(false, true);
            fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f);
            const float eDef = run_r();
            const float bDef = band_err;
            fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.5f);
            const float eS5 = run_r();
            fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 1.0f);
            const float eS10 = run_r();
            fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 1.0f);
            const float eS10F = run_r();
            const float bFlow = band_err;
            std::printf("         %4.0f: %.4f | %.4f | %.4f | %.4f | %.4f   (car-edge band: 256 %.4f | LSFG4 %.4f | flow smooth %.4f)\n",
                        S, e256, eDef, eS5, eS10, eS10F, b256, bDef, bFlow);
            sum256 += e256; sumDef += eDef; sumBest += eS10F;
            CHECK(bFlow < b256 * 1.05f, "flow smoothing must not smear motion boundaries");
        }
        hooks.ForceVariantsForTesting(false, false);
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f);
        CHECK(sumDef < sum256, "LSFG4 must beat Shader 256 on noisy fast motion");
        // Steam HLSL retuned the bilateral tolerance (0.75 + 0.16|v|): measured 9.9% on this scene.
        CHECK(sumBest < sum256 * 0.92f, "flow smoothing must cut fast-motion error by > 8%");
    }

    // Fast camera turn: the whole image pans S px per real frame with exact flows. At the screen
    // edge where new content enters, one frame's warp source lies outside the image (the clamp
    // sampler repeats the border pixel -> streaks); only the other frame holds that content.
    // Error vs the true mid-frame inside the edge bands, Shader 256 vs LSFG 4 defaults.
    {
        constexpr uint32_t EW = 192, EH = 108;
        auto scene = [](float x, float y, float* o) {
            const float g = 0.18f * std::sin(x * 0.53f + y * 0.21f) * std::sin(x * 0.17f - y * 0.47f);
            o[0] = 0.45f + g + 0.25f * ((static_cast<int>(std::floor(x / 6.0f)) & 1) ? 1.0f : 0.0f);
            o[1] = 0.40f + g * 0.8f; o[2] = 0.35f + g * 0.6f; o[3] = 1.0f;
        };
        auto fillE = [&](auto fn) {
            std::vector<float> v(EW * EH * 4);
            for (uint32_t y = 0; y < EH; ++y)
                for (uint32_t x = 0; x < EW; ++x) fn(x, y, &v[(y * EW + x) * 4]);
            return MakeRgba16f(dev, EW, EH, v);
        };
        Tex eout = MakeOutF32(dev, EW, EH);
        float e256_24 = 0.0f, e4_24 = 0.0f, interior_err = 0.0f;
        std::printf("       camera-turn edge-band RMSE vs true mid-frame (speed px/frame: 256 | LSFG4)\n");
        for (float S : {16.0f, 24.0f, 40.0f}) {
            Tex f0e = fillE([&](uint32_t x, uint32_t y, float* o) { scene(x + 0.5f, y + 0.5f, o); });
            Tex f1e = fillE([&](uint32_t x, uint32_t y, float* o) { scene(x + 0.5f - S, y + 0.5f, o); });
            // Candidate A exact; candidate B slightly off so the 4-candidate path runs too.
            Tex fAe = fillE([&](uint32_t, uint32_t, float* o) { o[0] = -S * 0.5f; o[1] = 0; o[2] = S * 0.5f; o[3] = 0; });
            Tex fBe = fillE([&](uint32_t x, uint32_t, float* o) {
                const float n = 0.8f * std::sin(x * 0.37f);
                o[0] = -S * 0.5f + n; o[1] = 0; o[2] = S * 0.5f + n; o[3] = 0; });
            Tex lge = fillE([&](uint32_t, uint32_t, float* o) { o[0] = o[1] = 0.6f; o[2] = o[3] = 0.0f; });
            auto run_e = [&]() {
                lsmod::LSFG3_CB cb{};
                cb.ResolutionInvScale = 1.0f;
                cb.Timestamp = 0.5f;
                auto b0 = MakeCb(dev, &cb, sizeof(cb));
                ClearCsState(ctx);
                ID3D11Buffer* cbs[] = {b0.Get()};
                ID3D11ShaderResourceView* srvs[] = {f0e.srv.Get(), f1e.srv.Get(), fAe.srv.Get(), fBe.srv.Get(), lge.srv.Get()};
                ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
                ID3D11UnorderedAccessView* uavs[] = {eout.uav.Get()};
                ctx->CSSetConstantBuffers(0, 1, cbs);
                ctx->CSSetShaderResources(0, 5, srvs);
                ctx->CSSetSamplers(0, 2, samps);
                ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
                ctx->CSSetShader(cs256.Get(), nullptr, 0);
                ctx->Dispatch((EW + 15) / 16, (EH + 15) / 16, 1);
                ClearCsState(ctx);
                const auto img = ReadbackF32(dev, ctx, eout.tex.Get());
                const uint32_t band = static_cast<uint32_t>(S * 0.5f) + 2;
                double se = 0, si = 0;
                size_t n = 0, ni = 0;
                for (uint32_t y = 2; y + 2 < EH; ++y)
                    for (uint32_t x = 0; x < EW; ++x) {
                        const bool edge = x < band || x + band >= EW; // left and right edge bands
                        float t[4];
                        scene(x + 0.5f - S * 0.5f, y + 0.5f, t);
                        for (int c = 0; c < 3; ++c) {
                            const double d = img[(y * EW + x) * 4 + c] - t[c];
                            if (edge) { se += d * d; ++n; } else { si += d * d; ++ni; }
                        }
                    }
                interior_err = static_cast<float>(std::sqrt(si / std::max<size_t>(ni, 1)));
                return static_cast<float>(std::sqrt(se / std::max<size_t>(n, 1)));
            };
            hooks.ForceVariantsForTesting(false, false);
            const float e256 = run_e();
            hooks.ForceVariantsForTesting(false, true);
            fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 1.0f); // INI defaults
            const float e4 = run_e();
            // Interior error with exact flows = the synthesis' own floor (flow errors excluded).
            std::printf("         %4.0f: %.4f | %.4f   (interior, exact flows: LSFG4 %.4f)\n", S, e256, e4, interior_err);
            CHECK(AllFinite({e4}), "edge-band error must be finite");
            if (S == 24.0f) { e256_24 = e256; e4_24 = e4; }
            if (S == 24.0f) {
                // Flow capture: one synthesis dispatch dumped as DX10 DDS + raw constant buffers.
                wchar_t tmp[MAX_PATH]{};
                GetTempPathW(MAX_PATH, tmp);
                const std::wstring dd = std::wstring(tmp) + L"lsmod_dump_" + std::to_wstring(GetCurrentProcessId());
                fg->RequestDumpForTesting(dd, 1);
                run_e();
                fg->FlushDumpsForTesting(ctx);
                const wchar_t* names[] = {L"frame0.dds", L"frame1.dds", L"flowA.dds", L"flowB.dds", L"logits.dds",
                                          L"output.dds", L"cb0.bin", L"cb1.bin"};
                for (const wchar_t* nm : names) {
                    const std::wstring f = dd + L"\\f00_" + nm;
                    WIN32_FILE_ATTRIBUTE_DATA fa{};
                    const bool exists = GetFileAttributesExW(f.c_str(), GetFileExInfoStandard, &fa) != 0;
                    CHECK(exists, "flow capture must write every input, the output and both constant buffers");
                    if (exists && std::wstring(nm) == L"frame0.dds") {
                        CHECK(fa.nFileSizeLow == 148u + EW * EH * 8u, "frame0.dds must be a DX10 DDS with tightly packed RGBA16F rows");
                    }
                    if (exists && std::wstring(nm) == L"output.dds") {
                        CHECK(fa.nFileSizeLow == 148u + EW * EH * 16u, "output.dds must hold the RGBA32F output");
                    }
                    if (exists && std::wstring(nm) == L"cb0.bin") CHECK(fa.nFileSizeLow == 48u, "cb0.bin must be the 48-byte LSFG3_CB");
                    DeleteFileW(f.c_str());
                }
                // Flow smoothing is on (INI defaults): the smoothed pair is dumped too.
                for (const wchar_t* nm : {L"flowA_smooth.dds", L"flowB_smooth.dds"}) {
                    CHECK(DeleteFileW((dd + L"\\f00_" + nm).c_str()) != 0, "flow capture must also dump the smoothed flows");
                }
                RemoveDirectoryW(dd.c_str());
                run_e(); // a 1-frame request must not dump again
                CHECK(GetFileAttributesW(dd.c_str()) == INVALID_FILE_ATTRIBUTES, "flow capture must stop after the requested frames");

                // Ground-truth capture: Crop (254) of A, B, C into LS's frame texture. B is held back
                // (LS gets A again) and written as truth.dds; the next synthesis dumps the t = 0.5
                // frames of LSFG 4 and Shader 256.
                std::vector<uint8_t> b254;
                ComPtr<ID3D11ComputeShader> cs254;
                CHECK(LoadRcDataResource(ori, 254, b254), "load RT_RCDATA 254");
                CHECK(SUCCEEDED(dev->CreateComputeShader(b254.data(), b254.size(), nullptr, cs254.GetAddressOf())), "create 254");
                Tex ls_frame = MakeOutF32(dev, EW, EH);
                Tex srcB = fillE([&](uint32_t x, uint32_t y, float* o) { scene(x + 0.5f - S * 0.5f, y + 0.5f, o); });
                auto crop = [&](const Tex& src) {
                    const uint32_t zero_cb[12] = {};
                    auto cb = MakeCb(dev, zero_cb, sizeof(zero_cb));
                    ClearCsState(ctx);
                    ID3D11Buffer* cbs[] = {cb.Get()};
                    ID3D11ShaderResourceView* srvs[] = {src.srv.Get()};
                    ID3D11UnorderedAccessView* uavs[] = {ls_frame.uav.Get()};
                    ctx->CSSetConstantBuffers(0, 1, cbs);
                    ctx->CSSetShaderResources(0, 1, srvs);
                    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
                    ctx->CSSetShader(cs254.Get(), nullptr, 0);
                    ctx->Dispatch((EW + 7) / 8, (EH + 7) / 8, 1);
                    ClearCsState(ctx);
                    return ReadbackF32(dev, ctx, ls_frame.tex.Get());
                };
                const std::wstring td = std::wstring(tmp) + L"lsmod_truth_" + std::to_wstring(GetCurrentProcessId());
                CreateDirectoryW(td.c_str(), nullptr);
                CreateDirectoryW((td + L"\\dumps").c_str(), nullptr);
                const std::wstring tdd = td + L"\\dumps\\t"; // contains \dumps\ so StartDump keeps it
                fg->RequestTruthCaptureForTesting(tdd);
                const auto a_img = crop(f0e);
                const auto held = crop(srcB);
                CHECK(MaxAbsDiff(a_img, held) < 1e-3f, "truth capture: LS must get frame A again in place of B");
                crop(f1e);
                run_e();
                fg->FlushDumpsForTesting(ctx);
                for (const wchar_t* nm : {L"truth.dds", L"mid_lsfg4.dds", L"mid_256.dds", L"frame0.dds", L"output.dds"}) {
                    const std::wstring f = tdd + L"\\f00_" + nm;
                    WIN32_FILE_ATTRIBUTE_DATA fa{};
                    const bool exists = GetFileAttributesExW(f.c_str(), GetFileExInfoStandard, &fa) != 0;
                    CHECK(exists, "truth capture must write truth.dds, both t=0.5 frames and the usual dump");
                    if (exists && std::wstring(nm) == L"truth.dds") CHECK(fa.nFileSizeLow == 148u + EW * EH * 16u, "truth.dds holds the RGBA32F frame");
                }
                auto read_dds_f32 = [&](const wchar_t* nm) {
                    std::vector<float> v(EW * EH * 4);
                    if (FILE* f = _wfopen((tdd + L"\\f00_" + nm).c_str(), L"rb")) {
                        std::fseek(f, 148, SEEK_SET);
                        if (std::fread(v.data(), sizeof(float), v.size(), f) != v.size()) v.clear();
                        std::fclose(f);
                    } else {
                        v.clear();
                    }
                    return v;
                };
                const auto mid4 = read_dds_f32(L"mid_lsfg4.dds"), out4 = read_dds_f32(L"output.dds"), mid256 = read_dds_f32(L"mid_256.dds");
                hooks.ForceVariantsForTesting(false, false);
                run_e();
                const auto van256 = ReadbackF32(dev, ctx, eout.tex.Get());
                hooks.ForceVariantsForTesting(false, true);
                CHECK(!mid4.empty() && MaxAbsDiff(mid4, out4) < 1e-5f, "mid_lsfg4 (t=0.5) must equal LSFG 4's own t=0.5 output");
                CHECK(!mid256.empty() && MaxAbsDiff(mid256, van256) < 1e-5f, "mid_256 must equal the real Shader 256 on the raw flows");
                const auto after = crop(srcB);
                CHECK(MaxAbsDiff(after, a_img) > 1e-2f, "after the capture Crop must run normally again");

                // FlowCaptureBurst=2: A, B, C, D, E -> LS gets A, A, C, C, E. (A, C) is dumped as f00_prev_
                // with truth B, (C, E) as f00_ with truth D.
                Tex srcD = fillE([&](uint32_t x, uint32_t y, float* o) { scene(x + 0.5f - S * 1.5f, y + 0.5f, o); });
                Tex srcE = fillE([&](uint32_t x, uint32_t y, float* o) { scene(x + 0.5f - S * 2.0f, y + 0.5f, o); });
                DeleteFileW((tdd + L"\\f00_truth.dds").c_str());
                fg->RequestTruthCaptureForTesting(tdd, 2);
                crop(f0e);
                crop(srcB);
                const auto c_img = crop(f1e);
                run_e();
                const auto held_d = crop(srcD);
                CHECK(MaxAbsDiff(held_d, c_img) < 1e-3f, "burst capture: LS must get frame C again in place of D");
                crop(srcE);
                run_e();
                const auto d_img = crop(srcD); // capture finished: Crop runs normally
                fg->FlushDumpsForTesting(ctx);
                const auto prev_truth = read_dds_f32(L"prev_truth.dds"), burst_truth = read_dds_f32(L"truth.dds");
                CHECK(!prev_truth.empty() && MaxAbsDiff(prev_truth, after) < 1e-5f, "burst capture: f00_prev_truth.dds must hold B");
                CHECK(!burst_truth.empty() && MaxAbsDiff(burst_truth, d_img) < 1e-5f, "burst capture: f00_truth.dds must hold D");
                for (const wchar_t* nm : {L"prev_frame0.dds", L"prev_flowA.dds", L"prev_cb0.bin", L"prev_mid_lsfg4.dds", L"mid_lsfg4.dds"}) {
                    CHECK(GetFileAttributesW((tdd + L"\\f00_" + nm).c_str()) != INVALID_FILE_ATTRIBUTES,
                          "burst capture must dump the prior pair as f00_prev_ and the test pair as f00_");
                }
                WIN32_FIND_DATAW fd{};
                if (HANDLE fh = FindFirstFileW((tdd + L"\\*").c_str(), &fd); fh != INVALID_HANDLE_VALUE) {
                    do { DeleteFileW((tdd + L"\\" + fd.cFileName).c_str()); } while (FindNextFileW(fh, &fd));
                    FindClose(fh);
                }
                RemoveDirectoryW(tdd.c_str());
                RemoveDirectoryW((td + L"\\dumps").c_str());
                RemoveDirectoryW(td.c_str());
            }
        }
        hooks.ForceVariantsForTesting(false, false);
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f);
        CHECK(e4_24 < e256_24 * 0.5f, "LSFG4 must halve Shader 256's screen-edge error on fast camera turns");
    }

    // TemporalPrior (C_T, LSFG5.md Phase 2): a textured block moves 16 px per pair over a static
    // background. The first pair's CNN flows track it; the second pair's miss it (zero), so LSFG 4
    // ghosts it, while C_T, carried from the first pair's winning flow, warps it to its true place.
    {
        constexpr uint32_t TW = 192, TH = 108;
        constexpr float kBx = 40.0f, kBy = 38.0f, kB = 32.0f, kV = 16.0f;
        auto pixel = [&](float px, float py, float bx, float* o) {
            if (px >= bx && px < bx + kB && py >= kBy && py < kBy + kB) {
                const float c = 0.5f + 0.4f * std::sin((px - bx) * 0.9f) * std::cos((py - kBy) * 0.7f);
                o[0] = 0.1f + 0.9f * c; o[1] = 0.2f + 0.5f * c; o[2] = 0.1f; o[3] = 1.0f;
            } else {
                const float g = 0.15f * std::sin(px * 0.61f + py * 0.23f) * std::sin(px * 0.19f - py * 0.53f);
                o[0] = 0.40f + g; o[1] = 0.42f + g * 0.9f; o[2] = 0.38f + g * 0.7f; o[3] = 1.0f;
            }
        };
        auto fill = [&](auto fn) {
            std::vector<float> v(TW * TH * 4, 0.0f);
            for (uint32_t y = 0; y < TH; ++y)
                for (uint32_t x = 0; x < TW; ++x) fn(x + 0.5f, y + 0.5f, &v[(y * TW + x) * 4]);
            return MakeRgba16f(dev, TW, TH, v);
        };
        auto frame = [&](float bx) { return fill([&](float px, float py, float* o) { pixel(px, py, bx, o); }); };
        Tex p0 = frame(kBx), p1 = frame(kBx + kV), p2 = frame(kBx + 2.0f * kV);
        // Flows on the mid-pair grid: the block (at its mid position) moves kV px per pair.
        Tex fl_track = fill([&](float px, float py, float* o) {
            const float bx = kBx + 0.5f * kV;
            if (px >= bx && px < bx + kB && py >= kBy && py < kBy + kB) { o[0] = -0.5f * kV; o[2] = 0.5f * kV; }
        });
        Tex fl_miss = fill([](float, float, float*) {});
        Tex lg = fill([](float, float, float* o) { o[0] = o[1] = 0.6f; });
        Tex tout = MakeOutF32(dev, TW, TH), ls_frame = MakeOutF32(dev, TW, TH);
        std::vector<uint8_t> b254;
        ComPtr<ID3D11ComputeShader> cs254;
        CHECK(LoadRcDataResource(ori, 254, b254) &&
              SUCCEEDED(dev->CreateComputeShader(b254.data(), b254.size(), nullptr, cs254.GetAddressOf())), "create 254");
        auto crop = [&](const Tex& src) { // a new source frame: the mod starts a new pair
            const uint32_t zero_cb[12] = {};
            auto cb = MakeCb(dev, zero_cb, sizeof(zero_cb));
            ClearCsState(ctx);
            ID3D11Buffer* cbs[] = {cb.Get()};
            ID3D11ShaderResourceView* srvs[] = {src.srv.Get()};
            ID3D11UnorderedAccessView* uavs[] = {ls_frame.uav.Get()};
            ctx->CSSetConstantBuffers(0, 1, cbs);
            ctx->CSSetShaderResources(0, 1, srvs);
            ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            ctx->CSSetShader(cs254.Get(), nullptr, 0);
            ctx->Dispatch((TW + 7) / 8, (TH + 7) / 8, 1);
            ClearCsState(ctx);
        };
        auto synth = [&](const Tex& a, const Tex& b, const Tex& fl) {
            lsmod::LSFG3_CB cb{};
            cb.ResolutionInvScale = 1.0f;
            cb.Timestamp = 0.5f;
            auto b0 = MakeCb(dev, &cb, sizeof(cb));
            ClearCsState(ctx);
            ID3D11Buffer* cbs[] = {b0.Get()};
            ID3D11ShaderResourceView* srvs[] = {a.srv.Get(), b.srv.Get(), fl.srv.Get(), fl.srv.Get(), lg.srv.Get()};
            ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
            ID3D11UnorderedAccessView* uavs[] = {tout.uav.Get()};
            ctx->CSSetConstantBuffers(0, 1, cbs);
            ctx->CSSetShaderResources(0, 5, srvs);
            ctx->CSSetSamplers(0, 2, samps);
            ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
            ctx->CSSetShader(cs256.Get(), nullptr, 0);
            ctx->Dispatch((TW + 15) / 16, (TH + 15) / 16, 1);
            ClearCsState(ctx);
            return ReadbackF32(dev, ctx, tout.tex.Get());
        };
        auto block_err = [&](const std::vector<float>& img, float x0, float x1) { // block rows, columns [x0, x1)
            double se = 0;
            size_t n = 0;
            for (uint32_t y = static_cast<uint32_t>(kBy); y < static_cast<uint32_t>(kBy + kB); ++y)
                for (uint32_t x = static_cast<uint32_t>(x0); x < static_cast<uint32_t>(x1); ++x) {
                    float t[4];
                    pixel(x + 0.5f, y + 0.5f, kBx + 1.5f * kV, t);
                    for (int c = 0; c < 3; ++c) {
                        const double d = img[(y * TW + x) * 4 + c] - t[c];
                        se += d * d;
                        ++n;
                    }
                }
            return static_cast<float>(std::sqrt(se / std::max<size_t>(n, 1)));
        };
        hooks.ForceVariantsForTesting(false, true);
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 0.0f);
        auto two_pairs = [&](int mode) {
            fg->SetTemporalPriorForTesting(mode);
            crop(p1);
            synth(p0, p1, fl_track); // pair 1: the CNN tracks the block
            crop(p2);
            return synth(p1, p2, fl_miss); // pair 2: the CNN misses it
        };
        const float xm = kBx + 1.5f * kV; // the block's true mid-pair position
        const auto img_off = two_pairs(false);
        const uint64_t n0 = fg->TemporalSynthesisCount();
        const auto img_on = two_pairs(true);
        const float e_off = block_err(img_off, xm, xm + kB), e_on = block_err(img_on, xm, xm + kB);
        std::printf("       temporal candidate C_T, block RMSE LSFG4 -> C_T: at its true place %.4f -> %.4f | "
                    "uncovered behind %.4f -> %.4f | covered ahead (one-sided) %.4f -> %.4f\n", e_off, e_on,
                    block_err(img_off, xm - 0.5f * kV, xm), block_err(img_on, xm - 0.5f * kV, xm),
                    block_err(img_off, xm + kB, xm + kB + 0.5f * kV), block_err(img_on, xm + kB, xm + kB + 0.5f * kV));
        CHECK(e_on < 0.5f * e_off, "C_T must at least halve the error on a block the CNN flows miss");
        // TemporalPrior=2: the learned endpoint selector on top of C_T keeps that fix and stays finite.
        const auto img_sel = two_pairs(2);
        const float e_sel = block_err(img_sel, xm, xm + kB);
        std::printf("       learned selector (TemporalPrior=2): block RMSE %.4f, max |selector - C_T| %.4f\n", e_sel,
                    MaxAbsDiff(img_sel, img_on));
        CHECK(AllFinite(img_sel), "learned selector output must be finite");
        CHECK(e_sel < 0.5f * e_off, "the learned selector must keep C_T's fix of a block the CNN flows miss");
        // C_T joins once a previous real pair exists: pair 2 of the C_T run, then both pairs of the selector run.
        CHECK(fg->TemporalSynthesisCount() == n0 + 3, "C_T and the selector must join only once a previous real pair exists");
        // The LSFG 5 list entry runs the selector even with [LSFG4] TemporalPrior=0.
        hooks.ForceVariantsForTesting(false, false, true);
        CHECK(MaxAbsDiff(two_pairs(0), img_sel) < 1e-6f, "LSFG 5 must run C_T + the learned selector whatever TemporalPrior says");
        hooks.ForceVariantsForTesting(false, true);
        fg->SetTemporalPriorForTesting(2);

        // Ground-truth capture with C_T on: mid_lsfg5 (= this t = 0.5 output) plus LSFG 4 and the GPU's
        // C_T inputs for the emulator's port check. The held-back frame's duplicate pair keeps the history.
        wchar_t tmp[MAX_PATH]{};
        GetTempPathW(MAX_PATH, tmp);
        const std::wstring td = std::wstring(tmp) + L"lsmod_ct_" + std::to_wstring(GetCurrentProcessId());
        CreateDirectoryW(td.c_str(), nullptr);
        CreateDirectoryW((td + L"\\dumps").c_str(), nullptr);
        const std::wstring tdd = td + L"\\dumps\\t";
        crop(p1);
        synth(p0, p1, fl_track); // the last real pair tracks the block: the captured pair's C_T matters
        fg->RequestTruthCaptureForTesting(tdd);
        crop(p0);
        crop(p1); // held back: LS gets p0 again
        crop(p2);
        const auto out5 = synth(p1, p2, fl_miss);
        fg->FlushDumpsForTesting(ctx);
        std::vector<float> mid5(TW * TH * 4);
        if (FILE* f = _wfopen((tdd + L"\\f00_mid_lsfg5.dds").c_str(), L"rb")) {
            std::fseek(f, 148, SEEK_SET);
            if (std::fread(mid5.data(), sizeof(float), mid5.size(), f) != mid5.size()) mid5.clear();
            std::fclose(f);
        } else {
            mid5.clear();
        }
        CHECK(!mid5.empty() && MaxAbsDiff(mid5, out5) < 1e-5f, "mid_lsfg5 must equal the C_T synthesis' own t=0.5 output");
        std::vector<float> mid4(TW * TH * 4);
        if (FILE* f = _wfopen((tdd + L"\\f00_mid_lsfg4.dds").c_str(), L"rb")) {
            std::fseek(f, 148, SEEK_SET);
            if (std::fread(mid4.data(), sizeof(float), mid4.size(), f) != mid4.size()) mid4.clear();
            std::fclose(f);
        } else {
            mid4.clear();
        }
        CHECK(!mid4.empty() && block_err(mid5, xm, xm + kB) < 0.5f * block_err(mid4, xm, xm + kB),
              "mid_lsfg5 must carry C_T (the block the flows miss at its true place), not the 2-candidate blend");
        for (const wchar_t* nm : {L"mid_lsfg4.dds", L"prior.dds", L"history.dds", L"truth.dds"}) {
            CHECK(GetFileAttributesW((tdd + L"\\f00_" + nm).c_str()) != INVALID_FILE_ATTRIBUTES,
                  "a C_T capture must also dump LSFG 4's t=0.5 frame and the GPU's C_T inputs");
        }
        WIN32_FIND_DATAW fd{};
        if (HANDLE fh = FindFirstFileW((tdd + L"\\*").c_str(), &fd); fh != INVALID_HANDLE_VALUE) {
            do { DeleteFileW((tdd + L"\\" + fd.cFileName).c_str()); } while (FindNextFileW(fh, &fd));
            FindClose(fh);
        }
        RemoveDirectoryW(tdd.c_str());
        RemoveDirectoryW((td + L"\\dumps").c_str());
        RemoveDirectoryW(td.c_str());
        fg->SetTemporalPriorForTesting(false);
        CHECK(MaxAbsDiff(two_pairs(false), [&] { crop(p2); return synth(p1, p2, fl_miss); }()) < 1e-6f,
              "TemporalPrior=0 must leave LSFG 4 unchanged");
        hooks.ForceVariantsForTesting(false, false);
        fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f);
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

// CS_LSFG4_LumaPyramid must reproduce LSFG 3.1 Shader 255 (all 7 R8 mips), and its u1 level must
// feed the half-res luma cache so a following synthesis takes CS_LSFG4_SynthesisFastHalf.
void TestLsfg4LumaPyramidAgainstShader255(WarpEnv& env, HMODULE ori) {
    auto& hooks = lsmod::ModHooks::Instance();
    lsmod::LSFG4Pipeline* fg = hooks.LSFG4();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();

    std::vector<uint8_t> bytes;
    ComPtr<ID3D11ComputeShader> cs255, cs256;
    CHECK(LoadRcDataResource(ori, 255, bytes), "load RT_RCDATA 255");
    CHECK(SUCCEEDED(dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs255.GetAddressOf())), "create 255");
    CHECK(LoadRcDataResource(ori, 256, bytes), "load RT_RCDATA 256");
    CHECK(SUCCEEDED(dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs256.GetAddressOf())), "create 256");

    constexpr uint32_t W = 128, H = 64, kMips = 7;
    auto frame = [&](float shift) {
        std::vector<float> v(W * H * 4);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                float* o = &v[(y * W + x) * 4];
                o[0] = 0.5f + 0.45f * std::sin((x - shift) * 0.23f + y * 0.05f);
                o[1] = 0.5f + 0.45f * std::cos(y * 0.19f - (x - shift) * 0.07f);
                o[2] = ((static_cast<int>(x - shift) / 5 + y / 5) & 1) ? 0.85f : 0.1f;
                o[3] = 1.0f;
            }
        return MakeRgba16f(dev, W, H, v);
    };
    Tex f0 = frame(0.0f), f1 = frame(6.0f);
    auto samp = MakeLinearSampler(dev);

    D3D11_TEXTURE2D_DESC pd{W, H, kMips, 1, DXGI_FORMAT_R8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT,
                            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS, 0, 0};
    ComPtr<ID3D11Texture2D> pyr;
    CHECK(SUCCEEDED(dev->CreateTexture2D(&pd, nullptr, pyr.GetAddressOf())), "create pyramid");
    ComPtr<ID3D11UnorderedAccessView> mip_uav[kMips];
    for (UINT m = 0; m < kMips; ++m) {
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R8_UNORM;
        ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        ud.Texture2D.MipSlice = m;
        dev->CreateUnorderedAccessView(pyr.Get(), &ud, mip_uav[m].GetAddressOf());
    }
    pd.Usage = D3D11_USAGE_STAGING;
    pd.BindFlags = 0;
    pd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    CHECK(SUCCEEDED(dev->CreateTexture2D(&pd, nullptr, staging.GetAddressOf())), "create pyramid staging");

    auto run = [&](const Tex& src, uint32_t hdr) {
        lsmod::LSFG3_CB cb{};
        cb.ResolutionInvScale = 1.0f;
        cb.HdrSupport = hdr;
        auto b0 = MakeCb(dev, &cb, sizeof(cb));
        ID3D11Buffer* cbs[] = {b0.Get()};
        ID3D11ShaderResourceView* srvs[] = {src.srv.Get()};
        ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
        ID3D11UnorderedAccessView* uavs[kMips];
        for (UINT m = 0; m < kMips; ++m) uavs[m] = mip_uav[m].Get();
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 1, srvs);
        ctx->CSSetSamplers(0, 2, samps);
        ctx->CSSetUnorderedAccessViews(0, kMips, uavs, nullptr);
        ctx->CSSetShader(cs255.Get(), nullptr, 0);
        ctx->Dispatch(W / 64, H / 64, 1);
        ID3D11UnorderedAccessView* null_uavs[kMips] = {};
        ctx->CSSetUnorderedAccessViews(0, kMips, null_uavs, nullptr);
        ClearCsState(ctx);
        ctx->CopyResource(staging.Get(), pyr.Get());
        std::vector<uint8_t> out;
        for (UINT m = 0; m < kMips; ++m) {
            D3D11_MAPPED_SUBRESOURCE map{};
            if (FAILED(ctx->Map(staging.Get(), m, D3D11_MAP_READ, 0, &map))) continue;
            const UINT mw = std::max(1u, W >> m), mh = std::max(1u, H >> m);
            for (UINT y = 0; y < mh; ++y) {
                const auto* row = static_cast<const uint8_t*>(map.pData) + static_cast<size_t>(y) * map.RowPitch;
                out.insert(out.end(), row, row + mw);
            }
            ctx->Unmap(staging.Get(), m);
        }
        hooks.ReassertHooks();
        return out;
    };

    for (uint32_t hdr : {0u, 1u}) {
        hooks.ForceVariantsForTesting(false, false);
        const auto vanilla = run(f0, hdr);
        hooks.ForceVariantsForTesting(false, true);
        const uint64_t before = fg->LumaPyramidDispatchCount();
        const auto mine = run(f0, hdr);
        CHECK(fg->LumaPyramidDispatchCount() == before + 1, "LSFG4 must intercept Shader 255");
        int max_diff = 0;
        for (size_t i = 0; i < vanilla.size() && i < mine.size(); ++i)
            max_diff = std::max(max_diff, std::abs(int(vanilla[i]) - int(mine[i])));
        std::printf("       CS_LSFG4_LumaPyramid vs real Shader 255 (HdrSupport=%u): max |diff| = %d/255 over %zu texels\n",
                    hdr, max_diff, vanilla.size());
        CHECK(!vanilla.empty() && vanilla.size() == mine.size(), "pyramid readback");
        CHECK(max_diff <= 1, "CS_LSFG4_LumaPyramid must reproduce Shader 255 (<= 1 LSB)");
    }

    // Both frames now have a cached half-res luma level: the fast synthesis must take the half path.
    run(f1, 0);
    fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f, 0.0f);
    Tex out = MakeOutF32(dev, W, H);
    lsmod::LSFG3_CB cb{};
    cb.ResolutionInvScale = 1.0f;
    cb.Timestamp = 0.5f;
    auto b0 = MakeCb(dev, &cb, sizeof(cb));
    ID3D11Buffer* cbs[] = {b0.Get()};
    ID3D11ShaderResourceView* srvs[] = {f0.srv.Get(), f1.srv.Get(), f0.srv.Get(), f1.srv.Get(), f0.srv.Get()};
    ID3D11SamplerState* samps[] = {samp.Get(), samp.Get()};
    ID3D11UnorderedAccessView* uavs[] = {out.uav.Get()};
    ctx->CSSetConstantBuffers(0, 1, cbs);
    ctx->CSSetShaderResources(0, 5, srvs);
    ctx->CSSetSamplers(0, 2, samps);
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx->CSSetShader(cs256.Get(), nullptr, 0);
    const uint64_t half_before = fg->FastHalfDispatchCount();
    ctx->Dispatch(W / 16, H / 16, 1);
    ClearCsState(ctx);
    CHECK(fg->FastHalfDispatchCount() == half_before + 1, "synthesis must use the cached half-res luma (FastHalf)");
    CHECK(AllFinite(ReadbackF32(dev, ctx, out.tex.Get())), "FastHalf output must be finite");
    hooks.ForceVariantsForTesting(false, false);
    fg->SetParamsForTesting(1.0f, 0.30f, 0.0f, 0.0f);
    std::puts("[PASS] TestLsfg4LumaPyramidAgainstShader255");
}

// Steam rewriter: the generated min16float LS1 Balanced passes must reproduce the real shaders
// (weights are read from the DXBC immediates) for every preset.
void TestLs1RewriterAgainstRealShaders(WarpEnv& env, HMODULE ori) {
    auto& hooks = lsmod::ModHooks::Instance();
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    hooks.ForceVariantsForTesting(false, false); // create the real shaders unmodified

    constexpr uint32_t W = 40, H = 36;
    std::vector<uint32_t> px(W * H);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            const uint8_t r = static_cast<uint8_t>(128 + 110 * std::sin(x * 0.61f + y * 0.23f));
            const uint8_t g = static_cast<uint8_t>(128 + 100 * std::cos(y * 0.37f - x * 0.11f));
            const uint8_t b = ((x / 3 + y / 4) & 1) ? 220 : 25;
            px[y * W + x] = (255u << 24) | (static_cast<uint32_t>(b) << 16) | (static_cast<uint32_t>(g) << 8) | r;
        }
    Tex input = MakeTex(dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, px.data(), W * 4, false);
    lsmod::LS1_CB cbv{W, H, W, H, 0, 0, 0, 0, W * 2, H * 2, 0, 0};
    auto cb = MakeCb(dev, &cbv, sizeof(cbv));

    auto readback_bytes = [&](ID3D11Texture2D* tex, uint32_t bpp) {
        D3D11_TEXTURE2D_DESC td{};
        tex->GetDesc(&td);
        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> st;
        std::vector<int> out;
        if (FAILED(dev->CreateTexture2D(&td, nullptr, st.GetAddressOf()))) return out;
        ctx->CopyResource(st.Get(), tex);
        D3D11_MAPPED_SUBRESOURCE m{};
        if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) {
            for (uint32_t y = 0; y < td.Height; ++y) {
                const auto* row = static_cast<const uint8_t*>(m.pData) + static_cast<size_t>(y) * m.RowPitch;
                for (uint32_t i = 0; i < td.Width * bpp; ++i)
                    out.push_back(bpp == 1 ? static_cast<int>(static_cast<int8_t>(row[i])) : static_cast<int>(row[i]));
            }
            ctx->Unmap(st.Get(), 0);
        }
        hooks.ReassertHooks();
        return out;
    };
    auto run = [&](ID3D11ComputeShader* cs, ID3D11ShaderResourceView* srv, ID3D11UnorderedAccessView* uav) {
        ID3D11Buffer* cbs[] = {cb.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 1, &srv);
        ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
        ctx->CSSetShader(cs, nullptr, 0);
        ctx->Dispatch((W + 15) / 16, (H + 15) / 16, 1);
        ClearCsState(ctx);
    };
    auto compile = [&](const std::string& hlsl, const std::string& entry) {
        ComPtr<ID3DBlob> code, errors;
        ComPtr<ID3D11ComputeShader> cs;
        if (FAILED(D3DCompile(hlsl.data(), hlsl.size(), "rewriter.hlsl", nullptr, nullptr, entry.c_str(), "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.GetAddressOf(), errors.GetAddressOf()))) {
            std::printf("       rewriter compile error: %s\n", errors ? static_cast<const char*>(errors->GetBufferPointer()) : "?");
            return cs;
        }
        dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, cs.GetAddressOf());
        return cs;
    };

    int worst = 0;
    for (uint16_t preset = 0; preset < 5; ++preset) {
        const uint16_t ids[3] = {static_cast<uint16_t>(147 + preset * 3), static_cast<uint16_t>(148 + preset * 3),
                                 static_cast<uint16_t>(149 + preset * 3)};
        const lsmod::ShaderRole roles[3] = {lsmod::ShaderRole::LS1_Balanced_P1, lsmod::ShaderRole::LS1_Balanced_P2,
                                            lsmod::ShaderRole::LS1_Balanced_P3};
        Tex featA = MakeTex(dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
        Tex featB = MakeTex(dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
        Tex outs[2][3];
        for (auto& o : outs) {
            o[0] = MakeTex(dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
            o[1] = MakeTex(dev, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
            o[2] = MakeTex(dev, W * 2, H * 2, DXGI_FORMAT_R8_SNORM, nullptr, 0, true);
        }
        // Real chain gives each pass its real input; both versions of a pass read the same input.
        ComPtr<ID3D11ComputeShader> real[3], mine[3];
        for (int k = 0; k < 3; ++k) {
            std::vector<uint8_t> bytes;
            CHECK(LoadRcDataResource(ori, ids[k], bytes), "load LS1 Balanced pass");
            dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, real[k].GetAddressOf());
            std::string hlsl, entry;
            const bool ok = lsmod::TryGenerateLs1BalancedHlsl(roles[k], bytes, true, hlsl, entry);
            CHECK(ok, "TryGenerateLs1BalancedHlsl must accept the real LS1 Balanced pass");
            std::string hlsl_nv, entry_nv;
            CHECK(lsmod::TryGenerateLs1BalancedHlsl(roles[k], bytes, false, hlsl_nv, entry_nv) == (k == 0),
                  "off Intel only P1 is rewritten");
            if (ok) mine[k] = compile(hlsl, entry);
            CHECK(mine[k] != nullptr, "rewritten LS1 pass must compile");
        }
        if (!mine[0] || !mine[1] || !mine[2]) continue;
        run(real[0].Get(), input.srv.Get(), featA.uav.Get());
        run(real[1].Get(), featA.srv.Get(), featB.uav.Get());
        ID3D11ShaderResourceView* in_srv[3] = {input.srv.Get(), featA.srv.Get(), featB.srv.Get()};
        for (int k = 0; k < 3; ++k) {
            run(real[k].Get(), in_srv[k], outs[0][k].uav.Get());
            run(mine[k].Get(), in_srv[k], outs[1][k].uav.Get());
            const uint32_t bpp = k == 2 ? 1 : 4;
            const auto a = readback_bytes(outs[0][k].tex.Get(), bpp);
            const auto b = readback_bytes(outs[1][k].tex.Get(), bpp);
            int d = 0;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
            CHECK(!a.empty() && a.size() == b.size(), "rewriter readback");
            worst = std::max(worst, d);
            if (d > 1) std::printf("       preset %u pass %d: max |diff| = %d LSB\n", preset, k + 1, d);
        }
    }
    {
        // Through the hook: LS2 active -> P1 is created from the rewrite but still tracked as P1.
        std::vector<uint8_t> bytes;
        CHECK(LoadRcDataResource(ori, 147, bytes), "load 147");
        hooks.ForceVariantsForTesting(true, false);
        const uint64_t before = hooks.ShaderRewriteCount();
        ComPtr<ID3D11ComputeShader> cs;
        CHECK(SUCCEEDED(dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs.GetAddressOf())), "create 147 hooked");
        CHECK(hooks.ShaderRewriteCount() == before + 1, "LS2 active: CreateComputeShader must rewrite LS1 P1");
        const lsmod::KnownShaderEntry* e = hooks.LookupShaderEntry(cs.Get());
        CHECK(e && e->role == lsmod::ShaderRole::LS1_Balanced_P1, "rewritten shader keeps its LS1 classification");
        hooks.ForceVariantsForTesting(false, false);
        ComPtr<ID3D11ComputeShader> cs2;
        dev->CreateComputeShader(bytes.data(), bytes.size(), nullptr, cs2.GetAddressOf());
        CHECK(hooks.ShaderRewriteCount() == before + 1, "LS2 inactive: no rewrite");
    }
    std::printf("       rewritten LS1 Balanced P1/P2/P3 vs real shaders (5 presets): max |diff| = %d LSB\n", worst);
    CHECK(worst <= 1, "rewritten LS1 passes must match the real shaders within 1 LSB");
    std::puts("[PASS] TestLs1RewriterAgainstRealShaders");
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

// Regression (P0): Lossless.dll creates the scaling device and then a second (capture) device.
// The first device's hooks must keep working after a GPU sync, each context must call its own
// original Dispatch, and a device LS releases must be dropped from the tracked list.
void TestMultiDeviceHooks(WarpEnv& first) {
    auto& hooks = lsmod::ModHooks::Instance();
    WarpEnv second;
    CHECK(CreateWarp(second), "second WARP device");
    if (!second.dev) return;
    CHECK(hooks.AttachToDevice(second.dev.Get(), second.ctx.Get()), "AttachToDevice(second) failed");
    CHECK(hooks.TrackedContextCount() == 2, "both devices must be tracked");

    void* const hook = reinterpret_cast<void*>(&lsmod::ModHooks::Hooked_Dispatch);
    auto slot = [](ID3D11DeviceContext* c) { return (*reinterpret_cast<void***>(c))[41]; };
    const char* src = "RWTexture2D<float4> o : register(u0); [numthreads(8,8,1)] void main(uint3 t : SV_DispatchThreadID){ o[t.xy] = 0.5; }";
    ComPtr<ID3DBlob> blob;
    D3DCompile(src, std::strlen(src), nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0, blob.GetAddressOf(), nullptr);
    CHECK(blob != nullptr, "multi-device test shader");
    if (!blob) return;

    auto fill = [&](WarpEnv& env) {
        ComPtr<ID3D11ComputeShader> cs;
        env.dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, cs.GetAddressOf());
        Tex t = MakeOutF32(env.dev.Get(), 16, 16);
        ClearCsState(env.ctx.Get());
        ID3D11UnorderedAccessView* u[] = {t.uav.Get()};
        env.ctx->CSSetUnorderedAccessViews(0, 1, u, nullptr);
        env.ctx->CSSetShader(cs.Get(), nullptr, 0);
        env.ctx->Dispatch(2, 2, 1);
        ClearCsState(env.ctx.Get());
        return ReadbackF32(env.dev.Get(), env.ctx.Get(), t.tex.Get()); // blocking Map: real GPU sync
    };

    const uint64_t h1 = lsmod::ModHooks::HookedDispatchCount(first.ctx.Get());
    for (int round = 0; round < 3; ++round) {
        const std::vector<float> a = fill(first);
        const std::vector<float> b = fill(second);
        CHECK(!a.empty() && std::fabs(a[0] - 0.5f) < 1e-6f, "first device dispatch produced wrong output");
        CHECK(!b.empty() && std::fabs(b[0] - 0.5f) < 1e-6f, "second device dispatch produced wrong output");
        CHECK(slot(first.ctx.Get()) == hook, "first device lost its Dispatch hook after the second device attached");
        CHECK(slot(second.ctx.Get()) == hook, "second device Dispatch hook missing");
    }
    CHECK(lsmod::ModHooks::HookedDispatchCount(first.ctx.Get()) >= h1 + 3,
          "dispatches on the first device are no longer intercepted");

    // LS releases the second device: re-attaching the first one must prune it.
    second.ctx.Reset();
    second.dev.Reset();
    CHECK(hooks.AttachToDevice(first.dev.Get(), first.ctx.Get()), "re-attach first device failed");
    CHECK(hooks.TrackedContextCount() == 1, "released device must be pruned from the tracked list");
    std::puts("[PASS] TestMultiDeviceHooks");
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

void TestTelemetry(WarpEnv& env) {
    wchar_t tmp[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp);
    const std::wstring dir = std::wstring(tmp) + L"lsmod_tel_" + std::to_wstring(GetCurrentProcessId());
    CreateDirectoryW(dir.c_str(), nullptr);
    auto& tel = lsmod::Telemetry::Instance();
    tel.Configure(true, dir);
    tel.SetAdapterDescription(L"WARP test adapter");
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    const int64_t frame = f.QuadPart / 60; // 60 Hz cadence
    int64_t t = 1000;
    for (int i = 0; i < 200; ++i) {           // ~3.3 s of frames, one 50 ms hitch
        tel.OnDispatch(env.ctx.Get());
        env.ctx->Flush();
        tel.BeforePresent(env.ctx.Get());
        const int64_t step = (i == 100) ? frame * 3 : frame;
        tel.AfterPresent(t, t + f.QuadPart / 1000); // 1 ms inside Present
        t += step;
    }
    tel.Configure(false, L"");
    std::vector<uint8_t> bytes;
    HANDLE h = CreateFileW((dir + L"\\telemetry.csv").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    std::string text;
    if (h != INVALID_HANDLE_VALUE) {
        char buf[8192];
        DWORD r = 0;
        while (ReadFile(h, buf, sizeof(buf), &r, nullptr) && r) text.append(buf, r);
        CloseHandle(h);
    }
    DeleteFileW((dir + L"\\telemetry.csv").c_str());
    RemoveDirectoryW(dir.c_str());
    CHECK(text.find("adapter: WARP test adapter") != std::string::npos, "telemetry header with adapter");
    CHECK(text.find("interval_p95_ms") != std::string::npos, "telemetry column header");
    const size_t lines = static_cast<size_t>(std::count(text.begin(), text.end(), '\n'));
    CHECK(lines >= 3, "telemetry must flush summary lines every ~2 s");
    CHECK(text.find(",1,") != std::string::npos, "the injected hitch must be counted");
    CHECK(text.find(",dgpu_vram_used_mb,dgpu_vram_total_mb,ls_vram_mb,hitch_gpu,hitch_queue,hitch_ext,sys_cpu_pct,sys_disk_pct\r\n") != std::string::npos,
          "telemetry must end with the VRAM, hitch-cause and system columns");
    // Hitch cause: 16.7 ms normal interval, a 50 ms hitch.
    CHECK(lsmod::ClassifyHitch(50.0f, 16.7f, 20.0f, 1.0f) == 1, "LS GPU time over the frame interval is an internal GPU hitch");
    CHECK(lsmod::ClassifyHitch(50.0f, 16.7f, 8.0f, 40.0f) == 2, "a Present blocked for most of the hitch is a queue hitch");
    CHECK(lsmod::ClassifyHitch(50.0f, 16.7f, 8.0f, 1.0f) == 3, "a late frame with idle GPU and free queue is external");
    {
        // Every data row must have exactly as many fields as the column header.
        const size_t hdr = text.find("time,");
        const auto commas = [](const std::string& s) { return std::count(s.begin(), s.end(), ','); };
        const auto header_commas = commas(text.substr(hdr, text.find('\n', hdr) - hdr));
        size_t pos = text.find('\n', hdr) + 1, rows = 0;
        while (pos < text.size()) {
            const size_t end = text.find('\n', pos);
            const std::string row = text.substr(pos, end - pos);
            if (!row.empty() && row[0] != '#') {
                CHECK(commas(row) == header_commas, "telemetry row field count must match the header");
                ++rows;
            }
            pos = end == std::string::npos ? text.size() : end + 1;
        }
        CHECK(rows >= 1, "telemetry must contain data rows");
    }
    CHECK(lsmod::PdhInstanceMatchesLuid(L"luid_0x00000000_0x0000D1B5_phys_0", LUID{0xD1B5, 0}),
          "PDH instance must match its adapter LUID");
    CHECK(lsmod::PdhInstanceMatchesLuid(L"LUID_0X00000000_0X0000d1b5_phys_0", LUID{0xD1B5, 0}),
          "PDH LUID match must ignore hex case");
    CHECK(!lsmod::PdhInstanceMatchesLuid(L"luid_0x00000000_0x0000D1B5_phys_0", LUID{0xD1B6, 0}),
          "PDH instance must not match another adapter");
    CHECK(!lsmod::PdhInstanceMatchesLuid(L"luid_0x0", LUID{0, 0}), "short PDH instance names must not match");
    std::printf("       telemetry sample: %s", text.substr(text.find('\n', text.find("time,")) + 1).c_str());
    std::puts("[PASS] TestTelemetry");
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
    TestTelemetry(env);
    TestSrvCache(env);
    HMODULE ori = LoadOriginalSteamLosslessDll(LOAD_LIBRARY_AS_DATAFILE);
    if (ori) {
        TestLs2AgainstRealLs1(env, ori);
        TestLs2QualityVsGroundTruth(env, ori);
        TestLsfg4AgainstRealShader256(env, ori);
        TestLsfg4LumaPyramidAgainstShader255(env, ori);
        TestLs1RewriterAgainstRealShaders(env, ori);
        FreeLibrary(ori);
    } else {
        std::puts("[SKIP] real-shader fidelity tests (Steam original Lossless.dll not found)");
    }
    TestCbRingSafety(env);
    TestMultiDeviceHooks(env);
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

void TestCursorLockPreservation() {
    const RECT vs{0, 0, 1920, 1080};
    const RECT ls_rect{0, 0, 1920, 1080};
    const RECT window{200, 100, 1480, 820};
    CHECK(lsmod::IsGamePointCursorLock(RECT{640, 400, 641, 401}, ls_rect, vs), "1x1 right-drag lock must be preserved");
    CHECK(lsmod::IsGamePointCursorLock(RECT{630, 390, 642, 402}, window, vs), "small lock inside window rect preserved");
    CHECK(!lsmod::IsGamePointCursorLock(vs, ls_rect, vs), "no clip -> LS applies its rect");
    CHECK(!lsmod::IsGamePointCursorLock(RECT{200, 100, 1480, 820}, ls_rect, vs), "large game clip -> LS rect wins (normal Clip Cursor)");
    CHECK(!lsmod::IsGamePointCursorLock(RECT{10, 10, 11, 11}, window, vs), "point outside LS rect -> not a lock of this game");

    HMODULE dll = LoadOriginalSteamLosslessDll(DONT_RESOLVE_DLL_REFERENCES);
    if (dll) {
        void* orig = nullptr;
        const bool hooked = lsmod::PatchIatEntry(dll, "USER32.dll", "ClipCursor",
                                                 reinterpret_cast<void*>(&ClipCursor), &orig);
        CHECK(hooked, "Lossless.dll must import USER32!ClipCursor through its IAT");
        FreeLibrary(dll);
    }
    std::puts("[PASS] TestCursorLockPreservation");
}

} // namespace

int main() {
    // Keep the suite's logs, telemetry and shader cache out of the user's real data directory.
    {
        wchar_t tmp[MAX_PATH]{};
        GetTempPathW(MAX_PATH, tmp);
        const std::wstring dir = std::wstring(tmp) + L"lsmod_test_data";
        CreateDirectoryW(dir.c_str(), nullptr);
        SetEnvironmentVariableW(L"LS2LSFG4_DATA_DIR", dir.c_str());
    }
    TestAbiLayouts();
    TestSha256AndIniConfig();
    TestRealLosslessDllClassification();
    TestCaptureOptimizerAndPacing();
    TestVariantGating();
    TestCursorLockPreservation();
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
