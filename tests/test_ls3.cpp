// LS3 WARP test suite (spec Gate 2), kept apart from test_mod_core.cpp.
// Drives LS3Pipeline::TryInterceptDispatch exactly like ModHooks::Hooked_Dispatch would: when it
// returns false the test issues the original Dispatch itself.
#include "lossless_types.h"
#include "ls3_pipeline.h"
#include "mod_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg));   \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

// ---------------------------------------------------------------------------------------------
// Helpers (same shape as test_mod_core.cpp, which LS3 must not touch)
// ---------------------------------------------------------------------------------------------
HMODULE LoadOriginalSteamLosslessDll() {
    static constexpr const wchar_t* kCandidates[] = {
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless_orig.dll",
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless_ori.dll",
        L"C:\\Program Files (x86)\\Steam\\steamapps\\common\\Lossless Scaling\\Lossless.dll",
    };
    for (const wchar_t* path : kCandidates) {
        HMODULE h = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_AS_DATAFILE);
        if (!h) continue;
        if (FindResourceW(h, MAKEINTRESOURCEW(146), RT_RCDATA) != nullptr) return h;
        FreeLibrary(h);
    }
    return nullptr;
}

ComPtr<ID3D11ComputeShader> RealCs(ID3D11Device* dev, HMODULE ori, uint16_t id) {
    ComPtr<ID3D11ComputeShader> cs;
    HRSRC rsrc = FindResourceW(ori, MAKEINTRESOURCEW(id), RT_RCDATA);
    HGLOBAL hg = rsrc ? LoadResource(ori, rsrc) : nullptr;
    const void* ptr = hg ? LockResource(hg) : nullptr;
    if (ptr) dev->CreateComputeShader(ptr, SizeofResource(ori, rsrc), nullptr, cs.GetAddressOf());
    CHECK(cs != nullptr, "real LS1 DXBC");
    return cs;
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
    if (mant & 0x1000u) ++h;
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

Tex MakeRgba8(ID3D11Device* dev, uint32_t w, uint32_t h, const std::vector<uint32_t>& px) {
    return MakeTex(dev, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, px.data(), w * 4u, false);
}

Tex MakeOutF32(ID3D11Device* dev, uint32_t w, uint32_t h) {
    return MakeTex(dev, w, h, DXGI_FORMAT_R32G32B32A32_FLOAT, nullptr, 0, true);
}

// Raw texel bytes (row-packed) of any texture.
std::vector<uint8_t> ReadbackRaw(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex, uint32_t bpp) {
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    td.MiscFlags = 0;
    ComPtr<ID3D11Texture2D> st;
    std::vector<uint8_t> out(static_cast<size_t>(td.Width) * td.Height * bpp, 0);
    if (FAILED(dev->CreateTexture2D(&td, nullptr, st.GetAddressOf()))) return out;
    ctx->CopyResource(st.Get(), tex);
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx->Map(st.Get(), 0, D3D11_MAP_READ, 0, &m))) {
        for (uint32_t y = 0; y < td.Height; ++y)
            std::memcpy(&out[static_cast<size_t>(y) * td.Width * bpp],
                        static_cast<const uint8_t*>(m.pData) + static_cast<size_t>(y) * m.RowPitch, td.Width * bpp);
        ctx->Unmap(st.Get(), 0);
    }
    return out;
}

std::vector<float> ReadbackF32(ID3D11Device* dev, ID3D11DeviceContext* ctx, ID3D11Texture2D* tex) {
    const std::vector<uint8_t> raw = ReadbackRaw(dev, ctx, tex, 16);
    std::vector<float> out(raw.size() / 4);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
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
    ID3D11ShaderResourceView* srvs[14] = {};
    ID3D11UnorderedAccessView* uavs[6] = {};
    ctx->CSSetShaderResources(0, 14, srvs);
    ctx->CSSetUnorderedAccessViews(0, 6, uavs, nullptr);
}

lsmod::TrackedShader Tracked(uint16_t id) {
    lsmod::TrackedShader t;
    for (const auto& e : lsmod::kKnownShaders)
        if (e.resource_id == id) t.entry = &e;
    return t;
}

// LS1 Balanced pipeline (P1 -> P2 -> P3 -> 146) wired like LS1::Process, with LS3 standing in
// for the Dispatch hook (ls3 == nullptr: vanilla LS1).
struct Rig {
    Tex input, featA, featB, resid, out;
    ComPtr<ID3D11Buffer> cb;
    ComPtr<ID3D11SamplerState> samp;
    ComPtr<ID3D11ComputeShader> cs[4]; // P1, P2, P3, 146
    uint16_t ids[4] = {147, 148, 149, 146};
    uint32_t in_w = 32, in_h = 32, out_w = 64, out_h = 64;

    void Setup(ID3D11Device* dev, HMODULE ori, uint16_t p1_id, const std::vector<uint32_t>& px) {
        ids[0] = p1_id;
        ids[1] = static_cast<uint16_t>(p1_id + 1);
        ids[2] = static_cast<uint16_t>(p1_id + 2);
        for (int i = 0; i < 4; ++i) cs[i] = RealCs(dev, ori, ids[i]);
        samp = MakeLinearSampler(dev);
        input = MakeRgba8(dev, in_w, in_h, px);
        featA = MakeTex(dev, in_w, in_h, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
        featB = MakeTex(dev, in_w, in_h, DXGI_FORMAT_R8G8B8A8_UNORM, nullptr, 0, true);
        resid = MakeTex(dev, in_w * 2, in_h * 2, DXGI_FORMAT_R8_SNORM, nullptr, 0, true);
    }
    void Dispatch(ID3D11DeviceContext* ctx, lsmod::LS3Pipeline* ls3, int pass, uint32_t w, uint32_t h) {
        ctx->CSSetShader(cs[pass].Get(), nullptr, 0);
        const UINT gx = (w + 15) / 16, gy = (h + 15) / 16;
        if (!ls3 || !ls3->TryInterceptDispatch(ctx, Tracked(ids[pass]), gx, gy, 1)) ctx->Dispatch(gx, gy, 1);
    }
    void RunPass(ID3D11DeviceContext* ctx, lsmod::LS3Pipeline* ls3, int pass, ID3D11ShaderResourceView* t0,
                 ID3D11UnorderedAccessView* u0) {
        ClearCsState(ctx);
        ID3D11Buffer* cbs[] = {cb.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ctx->CSSetShaderResources(0, 1, &t0);
        ctx->CSSetUnorderedAccessViews(0, 1, &u0, nullptr);
        Dispatch(ctx, ls3, pass, in_w, in_h);
    }
    void Run146(ID3D11DeviceContext* ctx, lsmod::LS3Pipeline* ls3, ID3D11ShaderResourceView* residual) {
        ClearCsState(ctx);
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
        Dispatch(ctx, ls3, 3, out_w, out_h);
        ClearCsState(ctx);
    }
    void RunAll(ID3D11DeviceContext* ctx, lsmod::LS3Pipeline* ls3) {
        RunPass(ctx, ls3, 0, input.srv.Get(), featA.uav.Get());
        RunPass(ctx, ls3, 1, featA.srv.Get(), featB.uav.Get());
        RunPass(ctx, ls3, 2, featB.srv.Get(), resid.uav.Get());
        Run146(ctx, ls3, resid.srv.Get());
    }
};

std::vector<uint32_t> TestPattern(uint32_t w, uint32_t h) {
    std::vector<uint32_t> px(w * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t r = static_cast<uint8_t>(128 + 100 * std::sin(x * 0.45f + y * 0.1f));
            const uint8_t g = static_cast<uint8_t>((y * 255u) / (h - 1));
            const uint8_t b = (x + y > (w + h) / 2 - 2) ? 210 : 30; // diagonal hard edge
            px[y * w + x] = (255u << 24) | (static_cast<uint32_t>(b) << 16) | (static_cast<uint32_t>(g) << 8) | r;
        }
    return px;
}

// ---------------------------------------------------------------------------------------------
// Gate 2 tests
// ---------------------------------------------------------------------------------------------
struct Env {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    HMODULE ori = nullptr;
};

std::unique_ptr<lsmod::LS3Pipeline> MakeLs3(Env& env, lsmod::Ls3Config cfg = {}) {
    auto p = std::make_unique<lsmod::LS3Pipeline>(cfg);
    CHECK(p->InitializeDevice(env.dev.Get(), LSMOD_DEFAULT_SHADER_DIR), "LS3 shaders must compile (fxc, warnings as errors)");
    return p;
}

// Tests 1 and 9: neutral == real 146 with a zero residual; readiness latch and late fallback.
void TestLs3NeutralAndFallback(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    Rig rig;
    rig.Setup(dev, env.ori, 147, TestPattern(32, 32));
    std::vector<int8_t> zero(64 * 64, 0);
    Tex resid0 = MakeTex(dev, 64, 64, DXGI_FORMAT_R8_SNORM, zero.data(), 64, false);
    rig.out = MakeOutF32(dev, 72, 70);

    lsmod::Ls3Config neutral_cfg;
    neutral_cfg.neutral_bilinear = true;
    auto neutral = MakeLs3(env, neutral_cfg);
    auto full = MakeLs3(env);
    lsmod::LS3Pipeline not_ready; // never initialized: no shader directory

    for (int crop = 0; crop < 2; ++crop) {
        lsmod::LS1_CB cb = crop ? lsmod::LS1_CB{32, 32, 24, 20, 4, 6, 0, 0, 64, 64, 5, 3}
                                : lsmod::LS1_CB{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
        rig.cb = MakeCb(dev, &cb, sizeof(cb));

        rig.Run146(ctx, nullptr, resid0.srv.Get());
        const auto real146 = ReadbackF32(dev, ctx, rig.out.tex.Get());

        rig.RunAll(ctx, neutral.get());
        const auto ls3n = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const float d = MaxAbsDiff(real146, ls3n);
        std::printf("       LS3 neutral vs real 146 (zero residual)%s: max |diff| = %.6f\n", crop ? " [crop+offset]" : "", d);
        CHECK(d < 1e-4f, "CS_LS3_NeutralBilinear must reproduce Shader 146 within 1e-4");
        CHECK(neutral->LastFrameSkippedLs1() && neutral->LastFrameUsedNeutral(), "neutral mode must skip LS1 P1..P3");

        // (a) not ready at P1: the whole frame is vanilla LS1, bit-exact.
        rig.RunAll(ctx, nullptr);
        const auto vanilla = ReadbackF32(dev, ctx, rig.out.tex.Get());
        rig.RunAll(ctx, &not_ready);
        const auto unready = ReadbackF32(dev, ctx, rig.out.tex.Get());
        CHECK(MaxAbsDiff(vanilla, unready) == 0.0f, "LS3 not ready at P1 must leave LS1 untouched");
        CHECK(!not_ready.LastFrameSkippedLs1(), "LS3 not ready must not skip LS1");

        // (b) latched at P1, late failure at 146: neutral, never the original 146.
        full->ForceLateFailureForTesting(true);
        rig.RunAll(ctx, full.get());
        const auto late = ReadbackF32(dev, ctx, rig.out.tex.Get());
        full->ForceLateFailureForTesting(false);
        CHECK(full->LastFrameSkippedLs1() && full->LastFrameUsedNeutral(), "late failure must use the neutral pass");
        CHECK(MaxAbsDiff(late, ls3n) == 0.0f, "late failure output must equal CS_LS3_NeutralBilinear");

        // Full spatial path: finite, alpha 1, nothing outside the output rectangle written.
        rig.RunAll(ctx, full.get());
        const auto spatial = ReadbackF32(dev, ctx, rig.out.tex.Get());
        CHECK(!full->LastFrameUsedNeutral(), "full LS3 path expected");
        bool ok = AllFinite(spatial);
        for (uint32_t y = 0; y < 70; ++y)
            for (uint32_t x = 0; x < 72; ++x) {
                const float* p = &spatial[(y * 72 + x) * 4];
                const bool in = x >= cb.OutOffsetX && x < cb.OutOffsetX + 64 && y >= cb.OutOffsetY && y < cb.OutOffsetY + 64;
                ok = ok && (in ? (p[0] != -7.0f && p[3] == 1.0f) : p[0] == -7.0f);
            }
        CHECK(ok, "LS3 must write exactly the output rectangle, finite, alpha 1 (no dead border, no OOB)");
        std::printf("       LS3 spatial vs neutral%s: max |diff| = %.4f\n", crop ? " [crop+offset]" : "", MaxAbsDiff(spatial, ls3n));
    }
    std::puts("[PASS] TestLs3NeutralAndFallback");
}

// Test 10: every KernelField0 texel decodes to an SPD matrix, m_xy = 0 is code 512.
void TestLs3KernelFieldSpd(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t W = 48, H = 48;
    std::vector<uint32_t> px(W * H);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            uint32_t v = 0;
            if (x < 16) v = ((x + y) / 2) % 2 ? 255 : 0;            // 2-px diagonal stripes, both slopes
            else if (x < 32) v = ((x + 64 - y) / 2) % 2 ? 255 : 0;
            else v = (y < 8) ? 128 : ((x / 3 + y / 3) % 2 ? 230 : 20); // flat band + checker
            px[y * W + x] = (255u << 24) | (v << 16) | (v << 8) | v;
        }
    Rig rig;
    rig.in_w = W; rig.in_h = H; rig.out_w = 72; rig.out_h = 72;
    rig.Setup(dev, env.ori, 147, px);
    rig.out = MakeOutF32(dev, 72, 72);
    lsmod::LS1_CB cb{W, H, W, H, 0, 0, 0, 0, 72, 72, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));
    auto ls3 = MakeLs3(env);
    rig.RunAll(ctx, ls3.get());
    CHECK(ls3->KernelField0ForTesting() != nullptr, "kernel field allocated");
    if (!ls3->KernelField0ForTesting()) return;
    const auto raw = ReadbackRaw(dev, ctx, ls3->KernelField0ForTesting(), 4);
    auto decode = [&](uint32_t x, uint32_t y, float& a, float& b, float& c) {
        uint32_t v;
        std::memcpy(&v, &raw[(y * W + x) * 4], 4);
        a = 0.25f + (v & 1023u) * (4.0f / 1023.0f);
        b = 0.25f + ((v >> 10) & 1023u) * (4.0f / 1023.0f);
        c = (static_cast<float>((v >> 20) & 1023u) - 512.0f) * (3.0f / 512.0f);
        return (v >> 20) & 1023u;
    };
    float min_det = 1e9f, min_mix = 1e9f, max_abs_xy = 0.0f;
    bool flat_zero = true;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            float a, b, c;
            const uint32_t kxy = decode(x, y, a, b, c);
            min_det = std::min(min_det, a * b - c * c);
            max_abs_xy = std::max(max_abs_xy, std::fabs(c));
            if (x >= 34 && y >= 1 && y < 6) flat_zero = flat_zero && kxy == 512u;
            if (x + 1 < W) { // midpoint between neighbours = what Pass C's bilinear sample sees
                float a2, b2, c2;
                decode(x + 1, y, a2, b2, c2);
                const float ma = 0.5f * (a + a2), mb = 0.5f * (b + b2), mc = 0.5f * (c + c2);
                min_mix = std::min(min_mix, ma * mb - mc * mc);
            }
        }
    std::printf("       KernelField0: min det = %.5f, min bilinear det = %.5f, max |m_xy| = %.3f\n", min_det, min_mix, max_abs_xy);
    CHECK(min_det > 0.0f, "every KernelField0 texel must be positive-definite");
    CHECK(min_mix > 0.0f, "bilinear samples of KernelField0 must be positive-definite");
    CHECK(max_abs_xy > 0.1f, "diagonal stripes must produce an anisotropic (rotated) kernel");
    CHECK(flat_zero, "flat input must encode m_xy = 0 exactly (code 512)");
    std::puts("[PASS] TestLs3KernelFieldSpd");
}

// Test 5: black is NaN-free, a smooth ramp stays continuous across texel and tile boundaries.
void TestLs3BlackAndSeams(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t W = 40, H = 40, OW = 60, OH = 60;
    auto ls3 = MakeLs3(env);
    auto neutral_cfg = lsmod::Ls3Config{};
    neutral_cfg.neutral_bilinear = true;
    auto neutral = MakeLs3(env, neutral_cfg);
    lsmod::LS1_CB cb{W, H, W, H, 0, 0, 0, 0, OW, OH, 0, 0};

    for (int scene = 0; scene < 2; ++scene) {
        std::vector<uint32_t> px(W * H, 0xFF000000u);
        if (scene == 1)
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    const uint32_t v = (x * 3 + y * 2) * 255u / ((W - 1) * 3 + (H - 1) * 2);
                    px[y * W + x] = (255u << 24) | (v << 16) | (((v * 3) / 4) << 8) | v;
                }
        Rig rig;
        rig.in_w = W; rig.in_h = H; rig.out_w = OW; rig.out_h = OH;
        rig.Setup(dev, env.ori, 147, px);
        rig.out = MakeOutF32(dev, OW, OH);
        rig.cb = MakeCb(dev, &cb, sizeof(cb));
        rig.RunAll(ctx, ls3.get());
        const auto out = ReadbackF32(dev, ctx, rig.out.tex.Get());
        CHECK(AllFinite(out), "LS3 output must be finite");
        if (scene == 0) {
            float worst = 0.0f;
            for (size_t i = 0; i < out.size(); i += 4) worst = std::max({worst, out[i], out[i + 1], out[i + 2]});
            CHECK(worst == 0.0f, "black input must stay exactly black");
            continue;
        }
        rig.RunAll(ctx, neutral.get());
        const auto base = ReadbackF32(dev, ctx, rig.out.tex.Get());
        auto max_jump = [&](const std::vector<float>& img) {
            float m = 0.0f;
            for (uint32_t y = 0; y < OH; ++y)
                for (uint32_t x = 0; x + 1 < OW; ++x)
                    m = std::max(m, std::fabs(img[(y * OW + x + 1) * 4] - img[(y * OW + x) * 4]));
            for (uint32_t y = 0; y + 1 < OH; ++y)
                for (uint32_t x = 0; x < OW; ++x)
                    m = std::max(m, std::fabs(img[((y + 1) * OW + x) * 4] - img[(y * OW + x) * 4]));
            return m;
        };
        const float j3 = max_jump(out), jb = max_jump(base);
        std::printf("       ramp max neighbour step: LS3 %.4f, bilinear %.4f\n", j3, jb);
        CHECK(j3 < jb * 1.5f + 1.0f / 255.0f, "LS3 must not create seams on a smooth ramp");
    }
    std::puts("[PASS] TestLs3BlackAndSeams");
}

// Test 7: scRGB (incl. 30/20/1 and negatives) and PQ inputs, odd sizes, crop and offset.
void TestLs3HdrOddSizes(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t W = 677, H = 375, OW = 1016, OH = 563, TW = 1040, TH = 580;
    lsmod::LS1_CB cb{W, H, 600, 340, 40, 20, 1, 0, OW, OH, 8, 6};
    auto ls3 = MakeLs3(env);
    for (int fmt = 0; fmt < 2; ++fmt) {
        Tex in;
        if (fmt == 0) {
            std::vector<uint16_t> half(W * H * 4);
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    float c[4] = {0.2f + 0.5f * std::sin(x * 0.3f), 0.4f, -0.03f, 1.0f};
                    if ((x / 7 + y / 5) % 9 == 0) { c[0] = 30.0f; c[1] = 20.0f; c[2] = 1.0f; } // HDR fireflies
                    for (int k = 0; k < 4; ++k) half[(y * W + x) * 4 + k] = FloatToHalf(c[k]);
                }
            in = MakeTex(dev, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, half.data(), W * 8, false);
        } else {
            std::vector<uint32_t> pq(W * H);
            for (uint32_t i = 0; i < W * H; ++i) pq[i] = (3u << 30) | ((i * 7u % 1024u) << 20) | (512u << 10) | (i % 1024u);
            in = MakeTex(dev, W, H, DXGI_FORMAT_R10G10B10A2_UNORM, pq.data(), W * 4, false);
        }
        Tex out = MakeOutF32(dev, TW, TH);
        const float sentinel[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        ctx->ClearUnorderedAccessViewFloat(out.uav.Get(), sentinel);
        ComPtr<ID3D11Buffer> b0 = MakeCb(dev, &cb, sizeof(cb));
        ComPtr<ID3D11SamplerState> s0 = MakeLinearSampler(dev);
        // P1 latch with the input on t0, then 146 with LS's bindings.
        ClearCsState(ctx);
        ID3D11ShaderResourceView* t0[] = {in.srv.Get()};
        ctx->CSSetShaderResources(0, 1, t0);
        CHECK(ls3->TryInterceptDispatch(ctx, Tracked(141), (W + 15) / 16, (H + 15) / 16, 1), "Perf P1 must be skipped");
        ID3D11ShaderResourceView* srvs[] = {nullptr, in.srv.Get()};
        ctx->CSSetShaderResources(0, 2, srvs);
        ID3D11UnorderedAccessView* u0[] = {out.uav.Get()};
        ctx->CSSetUnorderedAccessViews(0, 1, u0, nullptr);
        ID3D11Buffer* cbs[] = {b0.Get()};
        ctx->CSSetConstantBuffers(0, 1, cbs);
        ID3D11SamplerState* ss[] = {s0.Get()};
        ctx->CSSetSamplers(0, 1, ss);
        CHECK(ls3->TryInterceptDispatch(ctx, Tracked(146), (OW + 15) / 16, (OH + 15) / 16, 1), "146 replaced");
        CHECK(!ls3->LastFrameUsedNeutral(), "HDR input must run the full LS3 path");
        ClearCsState(ctx);
        const auto img = ReadbackF32(dev, ctx, out.tex.Get());
        bool finite = true, rect = true;
        float peak = 0.0f;
        for (uint32_t y = 0; y < TH; ++y)
            for (uint32_t x = 0; x < TW; ++x) {
                const float* p = &img[(y * TW + x) * 4];
                const bool inside = x >= 8 && x < 8 + OW && y >= 6 && y < 6 + OH;
                for (int k = 0; k < 4; ++k) finite = finite && std::isfinite(p[k]);
                rect = rect && (inside ? p[0] != -7.0f : p[0] == -7.0f);
                if (inside) peak = std::max({peak, p[0], p[1], p[2]});
            }
        std::printf("       LS3 %s %ux%u -> %ux%u: peak %.2f\n", fmt == 0 ? "scRGB" : "PQ   ", W, H, OW, OH, peak);
        CHECK(finite, "HDR output must be finite");
        CHECK(rect, "HDR output must cover the output rectangle exactly (no OOB, no dead border)");
        CHECK(fmt == 1 || peak <= 30.5f, "scRGB reconstruction must not exceed the local peak (no fireflies)");
        CHECK(fmt == 0 || peak <= 1.0f + 1e-5f, "PQ output must stay in [0,1]");
    }
    std::puts("[PASS] TestLs3HdrOddSizes");
}

// Test 8: every CS slot the 146 replacement touches is restored verbatim (null slots included).
void TestLs3StateRestore(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    auto ls3 = MakeLs3(env);
    std::vector<uint32_t> px = TestPattern(32, 32);
    Tex in = MakeRgba8(dev, 32, 32, px);
    Tex out = MakeOutF32(dev, 64, 64);
    Tex extra_u[5];
    for (auto& t : extra_u) t = MakeOutF32(dev, 8, 8);
    Tex srv_dummy[12];
    for (auto& t : srv_dummy) t = MakeRgba8(dev, 32, 32, px);
    lsmod::LS1_CB cb{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
    ComPtr<ID3D11Buffer> b0 = MakeCb(dev, &cb, sizeof(cb));
    ComPtr<ID3D11Buffer> b1 = MakeCb(dev, &cb, sizeof(cb));
    ComPtr<ID3D11Buffer> b2 = MakeCb(dev, &cb, sizeof(cb));
    ComPtr<ID3D11SamplerState> s0 = MakeLinearSampler(dev), s1 = MakeLinearSampler(dev);
    ComPtr<ID3D11ComputeShader> orig_cs = RealCs(dev, env.ori, 146);
    constexpr int kT = 14, kU = 6;

    // Real frame, then a generated frame (B + C only), each with live and with null extra slots.
    for (int run = 0; run < 4; ++run) {
        const bool null_extra = (run & 1) != 0;
        ClearCsState(ctx);
        ID3D11ShaderResourceView* p1[] = {in.srv.Get()};
        ctx->CSSetShaderResources(0, 1, p1);
        if (run >= 2) ls3->NoteSynthesisDispatch(true);
        ls3->TryInterceptDispatch(ctx, Tracked(147), 2, 2, 1);

        ID3D11ShaderResourceView* t[kT] = {nullptr, in.srv.Get()};
        for (int i = 2; i < kT; ++i) t[i] = null_extra ? nullptr : srv_dummy[i - 2].srv.Get();
        ID3D11UnorderedAccessView* u[kU] = {out.uav.Get()};
        for (int i = 1; i < kU; ++i) u[i] = null_extra ? nullptr : extra_u[i - 1].uav.Get();
        ID3D11Buffer* b[3] = {b0.Get(), null_extra ? nullptr : b1.Get(), null_extra ? nullptr : b2.Get()};
        ID3D11SamplerState* s[2] = {null_extra ? nullptr : s0.Get(), null_extra ? nullptr : s1.Get()}; // LS may leave s0 null
        ctx->CSSetShaderResources(0, kT, t);
        ctx->CSSetUnorderedAccessViews(0, kU, u, nullptr);
        ctx->CSSetConstantBuffers(0, 3, b);
        ctx->CSSetSamplers(0, 2, s);
        ctx->CSSetShader(orig_cs.Get(), nullptr, 0);
        CHECK(ls3->TryInterceptDispatch(ctx, Tracked(146), 4, 4, 1), "146 replaced");
        CHECK(ls3->LastFrameWasSynthetic() == (run >= 2), "frame classification");

        ComPtr<ID3D11ComputeShader> cs_now;
        ctx->CSGetShader(cs_now.GetAddressOf(), nullptr, nullptr);
        ID3D11ShaderResourceView* t_now[kT] = {};
        ctx->CSGetShaderResources(0, kT, t_now);
        ID3D11UnorderedAccessView* u_now[kU] = {};
        ctx->CSGetUnorderedAccessViews(0, kU, u_now);
        ID3D11Buffer* b_now[3] = {};
        ctx->CSGetConstantBuffers(0, 3, b_now);
        ID3D11SamplerState* s_now[2] = {};
        ctx->CSGetSamplers(0, 2, s_now);
        bool same = cs_now.Get() == orig_cs.Get();
        for (int i = 0; i < kT; ++i) same = same && t_now[i] == t[i];
        for (int i = 0; i < kU; ++i) same = same && u_now[i] == u[i];
        for (int i = 0; i < 3; ++i) same = same && b_now[i] == b[i];
        for (int i = 0; i < 2; ++i) same = same && s_now[i] == s[i];
        for (auto* q : t_now) if (q) q->Release();
        for (auto* q : u_now) if (q) q->Release();
        for (auto* q : b_now) if (q) q->Release();
        for (auto* q : s_now) if (q) q->Release();
        CHECK(same, null_extra ? "LS3 must restore null CS slots (t0..t13, u0..u5, b0..b2, s0..s1)"
                               : "LS3 must restore every CS slot it touched (t0..t13, u0..u5, b0..b2, s0..s1)");
    }
    ClearCsState(ctx);
    std::puts("[PASS] TestLs3StateRestore");
}

// ---------------------------------------------------------------------------------------------
// Quality vs supersampled ground truth (same analytic scene and metrics as TestLs2QualityVsGroundTruth)
// ---------------------------------------------------------------------------------------------
void SceneColor(float u, float v, float* rgb) {
    rgb[0] = 0.20f + 0.15f * v; rgb[1] = 0.30f + 0.20f * v; rgb[2] = 0.45f + 0.15f * v;
    const float dx = u - 0.33f, dy = (v - 0.52f) * 0.5625f;
    if (dx * dx + dy * dy < 0.20f * 0.20f) { rgb[0] = 0.90f; rgb[1] = 0.75f; rgb[2] = 0.20f; }
    const float ang = 0.44f, cs = std::cos(ang), sn = std::sin(ang);
    const float bx = (u - 0.70f) * cs + (v - 0.55f) * 0.5625f * sn, by = -(u - 0.70f) * sn + (v - 0.55f) * 0.5625f * cs;
    if (std::fabs(bx) < 0.20f && std::fabs(by) < 0.030f) { rgb[0] = 0.10f; rgb[1] = 0.08f; rgb[2] = 0.12f; }
    const float lx = 0.90f, ly = -0.20f * 0.5625f, len = std::sqrt(lx * lx + ly * ly);
    const float dist = std::fabs(((u - 0.05f) * ly - (v - 0.90f) * 0.5625f * lx) / len);
    if (dist < 0.0045f && u > 0.05f && u < 0.95f) { rgb[0] = rgb[1] = rgb[2] = 0.95f; }
    if (u > 0.04f && u < 0.30f && v > 0.62f && v < 0.95f) {
        rgb[0] = 0.10f; rgb[1] = 0.65f; rgb[2] = 0.15f;
        const float rx = u - 0.17f, ry = (v - 0.78f) * 0.5625f;
        if (rx * rx + ry * ry < 0.07f * 0.07f) { rgb[0] = 0.85f; rgb[1] = 0.12f; rgb[2] = 0.10f; }
        if (std::fabs(u - 0.26f) < 0.012f) { rgb[0] = 0.10f; rgb[1] = 0.20f; rgb[2] = 0.90f; }
    }
    if (u > 0.56f && u < 0.96f && v > 0.76f && v < 0.98f) {
        const float tx = std::sin(u * 38.0f * 6.2832f) * std::sin(v * 21.0f * 6.2832f + 1.3f * std::sin(u * 9.0f));
        const float ty = std::sin((u + v) * 27.0f * 6.2832f);
        rgb[0] = 0.48f + 0.20f * tx + 0.06f * ty; rgb[1] = 0.40f + 0.16f * tx + 0.05f * ty; rgb[2] = 0.28f + 0.10f * tx;
    }
    if (v > 0.08f && v < 0.20f && u > 0.06f && u < 0.30f) {
        const float cell = std::fmod((u - 0.06f) * 40.0f, 1.0f);
        if (cell < 0.30f) { rgb[0] = rgb[1] = rgb[2] = 1.0f; }
    }
}

float LumaClamped(const float* p) {
    return 0.299f * std::clamp(p[0], 0.0f, 1.0f) + 0.587f * std::clamp(p[1], 0.0f, 1.0f) + 0.114f * std::clamp(p[2], 0.0f, 1.0f);
}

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

struct Quality { float psnr, edge_psnr, jag_px, width_px, de_edges, tex_corr, tex_energy; };

// Staircase (std-dev of the 50% crossing) and 10-90% width along the rotated bar's long edge.
void MeasureBarEdge(const std::vector<float>& img, uint32_t W, uint32_t H, float* jag, float* width) {
    auto L = [&](float x, float y) {
        x = std::clamp(x - 0.5f, 0.0f, W - 1.001f);
        y = std::clamp(y - 0.5f, 0.0f, H - 1.001f);
        const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
        const float fx = x - x0, fy = y - y0;
        auto l = [&](int xx, int yy) { return LumaClamped(&img[(static_cast<size_t>(yy) * W + xx) * 4]); };
        return (l(x0, y0) * (1 - fx) + l(x0 + 1, y0) * fx) * (1 - fy) + (l(x0, y0 + 1) * (1 - fx) + l(x0 + 1, y0 + 1) * fx) * fy;
    };
    const float ang = 0.44f, cs = std::cos(ang), sn = std::sin(ang);
    const float cx = 0.70f * W, cy = 0.55f * H, half_w = 0.030f * W, nx = -sn, ny = cs;
    std::vector<float> pos;
    double width_acc = 0.0;
    for (float t = -25.0f; t <= 25.0f; t += 0.5f) {
        const float ex = cx + t * cs + half_w * nx, ey = cy + t * sn + half_w * ny;
        float prof[33];
        for (int k = 0; k < 33; ++k) prof[k] = L(ex + (-4.0f + 0.25f * k) * nx, ey + (-4.0f + 0.25f * k) * ny);
        const float inside = prof[0], span = prof[32] - prof[0];
        if (std::fabs(span) < 0.05f) continue;
        auto cross = [&](float frac) {
            const float target = inside + frac * span;
            for (int k = 0; k < 32; ++k) {
                const float a = prof[k] - target, b = prof[k + 1] - target;
                if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0))
                    return -4.0f + 0.25f * (k + ((std::fabs(b - a) > 1e-6f) ? a / (a - b) : 0.5f));
            }
            return 0.0f;
        };
        pos.push_back(cross(0.5f));
        width_acc += std::fabs(cross(0.9f) - cross(0.1f));
    }
    double mean = 0.0, var = 0.0;
    for (float p : pos) mean += p;
    mean /= std::max<size_t>(pos.size(), 1);
    for (float p : pos) var += (p - mean) * (p - mean);
    *jag = static_cast<float>(std::sqrt(var / std::max<size_t>(pos.size(), 1)));
    *width = static_cast<float>(width_acc / std::max<size_t>(pos.size(), 1));
}

Quality Score(const std::vector<float>& img, const std::vector<float>& gt, const std::vector<uint8_t>& edges, uint32_t W, uint32_t H) {
    Quality q{};
    double se = 0, se_e = 0, de = 0;
    size_t n = 0, n_e = 0, n_px = 0;
    for (size_t p = 0; p < edges.size(); ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = std::clamp(img[p * 4 + c], 0.0f, 1.0f) - gt[p * 4 + c];
            se += d * d; ++n;
            if (edges[p]) { se_e += d * d; ++n_e; }
        }
        if (edges[p]) { de += DeltaE(&img[p * 4], &gt[p * 4]); ++n_px; }
    }
    auto psnr = [](double mse) { return static_cast<float>(10.0 * std::log10(1.0 / std::max(mse, 1e-12))); };
    q.psnr = psnr(se / std::max<size_t>(n, 1));
    q.edge_psnr = psnr(se_e / std::max<size_t>(n_e, 1));
    q.de_edges = static_cast<float>(de / std::max<size_t>(n_px, 1));
    MeasureBarEdge(img, W, H, &q.jag_px, &q.width_px);
    auto hp = [&](const std::vector<float>& v, uint32_t x, uint32_t y) {
        float m = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) m += LumaClamped(&v[((y + dy) * W + x + dx) * 4]);
        return LumaClamped(&v[(y * W + x) * 4]) - m / 9.0f;
    };
    double sab = 0, saa = 0, sbb = 0;
    for (uint32_t y = static_cast<uint32_t>(0.80f * H); y < static_cast<uint32_t>(0.95f * H); ++y)
        for (uint32_t x = static_cast<uint32_t>(0.60f * W); x < static_cast<uint32_t>(0.92f * W); ++x) {
            const double a = hp(img, x, y), b = hp(gt, x, y);
            sab += a * b; saa += a * a; sbb += b * b;
        }
    q.tex_corr = static_cast<float>(sab / std::sqrt(std::max(saa * sbb, 1e-12)));
    q.tex_energy = static_cast<float>(std::sqrt(saa / std::max(sbb, 1e-12)));
    return q;
}

void TestLs3QualityVsGroundTruth(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t IW = 192, IH = 108, OW = 288, OH = 162;
    std::vector<uint32_t> px(IW * IH);
    for (uint32_t y = 0; y < IH; ++y)
        for (uint32_t x = 0; x < IW; ++x) {
            float c[3];
            SceneColor((x + 0.5f) / IW, (y + 0.5f) / IH, c);
            auto q = [](float f) { return static_cast<uint32_t>(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f)); };
            px[y * IW + x] = (255u << 24) | (q(c[2]) << 16) | (q(c[1]) << 8) | q(c[0]);
        }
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
    auto lum = [&](uint32_t x, uint32_t y) { return LumaClamped(&gt[(y * OW + x) * 4]); };
    for (uint32_t y = 1; y + 1 < OH; ++y)
        for (uint32_t x = 1; x + 1 < OW; ++x)
            if (std::fabs(lum(x + 1, y) - lum(x - 1, y)) + std::fabs(lum(x, y + 1) - lum(x, y - 1)) > 0.08f) edges[y * OW + x] = 1;

    Rig rig;
    rig.in_w = IW; rig.in_h = IH; rig.out_w = OW; rig.out_h = OH;
    rig.Setup(dev, env.ori, 153, px); // LS1 Balanced preset 2
    rig.out = MakeOutF32(dev, OW, OH);
    lsmod::LS1_CB cb{IW, IH, IW, IH, 0, 0, 0, 0, OW, OH, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));

    auto run = [&](lsmod::LS3Pipeline* p) {
        rig.RunAll(ctx, p);
        return Score(ReadbackF32(dev, ctx, rig.out.tex.Get()), gt, edges, OW, OH);
    };
    lsmod::Ls3Config cfg;
    cfg.neutral_bilinear = true;
    auto neutral = MakeLs3(env, cfg);
    cfg = {};
    cfg.tier = 1;
    auto eco = MakeLs3(env, cfg);
    cfg.tier = 2;
    auto ultra = MakeLs3(env, cfg);
    const Quality bil = run(neutral.get());
    const Quality ls1 = run(nullptr);
    const Quality q_eco = run(eco.get());
    const Quality q_ultra = run(ultra.get());
    float gt_jag, gt_width;
    MeasureBarEdge(gt, OW, OH, &gt_jag, &gt_width);

    std::printf("       %-34s  PSNR  edge-PSNR staircase  width  dE(edges) tex-corr energy\n", "quality vs 8x8 ground truth");
    std::printf("       %-34s    -       -     %5.3f px %5.2f\n", "ground truth", gt_jag, gt_width);
    auto row = [](const char* name, const Quality& q) {
        std::printf("       %-34s %6.2f %6.2f dB  %5.3f px %5.2f  %6.2f    %5.3f  %5.2f\n", name, q.psnr, q.edge_psnr,
                    q.jag_px, q.width_px, q.de_edges, q.tex_corr, q.tex_energy);
    };
    row("bilinear (LS1 146 base)", bil);
    row("LS1 Balanced (real shaders)", ls1);
    row("LS3 Eco (spatial, analytic)", q_eco);
    row("LS3 Ultra (spatial, analytic)", q_ultra);

    for (const Quality* q : {&q_eco, &q_ultra}) {
        CHECK(q->jag_px < bil.jag_px * 0.85f, "LS3 must cut bilinear's staircase by > 15%");
        CHECK(q->jag_px < ls1.jag_px, "LS3 must beat LS1's staircase");
        // Open gap: the analytic slice is ~0.5 dB below bilinear on edge PSNR (sharp edges keep the
        // point-sampled stair positions). The learned centroid shift (KernelField1.xy, still 0) is
        // what moves them; until then this guards the measured level against regression.
        CHECK(q->edge_psnr > ls1.edge_psnr + 0.5f, "LS3 must beat LS1 on edges by > 0.5 dB");
        CHECK(q->psnr > ls1.psnr, "LS3 must beat LS1 overall");
        CHECK(q->width_px < bil.width_px, "LS3 must be sharper than bilinear");
        CHECK(q->tex_corr > 0.90f, "LS3 must keep texture correlation (LS2 V3 regression was 0.79)");
        CHECK(q->tex_energy > 0.80f && q->tex_energy < 1.30f, "LS3 must neither flatten nor over-sharpen texture");
        CHECK(q->de_edges < ls1.de_edges, "LS3 edge colour error must beat LS1");
    }
    std::puts("[PASS] TestLs3QualityVsGroundTruth");
}


// ---------------------------------------------------------------------------------------------
// Block 1 wiring: [LS3] INI, capability bits, variant precedence and dispatch routing.
// These need neither WARP nor Lossless_ori.dll, so they always run (never [SKIP]).
// ---------------------------------------------------------------------------------------------
std::wstring WriteTempIni(const wchar_t* name, const char* text) {
    wchar_t tmp[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tmp);
    const std::wstring path = std::wstring(tmp) + name;
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (f) {
        std::fputs(text, f);
        std::fclose(f);
    }
    return path;
}

bool Near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

void TestLs3IniAndCapabilities() {
    using namespace lsmod;
    CHECK(kVariantBitLs2 == 1 && kVariantBitLsfg4 == 2 && kVariantBitLsfg5 == 4, "existing variant bits unchanged");
    CHECK(kVariantBitLs3 == 16 && kVariantBitLs3ForceEco == 32, "LS3 variant bits");
    CHECK(kCapLs2 == 1u && kCapLsfg4 == 2u && kCapLsfg5 == 4u && kCapLs3 == 8u, "capability bits");
    CHECK((kCapLs2 | kCapLsfg4 | kCapLsfg5 | kCapLs3) == 15u, "full capability mask");

    // Defaults (spec 7.2) when [LS3] is absent.
    const ModConfig def = LoadModConfigFromIni(WriteTempIni(L"lsmod_ls3_none.ini", "[LS2]\r\nMode=option\r\n"));
    CHECK(def.ls3_mode == PipelineMode::Option && def.ls3_tier == 0u && !def.ls3_expose_tier_entries, "LS3 defaults");
    CHECK(Near(def.ls3_detail_strength, 1.0f) && Near(def.ls3_temporal_strength, 0.85f) &&
              Near(def.ls3_anti_pump_strength, 0.45f) && Near(def.ls3_chroma_clarity, 0.06f) && def.ls3_weights_file.empty(),
          "LS3 float defaults");
    CHECK(def.Ls3Possible(), "LS3 possible by default");

    const ModConfig cfg = LoadModConfigFromIni(WriteTempIni(
        L"lsmod_ls3_in.ini",
        "[LS3]\r\nMode=option\r\nTier=eco\r\nExposeTierEntries=1\r\nDetailStrength=1.5\r\nTemporalStrength=0.85\r\n"
        "AntiPumpStrength=0.45\r\nChromaClarity=0.06\r\nWeightsFile=custom.ls3w\r\n"));
    CHECK(cfg.ls3_mode == PipelineMode::Option && cfg.ls3_tier == 1u && cfg.ls3_expose_tier_entries, "LS3 parsed mode/tier");
    CHECK(Near(cfg.ls3_detail_strength, 1.5f) && Near(cfg.ls3_temporal_strength, 0.85f) &&
              Near(cfg.ls3_anti_pump_strength, 0.45f) && Near(cfg.ls3_chroma_clarity, 0.06f),
          "LS3 parsed floats");
    CHECK(cfg.ls3_weights_file == L"custom.ls3w", "LS3 WeightsFile");

    const ModConfig clamp = LoadModConfigFromIni(WriteTempIni(
        L"lsmod_ls3_clamp.ini",
        "[LS3]\r\nMode=off\r\nTier=ultra\r\nDetailStrength=5\r\nTemporalStrength=-1\r\nAntiPumpStrength=3\r\n"
        "ChromaClarity=0.9\r\n"));
    CHECK(clamp.ls3_mode == PipelineMode::Off && !clamp.Ls3Possible(), "LS3 Mode=off");
    CHECK(clamp.ls3_tier == 2u, "Tier=ultra");
    CHECK(Near(clamp.ls3_detail_strength, 2.0f) && Near(clamp.ls3_temporal_strength, 0.0f) &&
              Near(clamp.ls3_anti_pump_strength, 1.0f) && Near(clamp.ls3_chroma_clarity, 0.25f),
          "LS3 clamping");
    const ModConfig bogus = LoadModConfigFromIni(WriteTempIni(L"lsmod_ls3_bogus.ini", "[LS3]\r\nTier=fast\r\n"));
    CHECK(bogus.ls3_tier == 0u, "unknown Tier falls back to auto");
    std::puts("[PASS] TestLs3IniAndCapabilities");
}

int g_resolver_bits = -1;
int __cdecl TestResolver() { return g_resolver_bits; }

void TestLs3VariantBitOrthogonality() {
    using namespace lsmod;
    ModHooks& hooks = ModHooks::Instance();
    hooks.SetVariantResolver(&TestResolver);
    struct Case { int bits; bool ls3, ls2, lsfg4, lsfg5; };
    const Case cases[] = {
        {16, true, false, false, false},
        {16 | 4, true, false, true, true},
        {16 | 1, true, false, false, false},
        {16 | 1 | 2, true, false, true, false},
        {1 | 2, false, true, true, false},
        {1, false, true, false, false},
        {0, false, false, false, false},
        {-1, false, false, false, false},
    };
    for (const Case& c : cases) {
        g_resolver_bits = c.bits;
        hooks.OnApplySettings(kScalingTypeLS1, kFrameGenLSFG3);
        char msg[96];
        std::snprintf(msg, sizeof(msg), "bits=%d", c.bits);
        CHECK(hooks.Ls3Active() == c.ls3, msg);
        CHECK(hooks.Ls2Active() == c.ls2, msg);
        CHECK(hooks.Lsfg4Active() == c.lsfg4, msg);
        CHECK(hooks.Lsfg5Active() == c.lsfg5, msg);
        CHECK(!(hooks.Ls3Active() && hooks.Ls2Active()), "LS3 and LS2 never both active");
        const int out = hooks.ActiveVariantBits();
        CHECK((out & (kVariantBitLs3 | kVariantBitLs2)) != (kVariantBitLs3 | kVariantBitLs2), "one upscaler bit reported");
    }
    // LS3 rides on the LS1 engine path: another scaling type (FSR, NIS...) never runs it.
    g_resolver_bits = 16 | 2;
    hooks.OnApplySettings(kScalingTypeLS1 + 1, kFrameGenLSFG3);
    CHECK(!hooks.Ls3Active() && hooks.Lsfg4Active(), "LS3 needs ScalingType LS1; frame gen bits independent");
    // Frame gen off (not LSFG 3.1): LS3 still applies.
    g_resolver_bits = 16 | 2;
    hooks.OnApplySettings(kScalingTypeLS1, 0);
    CHECK(hooks.Ls3Active() && !hooks.Lsfg4Active(), "LS3 independent of frame gen type");
    hooks.SetVariantResolver(nullptr);
    hooks.ForceVariantsForTesting(false, false);
    std::puts("[PASS] TestLs3VariantBitOrthogonality");
}

void TestLs3RoutingSkipsLs2() {
    using namespace lsmod;
    ModHooks& hooks = ModHooks::Instance();
    hooks.ForceVariantsForTesting(false, false, false, true);
    CHECK(hooks.Ls3Active() && !hooks.Ls2Active(), "forced LS3");
    CHECK(hooks.ActiveVariantBits() == kVariantBitLs3, "ActiveVariantBits reports bit 16, not bit 1");
    for (ShaderRole r : {ShaderRole::LS1_Balanced_P1, ShaderRole::LS1_Balanced_P2, ShaderRole::LS1_Balanced_P3,
                         ShaderRole::LS1_Perf_P1, ShaderRole::LS1_Shared_Reconstruct}) {
        CHECK(hooks.RoutesToLs3(r), "LS1 dispatches go to LS3 only");
        CHECK(!hooks.RewritesLs1Shaders(), "no LS1 CNN rewrite under LS3");
    }
    CHECK(!hooks.RoutesToLs3(ShaderRole::LSFG3_Shared_WarpSynth), "frame gen dispatches never go to LS3");

    hooks.ForceVariantsForTesting(true, false, false, true);
    CHECK(hooks.Ls3Active() && !hooks.Ls2Active(), "LS3 wins when both are forced");
    CHECK(hooks.ActiveVariantBits() == kVariantBitLs3, "still only bit 16");

    hooks.ForceVariantsForTesting(true, true, true);
    CHECK(!hooks.Ls3Active() && hooks.Ls2Active(), "3-arg overload keeps LS3 off");
    CHECK(!hooks.RoutesToLs3(ShaderRole::LS1_Balanced_P1) && hooks.RewritesLs1Shaders(), "LS2 path unchanged");
    CHECK(hooks.ActiveVariantBits() == (kVariantBitLs2 | kVariantBitLsfg5), "LS2 + LSFG 5 bits");
    hooks.ForceVariantsForTesting(false, false);

    ModConfig off;
    off.ls3_mode = PipelineMode::Off;
    CHECK(!off.Ls3Possible(), "Ls3Possible false when Mode=off");
    std::puts("[PASS] TestLs3RoutingSkipsLs2");
}

} // namespace

// A device that Lossless.dll creates but never dispatches LS1 on must not rebuild LS3 (in-game hitches).
void TestLs3LazyDeviceBinding(Env& env) {
    ID3D11DeviceContext* ctx = env.ctx.Get();
    Rig rig;
    rig.Setup(env.dev.Get(), env.ori, 147, TestPattern(32, 32));
    rig.cb = [&] { lsmod::LS1_CB cb{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0}; return MakeCb(env.dev.Get(), &cb, sizeof(cb)); }();
    rig.out = MakeOutF32(env.dev.Get(), 64, 64);

    lsmod::LS3Pipeline lazy;
    lazy.SetShaderDirectory(LSMOD_DEFAULT_SHADER_DIR);
    CHECK(!lazy.IsReady(), "SetShaderDirectory must not compile anything");
    rig.RunAll(ctx, &lazy);
    CHECK(lazy.IsReady() && lazy.LastFrameSkippedLs1(), "first P1 on the dispatching device builds LS3");
    ID3D11Texture2D* kf0 = lazy.KernelField0ForTesting();

    lazy.SetShaderDirectory(LSMOD_DEFAULT_SHADER_DIR); // what AttachToDevice now does for each new device
    rig.RunAll(ctx, &lazy);
    CHECK(lazy.LastFrameSkippedLs1() && !lazy.LastFrameUsedNeutral(), "LS3 keeps running after another device appears");
    CHECK(lazy.KernelField0ForTesting() == kf0, "a new device must not rebuild LS3's textures");
    std::puts("[PASS] TestLs3LazyDeviceBinding");
}

// ---------------------------------------------------------------------------------------------
// Block 2 / Block 3 gates: dual-rate history, adaptive guard, temporal seams, weight packs
// ---------------------------------------------------------------------------------------------

// Generated frames read history but never write it; a sub-frame never creates it.
void TestLs3DualRateSyntheticIsolation(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    Rig rig;
    rig.Setup(dev, env.ori, 147, TestPattern(32, 32));
    rig.out = MakeOutF32(dev, 64, 64);
    lsmod::LS1_CB cb{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));

    auto fresh = MakeLs3(env);
    fresh->NoteSynthesisDispatch(true);
    rig.RunAll(ctx, fresh.get());
    CHECK(fresh->LastFrameWasSynthetic(), "a 256 hint before P1 marks the frame as generated");
    CHECK(fresh->HistoryForTesting() == nullptr, "a generated frame must never create history");
    CHECK((fresh->LastModeFlags() & lsmod::kLs3FlagResetHistory) != 0, "no history yet: reset flag");
    CHECK(AllFinite(ReadbackF32(dev, ctx, rig.out.tex.Get())), "generated frame without history is finite");

    auto ls3 = MakeLs3(env);
    rig.RunAll(ctx, ls3.get());
    CHECK(!ls3->LastFrameWasSynthetic() && (ls3->LastModeFlags() & lsmod::kLs3FlagReal), "real frame");
    CHECK(ls3->HistoryForTesting() != nullptr, "a real frame creates history");
    rig.RunAll(ctx, ls3.get());
    CHECK((ls3->LastModeFlags() & lsmod::kLs3FlagResetHistory) == 0, "second real frame reuses history");
    CHECK((ls3->LastModeFlags() & lsmod::kLs3FlagHistory) != 0, "history bound");
    if (!ls3->HistoryForTesting()) return;
    const auto hist_before = ReadbackRaw(dev, ctx, ls3->HistoryForTesting(), 4);
    const auto real_out = ReadbackF32(dev, ctx, rig.out.tex.Get());

    for (int k = 0; k < 3; ++k) {
        ls3->NoteSynthesisDispatch(true);
        rig.RunAll(ctx, ls3.get());
        CHECK(ls3->LastFrameWasSynthetic() && !(ls3->LastModeFlags() & lsmod::kLs3FlagReal), "generated frame");
        const uint32_t phase = ls3->LastModeFlags() >> 8;
        CHECK(phase > 0 && phase < 255, "generated frame carries a phase in (0,1)");
        CHECK(ls3->HistoryForTesting() && ReadbackRaw(dev, ctx, ls3->HistoryForTesting(), 4) == hist_before,
              "a generated frame must not write history");
    }
    const auto synth_out = ReadbackF32(dev, ctx, rig.out.tex.Get());
    CHECK(AllFinite(synth_out), "generated frame output finite");
    std::printf("       generated vs real frame on a static scene: max |diff| = %.4f\n", MaxAbsDiff(synth_out, real_out));
    CHECK(MaxAbsDiff(synth_out, real_out) < 0.05f, "static scene: generated frame matches the real one");

    rig.RunAll(ctx, ls3.get());
    CHECK(!ls3->LastFrameWasSynthetic(), "real frame after the generated ones");
    CHECK((ls3->LastModeFlags() & lsmod::kLs3FlagResetHistory) == 0, "history survives generated frames");
    std::puts("[PASS] TestLs3DualRateSyntheticIsolation");
}

// LSFG Adaptive generating every frame: after 4 generated frames in a row LS3 drops to pure
// spatial, and the next real frame restarts history instead of resuming from a stale one.
void TestLs3AdaptiveSynthGuard(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    Rig rig;
    rig.Setup(dev, env.ori, 147, TestPattern(32, 32));
    rig.out = MakeOutF32(dev, 64, 64);
    lsmod::LS1_CB cb{32, 32, 32, 32, 0, 0, 0, 0, 64, 64, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));
    auto ls3 = MakeLs3(env);
    lsmod::Ls3Config spatial_cfg;
    spatial_cfg.temporal_strength = 0.0f;
    spatial_cfg.anti_pump_strength = 0.0f;
    auto spatial = MakeLs3(env, spatial_cfg);

    rig.RunAll(ctx, ls3.get());
    rig.RunAll(ctx, ls3.get());
    for (int k = 0; k < 3; ++k) { ls3->NoteSynthesisDispatch(true); rig.RunAll(ctx, ls3.get()); }
    rig.RunAll(ctx, ls3.get());
    CHECK((ls3->LastModeFlags() & lsmod::kLs3FlagResetHistory) == 0, "3 generated frames: history kept");

    for (int k = 0; k < 6; ++k) { ls3->NoteSynthesisDispatch(true); rig.RunAll(ctx, ls3.get()); }
    const auto guarded = ReadbackF32(dev, ctx, rig.out.tex.Get());
    rig.RunAll(ctx, spatial.get());
    const auto pure = ReadbackF32(dev, ctx, rig.out.tex.Get());
    std::printf("       adaptive guard vs pure spatial: max |diff| = %.5f\n", MaxAbsDiff(guarded, pure));
    CHECK(MaxAbsDiff(guarded, pure) < 2.0f / 255.0f, "guarded generated frames must be pure spatial");
    rig.RunAll(ctx, ls3.get());
    CHECK((ls3->LastModeFlags() & lsmod::kLs3FlagResetHistory) != 0, "leaving the guard restarts history");

    // Hints with no upscaled frame after them must not pile up past the cap.
    for (int k = 0; k < 50; ++k) ls3->NoteSynthesisDispatch(false);
    int synth_frames = 0;
    for (int k = 0; k < 12; ++k) { rig.RunAll(ctx, ls3.get()); synth_frames += ls3->LastFrameWasSynthetic() ? 1 : 0; }
    CHECK(synth_frames <= 8, "stale generated-frame hints are capped");
    std::puts("[PASS] TestLs3AdaptiveSynthGuard");
}

// Temporal path: flat colours stay flat (no 16x16 tile grid), black and white stay exact, a ramp
// stays seam-free after several frames of history.
void TestLs3GridSeamFreeAndFlatBlackSafe(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    constexpr uint32_t W = 40, H = 40, OW = 60, OH = 60;
    lsmod::LS1_CB cb{W, H, W, H, 0, 0, 0, 0, OW, OH, 0, 0};
    const uint32_t flats[3] = {0xFF000000u, 0xFFFFFFFFu, 0xFF2080C0u};
    for (int scene = 0; scene < 4; ++scene) {
        std::vector<uint32_t> px(W * H);
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                const uint32_t v = (x * 3 + y * 2) * 255u / ((W - 1) * 3 + (H - 1) * 2);
                px[y * W + x] = scene < 3 ? flats[scene] : (255u << 24) | (v << 16) | (((v * 3) / 4) << 8) | v;
            }
        Rig rig;
        rig.in_w = W; rig.in_h = H; rig.out_w = OW; rig.out_h = OH;
        rig.Setup(dev, env.ori, 147, px);
        rig.out = MakeOutF32(dev, OW, OH);
        rig.cb = MakeCb(dev, &cb, sizeof(cb));
        auto ls3 = MakeLs3(env);
        float worst_flat = 0.0f, worst_jump = 0.0f;
        bool finite = true;
        for (int f = 0; f < 6; ++f) {
            if (f == 2 || f == 4) ls3->NoteSynthesisDispatch(true);
            rig.RunAll(ctx, ls3.get());
            const auto img = ReadbackF32(dev, ctx, rig.out.tex.Get());
            finite = finite && AllFinite(img);
            if (scene < 3) {
                const float ref[3] = {(flats[scene] & 0xFF) / 255.0f, ((flats[scene] >> 8) & 0xFF) / 255.0f,
                                      ((flats[scene] >> 16) & 0xFF) / 255.0f};
                for (size_t i = 0; i < img.size(); i += 4)
                    for (int c = 0; c < 3; ++c) worst_flat = std::max(worst_flat, std::fabs(img[i + c] - ref[c]));
            } else {
                for (uint32_t y = 0; y < OH; ++y)
                    for (uint32_t x = 0; x + 1 < OW; ++x)
                        worst_jump = std::max(worst_jump, std::fabs(img[(y * OW + x + 1) * 4] - img[(y * OW + x) * 4]));
                for (uint32_t y = 0; y + 1 < OH; ++y)
                    for (uint32_t x = 0; x < OW; ++x)
                        worst_jump = std::max(worst_jump, std::fabs(img[((y + 1) * OW + x) * 4] - img[(y * OW + x) * 4]));
            }
        }
        CHECK(finite, "temporal output must be finite");
        if (scene == 0) {
            CHECK(worst_flat == 0.0f, "pure black must stay exactly black over real and generated frames");
        } else if (scene == 1) {
            std::printf("       pure white max error over 6 frames: %.6f\n", worst_flat);
            CHECK(worst_flat < 1e-4f, "pure white must stay white (no dither at the top end)");
        } else if (scene == 2) {
            std::printf("       flat colour max error over 6 frames: %.5f\n", worst_flat);
            CHECK(worst_flat <= 1.0f / 255.0f + 1e-5f, "a flat colour must stay flat (dither only, no tile grid)");
        } else {
            const float ramp_step = 3.0f / ((W - 1) * 3 + (H - 1) * 2) * (static_cast<float>(W) / OW);
            std::printf("       temporal ramp max neighbour step: %.4f (ramp step %.4f)\n", worst_jump, ramp_step);
            CHECK(worst_jump < ramp_step * 2.0f + 1.5f / 255.0f, "temporal path must not create seams on a ramp");
        }
    }
    std::puts("[PASS] TestLs3GridSeamFreeAndFlatBlackSafe");
}

// Weight packs: loader rejects bad files; an all-zero pack reproduces the analytic predictor
// (folded RepConv identity), a bias-only head moves the kernel and stays finite.
void TestLs3WeightPackLoader() {
    using namespace lsmod;
    CHECK(Ls3WeightCount(Ls3ShapeForTier(1)) == 1547u && Ls3WeightCount(Ls3ShapeForTier(2)) == 4911u, "net sizes");
    CHECK(Ls3WeightCount(Ls3ShapeForTier(2)) <= kLs3WeightsCbFloats, "Ultra fits in b2");
    CHECK(Ls3Crc32(reinterpret_cast<const uint8_t*>("123456789"), 9) == 0xCBF43926u, "CRC-32 check value");
    const float probes[] = {0.0f, 1.0f, -2.5f, 0.333f, 63.9f, 6.1e-5f};
    for (float f : probes) CHECK(std::fabs(Ls3HalfToFloat(Ls3FloatToHalf(f)) - f) <= std::fabs(f) * 1e-3f + 1e-7f, "fp16 round trip");

    std::vector<float> vals(1547);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = std::sin(static_cast<float>(i)) * 0.5f;
    const std::vector<uint8_t> good = BuildLs3Weights(1, vals);
    Ls3WeightPack pack;
    std::string err;
    CHECK(ParseLs3Weights(good.data(), good.size(), pack, &err), err.c_str());
    CHECK(pack.tier_id == 1 && pack.values.size() == 1547u && std::fabs(pack.values[7] - vals[7]) < 1e-3f, "parsed pack");

    auto rejects = [&](std::vector<uint8_t> bytes, const char* what) {
        Ls3WeightPack p;
        CHECK(!ParseLs3Weights(bytes.data(), bytes.size(), p, nullptr), what);
    };
    auto patch_payload = [&](uint16_t h) {
        std::vector<uint8_t> b = good;
        std::memcpy(&b[kLs3HeaderBytes + 10], &h, 2);
        const uint32_t crc = Ls3Crc32(&b[kLs3HeaderBytes], b.size() - kLs3HeaderBytes); // valid CRC, bad value
        std::memcpy(&b[20], &crc, 4);
        return b;
    };
    std::vector<uint8_t> b = good; b[0] = 'X'; rejects(b, "bad magic");
    b = good; b[4] = 2; rejects(b, "bad version");
    b = good; b[8] = 3; rejects(b, "bad tier");
    b = good; b[12] ^= 1; rejects(b, "channel counts do not match the tier");
    b = good; b[kLs3HeaderBytes + 3] ^= 0x10; rejects(b, "CRC mismatch");
    b = good; b.resize(b.size() - 2); rejects(b, "truncated payload");
    b = good; b.resize(10); rejects(b, "truncated header");
    rejects(patch_payload(0x7E00), "NaN");
    rejects(patch_payload(0x7C00), "Inf");
    rejects(patch_payload(Ls3FloatToHalf(65.0f)), "|value| > 64");
    rejects(BuildLs3Weights(2, vals), "Ultra tier with an Eco-sized payload");
    Ls3WeightPack builtin;
    CHECK(!Ls3BuiltinWeights(1, builtin) && !Ls3BuiltinWeights(2, builtin), "no trained pack is baked in yet");
    std::puts("[PASS] TestLs3WeightPackLoader");
}

void TestLs3NeuralPathEquivalence(Env& env) {
    ID3D11Device* dev = env.dev.Get();
    ID3D11DeviceContext* ctx = env.ctx.Get();
    Rig rig;
    rig.in_w = 48; rig.in_h = 48; rig.out_w = 72; rig.out_h = 72;
    rig.Setup(dev, env.ori, 147, TestPattern(48, 48));
    rig.out = MakeOutF32(dev, 72, 72);
    lsmod::LS1_CB cb{48, 48, 48, 48, 0, 0, 0, 0, 72, 72, 0, 0};
    rig.cb = MakeCb(dev, &cb, sizeof(cb));

    for (uint32_t tier = 1; tier <= 2; ++tier) {
        lsmod::Ls3Config cfg;
        cfg.tier = tier;
        cfg.temporal_strength = 0.0f; // single-frame comparison
        cfg.anti_pump_strength = 0.0f;
        auto analytic = MakeLs3(env, cfg);
        auto neural = MakeLs3(env, cfg);
        CHECK(!analytic->NeuralLoaded(), "no weights file: analytic predictor");
        rig.RunAll(ctx, analytic.get());
        const auto ref = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const auto ref_kf1 = ReadbackRaw(dev, ctx, analytic->KernelField1ForTesting(), 4);

        lsmod::Ls3WeightPack zero;
        zero.tier_id = tier;
        zero.shape = lsmod::Ls3ShapeForTier(tier);
        zero.values.assign(lsmod::Ls3WeightCount(zero.shape), 0.0f);
        CHECK(neural->SetWeightsForTesting(&zero) && neural->NeuralLoaded(), "zero pack uploads");
        rig.RunAll(ctx, neural.get());
        CHECK((neural->LastModeFlags() & lsmod::kLs3FlagNeural) != 0, "neural flag set for the matching tier");
        const auto zero_out = ReadbackF32(dev, ctx, rig.out.tex.Get());
        const auto zero_kf1 = ReadbackRaw(dev, ctx, neural->KernelField1ForTesting(), 4);
        std::printf("       tier %u zero-weight net vs analytic: max |diff| = %.6f\n", tier, MaxAbsDiff(zero_out, ref));
        CHECK(zero_kf1 == ref_kf1, "zero residuals must reproduce the analytic kernel field exactly");
        CHECK(MaxAbsDiff(zero_out, ref) < 1e-5f, "zero residuals must reproduce the analytic output");

        // Bias-only head: r1 (scale) and r5 (amplitude) nudged, everything else zero.
        lsmod::Ls3WeightPack bias = zero;
        const uint32_t C = zero.shape.ctx_channels, Cb = zero.shape.kernel_channels;
        auto block = [](uint32_t n) { return 3u * n * n + 13u * n; };
        const uint32_t head_b = 8u * C + C + 2u * block(C) + (8u + C) * Cb + Cb + block(Cb) + Cb * 7u;
        CHECK(head_b + 7u == lsmod::Ls3WeightCount(zero.shape), "head bias is the last 7 values");
        bias.values[head_b + 1] = 0.5f;
        bias.values[head_b + 5] = 0.5f;
        CHECK(neural->SetWeightsForTesting(&bias), "bias pack uploads");
        rig.RunAll(ctx, neural.get());
        CHECK(AllFinite(ReadbackF32(dev, ctx, rig.out.tex.Get())), "bias-only head output finite");
        CHECK(ReadbackRaw(dev, ctx, neural->KernelField1ForTesting(), 4) != ref_kf1, "head bias must change the kernel field");

        // Wrong-tier pack: ignored, analytic path.
        lsmod::Ls3WeightPack other = zero;
        other.tier_id = 3 - tier;
        other.shape = lsmod::Ls3ShapeForTier(other.tier_id);
        other.values.assign(lsmod::Ls3WeightCount(other.shape), 0.25f);
        neural->SetWeightsForTesting(&other);
        rig.RunAll(ctx, neural.get());
        CHECK((neural->LastModeFlags() & lsmod::kLs3FlagNeural) == 0, "a pack for the other tier is not used");
        CHECK(ReadbackRaw(dev, ctx, neural->KernelField1ForTesting(), 4) == ref_kf1, "other-tier pack: analytic kernel field");
    }
    std::puts("[PASS] TestLs3NeuralPathEquivalence");
}

int main() {
    {
        wchar_t tmp[MAX_PATH]{};
        GetTempPathW(MAX_PATH, tmp);
        const std::wstring dir = std::wstring(tmp) + L"lsmod_test_data";
        CreateDirectoryW(dir.c_str(), nullptr);
        SetEnvironmentVariableW(L"LS2LSFG4_DATA_DIR", dir.c_str());
    }
    TestLs3IniAndCapabilities();
    TestLs3VariantBitOrthogonality();
    TestLs3RoutingSkipsLs2();
    TestLs3WeightPackLoader();

    Env env;
    const D3D_FEATURE_LEVEL req[] = {D3D_FEATURE_LEVEL_11_0};
    CHECK(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, req, 1, D3D11_SDK_VERSION,
                                      env.dev.GetAddressOf(), nullptr, env.ctx.GetAddressOf())),
          "WARP device");
    env.ori = LoadOriginalSteamLosslessDll();
    if (env.dev && env.ori) {
        TestLs3NeutralAndFallback(env);
        TestLs3KernelFieldSpd(env);
        TestLs3BlackAndSeams(env);
        TestLs3HdrOddSizes(env);
        TestLs3StateRestore(env);
        TestLs3QualityVsGroundTruth(env);
        TestLs3LazyDeviceBinding(env);
        TestLs3DualRateSyntheticIsolation(env);
        TestLs3AdaptiveSynthGuard(env);
        TestLs3GridSeamFreeAndFlatBlackSafe(env);
        TestLs3NeuralPathEquivalence(env);
        FreeLibrary(env.ori);
    } else if (env.dev) {
        std::puts("[SKIP] LS3 tests need the real LS1 shaders (Steam original Lossless.dll not found)");
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::puts("ALL LS3 TESTS PASSED.");
    return 0;
}
