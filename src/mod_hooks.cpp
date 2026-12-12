#include "mod_hooks.h"
#include "shader_rewriter.h"

#include "capture_opt.h"
#include "telemetry.h"
#include "ls2_pipeline.h"
#include "ls3_pipeline.h"
#include "lsfg4_pipeline.h"

#include <d3dcompiler.h>
#include <shlwapi.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace lsmod {
namespace {

// Verified via CINTERFACE offsetof(...) / sizeof(void*) against Windows SDK headers
constexpr size_t kSlotDevCreateBuffer             = 3;
constexpr size_t kSlotDevCreateShaderResourceView = 7;
constexpr size_t kSlotDevCreateComputeShader      = 18;
constexpr size_t kSlotDevCheckFeatureSupport      = 33;

constexpr size_t kSlotCtxDispatch                 = 41;
constexpr size_t kSlotCtxCSSetShader              = 69;
constexpr size_t kSlotCtxFlush                    = 111;

constexpr size_t kSlotFactory2CreateSwapChainHwnd = 15;
constexpr size_t kSlotSwapChainPresent            = 8;

using PFN_D3D11CreateDevice = HRESULT(WINAPI*)(
    IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT,
    const D3D_FEATURE_LEVEL*, UINT, UINT,
    ID3D11Device**, D3D_FEATURE_LEVEL*, ID3D11DeviceContext**);

using PFN_CreateBuffer = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device*, const D3D11_BUFFER_DESC*, const D3D11_SUBRESOURCE_DATA*, ID3D11Buffer**);

using PFN_CreateSRV = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device*, ID3D11Resource*, const D3D11_SHADER_RESOURCE_VIEW_DESC*, ID3D11ShaderResourceView**);

using PFN_CreateComputeShader = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device*, const void*, SIZE_T, ID3D11ClassLinkage*, ID3D11ComputeShader**);

using PFN_CheckFeatureSupport = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device*, D3D11_FEATURE, void*, UINT);

using PFN_Dispatch = void(STDMETHODCALLTYPE*)(
    ID3D11DeviceContext*, UINT, UINT, UINT);

using PFN_CSSetShader = void(STDMETHODCALLTYPE*)(
    ID3D11DeviceContext*, ID3D11ComputeShader*, ID3D11ClassInstance* const*, UINT);

using PFN_CreateSwapChainForHwnd = HRESULT(STDMETHODCALLTYPE*)(
    IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);

using PFN_Present = HRESULT(STDMETHODCALLTYPE*)(
    IDXGISwapChain*, UINT, UINT);

using PFN_ClipCursor = BOOL(WINAPI*)(const RECT*);
PFN_ClipCursor              g_orig_ClipCursor              = nullptr;

PFN_D3D11CreateDevice       g_orig_D3D11CreateDevice       = nullptr;
PFN_CreateBuffer            g_orig_CreateBuffer            = nullptr;
PFN_CreateSRV               g_orig_CreateSRV               = nullptr;
PFN_CreateComputeShader     g_orig_CreateComputeShader     = nullptr;
PFN_CheckFeatureSupport     g_orig_CheckFeatureSupport     = nullptr;
PFN_Dispatch                g_orig_Dispatch                = nullptr;
PFN_CSSetShader             g_orig_CSSetShader             = nullptr;
using PFN_Flush = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*);
PFN_Flush                   g_orig_Flush                   = nullptr;
PFN_CreateSwapChainForHwnd  g_orig_CreateSwapChainForHwnd  = nullptr;
PFN_Present                 g_orig_Present                 = nullptr;

// Originals keyed by (vtable, slot): every device / immediate context has its own heap vtable,
// so a single process-global original calls the wrong device's function once LS owns two devices.
// The g_orig_* globals above remain only as a fallback for vtables not in this table.
struct SlotOriginal {
    std::atomic<void**> vtable{nullptr}; // nullptr = free entry
    size_t slot = 0;
    std::atomic<void*> original{nullptr};
    std::atomic<uint64_t> hooked{0};      // Dispatch slot only: calls seen by the hook
    std::atomic<uint64_t> intercepted{0}; // Dispatch slot only: calls replaced by LS2/LSFG4
};
constexpr size_t kMaxSlotOriginals = 256;
SlotOriginal g_slot_originals[kMaxSlotOriginals];
std::atomic<size_t> g_slot_original_high{0};
std::mutex g_slot_write_mutex;

SlotOriginal* FindSlotEntry(void** vtable, size_t slot) {
    if (!vtable) {
        return nullptr;
    }
    const size_t n = g_slot_original_high.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        SlotOriginal& e = g_slot_originals[i];
        if (e.vtable.load(std::memory_order_acquire) == vtable && e.slot == slot) {
            return &e;
        }
    }
    return nullptr;
}

void StoreOriginal(void** vtable, size_t slot, void* fn) {
    if (!vtable || !fn) {
        return;
    }
    std::lock_guard lock(g_slot_write_mutex);
    if (SlotOriginal* e = FindSlotEntry(vtable, slot)) {
        e->original.store(fn, std::memory_order_release);
        return;
    }
    const size_t n = g_slot_original_high.load(std::memory_order_relaxed);
    SlotOriginal* free_entry = nullptr;
    for (size_t i = 0; i < n && !free_entry; ++i) {
        if (!g_slot_originals[i].vtable.load(std::memory_order_relaxed)) {
            free_entry = &g_slot_originals[i];
        }
    }
    if (!free_entry) {
        if (n >= kMaxSlotOriginals) {
            return; // table full: the g_orig_* fallback still applies
        }
        free_entry = &g_slot_originals[n];
    }
    free_entry->slot = slot;
    free_entry->original.store(fn, std::memory_order_relaxed);
    free_entry->hooked.store(0, std::memory_order_relaxed);
    free_entry->intercepted.store(0, std::memory_order_relaxed);
    free_entry->vtable.store(vtable, std::memory_order_release); // publish last
    if (free_entry == &g_slot_originals[n]) {
        g_slot_original_high.store(n + 1, std::memory_order_release);
    }
}

void ForgetVtableOriginals(void** vtable) {
    if (!vtable) {
        return;
    }
    std::lock_guard lock(g_slot_write_mutex);
    const size_t n = g_slot_original_high.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        if (g_slot_originals[i].vtable.load(std::memory_order_relaxed) == vtable) {
            g_slot_originals[i].vtable.store(nullptr, std::memory_order_release);
        }
    }
}

template <typename Fn>
Fn OrigFor(void* self, size_t slot, Fn fallback) {
    if (self) {
        if (SlotOriginal* e = FindSlotEntry(*reinterpret_cast<void***>(self), slot)) {
            if (void* p = e->original.load(std::memory_order_acquire)) {
                return reinterpret_cast<Fn>(p);
            }
        }
    }
    return fallback;
}

thread_local bool t_in_internal_d3d = false;
std::atomic<DWORD> g_render_thread_id{0};

// Runtime RT_RCDATA SHA-256 entries scanned from Lossless.dll when loaded
struct DynamicShaderHash {
    std::string sha256;
    KnownShaderEntry meta;
};
std::shared_mutex g_dynamic_hash_mutex;
std::deque<DynamicShaderHash> g_dynamic_hashes; // deque: stable element addresses for returned entry pointers

struct ScopedFlag {
    bool& ref;
    bool prev;
    explicit ScopedFlag(bool& r) : ref(r), prev(r) { ref = true; }
    ~ScopedFlag() { ref = prev; }
};

uint32_t RotR(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

bool EqualsIgnoreCaseAscii(const char* a, const char* b) {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        if (std::tolower(static_cast<unsigned char>(*a)) !=
            std::tolower(static_cast<unsigned char>(*b))) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == *b;
}

float ReadIniFloat(const wchar_t* ini, const wchar_t* sec, const wchar_t* key, float def) {
    wchar_t buf[64]{};
    GetPrivateProfileStringW(sec, key, L"", buf, 64, ini);
    if (buf[0] == L'\0') {
        return def;
    }
    wchar_t* end = nullptr;
    float v = std::wcstof(buf, &end);
    return (end != buf) ? v : def;
}

PipelineMode ReadPipelineMode(const wchar_t* ini, const wchar_t* sec) {
    wchar_t buf[32]{};
    GetPrivateProfileStringW(sec, L"Mode", L"", buf, 32, ini);
    if (_wcsicmp(buf, L"replace") == 0) return PipelineMode::Replace;
    if (_wcsicmp(buf, L"off") == 0) return PipelineMode::Off;
    if (_wcsicmp(buf, L"option") == 0) return PipelineMode::Option;
    // Backward compatibility with V1 INI files: Enable=0 means off.
    if (GetPrivateProfileIntW(sec, L"Enable", 1, ini) == 0) return PipelineMode::Off;
    return PipelineMode::Option;
}

Ls2DetailSource ReadDetailSource(const wchar_t* ini) {
    wchar_t buf[32]{};
    GetPrivateProfileStringW(L"LS2", L"DetailSource", L"auto", buf, 32, ini);
    if (_wcsicmp(buf, L"cnn") == 0) return Ls2DetailSource::Cnn;
    if (_wcsicmp(buf, L"fused") == 0) return Ls2DetailSource::Fused;
    return Ls2DetailSource::Auto;
}

void RegisterRuntimeRsrc(HMODULE mod, uint16_t id, ShaderRole role, uint8_t variant, const char* label) {
    HRSRC hrsrc = FindResourceW(mod, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!hrsrc) {
        return;
    }
    DWORD sz = SizeofResource(mod, hrsrc);
    HGLOBAL hg = LoadResource(mod, hrsrc);
    if (!hg || sz == 0) {
        return;
    }
    const auto* ptr = static_cast<const uint8_t*>(LockResource(hg));
    if (!ptr) {
        return;
    }
    std::string hex = Sha256ToHex(ComputeSha256(std::span<const uint8_t>(ptr, sz)));
    std::unique_lock lock(g_dynamic_hash_mutex);
    for (const auto& existing : g_dynamic_hashes) {
        if (existing.meta.resource_id == id && existing.sha256 == hex) {
            return;
        }
    }
    g_dynamic_hashes.push_back(DynamicShaderHash{std::move(hex), KnownShaderEntry{id, role, variant, nullptr, label}});
}

void ScanLosslessModuleResources(HMODULE target_module) {
    if (!target_module) {
        return;
    }
    // Performance LSFG3 entries not pre-listed statically in kKnownShaders
    RegisterRuntimeRsrc(target_module, 280, ShaderRole::LSFG3_Flow_Init,           1, "LSFG3_Perf_FlowInit");
    RegisterRuntimeRsrc(target_module, 290, ShaderRole::LSFG3_Feat_Entry,          1, "LSFG3_Perf_FeatEntry");
    RegisterRuntimeRsrc(target_module, 298, ShaderRole::LSFG3_UI_Entry,            1, "LSFG3_Perf_UIEntry");
    RegisterRuntimeRsrc(target_module, 302, ShaderRole::LSFG3_UI_ThresholdPyramid, 1, "LSFG3_Perf_UIPyramid");
}

} // namespace

HRESULT CallOrigCreateBuffer(
    ID3D11Device* device,
    const D3D11_BUFFER_DESC* desc,
    const D3D11_SUBRESOURCE_DATA* init,
    ID3D11Buffer** out_buf) {
    ScopedFlag guard(t_in_internal_d3d);
    if (PFN_CreateBuffer fn = OrigFor(device, kSlotDevCreateBuffer, g_orig_CreateBuffer)) {
        return fn(device, desc, init, out_buf);
    }
    return device->CreateBuffer(desc, init, out_buf);
}

void RearmContextHooks(ID3D11DeviceContext* ctx); // defined below

void CallOrigDispatch(
    ID3D11DeviceContext* ctx,
    UINT x,
    UINT y,
    UINT z) {
    ScopedFlag guard(t_in_internal_d3d);
    if (PFN_Dispatch fn = OrigFor(ctx, kSlotCtxDispatch, g_orig_Dispatch)) {
        fn(ctx, x, y, z);
        RearmContextHooks(ctx);
    } else {
        ctx->Dispatch(x, y, z);
    }
}

std::wstring ModDataDirectory() {
    wchar_t buf[MAX_PATH]{};
    if (GetEnvironmentVariableW(L"LS2LSFG4_DATA_DIR", buf, MAX_PATH) > 0) {
        return std::wstring(buf);
    }
    if (GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH) > 0) {
        return std::wstring(buf) + L"\\LS2LSFG4";
    }
    return L"";
}

void LogMessage(const wchar_t* level, const wchar_t* fmt, ...) {
    wchar_t body[1024]{};
    va_list args;
    va_start(args, fmt);
    _vsnwprintf_s(body, _TRUNCATE, fmt, args);
    va_end(args);

    wchar_t line[1152]{};
    _snwprintf_s(line, _TRUNCATE, L"[LS2/LSFG4][%ls] %ls\n", level ? level : L"INFO", body);
    OutputDebugStringW(line);

    // Also append to <data dir>\\mod.log (infrequent messages only; capped at 1 MB).
    static std::mutex log_mutex;
    std::lock_guard lock(log_mutex);
    const std::wstring dir = ModDataDirectory();
    if (dir.empty()) return;
    CreateDirectoryW(dir.c_str(), nullptr);
    const std::wstring file = dir + L"\\mod.log";
    WIN32_FILE_ATTRIBUTE_DATA fa{};
    if (GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &fa) && fa.nFileSizeLow > (1u << 20)) {
        DeleteFileW(file.c_str());
    }
    HANDLE h = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        SYSTEMTIME st{};
        GetLocalTime(&st);
        char utf8[1400]{};
        const int n = std::snprintf(utf8, 32, "%02u:%02u:%02u.%03u ", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
        WideCharToMultiByte(CP_UTF8, 0, line, -1, utf8 + n, static_cast<int>(sizeof(utf8)) - n, nullptr, nullptr);
        DWORD w = 0;
        WriteFile(h, utf8, static_cast<DWORD>(std::strlen(utf8)), &w, nullptr);
        CloseHandle(h);
    }
}

std::array<uint8_t, 32> ComputeSha256(std::span<const uint8_t> bytes) {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    const uint64_t bit_len = static_cast<uint64_t>(bytes.size()) * 8ULL;
    const size_t rem = (bytes.size() + 1) % 64;
    const size_t zero_pad = (rem <= 56) ? (56 - rem) : (64 + 56 - rem);
    const size_t total = bytes.size() + 1 + zero_pad + 8;

    std::vector<uint8_t> padded(total, 0);
    if (!bytes.empty()) {
        std::memcpy(padded.data(), bytes.data(), bytes.size());
    }
    padded[bytes.size()] = 0x80;
    for (int i = 0; i < 8; ++i) {
        padded[total - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }

    for (size_t off = 0; off < total; off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            const size_t b = off + static_cast<size_t>(i) * 4;
            w[i] = (static_cast<uint32_t>(padded[b]) << 24) |
                   (static_cast<uint32_t>(padded[b + 1]) << 16) |
                   (static_cast<uint32_t>(padded[b + 2]) << 8) |
                   static_cast<uint32_t>(padded[b + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kRound[i] + w[i];
            const uint32_t S0 = RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

std::string Sha256ToHex(const std::array<uint8_t, 32>& digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

bool IsValidDxbcHeader(std::span<const uint8_t> bytecode) {
    if (bytecode.size() < 32) {
        return false;
    }
    return bytecode[0] == 'D' && bytecode[1] == 'X' && bytecode[2] == 'B' && bytecode[3] == 'C';
}

const KnownShaderEntry* ClassifyDxbcShader(std::span<const uint8_t> bytecode) {
    if (!IsValidDxbcHeader(bytecode)) {
        return nullptr;
    }
    const std::string hex = Sha256ToHex(ComputeSha256(bytecode));
    for (const auto& entry : kKnownShaders) {
        if (entry.sha256_hex && hex == entry.sha256_hex) {
            return &entry;
        }
    }
    std::shared_lock lock(g_dynamic_hash_mutex);
    for (const auto& dyn : g_dynamic_hashes) {
        if (hex == dyn.sha256) {
            return &dyn.meta;
        }
    }
    return nullptr;
}

ModConfig LoadModConfigFromIni(std::wstring_view ini_path) {
    ModConfig cfg;
    if (ini_path.empty()) {
        return cfg;
    }
    std::wstring path(ini_path);
    const wchar_t* ini = path.c_str();
    cfg.ls2_mode = ReadPipelineMode(ini, L"LS2");
    cfg.ls2_detail_source = ReadDetailSource(ini);
    cfg.ls2_sharpness = std::clamp(ReadIniFloat(ini, L"LS2", L"Sharpness", cfg.ls2_sharpness), 0.0f, 1.0f);
    cfg.ls2_deringing = std::clamp(ReadIniFloat(ini, L"LS2", L"DeringingStrength", cfg.ls2_deringing), 0.0f, 1.0f);
    cfg.ls2_antialiasing = std::clamp(ReadIniFloat(ini, L"LS2", L"AntiAliasing", cfg.ls2_antialiasing), 0.0f, 1.0f);
    cfg.ls2_detail_strength = std::clamp(ReadIniFloat(ini, L"LS2", L"DetailStrength", cfg.ls2_detail_strength), 0.0f, 2.0f);
    cfg.ls2_color_edges = std::clamp(ReadIniFloat(ini, L"LS2", L"ColorEdges", cfg.ls2_color_edges), 0.0f, 1.0f);
    {
        wchar_t up[32]{};
        GetPrivateProfileStringW(L"LS2", L"Upscaler", L"edge", up, 32, ini);
        cfg.ls2_upscale_mode = (_wcsicmp(up, L"bilinear") == 0 || _wcsicmp(up, L"ls1") == 0) ? 0u : 1u;
    }
    cfg.force_min16f_nvidia = GetPrivateProfileIntW(L"LS2", L"ForceMin16FloatNvidia", 1, ini) != 0;

    cfg.ls3_mode = ReadPipelineMode(ini, L"LS3");
    {
        wchar_t tier[32]{};
        GetPrivateProfileStringW(L"LS3", L"Tier", L"auto", tier, 32, ini);
        cfg.ls3_tier = _wcsicmp(tier, L"eco") == 0 ? 1u : (_wcsicmp(tier, L"ultra") == 0 ? 2u : 0u);
    }
    cfg.ls3_expose_tier_entries = GetPrivateProfileIntW(L"LS3", L"ExposeTierEntries", 0, ini) != 0;
    cfg.ls3_detail_strength = std::clamp(ReadIniFloat(ini, L"LS3", L"DetailStrength", cfg.ls3_detail_strength), 0.0f, 2.0f);
    cfg.ls3_temporal_strength = std::clamp(ReadIniFloat(ini, L"LS3", L"TemporalStrength", cfg.ls3_temporal_strength), 0.0f, 1.0f);
    cfg.ls3_anti_pump_strength = std::clamp(ReadIniFloat(ini, L"LS3", L"AntiPumpStrength", cfg.ls3_anti_pump_strength), 0.0f, 1.0f);
    cfg.ls3_chroma_clarity = std::clamp(ReadIniFloat(ini, L"LS3", L"ChromaClarity", cfg.ls3_chroma_clarity), 0.0f, 0.25f);
    {
        wchar_t wf[MAX_PATH]{};
        GetPrivateProfileStringW(L"LS3", L"WeightsFile", L"", wf, MAX_PATH, ini);
        cfg.ls3_weights_file = wf;
    }

    cfg.lsfg4_mode = ReadPipelineMode(ini, L"LSFG4");
    cfg.lsfg5_mode = ReadPipelineMode(ini, L"LSFG5");
    cfg.lsfg4_consistency_weight = std::clamp(ReadIniFloat(ini, L"LSFG4", L"ConsistencyWeight", cfg.lsfg4_consistency_weight), 0.0f, 4.0f);
    cfg.lsfg4_scene_cut_threshold = std::clamp(ReadIniFloat(ini, L"LSFG4", L"SceneCutThreshold", cfg.lsfg4_scene_cut_threshold), 0.0f, 1.0f);
    cfg.lsfg4_occlusion_fallback = std::clamp(ReadIniFloat(ini, L"LSFG4", L"OcclusionFallback", cfg.lsfg4_occlusion_fallback), 0.0f, 1.0f);
    cfg.lsfg4_logit_smoothing = std::clamp(ReadIniFloat(ini, L"LSFG4", L"LogitSmoothing", cfg.lsfg4_logit_smoothing), 0.0f, 1.0f);
    cfg.lsfg4_flow_smoothing = std::clamp(ReadIniFloat(ini, L"LSFG4", L"FlowSmoothing", cfg.lsfg4_flow_smoothing), 0.0f, 1.0f);
    cfg.lsfg4_hud_guard = std::clamp(ReadIniFloat(ini, L"LSFG4", L"HudGuard", cfg.lsfg4_hud_guard), 0.0f, 1.0f);
    cfg.lsfg4_occlusion_start = std::clamp(ReadIniFloat(ini, L"LSFG4", L"OcclusionStart", cfg.lsfg4_occlusion_start), 0.02f, 0.30f);
    cfg.lsfg4_edge_snap = std::clamp(ReadIniFloat(ini, L"LSFG4", L"EdgeSnap", cfg.lsfg4_edge_snap), 0.0f, 1.0f);
    cfg.lsfg4_ghost_free = std::clamp(ReadIniFloat(ini, L"LSFG4", L"GhostFree", cfg.lsfg4_ghost_free), 0.0f, 1.0f);
    cfg.lsfg4_flow_capture_seconds = std::clamp(static_cast<int>(GetPrivateProfileIntW(L"LSFG4", L"FlowCapture", 0, ini)), 0, 3600);
    cfg.lsfg4_flow_capture_max = std::clamp(static_cast<int>(GetPrivateProfileIntW(L"LSFG4", L"FlowCaptureMax", 40, ini)), 1, 100000);
    cfg.lsfg4_flow_capture_burst = std::clamp(static_cast<int>(GetPrivateProfileIntW(L"LSFG4", L"FlowCaptureBurst", 1, ini)), 1, 2);
    cfg.lsfg4_temporal_prior = std::clamp(static_cast<int>(GetPrivateProfileIntW(L"LSFG4", L"TemporalPrior", 0, ini)), 0, 2);
    cfg.lsfg4_intel_performance_flow = GetPrivateProfileIntW(L"LSFG4", L"IntelPerformanceFlow", 0, ini) != 0;

    cfg.telemetry_enabled = GetPrivateProfileIntW(L"Telemetry", L"Enable", 1, ini) != 0;
    cfg.preserve_game_cursor_lock = GetPrivateProfileIntW(L"Cursor", L"PreserveGameLock", 1, ini) != 0;
    cfg.enable_capture_opt = GetPrivateProfileIntW(L"Capture", L"EnableSrvCache", 1, ini) != 0;
    cfg.enable_waitable_swapchain = GetPrivateProfileIntW(L"Capture", L"EnableWaitableSwapchain", 0, ini) != 0;
    cfg.max_frame_latency = static_cast<uint32_t>(
        std::clamp<int>(GetPrivateProfileIntW(L"Capture", L"MaxFrameLatency", 1, ini), 1, 8));
    cfg.intel_clamp_latency = GetPrivateProfileIntW(L"Capture", L"IntelClampLatency", 1, ini) != 0;
    return cfg;
}

namespace {

// Re-points a vtable slot at hook_fn, adopting the slot's current value as the new original.
// Needed because the D3D11 runtime rebuilds its (heap-allocated) immediate-context dispatch
// table after a blocking Map(D3D11_MAP_READ) on a staging resource, silently restoring the
// original Dispatch / CSSetShader entries. Verified on WARP and on real hardware.
void RepatchSlot(void** vtable, size_t slot_index, void* hook_fn, void** orig_storage) {
    void* current = vtable[slot_index];
    if (current == hook_fn) {
        return;
    }
    DWORD old_prot = 0;
    if (!VirtualProtect(&vtable[slot_index], sizeof(void*), PAGE_EXECUTE_READWRITE, &old_prot)) {
        return;
    }
    if (current) {
        StoreOriginal(vtable, slot_index, current);
        InterlockedExchangePointer(orig_storage, current);
    }
    InterlockedExchangePointer(&vtable[slot_index], hook_fn);
    VirtualProtect(&vtable[slot_index], sizeof(void*), old_prot, &old_prot);
}

} // namespace

// After a CPU<->GPU sync the D3D11 runtime installs a one-shot trampoline in the context's
// dispatch table; the first call through it writes the steady-state function back into the
// slot, overwriting our hook. Calling this right after every original call adopts that
// steady-state pointer as the new original and re-arms the hook (verified on WARP and HW).
void RearmContextHooks(ID3D11DeviceContext* ctx) {
    if (!ctx) {
        return;
    }
    void** vtbl = *reinterpret_cast<void***>(ctx);
    if (vtbl[kSlotCtxDispatch] != reinterpret_cast<void*>(&ModHooks::Hooked_Dispatch)) {
        RepatchSlot(vtbl, kSlotCtxDispatch, reinterpret_cast<void*>(&ModHooks::Hooked_Dispatch),
                    reinterpret_cast<void**>(&g_orig_Dispatch));
    }
    if (vtbl[kSlotCtxCSSetShader] != reinterpret_cast<void*>(&ModHooks::Hooked_CSSetShader)) {
        RepatchSlot(vtbl, kSlotCtxCSSetShader, reinterpret_cast<void*>(&ModHooks::Hooked_CSSetShader),
                    reinterpret_cast<void**>(&g_orig_CSSetShader));
    }
    if (vtbl[kSlotCtxFlush] != reinterpret_cast<void*>(&ModHooks::Hooked_Flush)) {
        RepatchSlot(vtbl, kSlotCtxFlush, reinterpret_cast<void*>(&ModHooks::Hooked_Flush),
                    reinterpret_cast<void**>(&g_orig_Flush));
    }
}

void ModHooks::ReassertHooks() {
    std::shared_lock lock(reassert_mutex_);
    for (const TrackedDevice& td : tracked_devices_) {
        if (td.context) {
            void** ctx_vtbl = *reinterpret_cast<void***>(td.context.Get());
            if (ctx_vtbl[kSlotCtxDispatch] != reinterpret_cast<void*>(&Hooked_Dispatch) ||
                ctx_vtbl[kSlotCtxCSSetShader] != reinterpret_cast<void*>(&Hooked_CSSetShader) ||
                ctx_vtbl[kSlotCtxFlush] != reinterpret_cast<void*>(&Hooked_Flush)) {
                RearmContextHooks(td.context.Get());
                reassert_count_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (td.device) {
            void** dev_vtbl = *reinterpret_cast<void***>(td.device.Get());
            RepatchSlot(dev_vtbl, kSlotDevCreateBuffer, reinterpret_cast<void*>(&Hooked_CreateBuffer),
                        reinterpret_cast<void**>(&g_orig_CreateBuffer));
            RepatchSlot(dev_vtbl, kSlotDevCreateShaderResourceView, reinterpret_cast<void*>(&Hooked_CreateShaderResourceView),
                        reinterpret_cast<void**>(&g_orig_CreateSRV));
            RepatchSlot(dev_vtbl, kSlotDevCreateComputeShader, reinterpret_cast<void*>(&Hooked_CreateComputeShader),
                        reinterpret_cast<void**>(&g_orig_CreateComputeShader));
        }
    }
}

size_t ModHooks::TrackedContextCount() const {
    std::shared_lock lock(reassert_mutex_);
    return tracked_devices_.size();
}

uint64_t ModHooks::HookedDispatchCount(ID3D11DeviceContext* ctx) {
    SlotOriginal* e = ctx ? FindSlotEntry(*reinterpret_cast<void***>(ctx), kSlotCtxDispatch) : nullptr;
    return e ? e->hooked.load(std::memory_order_relaxed) : 0;
}

uint64_t ModHooks::InterceptedDispatchCount(ID3D11DeviceContext* ctx) {
    SlotOriginal* e = ctx ? FindSlotEntry(*reinterpret_cast<void***>(ctx), kSlotCtxDispatch) : nullptr;
    return e ? e->intercepted.load(std::memory_order_relaxed) : 0;
}

// Drops devices Lossless.dll has released (only our references keep them alive), logs their
// per-device dispatch counters and frees their vtable originals. Mirrors the Steam build.
void ModHooks::PruneReleasedDevicesLocked(ID3D11Device* keep, std::vector<TrackedDevice>& released) {
    constexpr size_t kMaxImplicitContexts = 8;
    size_t implicit = 0;
    for (const TrackedDevice& td : tracked_devices_) {
        implicit += td.explicit_context ? 0 : 1;
    }
    for (auto it = tracked_devices_.begin(); it != tracked_devices_.end();) {
        bool drop = false;
        if (it->device.Get() != keep) {
            if (it->explicit_context) {
                // Our ComPtr is the last reference: LS has released this device.
                drop = !it->context || (it->context->AddRef(), it->context->Release() == 1);
            } else if (implicit > kMaxImplicitContexts) {
                drop = true; // no way to tell if LS still uses it: cap the list, oldest first
                --implicit;
            }
        }
        if (!drop) {
            ++it;
            continue;
        }
        LogMessage(L"INFO", L"Device released: %ls, dispatches hooked=%llu, replaced by LS2/LSFG4=%llu",
                   it->adapter.c_str(), static_cast<unsigned long long>(HookedDispatchCount(it->context.Get())),
                   static_cast<unsigned long long>(InterceptedDispatchCount(it->context.Get())));
        released.push_back(std::move(*it));
        it = tracked_devices_.erase(it);
    }
    // Forget originals of vtables no remaining device uses (heap vtables can be reused).
    auto in_use = [&](void** vtbl) {
        for (const TrackedDevice& td : tracked_devices_) {
            if ((td.context && *reinterpret_cast<void***>(td.context.Get()) == vtbl) ||
                (td.device && *reinterpret_cast<void***>(td.device.Get()) == vtbl)) {
                return true;
            }
        }
        return false;
    };
    for (const TrackedDevice& td : released) {
        void** ctx_vtbl = td.context ? *reinterpret_cast<void***>(td.context.Get()) : nullptr;
        void** dev_vtbl = td.device ? *reinterpret_cast<void***>(td.device.Get()) : nullptr;
        if (ctx_vtbl && !in_use(ctx_vtbl)) {
            ForgetVtableOriginals(ctx_vtbl);
        }
        if (dev_vtbl && !in_use(dev_vtbl)) {
            ForgetVtableOriginals(dev_vtbl);
        }
    }
}

bool PatchVtableSlot(void** vtable, size_t slot_index, void* hook_fn, void** out_original) {
    if (!vtable || !hook_fn) {
        return false;
    }
    if (vtable[slot_index] == hook_fn) {
        return true; // Already patched by this hook
    }

    DWORD old_prot = 0;
    if (!VirtualProtect(&vtable[slot_index], sizeof(void*), PAGE_EXECUTE_READWRITE, &old_prot)) {
        return false;
    }
    void* prev = InterlockedExchangePointer(&vtable[slot_index], hook_fn);
    if (prev != hook_fn) {
        StoreOriginal(vtable, slot_index, prev);
    }
    if (out_original && *out_original == nullptr && prev != hook_fn) {
        *out_original = prev;
    }
    VirtualProtect(&vtable[slot_index], sizeof(void*), old_prot, &old_prot);
    return true;
}

namespace {

struct DelayImportDescriptor {
    uint32_t grAttrs;
    uint32_t rvaDLLName;
    uint32_t rvaHmod;
    uint32_t rvaIAT;
    uint32_t rvaINT;
    uint32_t rvaBoundIAT;
    uint32_t rvaUnloadIAT;
    uint32_t dwTimeStamp;
};
static_assert(sizeof(DelayImportDescriptor) == 32, "PE Delay Import Descriptor must be 32 bytes");

const IMAGE_NT_HEADERS* GetModuleNtHeaders(HMODULE module, uint8_t*& out_base) {
    if (!module) {
        return nullptr;
    }
    out_base = reinterpret_cast<uint8_t*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(out_base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) {
        return nullptr;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(out_base + dos->e_lfanew);
    return (nt->Signature == IMAGE_NT_SIGNATURE) ? nt : nullptr;
}

bool SwapIatFunctionSlot(void** slot, void* hook_fn, void* explicit_orig, void** out_original) {
    if (*slot == hook_fn) {
        if (out_original && *out_original == nullptr && explicit_orig) {
            *out_original = explicit_orig;
        }
        return true;
    }
    DWORD old_prot = 0;
    if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_prot)) {
        return false;
    }
    void* prev = InterlockedExchangePointer(slot, hook_fn);
    if (out_original && *out_original == nullptr) {
        *out_original = explicit_orig ? explicit_orig : prev;
    }
    VirtualProtect(slot, sizeof(void*), old_prot, &old_prot);
    return true;
}

} // namespace

bool PatchIatEntry(HMODULE module, const char* import_dll, const char* func_name, void* hook_fn, void** out_original) {
    if (!import_dll || !func_name || !hook_fn) {
        return false;
    }
    uint8_t* base = nullptr;
    const IMAGE_NT_HEADERS* nt = GetModuleNtHeaders(module, base);
    if (!nt) {
        return false;
    }

    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (dir.VirtualAddress == 0 || dir.Size == 0) {
        return false;
    }

    auto* imp = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress);
    for (; imp->Name != 0; ++imp) {
        const char* dll = reinterpret_cast<const char*>(base + imp->Name);
        if (!EqualsIgnoreCaseAscii(dll, import_dll)) {
            continue;
        }
        auto* oft = reinterpret_cast<IMAGE_THUNK_DATA*>(
            base + (imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk));
        auto* ft = reinterpret_cast<IMAGE_THUNK_DATA*>(base + imp->FirstThunk);
        for (; oft->u1.AddressOfData != 0; ++oft, ++ft) {
            if (IMAGE_SNAP_BY_ORDINAL(oft->u1.Ordinal)) {
                continue;
            }
            const auto* ibn = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + oft->u1.AddressOfData);
            if (std::strcmp(reinterpret_cast<const char*>(ibn->Name), func_name) != 0) {
                continue;
            }
            return SwapIatFunctionSlot(reinterpret_cast<void**>(&ft->u1.Function), hook_fn, nullptr, out_original);
        }
    }
    return false;
}

bool PatchDelayIatEntry(HMODULE module, const char* import_dll, const char* func_name, void* hook_fn, void** out_original) {
    if (!import_dll || !func_name || !hook_fn) {
        return false;
    }
    uint8_t* base = nullptr;
    const IMAGE_NT_HEADERS* nt = GetModuleNtHeaders(module, base);
    if (!nt) {
        return false;
    }

    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
    if (dir.VirtualAddress == 0 || dir.Size < sizeof(DelayImportDescriptor)) {
        return false;
    }

    auto* desc = reinterpret_cast<const DelayImportDescriptor*>(base + dir.VirtualAddress);
    for (; desc->rvaDLLName != 0; ++desc) {
        if ((desc->grAttrs & 1u) == 0 || desc->rvaINT == 0 || desc->rvaIAT == 0) {
            continue;
        }
        const char* dll = reinterpret_cast<const char*>(base + desc->rvaDLLName);
        if (!EqualsIgnoreCaseAscii(dll, import_dll)) {
            continue;
        }
        auto* int_arr = reinterpret_cast<const IMAGE_THUNK_DATA*>(base + desc->rvaINT);
        auto* iat_arr = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->rvaIAT);
        for (; int_arr->u1.AddressOfData != 0; ++int_arr, ++iat_arr) {
            if (IMAGE_SNAP_BY_ORDINAL(int_arr->u1.Ordinal)) {
                continue;
            }
            const auto* ibn = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + int_arr->u1.AddressOfData);
            if (std::strcmp(reinterpret_cast<const char*>(ibn->Name), func_name) != 0) {
                continue;
            }
            // Resolve actual DLL export instead of saving the lazy __delayLoadHelper2 stub as original
            HMODULE target_dll = GetModuleHandleA(import_dll);
            if (!target_dll) {
                target_dll = LoadLibraryA(import_dll);
            }
            void* real_fn = target_dll ? reinterpret_cast<void*>(GetProcAddress(target_dll, func_name)) : nullptr;
            return SwapIatFunctionSlot(reinterpret_cast<void**>(&iat_arr->u1.Function), hook_fn, real_fn, out_original);
        }
    }
    return false;
}

ModHooks& ModHooks::Instance() {
    static ModHooks instance;
    return instance;
}

ModHooks::~ModHooks() = default;

bool ModHooks::Initialize(const ModConfig& config, HMODULE self_module) {
    config_ = config;
    self_module_ = self_module;

    if (config_.shader_directory.empty()) {
        wchar_t path_buf[MAX_PATH]{};
        if (self_module && GetModuleFileNameW(self_module, path_buf, MAX_PATH)) {
            PathRemoveFileSpecW(path_buf);
            std::wstring beside_dll = std::wstring(path_buf) + L"\\shaders";
            if (GetFileAttributesW(beside_dll.c_str()) != INVALID_FILE_ATTRIBUTES) {
                config_.shader_directory = beside_dll;
            }
        }
        if (config_.shader_directory.empty()) {
#ifdef LSMOD_DEFAULT_SHADER_DIR
            config_.shader_directory = LSMOD_DEFAULT_SHADER_DIR;
#else
            config_.shader_directory = L".\\shaders";
#endif
        }
    }

    // One line per start with the values actually in effect, so a test can be matched to the
    // build and INI that produced it (an old DLL never prints GhostFree).
    LogMessage(L"INFO", L"config: LSFG4 mode=%d ConsistencyWeight=%.2f OcclusionFallback=%.2f OcclusionStart=%.2f "
                        L"GhostFree=%.2f EdgeSnap=%.2f HudGuard=%.2f FlowSmoothing=%.2f TemporalPrior=%d | LS2 Sharpness=%.2f ColorEdges=%.2f | shaders=%ls",
               static_cast<int>(config_.lsfg4_mode), config_.lsfg4_consistency_weight, config_.lsfg4_occlusion_fallback,
               config_.lsfg4_occlusion_start, config_.lsfg4_ghost_free, config_.lsfg4_edge_snap, config_.lsfg4_hud_guard, config_.lsfg4_flow_smoothing,
               config_.lsfg4_temporal_prior, config_.ls2_sharpness, config_.ls2_color_edges, config_.shader_directory.c_str());
    LogMessage(L"INFO", L"config: LS3 mode=%d Tier=%u DetailStrength=%.2f TemporalStrength=%.2f AntiPumpStrength=%.2f "
                        L"ChromaClarity=%.2f ExposeTierEntries=%d WeightsFile=%ls",
               static_cast<int>(config_.ls3_mode), config_.ls3_tier, config_.ls3_detail_strength,
               config_.ls3_temporal_strength, config_.ls3_anti_pump_strength, config_.ls3_chroma_clarity,
               config_.ls3_expose_tier_entries ? 1 : 0, config_.ls3_weights_file.c_str());
    Telemetry::Instance().Configure(config_.telemetry_enabled, ModDataDirectory());
    ls2_ = std::make_unique<LS2Pipeline>(config_);
    {
        Ls3Config ls3_cfg;
        ls3_cfg.detail_strength = config_.ls3_detail_strength;
        ls3_cfg.tier = config_.ls3_tier;
        ls3_cfg.temporal_strength = config_.ls3_temporal_strength;
        ls3_cfg.anti_pump_strength = config_.ls3_anti_pump_strength;
        ls3_cfg.chroma_clarity = config_.ls3_chroma_clarity;
        ls3_cfg.weights_file = config_.ls3_weights_file;
        ls3_ = std::make_unique<LS3Pipeline>(ls3_cfg);
    }
    lsfg4_ = std::make_unique<LSFG4Pipeline>(config_);
    capture_ = std::make_unique<CaptureOptimizer>(config_);
    initialized_ = true;

    // Replace mode keeps the V1 behaviour: active regardless of the UI selection.
    ls2_active_.store(config_.ls2_mode == PipelineMode::Replace, std::memory_order_release);
    ForceVariantsForTesting(config_.ls2_mode == PipelineMode::Replace,
                            config_.lsfg4_mode == PipelineMode::Replace || config_.lsfg5_mode == PipelineMode::Replace,
                            config_.lsfg5_mode == PipelineMode::Replace, config_.ls3_mode == PipelineMode::Replace);

    LogMessage(L"INFO", L"Initialized mod (LS3 mode=%d, LS2 mode=%d, LSFG4 mode=%d, LSFG5 mode=%d, CaptureOpt=%d, Waitable=%d, Shaders=%ls)",
               static_cast<int>(config_.ls3_mode),
               static_cast<int>(config_.ls2_mode),
               static_cast<int>(config_.lsfg4_mode),
               static_cast<int>(config_.lsfg5_mode),
               config_.enable_capture_opt ? 1 : 0,
               config_.enable_waitable_swapchain ? 1 : 0,
               config_.shader_directory.c_str());
    return true;
}

void ModHooks::Shutdown() {
    if (!initialized_) {
        return;
    }
    if (ls2_) {
        ls2_->Shutdown();
    }
    if (ls3_) {
        ls3_->Shutdown();
    }
    if (lsfg4_) {
        lsfg4_->Shutdown();
    }
    if (capture_) {
        capture_->InvalidateAll();
    }
    {
        std::unique_lock lock(shader_mutex_);
        tracked_shaders_.clear();
    }
    {
        std::unique_lock lock(ctx_mutex_);
        active_cs_.clear();
    }
    std::vector<TrackedDevice> released;
    {
        std::unique_lock lock(reassert_mutex_);
        released.swap(tracked_devices_);
    }
    initialized_ = false; // released devices drop their references here, outside the lock
}

void ModHooks::OnApplySettings(int scaling_type, int frame_generation_type) {
    bool ls2 = false;
    bool lsfg4 = false;
    int bits = -1;
    if (VariantResolverFn fn = resolver_.load(std::memory_order_acquire)) {
        bits = fn();
    }
    switch (config_.ls2_mode) {
    case PipelineMode::Replace: ls2 = true; break;
    case PipelineMode::Off: ls2 = false; break;
    case PipelineMode::Option:
        // LS2 runs on top of the LS1 engine path, so it only applies when the profile resolves to LS1.
        ls2 = (scaling_type == kScalingTypeLS1) && bits >= 0 && (bits & kVariantBitLs2) != 0;
        break;
    }
    // LS3 also runs on the LS1 engine path; it wins over LS2 (LS3 > LS2 > LS1).
    bool ls3 = false;
    switch (config_.ls3_mode) {
    case PipelineMode::Replace: ls3 = true; break;
    case PipelineMode::Off: ls3 = false; break;
    case PipelineMode::Option:
        ls3 = (scaling_type == kScalingTypeLS1) && bits >= 0 && (bits & kVariantBitLs3) != 0;
        break;
    }
    ls2 = ls2 && !ls3;
    auto variant = [&](PipelineMode mode, int bit) {
        switch (mode) {
        case PipelineMode::Replace: return true;
        case PipelineMode::Off: return false;
        case PipelineMode::Option: break;
        }
        return frame_generation_type == kFrameGenLSFG3 && bits >= 0 && (bits & bit) != 0;
    };
    const bool lsfg5 = variant(config_.lsfg5_mode, kVariantBitLsfg5);
    lsfg4 = lsfg5 || variant(config_.lsfg4_mode, kVariantBitLsfg4);
    ForceVariantsForTesting(ls2, lsfg4, lsfg5, ls3);
    LogMessage(L"INFO", L"ApplySettings(scalingType=%d, frameGen=%d, uiBits=%d) -> LS3=%d LS2=%d LSFG4=%d LSFG5=%d",
               scaling_type, frame_generation_type, bits, ls3 ? 1 : 0, ls2 ? 1 : 0, (lsfg4 && !lsfg5) ? 1 : 0, lsfg5 ? 1 : 0);
}

void ModHooks::ForceVariantsForTesting(bool ls2, bool lsfg4, bool lsfg5, bool ls3) {
    ls3_active_.store(ls3, std::memory_order_release);
    ls2_active_.store(ls2 && !ls3, std::memory_order_release);
    lsfg5_active_.store(lsfg5, std::memory_order_release);
    lsfg4_active_.store(lsfg4 || lsfg5, std::memory_order_release);
    if (lsfg4_) lsfg4_->SetLsfg5(lsfg5);
}

void ModHooks::OnApplySettings(const ApplySettingsArgs& a) {
    OnApplySettings(a.scaling_type, a.frame_generation_type);
    wchar_t line[512];
    _snwprintf_s(line, _TRUNCATE,
                 L"settings: scaling=%d subtype=%d sharp=%d scale=%.2f | framegen=%d size=%d mode=%d mult=%.2f target=%.1f "
                 L"flowscale=%d | sync=%d maxlatency=%d capture=%d queue=%d gpu=%d clipcursor=%d | LS3=%d LS2=%d LSFG4=%d LSFG5=%d",
                 a.scaling_type, a.scaling_subtype, a.sharpness, a.scale_factor, a.frame_generation_type,
                 a.frame_generation_size, a.frame_generation_mode, a.frame_generation_multiplier, a.frame_generation_target,
                 a.flow_scale, a.sync_mode, a.max_frame_latency, a.capture_api, a.queue_target, a.gpu_id,
                 a.clip_cursor ? 1 : 0, Ls3Active() ? 1 : 0, Ls2Active() ? 1 : 0, (Lsfg4Active() && !Lsfg5Active()) ? 1 : 0,
                 Lsfg5Active() ? 1 : 0);
    LogMessage(L"INFO", L"%ls", line);
    char utf8[512]{};
    WideCharToMultiByte(CP_UTF8, 0, line, -1, utf8, sizeof(utf8), nullptr, nullptr);
    Telemetry::Instance().NoteSettings(utf8);
}

bool IsGamePointCursorLock(const RECT& cur, const RECT& req, const RECT& vs) {
    const LONG cw = cur.right - cur.left, ch = cur.bottom - cur.top;
    const bool unclipped = cur.left <= vs.left && cur.top <= vs.top && cur.right >= vs.right && cur.bottom >= vs.bottom;
    if (unclipped || cw <= 0 || ch <= 0) {
        return false;
    }
    const bool point_lock = cw <= 16 && ch <= 16;
    const bool inside = cur.left >= req.left && cur.top >= req.top && cur.right <= req.right && cur.bottom <= req.bottom;
    return point_lock && inside;
}

namespace {

BOOL WINAPI Hooked_ClipCursor(const RECT* rect) {
    PFN_ClipCursor real = g_orig_ClipCursor ? g_orig_ClipCursor : &ClipCursor;
    if (rect && ModHooks::Instance().Config().preserve_game_cursor_lock) {
        RECT cur{};
        if (GetClipCursor(&cur)) {
            const RECT vs{GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN),
                          GetSystemMetrics(SM_XVIRTUALSCREEN) + GetSystemMetrics(SM_CXVIRTUALSCREEN),
                          GetSystemMetrics(SM_YVIRTUALSCREEN) + GetSystemMetrics(SM_CYVIRTUALSCREEN)};
            if (IsGamePointCursorLock(cur, *rect, vs)) {
                return TRUE; // the game holds a point lock: do not replace it with the scaled rect
            }
        }
    }
    return real(rect);
}

} // namespace

bool ModHooks::InstallModuleHooks(HMODULE target_module) {
    if (!target_module) {
        return false;
    }
    ScanLosslessModuleResources(target_module);
    bool ok = PatchIatEntry(
        target_module,
        "d3d11.dll",
        "D3D11CreateDevice",
        reinterpret_cast<void*>(&ModHooks::Hooked_D3D11CreateDevice),
        reinterpret_cast<void**>(&g_orig_D3D11CreateDevice));
    const bool delay_ok = !ok && PatchDelayIatEntry(
        target_module,
        "d3d11.dll",
        "D3D11CreateDevice",
        reinterpret_cast<void*>(&ModHooks::Hooked_D3D11CreateDevice),
        reinterpret_cast<void**>(&g_orig_D3D11CreateDevice));
    ok = ok || delay_ok;
    const bool clip_ok = PatchIatEntry(target_module, "USER32.dll", "ClipCursor",
                                       reinterpret_cast<void*>(&Hooked_ClipCursor),
                                       reinterpret_cast<void**>(&g_orig_ClipCursor));
    LogMessage(clip_ok ? L"INFO" : L"WARN", L"IAT hook Lossless.dll!ClipCursor (preserve game cursor lock) -> %ls",
               clip_ok ? L"OK" : L"NOT FOUND");
    LogMessage(ok ? L"INFO" : L"WARN", L"%ls hook Lossless.dll!D3D11CreateDevice -> %ls",
               delay_ok ? L"Delay-IAT" : L"IAT",
               ok ? L"OK" : L"NOT FOUND");
    return ok;
}

bool ModHooks::AttachToDevice(ID3D11Device* device, ID3D11DeviceContext* context) {
    if (!device || !initialized_) {
        return false;
    }

    // Lossless.dll may own more than one device (cross-adapter DXGI capture), so nothing is
    // invalidated here: caches are keyed per device and pipelines re-bind lazily to the device
    // of the context that actually dispatches.
    current_device_.store(device, std::memory_order_release);
    std::wstring adapter_name = L"unknown adapter";
    uint32_t vendor_id = 0;
    {
        Microsoft::WRL::ComPtr<IDXGIDevice> dxgi;
        Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC desc{};
        if (SUCCEEDED(device->QueryInterface(IID_IDXGIDevice, reinterpret_cast<void**>(dxgi.GetAddressOf()))) &&
            SUCCEEDED(dxgi->GetAdapter(adapter.GetAddressOf())) && SUCCEEDED(adapter->GetDesc(&desc))) {
            adapter_name = desc.Description;
            vendor_id = desc.VendorId;
            Telemetry::Instance().SetAdapterDescription(desc.Description);
            LogMessage(L"INFO", L"D3D11 device on adapter: %ls (vendor 0x%04X, %llu MB dedicated)", desc.Description,
                       desc.VendorId, static_cast<unsigned long long>(desc.DedicatedVideoMemory >> 20));
            if (vendor_id == 0x8086) {
                // Intel iGPU drives the panel on Optimus laptops: keep its DXGI queue as short as
                // the configured MaxFrameLatency (min 1), as the Steam build does.
                Microsoft::WRL::ComPtr<IDXGIDevice1> dxgi1;
                const UINT latency = std::max<UINT>(1u, config_.max_frame_latency);
                if (SUCCEEDED(dxgi.As(&dxgi1)) && SUCCEEDED(dxgi1->SetMaximumFrameLatency(latency))) {
                    LogMessage(L"INFO", L"Intel Iris Xe: SetMaximumFrameLatency(%u) applied.", latency);
                }
            }
        }
    }

    void** dev_vtbl = *reinterpret_cast<void***>(device);
    PatchVtableSlot(dev_vtbl, kSlotDevCreateBuffer, reinterpret_cast<void*>(&Hooked_CreateBuffer),
                    reinterpret_cast<void**>(&g_orig_CreateBuffer));
    PatchVtableSlot(dev_vtbl, kSlotDevCreateShaderResourceView, reinterpret_cast<void*>(&Hooked_CreateShaderResourceView),
                    reinterpret_cast<void**>(&g_orig_CreateSRV));
    PatchVtableSlot(dev_vtbl, kSlotDevCreateComputeShader, reinterpret_cast<void*>(&Hooked_CreateComputeShader),
                    reinterpret_cast<void**>(&g_orig_CreateComputeShader));
    PatchVtableSlot(dev_vtbl, kSlotDevCheckFeatureSupport, reinterpret_cast<void*>(&Hooked_CheckFeatureSupport),
                    reinterpret_cast<void**>(&g_orig_CheckFeatureSupport));

    const bool explicit_context = context != nullptr;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> imm_ctx;
    if (!context) {
        device->GetImmediateContext(imm_ctx.GetAddressOf());
        context = imm_ctx.Get();
    }
    if (context) {
        std::vector<TrackedDevice> released; // destroyed after the lock is dropped
        size_t tracked = 0;
        {
            std::unique_lock lock(reassert_mutex_);
            PruneReleasedDevicesLocked(device, released);
            auto it = std::find_if(tracked_devices_.begin(), tracked_devices_.end(),
                                   [&](const TrackedDevice& td) { return td.device.Get() == device; });
            if (it == tracked_devices_.end()) {
                it = tracked_devices_.emplace(tracked_devices_.end());
                it->device = device;
            }
            it->context = context;
            it->explicit_context = it->explicit_context || explicit_context;
            it->adapter = adapter_name;
            it->vendor_id = vendor_id;
            tracked = tracked_devices_.size();
        }
        ReassertHooks();
        LogMessage(L"INFO", L"Hooks armed on %ls (context %p); tracking %zu device(s)", adapter_name.c_str(),
                   static_cast<void*>(context), tracked);
    }

    // Also attach DXGI factory CreateSwapChainForHwnd if retrievable via IDXGIDevice
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_dev;
    if (SUCCEEDED(device->QueryInterface(IID_IDXGIDevice, reinterpret_cast<void**>(dxgi_dev.GetAddressOf())))) {
        Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(dxgi_dev->GetAdapter(adapter.GetAddressOf()))) {
            Microsoft::WRL::ComPtr<IDXGIFactory2> factory2;
            if (SUCCEEDED(adapter->GetParent(IID_IDXGIFactory2, reinterpret_cast<void**>(factory2.GetAddressOf())))) {
                void** fac_vtbl = *reinterpret_cast<void***>(factory2.Get());
                PatchVtableSlot(fac_vtbl, kSlotFactory2CreateSwapChainHwnd,
                                reinterpret_cast<void*>(&Hooked_CreateSwapChainForHwnd),
                                reinterpret_cast<void**>(&g_orig_CreateSwapChainForHwnd));
            }
        }
    }

    if (config_.Ls2Possible() && ls2_) {
        ScopedFlag guard(t_in_internal_d3d);
        ls2_->InitializeDevice(device, config_.shader_directory);
    }
    if (config_.Ls3Possible() && ls3_) {
        // Lazy: every D3D11CreateDevice used to rebuild LS3 here, and the next P1 on the real device
        // rebuilt it again (55 rebuilds in one game session). LS3 now builds on its dispatching device.
        ls3_->SetShaderDirectory(config_.shader_directory);
    }
    if (config_.Lsfg4Possible() && lsfg4_) {
        ScopedFlag guard(t_in_internal_d3d);
        lsfg4_->InitializeDevice(device, config_.shader_directory);
    }
    return true;
}

bool ModHooks::AttachToSwapChain(IDXGISwapChain* swapchain) {
    if (!swapchain || !initialized_) {
        return false;
    }
    void** sc_vtbl = *reinterpret_cast<void***>(swapchain);
    const bool ok = PatchVtableSlot(
        sc_vtbl, kSlotSwapChainPresent,
        reinterpret_cast<void*>(&Hooked_Present),
        reinterpret_cast<void**>(&g_orig_Present));
    if (capture_) {
        capture_->RegisterSwapChain(swapchain);
    }
    return ok;
}

const TrackedShader* ModHooks::LookupShader(ID3D11ComputeShader* cs) const {
    if (!cs) {
        return nullptr;
    }
    std::shared_lock lock(shader_mutex_);
    auto it = tracked_shaders_.find(cs);
    return (it != tracked_shaders_.end()) ? &it->second : nullptr;
}

const KnownShaderEntry* ModHooks::LookupShaderEntry(ID3D11ComputeShader* cs) const {
    if (!cs) {
        return nullptr;
    }
    std::shared_lock lock(shader_mutex_);
    auto it = tracked_shaders_.find(cs);
    return (it != tracked_shaders_.end()) ? it->second.entry : nullptr; // entries point into static/stable tables
}

void ModHooks::RegisterShader(ID3D11ComputeShader* cs, TrackedShader info) {
    if (!cs) {
        return;
    }
    std::unique_lock lock(shader_mutex_);
    tracked_shaders_[cs] = std::move(info);
}

void ModHooks::ForgetShader(ID3D11ComputeShader* cs) {
    if (!cs) {
        return;
    }
    std::unique_lock lock(shader_mutex_);
    tracked_shaders_.erase(cs);
}

void ModHooks::UnregisterDeviceState(ID3D11Device* device) {
    (void)device;
    std::unique_lock lock(shader_mutex_);
    tracked_shaders_.clear();
}

namespace {

// Compiled-bytecode cache. D3DCompile at O3 costs ~0.9 s for the five LS2/LSFG4 entry points;
// without a cache that cost hit every scaling activation and every lazy re-bind to a new device
// (on the render thread: a visible hitch). Key = SHA-256(source bytes, entry, flags, version).
std::mutex g_blob_mutex;
std::unordered_map<std::string, std::vector<uint8_t>> g_blob_cache;

std::wstring ShaderCacheDir() {
    wchar_t buf[MAX_PATH]{};
    if (GetEnvironmentVariableW(L"LS2LSFG4_DATA_DIR", buf, MAX_PATH) > 0) {
        return std::wstring(buf) + L"\\shadercache";
    }
    if (GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH) > 0) {
        return std::wstring(buf) + L"\\LS2LSFG4\\shadercache";
    }
    return L"";
}

bool ReadWholeFile(const std::wstring& path, std::vector<uint8_t>& out) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) && size.QuadPart > 0 && size.QuadPart < (64LL << 20);
    if (ok) {
        out.resize(static_cast<size_t>(size.QuadPart));
        DWORD read = 0;
        ok = ReadFile(h, out.data(), static_cast<DWORD>(out.size()), &read, nullptr) && read == out.size();
    }
    CloseHandle(h);
    return ok;
}

void WriteWholeFileAtomic(const std::wstring& path, const void* data, size_t size) {
    const std::wstring tmp = path + L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD written = 0;
    const bool ok = WriteFile(h, data, static_cast<DWORD>(size), &written, nullptr) && written == size;
    CloseHandle(h);
    if (ok) MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
    else DeleteFileW(tmp.c_str());
}

// D3DCompile with a memory + on-disk cache. Key = SHA-256(source, entry, profile, flags, tag).
HRESULT CompileCachedHlslBlob(const std::vector<uint8_t>& source, const char* source_name, const char* entry_point,
                              const char* cache_tag, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (source.empty()) {
        return E_INVALIDARG;
    }
    const UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS;
    std::vector<uint8_t> keyed(source);
    const std::string suffix = std::string("|") + entry_point + "|cs_5_0|" + std::to_string(flags) + "|" + cache_tag;
    keyed.insert(keyed.end(), suffix.begin(), suffix.end());
    const std::string key = Sha256ToHex(ComputeSha256(keyed));

    {
        std::lock_guard lock(g_blob_mutex);
        auto it = g_blob_cache.find(key);
        if (it != g_blob_cache.end()) {
            out_blob = it->second;
            return S_OK;
        }
    }

    const std::wstring dir = ShaderCacheDir();
    const std::wstring cso = dir.empty() ? L"" : dir + L"\\" + std::wstring(key.begin(), key.end()) + L".cso";
    std::vector<uint8_t> blob;
    if (!cso.empty() && ReadWholeFile(cso, blob) && IsValidDxbcHeader(blob)) {
        std::lock_guard lock(g_blob_mutex);
        g_blob_cache[key] = blob;
        out_blob = std::move(blob);
        return S_OK;
    }

    Microsoft::WRL::ComPtr<ID3DBlob> code, errors;
    HRESULT hr = D3DCompile(source.data(), source.size(), source_name, nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                            entry_point, "cs_5_0", flags, 0, code.GetAddressOf(), errors.GetAddressOf());
    if (FAILED(hr)) {
        if (errors && errors->GetBufferPointer()) {
            LogMessage(L"ERR", L"HLSL compile failed (%S): %S", entry_point,
                       static_cast<const char*>(errors->GetBufferPointer()));
        }
        // A compiler warning must not switch the whole mod off for the user: retry once without
        // WARNINGS_ARE_ERRORS (real errors still fail) and keep the warning in mod.log.
        code.Reset();
        errors.Reset();
        hr = D3DCompile(source.data(), source.size(), source_name, nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                        entry_point, "cs_5_0", flags & ~D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, code.GetAddressOf(),
                        errors.GetAddressOf());
        if (FAILED(hr)) {
            return hr;
        }
        LogMessage(L"WARN", L"HLSL %S compiled only with warnings allowed; it runs, see the error above.", entry_point);
    }
    const auto* bytes = static_cast<const uint8_t*>(code->GetBufferPointer());
    out_blob.assign(bytes, bytes + code->GetBufferSize());
    if (!cso.empty()) {
        CreateDirectoryW(dir.substr(0, dir.find_last_of(L'\\')).c_str(), nullptr);
        CreateDirectoryW(dir.c_str(), nullptr);
        WriteWholeFileAtomic(cso, out_blob.data(), out_blob.size());
    }
    std::lock_guard lock(g_blob_mutex);
    g_blob_cache[key] = out_blob;
    return S_OK;
}

} // namespace

HRESULT ModHooks::CompileComputeShaderFromFile(
    ID3D11Device* device,
    const wchar_t* file_path,
    const char* entry_point,
    const D3D_SHADER_MACRO* defines,
    ID3D11ComputeShader** out_shader) {
    if (!device || !file_path || !entry_point || !out_shader) {
        return E_INVALIDARG;
    }
    auto create = [&](const void* code, size_t size) -> HRESULT {
        ScopedFlag guard(t_in_internal_d3d);
        if (g_orig_CreateComputeShader) {
            return g_orig_CreateComputeShader(device, code, size, nullptr, out_shader);
        }
        return device->CreateComputeShader(code, size, nullptr, out_shader);
    };

    std::vector<uint8_t> source;
    if (defines != nullptr || !ReadWholeFile(file_path, source)) {
        // Uncacheable request (or unreadable file): plain compile.
        const UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS;
        Microsoft::WRL::ComPtr<ID3DBlob> code, errors;
        HRESULT hr = D3DCompileFromFile(file_path, defines, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry_point,
                                        "cs_5_0", flags, 0, code.GetAddressOf(), errors.GetAddressOf());
        if (FAILED(hr)) {
            if (errors && errors->GetBufferPointer()) {
                LogMessage(L"ERR", L"HLSL compile failed (%S): %S", entry_point,
                           static_cast<const char*>(errors->GetBufferPointer()));
            }
            code.Reset();
            errors.Reset();
            hr = D3DCompileFromFile(file_path, defines, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry_point, "cs_5_0",
                                    flags & ~D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, code.GetAddressOf(), errors.GetAddressOf());
            if (FAILED(hr)) {
                return hr;
            }
            LogMessage(L"WARN", L"HLSL %S compiled only with warnings allowed; it runs, see the error above.", entry_point);
        }
        return create(code->GetBufferPointer(), code->GetBufferSize());
    }
    char narrow_path[MAX_PATH * 2]{};
    WideCharToMultiByte(CP_ACP, 0, file_path, -1, narrow_path, sizeof(narrow_path), nullptr, nullptr);
    std::vector<uint8_t> blob;
    const HRESULT hr = CompileCachedHlslBlob(source, narrow_path, entry_point, "lsmod-cache-v1", blob);
    if (FAILED(hr)) {
        return hr;
    }
    return create(blob.data(), blob.size());
}

uint32_t ModHooks::DeviceVendorId(ID3D11Device* device) {
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi;
    Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    if (device && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(dxgi.GetAddressOf()))) &&
        SUCCEEDED(dxgi->GetAdapter(adapter.GetAddressOf())) && SUCCEEDED(adapter->GetDesc(&desc))) {
        return desc.VendorId;
    }
    return 0;
}

HRESULT WINAPI ModHooks::Hooked_D3D11CreateDevice(
    IDXGIAdapter* pAdapter,
    D3D_DRIVER_TYPE DriverType,
    HMODULE Software,
    UINT Flags,
    const D3D_FEATURE_LEVEL* pFeatureLevels,
    UINT FeatureLevels,
    UINT SDKVersion,
    ID3D11Device** ppDevice,
    D3D_FEATURE_LEVEL* pFeatureLevel,
    ID3D11DeviceContext** ppImmediateContext) {
    PFN_D3D11CreateDevice real_fn = g_orig_D3D11CreateDevice ? g_orig_D3D11CreateDevice : &D3D11CreateDevice;
    HRESULT hr = real_fn(
        pAdapter, DriverType, Software, Flags, pFeatureLevels, FeatureLevels,
        SDKVersion, ppDevice, pFeatureLevel, ppImmediateContext);
    if (SUCCEEDED(hr) && ppDevice && *ppDevice) {
        ModHooks::Instance().AttachToDevice(
            *ppDevice, ppImmediateContext ? *ppImmediateContext : nullptr);
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_CreateComputeShader(
    ID3D11Device* self,
    const void* pShaderBytecode,
    SIZE_T BytecodeLength,
    ID3D11ClassLinkage* pClassLinkage,
    ID3D11ComputeShader** ppComputeShader) {
    PFN_CreateComputeShader orig = OrigFor(self, kSlotDevCreateComputeShader, g_orig_CreateComputeShader);
    if (!orig) {
        return E_FAIL;
    }
    const bool track = !t_in_internal_d3d && ppComputeShader && pShaderBytecode && BytecodeLength > 0;
    std::span<const uint8_t> bytes;
    const KnownShaderEntry* entry = nullptr;
    if (track) {
        bytes = std::span<const uint8_t>(static_cast<const uint8_t*>(pShaderBytecode), BytecodeLength);
        entry = ClassifyDxbcShader(bytes);
    }

    // Steam build: with LS2 active, LS1 Balanced passes are swapped for min16float rebuilds made
    // from their own weights (P1 everywhere, P2/P3 on Intel). Any failure keeps the original.
    HRESULT hr = E_FAIL;
    bool rewritten = false;
    ModHooks& hooks = ModHooks::Instance();
    if (entry && !pClassLinkage && hooks.RewritesLs1Shaders() &&
        (entry->role == ShaderRole::LS1_Balanced_P1 || entry->role == ShaderRole::LS1_Balanced_P2 ||
         entry->role == ShaderRole::LS1_Balanced_P3)) {
        const uint32_t vendor = DeviceVendorId(self);
        std::string hlsl, entry_point;
        std::vector<uint8_t> blob;
        if (TryGenerateLs1BalancedHlsl(entry->role, bytes, vendor == 0x8086, hlsl, entry_point) &&
            SUCCEEDED(CompileCachedHlslBlob(std::vector<uint8_t>(hlsl.begin(), hlsl.end()), "rewriter.hlsl",
                                            entry_point.c_str(), "lsmod-cache-v2", blob)) &&
            !blob.empty()) {
            hr = orig(self, blob.data(), blob.size(), nullptr, ppComputeShader);
            if (SUCCEEDED(hr) && *ppComputeShader) {
                rewritten = true;
                hooks.shader_rewrite_count_.fetch_add(1, std::memory_order_relaxed);
                LogMessage(L"INFO", L"Shader rewrite -> %S (id=%u, vendor=0x%04X)", entry_point.c_str(),
                           static_cast<unsigned>(entry->resource_id), vendor);
            }
        }
    }
    if (!rewritten) {
        hr = orig(self, pShaderBytecode, BytecodeLength, pClassLinkage, ppComputeShader);
    }

    if (SUCCEEDED(hr) && track && *ppComputeShader) {
        if (entry) {
            TrackedShader ts{};
            ts.entry = entry;
            ts.sha256 = Sha256ToHex(ComputeSha256(bytes));
            ModHooks::Instance().RegisterShader(*ppComputeShader, std::move(ts));
        } else {
            // A released tracked shader's address can be reused by an unrelated shader: forget it.
            ModHooks::Instance().ForgetShader(*ppComputeShader);
        }
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_CreateBuffer(
    ID3D11Device* self,
    const D3D11_BUFFER_DESC* pDesc,
    const D3D11_SUBRESOURCE_DATA* pInitialData,
    ID3D11Buffer** ppBuffer) {
    ModHooks& hooks = ModHooks::Instance();
    if (!t_in_internal_d3d) {
        hooks.ReassertHooks(); // LSFG3 creates CBs every generated frame
    }
    if (!t_in_internal_d3d &&
        hooks.lsfg4_ &&
        hooks.Lsfg4Active() &&
        GetCurrentThreadId() == g_render_thread_id.load(std::memory_order_relaxed)) {
        ScopedFlag guard(t_in_internal_d3d);
        if (hooks.lsfg4_->TryReuseDynamicConstantBuffer(self, pDesc, pInitialData, ppBuffer)) {
            return S_OK;
        }
    }
    PFN_CreateBuffer orig = OrigFor(self, kSlotDevCreateBuffer, g_orig_CreateBuffer);
    return orig ? orig(self, pDesc, pInitialData, ppBuffer) : E_FAIL;
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_CreateShaderResourceView(
    ID3D11Device* self,
    ID3D11Resource* pResource,
    const D3D11_SHADER_RESOURCE_VIEW_DESC* pDesc,
    ID3D11ShaderResourceView** ppSRView) {
    ModHooks& hooks = ModHooks::Instance();
    if (!t_in_internal_d3d) {
        hooks.ReassertHooks(); // DD/WGC AcquireFrame creates an SRV every captured frame
        Telemetry::Instance().OnCaptureSrv();
    }
    if (!t_in_internal_d3d && hooks.capture_ && hooks.config_.enable_capture_opt) {
        ScopedFlag guard(t_in_internal_d3d);
        return hooks.capture_->GetOrCreateCachedSrv(self, pResource, pDesc, ppSRView);
    }
    PFN_CreateSRV orig = OrigFor(self, kSlotDevCreateShaderResourceView, g_orig_CreateSRV);
    return orig ? orig(self, pResource, pDesc, ppSRView) : E_FAIL;
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_CheckFeatureSupport(
    ID3D11Device* self,
    D3D11_FEATURE Feature,
    void* pFeatureSupportData,
    UINT FeatureSupportDataSize) {
    PFN_CheckFeatureSupport orig = OrigFor(self, kSlotDevCheckFeatureSupport, g_orig_CheckFeatureSupport);
    HRESULT hr = orig ? orig(self, Feature, pFeatureSupportData, FeatureSupportDataSize) : E_FAIL;

    if (SUCCEEDED(hr) &&
        ModHooks::Instance().config_.force_min16f_nvidia &&
        Feature == D3D11_FEATURE_SHADER_MIN_PRECISION_SUPPORT &&
        pFeatureSupportData &&
        FeatureSupportDataSize >= sizeof(D3D11_FEATURE_DATA_SHADER_MIN_PRECISION_SUPPORT)) {
        auto* data = static_cast<D3D11_FEATURE_DATA_SHADER_MIN_PRECISION_SUPPORT*>(pFeatureSupportData);
        if ((data->AllOtherShaderStagesMinPrecision & D3D11_SHADER_MIN_PRECISION_16_BIT) == 0) {
            data->AllOtherShaderStagesMinPrecision |= D3D11_SHADER_MIN_PRECISION_16_BIT;
        }
    }
    return hr;
}

void STDMETHODCALLTYPE ModHooks::Hooked_CSSetShader(
    ID3D11DeviceContext* self,
    ID3D11ComputeShader* pComputeShader,
    ID3D11ClassInstance* const* ppClassInstances,
    UINT NumClassInstances) {
    if (!t_in_internal_d3d && self) {
        std::unique_lock lock(ModHooks::Instance().ctx_mutex_);
        ModHooks::Instance().active_cs_[self] = pComputeShader;
    }
    if (PFN_CSSetShader orig = OrigFor(self, kSlotCtxCSSetShader, g_orig_CSSetShader)) {
        orig(self, pComputeShader, ppClassInstances, NumClassInstances);
        RearmContextHooks(self);
    }
}

void STDMETHODCALLTYPE ModHooks::Hooked_Flush(ID3D11DeviceContext* self) {
    if (!self) {
        return;
    }
    if (!t_in_internal_d3d) {
        Telemetry::Instance().OnFlush(self);
    }
    if (PFN_Flush orig = OrigFor(self, kSlotCtxFlush, g_orig_Flush)) {
        orig(self);
        RearmContextHooks(self);
    }
}

void STDMETHODCALLTYPE ModHooks::Hooked_Dispatch(
    ID3D11DeviceContext* self,
    UINT ThreadGroupCountX,
    UINT ThreadGroupCountY,
    UINT ThreadGroupCountZ) {
    SlotOriginal* slot = self ? FindSlotEntry(*reinterpret_cast<void***>(self), kSlotCtxDispatch) : nullptr;
    if (!t_in_internal_d3d && self) {
        g_render_thread_id.store(GetCurrentThreadId(), std::memory_order_relaxed);
        if (slot) {
            slot->hooked.fetch_add(1, std::memory_order_relaxed);
        }
        Telemetry::Instance().OnDispatch(self);

        ID3D11ComputeShader* bound_cs = nullptr;
        {
            std::shared_lock lock(ModHooks::Instance().ctx_mutex_);
            auto it = ModHooks::Instance().active_cs_.find(self);
            if (it != ModHooks::Instance().active_cs_.end()) {
                bound_cs = it->second;
            }
        }
        if (!bound_cs) {
            Microsoft::WRL::ComPtr<ID3D11ComputeShader> queried;
            self->CSGetShader(queried.GetAddressOf(), nullptr, nullptr);
            bound_cs = queried.Get();
        }

        ModHooks& hooks = ModHooks::Instance();
        if (const KnownShaderEntry* entry = hooks.LookupShaderEntry(bound_cs)) {
            ScopedFlag guard(t_in_internal_d3d);
            TrackedShader ts{};
            ts.entry = entry;
            // One LSFG synthesis dispatch per generated frame: tells LS3 the next upscaled frame is an
            // LSFG sub-frame (read-only hint; LSFG itself is routed below as before).
            if (entry->role == ShaderRole::LSFG3_Shared_WarpSynth && hooks.ls3_ && hooks.Ls3Active()) {
                hooks.ls3_->NoteSynthesisDispatch(hooks.Lsfg4Active());
            }
            // LS3 owns every LS1 dispatch while active: if it declines (not ready), vanilla LS1 runs,
            // never LS2.
            const bool handled =
                hooks.RoutesToLs3(entry->role)
                    ? (hooks.ls3_ &&
                       hooks.ls3_->TryInterceptDispatch(self, ts, ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ))
                    : ((hooks.ls2_ && hooks.Ls2Active() &&
                        hooks.ls2_->TryInterceptDispatch(self, ts, ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ)) ||
                       (hooks.lsfg4_ && hooks.Lsfg4Active() &&
                        hooks.lsfg4_->TryInterceptDispatch(self, ts, ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ)));
            if (handled) {
                if (slot) {
                    slot->intercepted.fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }
    }

    PFN_Dispatch orig = (slot && slot->original.load(std::memory_order_acquire))
        ? reinterpret_cast<PFN_Dispatch>(slot->original.load(std::memory_order_acquire))
        : g_orig_Dispatch;
    if (orig) {
        orig(self, ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ);
        RearmContextHooks(self);
    }
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_CreateSwapChainForHwnd(
    IDXGIFactory2* self,
    IUnknown* pDevice,
    HWND hWnd,
    const DXGI_SWAP_CHAIN_DESC1* pDesc,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
    IDXGIOutput* pRestrictToOutput,
    IDXGISwapChain1** ppSwapChain) {
    ModHooks& hooks = ModHooks::Instance();
    DXGI_SWAP_CHAIN_DESC1 modified{};
    const DXGI_SWAP_CHAIN_DESC1* effective_desc = pDesc;
    if (pDesc && hooks.capture_) {
        modified = *pDesc;
        hooks.capture_->UpgradeSwapChainDesc(&modified);
        effective_desc = &modified;
    }

    HRESULT hr = g_orig_CreateSwapChainForHwnd
        ? g_orig_CreateSwapChainForHwnd(self, pDevice, hWnd, effective_desc, pFullscreenDesc, pRestrictToOutput, ppSwapChain)
        : E_FAIL;

    if (SUCCEEDED(hr) && ppSwapChain && *ppSwapChain) {
        hooks.AttachToSwapChain(*ppSwapChain);
    }
    return hr;
}

HRESULT STDMETHODCALLTYPE ModHooks::Hooked_Present(
    IDXGISwapChain* self,
    UINT SyncInterval,
    UINT Flags) {
    g_render_thread_id.store(GetCurrentThreadId(), std::memory_order_relaxed);
    ModHooks& hooks = ModHooks::Instance();
    hooks.ReassertHooks(); // every presented frame
    // V1 blocked up to 50 ms on the latency waitable AFTER every Present. That wait shifted every
    // frame that Effect::WaitFramePacingTimer (0x180014b80) had just paced, producing sudden
    // cadence hitches and a latency that drifted with the DXGI queue. The waitable path is now
    // opt-in and, when enabled, throttles BEFORE Present with a short bounded timeout instead.
    if (hooks.capture_ && hooks.config_.enable_waitable_swapchain) {
        hooks.capture_->WaitOnSwapChainLatency(self, 8);
    }
    Telemetry& tel = Telemetry::Instance();
    if (!tel.Enabled()) {
        return g_orig_Present ? g_orig_Present(self, SyncInterval, Flags) : E_FAIL;
    }
    // Telemetry follows the device that owns this swap chain (LS may own several devices).
    Microsoft::WRL::ComPtr<ID3D11Device> sc_device;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> sc_context;
    if (SUCCEEDED(self->GetDevice(IID_PPV_ARGS(sc_device.GetAddressOf()))) && sc_device) {
        sc_device->GetImmediateContext(sc_context.GetAddressOf());
    }
    tel.BeforePresent(sc_context.Get());
    LARGE_INTEGER t0{}, t1{};
    QueryPerformanceCounter(&t0);
    const HRESULT hr = g_orig_Present ? g_orig_Present(self, SyncInterval, Flags) : E_FAIL;
    QueryPerformanceCounter(&t1);
    tel.SetCounters(hooks.ls2_ ? hooks.ls2_->ReconstructCount() : 0,
                    hooks.lsfg4_ ? hooks.lsfg4_->SynthesisDispatchCount() : 0,
                    hooks.ActiveVariantBits(),
                    HookedDispatchCount(sc_context.Get()),
                    InterceptedDispatchCount(sc_context.Get()));
    tel.AfterPresent(t0.QuadPart, t1.QuadPart);
    return hr;
}

} // namespace lsmod
