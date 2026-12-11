#include "lossless_types.h"
#include "mod_hooks.h"

#include <shlwapi.h>

#include <dxgi.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

#ifdef LSMOD_BUILDING_DLL
#define LSMOD_EXPORT extern "C" __declspec(dllexport)
#else
#define LSMOD_EXPORT extern "C"
#endif

namespace {

constexpr const char* kProxyExportNames[11] = {
    "Activate",
    "ApplySettings",
    "GetAdapterNames",
    "GetDisplayNames",
    "GetDwmRefreshRate",
    "GetForegroundWindowEx",
    "Init",
    "IsWindowsBuildAtLeast",
    "SetDriverSettings",
    "SetWindowsSettings",
    "UnInit",
};

HMODULE g_self_module = nullptr;
HMODULE g_orig_lossless_dll = nullptr;
HANDLE  g_init_thread = nullptr;
std::atomic<bool> g_stop_worker{false};
std::once_flag g_init_once;
std::once_flag g_proxy_once;

std::wstring ResolveSelfDir(HMODULE mod) {
    wchar_t buf[MAX_PATH]{};
    if (mod && GetModuleFileNameW(mod, buf, MAX_PATH)) {
        PathRemoveFileSpecW(buf);
        return std::wstring(buf);
    }
    return L".";
}

bool IsSelfNamedLosslessDll(HMODULE mod) {
    wchar_t buf[MAX_PATH]{};
    if (!mod || !GetModuleFileNameW(mod, buf, MAX_PATH)) {
        return false;
    }
    const wchar_t* fname = PathFindFileNameW(buf);
    return fname && _wcsicmp(fname, L"Lossless.dll") == 0;
}

void EnsureModInitialized() {
    std::call_once(g_init_once, []() {
        const std::wstring ini_path = ResolveSelfDir(g_self_module) + L"\\ls2_lsfg4_mod.ini";
        const lsmod::ModConfig cfg = lsmod::LoadModConfigFromIni(ini_path);
        lsmod::ModHooks::Instance().Initialize(cfg, g_self_module);
    });
}

DWORD WINAPI InitWorkerProc(LPVOID param) {
    auto* mod = static_cast<HMODULE>(param);
    EnsureModInitialized();

    // When deployed as drop-in Lossless.dll proxy, hooks attach synchronously on ResolveLosslessExport.
    if (IsSelfNamedLosslessDll(mod)) {
        return 0;
    }

    // Injected mode: .NET 9 (LosslessScaling.dll) delay-loads Lossless.dll upon first P/Invoke.
    for (int attempt = 0; attempt < 300 && !g_stop_worker.load(std::memory_order_relaxed); ++attempt) {
        HMODULE lossless = GetModuleHandleW(L"Lossless.dll");
        if (lossless && lossless != mod) {
            lsmod::ModHooks::Instance().InstallModuleHooks(lossless);
            return 0;
        }
        Sleep(100);
    }
    if (!g_stop_worker.load(std::memory_order_relaxed)) {
        lsmod::LogMessage(L"WARN", L"Timed out waiting for Lossless.dll P/Invoke load.");
    }
    return 0;
}

} // namespace

extern "C" {
void* g_proxy_targets[11] = {};

void* ResolveLosslessExport(uint32_t index) {
    std::call_once(g_proxy_once, []() {
        EnsureModInitialized();
        static constexpr const wchar_t* kBackupNames[] = {
            L"Lossless_orig.dll",
            L"Lossless_ori.dll",
            L"Lossless.orig.dll",
            L"Lossless_backup.dll",
            L"Lossless_real.dll",
        };
        const std::wstring self_dir = ResolveSelfDir(g_self_module);
        for (const wchar_t* candidate : kBackupNames) {
            const std::wstring orig_path = self_dir + L"\\" + candidate;
            if (GetFileAttributesW(orig_path.c_str()) == INVALID_FILE_ATTRIBUTES) {
                continue;
            }
            g_orig_lossless_dll = LoadLibraryW(orig_path.c_str());
            if (g_orig_lossless_dll) {
                lsmod::LogMessage(L"INFO", L"Drop-in proxy loaded original DLL: %ls", orig_path.c_str());
                break;
            }
        }
        if (!g_orig_lossless_dll) {
            lsmod::LogMessage(L"ERR", L"Drop-in proxy failed finding Lossless_orig.dll / Lossless_ori.dll in %ls (err=%lu).",
                              self_dir.c_str(), GetLastError());
            return;
        }
        for (size_t i = 0; i < 11; ++i) {
            g_proxy_targets[i] = reinterpret_cast<void*>(
                GetProcAddress(g_orig_lossless_dll, kProxyExportNames[i]));
        }
        lsmod::ModHooks::Instance().InstallModuleHooks(g_orig_lossless_dll);
    });
    return (index < 11u) ? g_proxy_targets[index] : nullptr;
}
} // extern "C"

// Called by the ApplySettings thunk with ApplySettings' 3rd (scalingType) and 9th
// (frameGenerationType) arguments, before the call is forwarded unchanged to Lossless_ori.dll.
// Lossless_ori.dll!ApplySettings (0x18002be80, REA/Ghidra) only stores these into globals
// (DAT_1800505c0 / DAT_180050578), so choosing the LS2/LSFG4 variant here is race-free.
// regs = saved rcx, rdx, r8, r9 (args 1..4); entry_rsp = caller's stack at entry, so argument n
// (n >= 5) lives at entry_rsp[n]. On an Intel iGPU two stack arguments may be rewritten in place
// before the call is forwarded (frame generation size, MaxFrameLatency), as the Steam build does.
extern "C" void LsModPreApplySettings(const uint64_t* regs, uint64_t* entry_rsp) {
    EnsureModInitialized();
    lsmod::ApplySettingsArgs a{};
    auto i32 = [](uint64_t v) { return static_cast<int32_t>(v & 0xFFFFFFFFu); };
    auto f32 = [](uint64_t v) { float f; const uint32_t bits = static_cast<uint32_t>(v); std::memcpy(&f, &bits, 4); return f; };
    a.scaling_mode = i32(regs[0]);
    a.scaling_type = i32(regs[2]);
    a.scaling_subtype = i32(regs[3]);
    a.scale_factor = f32(entry_rsp[5]);
    a.sharpness = i32(entry_rsp[7]);
    a.frame_generation_type = i32(entry_rsp[9]);
    a.frame_generation_size = i32(entry_rsp[10]);
    a.frame_generation_mode = i32(entry_rsp[11]);
    a.frame_generation_multiplier = f32(entry_rsp[12]);
    a.frame_generation_target = f32(entry_rsp[13]);
    a.flow_scale = i32(entry_rsp[14]);
    a.clip_cursor = i32(entry_rsp[15]) != 0;
    a.sync_mode = i32(entry_rsp[19]);
    a.max_frame_latency = i32(entry_rsp[20]);
    a.capture_api = i32(entry_rsp[23]);
    a.queue_target = i32(entry_rsp[24]);
    a.gpu_id = i32(entry_rsp[26]);
    lsmod::ModHooks& hooks = lsmod::ModHooks::Instance();
    hooks.OnApplySettings(a);
    if ((!hooks.Ls2Active() && !hooks.Ls3Active() && !hooks.Lsfg4Active()) || a.gpu_id < 0) {
        return;
    }
    bool intel = false;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))) &&
        SUCCEEDED(factory->EnumAdapters1(static_cast<UINT>(a.gpu_id), adapter.GetAddressOf())) &&
        SUCCEEDED(adapter->GetDesc1(&desc))) {
        intel = desc.VendorId == 0x8086 && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0;
    }
    if (!intel) {
        return;
    }
    const lsmod::ModConfig& cfg = hooks.Config();
    auto set_i32 = [](uint64_t& slot, int32_t v) { slot = (slot & ~0xFFFFFFFFull) | static_cast<uint32_t>(v); };
    if (hooks.Lsfg4Active() && cfg.lsfg4_intel_performance_flow && a.frame_generation_size == 0) {
        set_i32(entry_rsp[10], 1);
        lsmod::LogMessage(L"INFO", L"Intel Iris Xe: forcing LSFG 3.1 Performance flow backbone (280..302) for LSFG 4.");
    }
    const int32_t target = static_cast<int32_t>(std::max<uint32_t>(1u, cfg.max_frame_latency));
    if (cfg.intel_clamp_latency && a.max_frame_latency <= 16 && target < a.max_frame_latency) {
        set_i32(entry_rsp[20], target);
        lsmod::LogMessage(L"INFO", L"Intel Iris Xe: clamping MaxFrameLatency %d -> %d.", a.max_frame_latency, target);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Preserves all x64 fastcall argument registers (rcx, rdx, r8, r9, xmm0..xmm3) on lazy init,
// then tail-jumps to the real Lossless_orig.dll export without touching stack arguments 5+.
__asm__(
    ".intel_syntax noprefix\n"
    ".macro DEFINE_LS_PROXY idx, name\n"
    ".text\n"
    ".globl \\name\n"
    ".def \\name; .scl 2; .type 32; .endef\n"
    "\\name:\n"
    "    mov eax, \\idx\n"
    "    lea r10, [rip + g_proxy_targets]\n"
    "    mov rax, qword ptr [r10 + rax*8]\n"
    "    test rax, rax\n"
    "    jz 1f\n"
    "    jmp rax\n"
    "1:\n"
    "    sub rsp, 136\n"
    "    mov qword ptr [rsp + 32], rcx\n"
    "    mov qword ptr [rsp + 40], rdx\n"
    "    mov qword ptr [rsp + 48], r8\n"
    "    mov qword ptr [rsp + 56], r9\n"
    "    movdqa xmmword ptr [rsp + 64], xmm0\n"
    "    movdqa xmmword ptr [rsp + 80], xmm1\n"
    "    movdqa xmmword ptr [rsp + 96], xmm2\n"
    "    movdqa xmmword ptr [rsp + 112], xmm3\n"
    "    mov ecx, \\idx\n"
    "    call ResolveLosslessExport\n"
    "    movdqa xmm3, xmmword ptr [rsp + 112]\n"
    "    movdqa xmm2, xmmword ptr [rsp + 96]\n"
    "    movdqa xmm1, xmmword ptr [rsp + 80]\n"
    "    movdqa xmm0, xmmword ptr [rsp + 64]\n"
    "    mov r9, qword ptr [rsp + 56]\n"
    "    mov r8, qword ptr [rsp + 48]\n"
    "    mov rdx, qword ptr [rsp + 40]\n"
    "    mov rcx, qword ptr [rsp + 32]\n"
    "    add rsp, 136\n"
    "    test rax, rax\n"
    "    jz 2f\n"
    "    jmp rax\n"
    "2:\n"
    "    xor eax, eax\n"
    "    ret\n"
    ".endm\n"
    "DEFINE_LS_PROXY 0,  Activate\n"
    "DEFINE_LS_PROXY 1,  LsProxy_ApplySettings_Forward\n"
    "DEFINE_LS_PROXY 2,  GetAdapterNames\n"
    "DEFINE_LS_PROXY 3,  GetDisplayNames\n"
    "DEFINE_LS_PROXY 4,  GetDwmRefreshRate\n"
    "DEFINE_LS_PROXY 5,  GetForegroundWindowEx\n"
    "DEFINE_LS_PROXY 6,  Init\n"
    "DEFINE_LS_PROXY 7,  IsWindowsBuildAtLeast\n"
    "DEFINE_LS_PROXY 8,  SetDriverSettings\n"
    "DEFINE_LS_PROXY 9,  SetWindowsSettings\n"
    "DEFINE_LS_PROXY 10, UnInit\n"
    // ApplySettings: 33 cdecl args (REA-verified: i4,i4,i4,i4,r4,bool,i4,bool,i4,...).
    // arg3 (scalingType) is in r8; arg9 (frameGenerationType) is at [entry_rsp + 9*8].
    // Every register and stack slot is restored before the tail-jump, so the ABI is untouched.
    ".text\n"
    ".globl ApplySettings\n"
    ".def ApplySettings; .scl 2; .type 32; .endef\n"
    "ApplySettings:\n"
    "    sub rsp, 136\n"
    "    mov qword ptr [rsp + 32], rcx\n"
    "    mov qword ptr [rsp + 40], rdx\n"
    "    mov qword ptr [rsp + 48], r8\n"
    "    mov qword ptr [rsp + 56], r9\n"
    "    movdqa xmmword ptr [rsp + 64], xmm0\n"
    "    movdqa xmmword ptr [rsp + 80], xmm1\n"
    "    movdqa xmmword ptr [rsp + 96], xmm2\n"
    "    movdqa xmmword ptr [rsp + 112], xmm3\n"
    "    lea rcx, [rsp + 32]\n"
    "    lea rdx, [rsp + 136]\n"
    "    call LsModPreApplySettings\n"
    "    movdqa xmm3, xmmword ptr [rsp + 112]\n"
    "    movdqa xmm2, xmmword ptr [rsp + 96]\n"
    "    movdqa xmm1, xmmword ptr [rsp + 80]\n"
    "    movdqa xmm0, xmmword ptr [rsp + 64]\n"
    "    mov r9, qword ptr [rsp + 56]\n"
    "    mov r8, qword ptr [rsp + 48]\n"
    "    mov rdx, qword ptr [rsp + 40]\n"
    "    mov rcx, qword ptr [rsp + 32]\n"
    "    add rsp, 136\n"
    "    jmp LsProxy_ApplySettings_Forward\n"
    ".att_syntax prefix\n"
);
#endif

LSMOD_EXPORT BOOL WINAPI LsModInitialize(HMODULE target_lossless_dll) {
    EnsureModInitialized();
    if (target_lossless_dll && target_lossless_dll != g_self_module) {
        return lsmod::ModHooks::Instance().InstallModuleHooks(target_lossless_dll) ? TRUE : FALSE;
    }
    if (g_orig_lossless_dll) {
        return lsmod::ModHooks::Instance().InstallModuleHooks(g_orig_lossless_dll) ? TRUE : FALSE;
    }
    if (HMODULE lossless = GetModuleHandleW(L"Lossless.dll")) {
        if (lossless != g_self_module) {
            return lsmod::ModHooks::Instance().InstallModuleHooks(lossless) ? TRUE : FALSE;
        }
    }
    return TRUE;
}

// ---- Managed UI bridge (LS2LSFG4.UiHook.dll startup hook) ----------------------------
// API version 2: LS2 / LSFG 4 exposed as separate UI options; 3: + LSFG 5 (variant bit 4).
LSMOD_EXPORT int __cdecl LsModGetApiVersion() {
    return 3;
}

// Additive export (older DLLs lack it; the UI hook then assumes LS2 + LSFG 4 [+ LSFG 5 on API v3]).
LSMOD_EXPORT uint32_t __cdecl LsModGetCapabilities() {
    return lsmod::kCapLs2 | lsmod::kCapLsfg4 | lsmod::kCapLsfg5 | lsmod::kCapLs3;
}

LSMOD_EXPORT void __cdecl LsModRegisterVariantResolver(lsmod::VariantResolverFn fn) {
    EnsureModInitialized();
    lsmod::ModHooks::Instance().SetVariantResolver(fn);
    lsmod::LogMessage(L"INFO", L"UI variant resolver %ls.", fn ? L"registered" : L"cleared");
}

LSMOD_EXPORT int __cdecl LsModGetActiveVariants() {
    return lsmod::ModHooks::Instance().ActiveVariantBits();
}

LSMOD_EXPORT void WINAPI LsModShutdown() {
    g_stop_worker.store(true, std::memory_order_relaxed);
    lsmod::ModHooks::Instance().Shutdown();
    if (g_orig_lossless_dll) {
        FreeLibrary(g_orig_lossless_dll);
        g_orig_lossless_dll = nullptr;
    }
}

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ul_reason_for_call, LPVOID lpReserved) {
    (void)lpReserved;
    switch (ul_reason_for_call) {
    case DLL_PROCESS_ATTACH:
        g_self_module = hModule;
        g_stop_worker.store(false, std::memory_order_relaxed);
        DisableThreadLibraryCalls(hModule);
        if (!IsSelfNamedLosslessDll(hModule)) {
            g_init_thread = CreateThread(nullptr, 0, InitWorkerProc, hModule, 0, nullptr);
        }
        break;
    case DLL_PROCESS_DETACH:
        g_stop_worker.store(true, std::memory_order_relaxed);
        if (g_init_thread) {
            WaitForSingleObject(g_init_thread, 2000);
            CloseHandle(g_init_thread);
            g_init_thread = nullptr;
        }
        lsmod::ModHooks::Instance().Shutdown();
        if (g_orig_lossless_dll && !lpReserved) {
            FreeLibrary(g_orig_lossless_dll);
            g_orig_lossless_dll = nullptr;
        }
        break;
    default:
        break;
    }
    return TRUE;
}
