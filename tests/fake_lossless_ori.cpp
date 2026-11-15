// Test double for Lossless_ori.dll: exports the same 11 cdecl entry points that
// LosslessScaling.dll P/Invokes (REA-verified signatures) and records ApplySettings' arguments,
// so the proxy's ApplySettings thunk can be checked for bit-exact argument forwarding.
#include <windows.h>

#include <cstdint>
#include <cstring>

namespace {
int32_t g_last_apply[33] = {};
int g_apply_calls = 0;

int32_t AsBits(float f) {
    int32_t i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}
} // namespace

#define FAKE_EXPORT extern "C" __declspec(dllexport)

// bool parameters are marshalled by .NET as 4-byte Win32 BOOL.
FAKE_EXPORT void __cdecl ApplySettings(
    int32_t a1, int32_t a2, int32_t a3, int32_t a4, float a5, int32_t a6, int32_t a7, int32_t a8,
    int32_t a9, int32_t a10, int32_t a11, float a12, float a13, int32_t a14, int32_t a15, int32_t a16,
    int32_t a17, int32_t a18, int32_t a19, int32_t a20, int32_t a21, int32_t a22, int32_t a23, int32_t a24,
    int32_t a25, int32_t a26, int32_t a27, int32_t a28, int32_t a29, int32_t a30, int32_t a31, int32_t a32,
    int32_t a33) {
    const int32_t v[33] = {a1, a2, a3, a4, AsBits(a5), a6, a7, a8, a9, a10, a11, AsBits(a12), AsBits(a13),
                           a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28,
                           a29, a30, a31, a32, a33};
    std::memcpy(g_last_apply, v, sizeof(v));
    ++g_apply_calls;
}

FAKE_EXPORT int __cdecl FakeGetLastApply(int32_t* out33) {
    std::memcpy(out33, g_last_apply, sizeof(g_last_apply));
    return g_apply_calls;
}

FAKE_EXPORT BOOL __cdecl Activate(void*) { return TRUE; }
FAKE_EXPORT const wchar_t* __cdecl GetAdapterNames() { return L"FakeAdapter"; }
FAKE_EXPORT const wchar_t* __cdecl GetDisplayNames() { return L"FakeDisplay"; }
FAKE_EXPORT float __cdecl GetDwmRefreshRate() { return 60.0f; }
FAKE_EXPORT void* __cdecl GetForegroundWindowEx() { return nullptr; }
FAKE_EXPORT BOOL __cdecl Init(void*) { return TRUE; }
FAKE_EXPORT BOOL __cdecl IsWindowsBuildAtLeast(uint32_t build) { return build <= 26300 ? TRUE : FALSE; }
FAKE_EXPORT BOOL __cdecl SetDriverSettings() { return TRUE; }
FAKE_EXPORT BOOL __cdecl SetWindowsSettings(int32_t) { return TRUE; }
FAKE_EXPORT void __cdecl UnInit() {}
