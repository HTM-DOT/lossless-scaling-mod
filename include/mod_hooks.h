#pragma once

#include <d3d11_1.h>
#include <dxgi1_3.h>
#include <wrl/client.h>

#include <atomic>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "lossless_types.h"

namespace lsmod {

class LS2Pipeline;
class LS3Pipeline;
class LSFG4Pipeline;
class CaptureOptimizer;

// LosslessScaling.dll enum values verified via REA (UI.Profile+ScalingTypeEnum / FrameGenerationEnum)
inline constexpr int kScalingTypeLS1 = 1;
inline constexpr int kFrameGenLSFG3 = 1;

// Bits returned by the managed UI hook's resolver for the profile being applied.
inline constexpr int kVariantBitLs2 = 1;
inline constexpr int kVariantBitLsfg4 = 2;
inline constexpr int kVariantBitLsfg5 = 4;
inline constexpr int kVariantBitLs3 = 16;         // LS3 upscaler; wins over LS2 when both are set
inline constexpr int kVariantBitLs3ForceEco = 32; // reserved for ExposeTierEntries "LS3 (Eco)"

// Bits returned by LsModGetCapabilities(): which variants this DLL can run.
inline constexpr uint32_t kCapLs2 = 1u;
inline constexpr uint32_t kCapLsfg4 = 2u;
inline constexpr uint32_t kCapLsfg5 = 4u;
inline constexpr uint32_t kCapLs3 = 8u;

// cdecl callback registered by the managed startup hook (LS2LSFG4.UiHook.dll).
// Returns kVariantBit* flags for the profile currently being applied, or -1 if unknown.
using VariantResolverFn = int (__cdecl*)();

// Subset of the 33 ApplySettings arguments (REA-verified order) used for gating and telemetry.
struct ApplySettingsArgs {
    int scaling_mode = 0, scaling_type = 0, scaling_subtype = 0, sharpness = 0;
    float scale_factor = 0.0f;
    int frame_generation_type = 0, frame_generation_size = 0, frame_generation_mode = 0;
    float frame_generation_multiplier = 0.0f, frame_generation_target = 0.0f;
    int flow_scale = 0;
    bool clip_cursor = false;
    int sync_mode = 0, max_frame_latency = 0, capture_api = 0, queue_target = 0, gpu_id = 0;
};

struct DispatchSnapshot {
    ID3D11ComputeShader* shader = nullptr;
    ID3D11Buffer* cb0 = nullptr;
    ID3D11ShaderResourceView* srvs[12] = {};
    ID3D11UnorderedAccessView* uavs[8] = {};
    ID3D11SamplerState* samplers[4] = {};
};

// Central hook coordinator across Lossless.dll IAT (D3D11CreateDevice / DXGI)
// and D3D11/DXGI COM vtables.
class ModHooks {
public:
    static ModHooks& Instance();

    bool Initialize(const ModConfig& config, HMODULE self_module);
    void Shutdown();

    // Attach COM vtable hooks onto an externally created device/context/factory (also used in tests).
    bool AttachToDevice(ID3D11Device* device, ID3D11DeviceContext* context);
    bool AttachToSwapChain(IDXGISwapChain* swapchain);

    // Install IAT hooks into Lossless.dll if loaded in the host process.
    bool InstallModuleHooks(HMODULE target_module);

    const ModConfig& Config() const { return config_; }
    LS2Pipeline* LS2() const { return ls2_.get(); }
    LS3Pipeline* LS3() const { return ls3_.get(); }
    LSFG4Pipeline* LSFG4() const { return lsfg4_.get(); }
    CaptureOptimizer* Capture() const { return capture_.get(); }

    // ---- LS2 / LSFG 4 as separate options --------------------------------------------
    // Called from the ApplySettings proxy thunk (before forwarding to Lossless_ori.dll).
    void OnApplySettings(int scaling_type, int frame_generation_type);
    void OnApplySettings(const ApplySettingsArgs& args);
    void SetVariantResolver(VariantResolverFn fn) { resolver_.store(fn, std::memory_order_release); }
    bool HasVariantResolver() const { return resolver_.load(std::memory_order_acquire) != nullptr; }
    bool Ls2Active() const { return ls2_active_.load(std::memory_order_acquire); }
    // True while LS3 replaces LS1 (LS2 is then always off).
    bool Ls3Active() const { return ls3_active_.load(std::memory_order_acquire); }
    // LS1 dispatches (141..161) go to LS3 alone, never on to LS2.
    bool RoutesToLs3(ShaderRole role) const {
        return Ls3Active() && (role == ShaderRole::LS1_Balanced_P1 || role == ShaderRole::LS1_Balanced_P2 ||
                               role == ShaderRole::LS1_Balanced_P3 || role == ShaderRole::LS1_Perf_P1 ||
                               role == ShaderRole::LS1_Shared_Reconstruct);
    }
    // LS1 Balanced CNN rewrite (shader_rewriter.cpp) only serves LS2; LS3 skips those passes.
    bool RewritesLs1Shaders() const { return Ls2Active() && !Ls3Active(); }
    // True while the LSFG 4 pipeline replaces LSFG 3.1, as LSFG 4 or as LSFG 5 (Lsfg5Active()).
    bool Lsfg4Active() const { return lsfg4_active_.load(std::memory_order_acquire); }
    bool Lsfg5Active() const { return lsfg5_active_.load(std::memory_order_acquire); }
    int ActiveVariantBits() const {
        return (Ls3Active() ? kVariantBitLs3 : (Ls2Active() ? kVariantBitLs2 : 0)) |
               (Lsfg5Active() ? kVariantBitLsfg5 : (Lsfg4Active() ? kVariantBitLsfg4 : 0));
    }
    // Test hook: force the active variants without going through ApplySettings.
    // LS3 wins over LS2 when both are true.
    void ForceVariantsForTesting(bool ls2, bool lsfg4, bool lsfg5 = false, bool ls3 = false);

    // Re-applies context/device vtable hooks if the D3D11 runtime restored the originals
    // (it rebuilds the immediate-context table after a blocking Map(READ)). Cheap; called
    // from Present / CreateBuffer / CreateShaderResourceView hooks.
    void ReassertHooks();
    size_t TrackedContextCount() const;
    // Per-context-vtable counters (what the Steam build logs on "Device released").
    static uint64_t HookedDispatchCount(ID3D11DeviceContext* ctx);
    static uint64_t InterceptedDispatchCount(ID3D11DeviceContext* ctx);
    static uint32_t DeviceVendorId(ID3D11Device* device);
    uint64_t ShaderRewriteCount() const { return shader_rewrite_count_.load(std::memory_order_relaxed); }
    uint64_t ReassertCount() const { return reassert_count_.load(std::memory_order_relaxed); }

    const TrackedShader* LookupShader(ID3D11ComputeShader* cs) const;
    const KnownShaderEntry* LookupShaderEntry(ID3D11ComputeShader* cs) const;
    void RegisterShader(ID3D11ComputeShader* cs, TrackedShader info);
    void ForgetShader(ID3D11ComputeShader* cs);
    void UnregisterDeviceState(ID3D11Device* device);

    // Utility: compile HLSL cs_5_0 compute shader with full optimization (no SKIP_OPTIMIZATION).
    static HRESULT CompileComputeShaderFromFile(
        ID3D11Device* device,
        const wchar_t* file_path,
        const char* entry_point,
        const D3D_SHADER_MACRO* defines,
        ID3D11ComputeShader** out_shader);

    // Public hook trampolines for IAT / vtable callbacks.
    static HRESULT WINAPI Hooked_D3D11CreateDevice(
        IDXGIAdapter* pAdapter,
        D3D_DRIVER_TYPE DriverType,
        HMODULE Software,
        UINT Flags,
        const D3D_FEATURE_LEVEL* pFeatureLevels,
        UINT FeatureLevels,
        UINT SDKVersion,
        ID3D11Device** ppDevice,
        D3D_FEATURE_LEVEL* pFeatureLevel,
        ID3D11DeviceContext** ppImmediateContext);

    static HRESULT STDMETHODCALLTYPE Hooked_CreateComputeShader(
        ID3D11Device* self,
        const void* pShaderBytecode,
        SIZE_T BytecodeLength,
        ID3D11ClassLinkage* pClassLinkage,
        ID3D11ComputeShader** ppComputeShader);

    static HRESULT STDMETHODCALLTYPE Hooked_CreateBuffer(
        ID3D11Device* self,
        const D3D11_BUFFER_DESC* pDesc,
        const D3D11_SUBRESOURCE_DATA* pInitialData,
        ID3D11Buffer** ppBuffer);

    static HRESULT STDMETHODCALLTYPE Hooked_CreateShaderResourceView(
        ID3D11Device* self,
        ID3D11Resource* pResource,
        const D3D11_SHADER_RESOURCE_VIEW_DESC* pDesc,
        ID3D11ShaderResourceView** ppSRView);

    static HRESULT STDMETHODCALLTYPE Hooked_CheckFeatureSupport(
        ID3D11Device* self,
        D3D11_FEATURE Feature,
        void* pFeatureSupportData,
        UINT FeatureSupportDataSize);

    static void STDMETHODCALLTYPE Hooked_CSSetShader(
        ID3D11DeviceContext* self,
        ID3D11ComputeShader* pComputeShader,
        ID3D11ClassInstance* const* ppClassInstances,
        UINT NumClassInstances);

    static void STDMETHODCALLTYPE Hooked_Flush(ID3D11DeviceContext* self);

    static void STDMETHODCALLTYPE Hooked_Dispatch(
        ID3D11DeviceContext* self,
        UINT ThreadGroupCountX,
        UINT ThreadGroupCountY,
        UINT ThreadGroupCountZ);

    static HRESULT STDMETHODCALLTYPE Hooked_CreateSwapChainForHwnd(
        IDXGIFactory2* self,
        IUnknown* pDevice,
        HWND hWnd,
        const DXGI_SWAP_CHAIN_DESC1* pDesc,
        const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc,
        IDXGIOutput* pRestrictToOutput,
        IDXGISwapChain1** ppSwapChain);

    static HRESULT STDMETHODCALLTYPE Hooked_Present(
        IDXGISwapChain* self,
        UINT SyncInterval,
        UINT Flags);

private:
    ModHooks() = default;
    ~ModHooks();

    ModConfig config_{};
    HMODULE self_module_ = nullptr;
    bool initialized_ = false;

    mutable std::shared_mutex shader_mutex_;
    std::unordered_map<ID3D11ComputeShader*, TrackedShader> tracked_shaders_;

    // Per-context lightweight tracked active shader state
    mutable std::shared_mutex ctx_mutex_;
    std::unordered_map<ID3D11DeviceContext*, ID3D11ComputeShader*> active_cs_;

    std::atomic<VariantResolverFn> resolver_{nullptr};
    std::atomic<bool> ls2_active_{false};
    std::atomic<bool> ls3_active_{false};
    std::atomic<bool> lsfg4_active_{false};
    std::atomic<bool> lsfg5_active_{false};
    std::atomic<ID3D11Device*> current_device_{nullptr};

    // Lossless.dll can own several devices at once (scaling device + cross-adapter capture
    // device); every one keeps its hooks re-asserted.
    struct TrackedDevice {
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
        std::wstring adapter;
        uint32_t vendor_id = 0;
        bool explicit_context = false; // context came from D3D11CreateDevice (LS holds its own ref)
    };
    void PruneReleasedDevicesLocked(ID3D11Device* keep, std::vector<TrackedDevice>& released);

    mutable std::shared_mutex reassert_mutex_;
    std::vector<TrackedDevice> tracked_devices_;
    std::atomic<uint64_t> reassert_count_{0};
    std::atomic<uint64_t> shader_rewrite_count_{0};

    std::unique_ptr<LS2Pipeline> ls2_;
    std::unique_ptr<LS3Pipeline> ls3_;
    std::unique_ptr<LSFG4Pipeline> lsfg4_;
    std::unique_ptr<CaptureOptimizer> capture_;
};

// Reusable VTable / IAT / Delay-Load IAT slot patchers
bool PatchVtableSlot(void** vtable, size_t slot_index, void* hook_fn, void** out_original);
bool PatchIatEntry(HMODULE module, const char* import_dll, const char* func_name, void* hook_fn, void** out_original);
bool PatchDelayIatEntry(HMODULE module, const char* import_dll, const char* func_name, void* hook_fn, void** out_original);

} // namespace lsmod
