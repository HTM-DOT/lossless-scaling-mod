#pragma once

#include <d3d11_1.h>
#include <dxgi1_3.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <shared_mutex>
#include <unordered_map>

#include "lossless_types.h"

namespace lsmod {

// Capture & Presentation Optimizer:
// 1. Eliminates per-frame CreateShaderResourceView allocation churn observed in
//    DD::AcquireFrame (0x18000dd80) and WGC::AcquireFrame (0x180033c30).
// 2. Upgrades DXGI_SWAP_CHAIN_DESC1 at CreateSwapChainForHwnd (0x180012770) to set
//    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT (0x40), binds IDXGISwapChain2
//    max latency, and synchronizes presentation via GetFrameLatencyWaitableObject().
// 3. Provides _mm_pause()-friendly hybrid waitable-timer + micro-spin frame pacing
//    replacing Effect::WaitFramePacingTimer's (0x180014b80) hot QPC loop.
class CaptureOptimizer {
public:
    explicit CaptureOptimizer(const ModConfig& config);
    ~CaptureOptimizer();

    // Mutates swapchain descriptor to enable waitable frame latency object.
    void UpgradeSwapChainDesc(DXGI_SWAP_CHAIN_DESC1* desc) const;

    // Captures waitable latency handle + enforces MaxFrameLatency on IDXGISwapChain2.
    void RegisterSwapChain(IDXGISwapChain* swapchain);
    void UnregisterSwapChain(IDXGISwapChain* swapchain);

    // Waits (non-alertable, bounded) on the IDXGISwapChain2 waitable handle before Present.
    // Only used when [Capture] EnableWaitableSwapchain=1.
    void WaitOnSwapChainLatency(IDXGISwapChain* swapchain, uint32_t timeout_ms);

    // Hybrid high-res wait + YieldProcessor (_mm_pause) micro-spin targeting a QPC deadline.
    void PaceUntilQpc(int64_t target_qpc_ticks) const;

    // SRV cache keyed by (ID3D11Resource*, DXGI_FORMAT) to remove per-frame SRV churn.
    HRESULT GetOrCreateCachedSrv(
        ID3D11Device* device,
        ID3D11Resource* resource,
        const D3D11_SHADER_RESOURCE_VIEW_DESC* desc,
        ID3D11ShaderResourceView** out_srv);

    void InvalidateAll();

    uint64_t SrvCacheHits() const { return srv_cache_hits_.load(); }
    uint64_t SrvCacheMisses() const { return srv_cache_misses_.load(); }
    size_t SrvCacheSize() const;

private:
    struct SrvCacheKey {
        ID3D11Device* device;
        ID3D11Resource* resource;
        bool has_desc;
        D3D11_SHADER_RESOURCE_VIEW_DESC desc; // zero-filled when has_desc == false

        bool operator==(const SrvCacheKey& rhs) const noexcept {
            return device == rhs.device && resource == rhs.resource && has_desc == rhs.has_desc &&
                   std::memcmp(&desc, &rhs.desc, sizeof(desc)) == 0;
        }
    };

    struct SrvCacheKeyHash {
        size_t operator()(const SrvCacheKey& k) const noexcept {
            size_t h = reinterpret_cast<uintptr_t>(k.resource) ^ (reinterpret_cast<uintptr_t>(k.device) >> 4);
            h ^= (static_cast<size_t>(k.desc.Format) << 20) ^ (static_cast<size_t>(k.desc.ViewDimension) << 12);
            return h;
        }
    };

    ModConfig config_{};
    int64_t qpc_freq_ = 0;
    HANDLE hires_timer_ = nullptr;
    bool timer_period_acquired_ = false;

    mutable std::shared_mutex cache_mutex_;
    struct SrvCacheEntry {
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        mutable std::atomic<uint64_t> last_use{0};
    };
    std::unordered_map<SrvCacheKey, SrvCacheEntry, SrvCacheKeyHash> srv_cache_;
    std::atomic<uint64_t> use_clock_{0};
    static constexpr uint64_t kEvictAfterLookups = 512;
    std::unordered_map<IDXGISwapChain*, HANDLE> waitable_handles_;

    // Drops SRVs that were not requested during the last kEvictAfterLookups lookups (e.g. textures
    // of a DD/WGC pool that was recreated on resize), releasing the resources they kept alive.
    // Caller holds cache_mutex_ exclusively.
    void PruneStaleUnlocked(uint64_t now);

    std::atomic<uint64_t> srv_cache_hits_{0};
    std::atomic<uint64_t> srv_cache_misses_{0};
};

} // namespace lsmod
