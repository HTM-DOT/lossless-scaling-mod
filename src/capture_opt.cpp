#include "capture_opt.h"

#include <mmsystem.h>

#include <algorithm>
#include <mutex>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace lsmod {

CaptureOptimizer::CaptureOptimizer(const ModConfig& config)
    : config_(config) {
    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);
    qpc_freq_ = freq.QuadPart > 0 ? freq.QuadPart : 10000000LL;

    if (timeBeginPeriod(1) == TIMERR_NOERROR) {
        timer_period_acquired_ = true;
    }

    hires_timer_ = CreateWaitableTimerExW(
        nullptr,
        nullptr,
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        TIMER_ALL_ACCESS);
    if (!hires_timer_) {
        hires_timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr);
    }
}

CaptureOptimizer::~CaptureOptimizer() {
    InvalidateAll();
    if (hires_timer_) {
        CloseHandle(hires_timer_);
        hires_timer_ = nullptr;
    }
    if (timer_period_acquired_) {
        timeEndPeriod(1);
        timer_period_acquired_ = false;
    }
}

void CaptureOptimizer::UpgradeSwapChainDesc(DXGI_SWAP_CHAIN_DESC1* desc) const {
    if (!desc || !config_.enable_waitable_swapchain) {
        return;
    }
    // Effect::InitSwapChainAndD2DFpsOverlay (0x180012770) omits DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT (0x40).
    // Note: FLIP_DISCARD (4) or FLIP_SEQUENTIAL (3) is required for waitable swapchains.
    if (desc->SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD ||
        desc->SwapEffect == DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL) {
        desc->Flags |= DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        if (desc->BufferCount < 2) {
            desc->BufferCount = 2;
        }
    }
}

void CaptureOptimizer::RegisterSwapChain(IDXGISwapChain* swapchain) {
    if (!swapchain || !config_.enable_waitable_swapchain) {
        return;
    }

    DXGI_SWAP_CHAIN_DESC desc{};
    if (FAILED(swapchain->GetDesc(&desc)) ||
        (desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) == 0) {
        return;
    }

    Microsoft::WRL::ComPtr<IDXGISwapChain2> sc2;
    if (FAILED(swapchain->QueryInterface(IID_IDXGISwapChain2, reinterpret_cast<void**>(sc2.GetAddressOf())))) {
        return;
    }

    const uint32_t target_latency = std::max<uint32_t>(1u, config_.max_frame_latency);
    sc2->SetMaximumFrameLatency(target_latency);
    HANDLE wait_handle = sc2->GetFrameLatencyWaitableObject();
    if (!wait_handle) {
        return;
    }

    std::unique_lock lock(cache_mutex_);
    auto it = waitable_handles_.find(swapchain);
    if (it != waitable_handles_.end() && it->second && it->second != wait_handle) {
        CloseHandle(it->second);
    }
    waitable_handles_[swapchain] = wait_handle;
}

void CaptureOptimizer::UnregisterSwapChain(IDXGISwapChain* swapchain) {
    if (!swapchain) {
        return;
    }
    std::unique_lock lock(cache_mutex_);
    auto it = waitable_handles_.find(swapchain);
    if (it != waitable_handles_.end()) {
        if (it->second) {
            CloseHandle(it->second);
        }
        waitable_handles_.erase(it);
    }
}

void CaptureOptimizer::WaitOnSwapChainLatency(IDXGISwapChain* swapchain, uint32_t timeout_ms) {
    if (!swapchain || !config_.enable_waitable_swapchain) {
        return;
    }
    HANDLE h = nullptr;
    {
        std::shared_lock lock(cache_mutex_);
        auto it = waitable_handles_.find(swapchain);
        if (it != waitable_handles_.end()) {
            h = it->second;
        }
    }
    if (h) {
        // Non-alertable: an alertable wait returns early on queued APCs and lets the queue grow.
        WaitForSingleObject(h, timeout_ms);
    }
}

void CaptureOptimizer::PaceUntilQpc(int64_t target_qpc_ticks) const {
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    int64_t remaining_ticks = target_qpc_ticks - now.QuadPart;
    if (remaining_ticks <= 0) {
        return;
    }

    // Coarse OS wait down to ~0.6 ms before target using high-res waitable timer,
    // replacing Lossless.dll's -2ms WaitableTimer + unpaused hot QPC spin in 0x180014b80.
    const int64_t spin_margin_ticks = (qpc_freq_ * 600LL) / 1000000LL; // 600 us
    if (hires_timer_ && remaining_ticks > spin_margin_ticks) {
        const int64_t sleep_100ns =
            ((remaining_ticks - spin_margin_ticks) * 10000000LL) / qpc_freq_;
        if (sleep_100ns > 1000LL) {
            LARGE_INTEGER due{};
            due.QuadPart = -sleep_100ns;
            if (SetWaitableTimer(hires_timer_, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(hires_timer_, 30);
            }
        }
    }

    for (;;) {
        QueryPerformanceCounter(&now);
        if (now.QuadPart >= target_qpc_ticks) {
            break;
        }
        YieldProcessor(); // _mm_pause on x86_64
    }
}

HRESULT CaptureOptimizer::GetOrCreateCachedSrv(
    ID3D11Device* device,
    ID3D11Resource* resource,
    const D3D11_SHADER_RESOURCE_VIEW_DESC* desc,
    ID3D11ShaderResourceView** out_srv) {
    if (!device || !resource || !out_srv) {
        return E_INVALIDARG;
    }

    SrvCacheKey key{};
    key.device = device;
    key.resource = resource;
    key.has_desc = desc != nullptr;
    if (desc) {
        // Copy only the active union member so uninitialised caller bytes never cause misses.
        key.desc.Format = desc->Format;
        key.desc.ViewDimension = desc->ViewDimension;
        switch (desc->ViewDimension) {
        case D3D11_SRV_DIMENSION_TEXTURE2D: key.desc.Texture2D = desc->Texture2D; break;
        case D3D11_SRV_DIMENSION_TEXTURE2DARRAY: key.desc.Texture2DArray = desc->Texture2DArray; break;
        case D3D11_SRV_DIMENSION_TEXTURE1D: key.desc.Texture1D = desc->Texture1D; break;
        case D3D11_SRV_DIMENSION_TEXTURE3D: key.desc.Texture3D = desc->Texture3D; break;
        case D3D11_SRV_DIMENSION_TEXTURECUBE: key.desc.TextureCube = desc->TextureCube; break;
        case D3D11_SRV_DIMENSION_BUFFER: key.desc.Buffer = desc->Buffer; break;
        case D3D11_SRV_DIMENSION_BUFFEREX: key.desc.BufferEx = desc->BufferEx; break;
        default: key.desc = *desc; break;
        }
    }

    const uint64_t now = use_clock_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (config_.enable_capture_opt) {
        std::shared_lock lock(cache_mutex_);
        auto it = srv_cache_.find(key);
        if (it != srv_cache_.end() && it->second.srv) {
            it->second.last_use.store(now, std::memory_order_relaxed);
            ++srv_cache_hits_;
            return it->second.srv.CopyTo(out_srv);
        }
    }

    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> created;
    const HRESULT hr = device->CreateShaderResourceView(resource, desc, created.GetAddressOf());
    if (FAILED(hr)) {
        return hr;
    }

    if (config_.enable_capture_opt) {
        std::unique_lock lock(cache_mutex_);
        ++srv_cache_misses_;
        PruneStaleUnlocked(now);
        if (srv_cache_.size() < 64) {
            auto& entry = srv_cache_[key];
            entry.srv = created;
            entry.last_use.store(now, std::memory_order_relaxed);
        }
    }
    return created.CopyTo(out_srv);
}

void CaptureOptimizer::PruneStaleUnlocked(uint64_t now) {
    for (auto it = srv_cache_.begin(); it != srv_cache_.end();) {
        if (now - it->second.last_use.load(std::memory_order_relaxed) > kEvictAfterLookups) {
            it = srv_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t CaptureOptimizer::SrvCacheSize() const {
    std::shared_lock lock(cache_mutex_);
    return srv_cache_.size();
}

void CaptureOptimizer::InvalidateAll() {
    std::unique_lock lock(cache_mutex_);
    srv_cache_.clear();
    for (auto& [sc, handle] : waitable_handles_) {
        (void)sc;
        if (handle) {
            CloseHandle(handle);
        }
    }
    waitable_handles_.clear();
}

} // namespace lsmod
