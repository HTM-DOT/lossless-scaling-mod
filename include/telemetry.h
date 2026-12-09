#pragma once

#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace lsmod {

// True when a PDH "GPU Adapter Memory" instance name ("luid_0xHHHHHHHH_0xLLLLLLLL_phys_N")
// belongs to the adapter with this LUID (hex compared case-insensitively).
bool PdhInstanceMatchesLuid(std::wstring_view instance, LUID luid);

// Cause of one present-interval hitch, judged from that frame's own measurements:
// 1 = LS GPU time over the normal frame interval (internal), 2 = Present blocked for most of the
// interval / full queue (internal), 3 = neither: the game, CPU or disk was late (external).
int ClassifyHitch(float interval_ms, float p50_ms, float gpu_ms, float block_ms);

// Lightweight frame telemetry (render thread only; no CPU<->GPU stalls).
// Every ~2 s it appends one CSV line to <data dir>\telemetry.csv:
//   - Present cadence: interval avg / p50 / p95 / p99 / max and hitch count (> 1.5x median)
//   - Present blocking time (time spent inside IDXGISwapChain::Present): when the DXGI queue is
//     full this grows and so does input latency
//   - GPU time of each Lossless Scaling frame (first dispatch after a Present -> next Present),
//     from D3D11 timestamp queries read back with D3D11_ASYNC_GETDATA_DONOTFLUSH
//   - LS2 / LSFG 4 activity counters
class Telemetry {
public:
    static Telemetry& Instance();

    void Configure(bool enabled, const std::wstring& data_dir);
    bool Enabled() const { return enabled_; }

    void SetAdapterDescription(const std::wstring& desc);
    void NoteSettings(const std::string& settings); // writes a "# settings" comment line

    // Render-thread hooks.
    void OnDispatch(ID3D11DeviceContext* ctx);
    void BeforePresent(ID3D11DeviceContext* ctx);
    void AfterPresent(int64_t present_begin_qpc, int64_t present_end_qpc);
    void SetCounters(uint64_t ls2_frames, uint64_t lsfg4_frames, int active_variants,
                     uint64_t dispatches = 0, uint64_t replaced = 0);
    void OnCaptureSrv(); // a captured frame entered LS (DD/WGC AcquireFrame creates an SRV)
    void OnFlush(ID3D11DeviceContext* ctx);

private:
    Telemetry() = default;
    void CollectGpu(ID3D11DeviceContext* ctx);
    void Flush(int64_t now_qpc);
    void WriteLine(const std::string& line, bool header);

    struct QuerySet {
        Microsoft::WRL::ComPtr<ID3D11Query> disjoint;
        Microsoft::WRL::ComPtr<ID3D11Query> begin;
        Microsoft::WRL::ComPtr<ID3D11Query> end;
        bool pending = false;
    };

    bool enabled_ = false;
    std::wstring file_;
    std::wstring adapter_;
    std::mutex mutex_;
    int64_t qpc_freq_ = 0;

    // Present cadence.
    int64_t last_present_begin_ = 0;
    int64_t window_start_ = 0;
    std::vector<float> intervals_ms_;
    std::vector<float> block_ms_;
    std::vector<float> gpu_ms_;
    std::vector<float> frame_gpu_ms_;   // newest collected GPU time at each interval (hitch cause)
    std::vector<float> frame_block_ms_; // Present block time of each interval's frame
    float last_gpu_ms_ = 0.0f;

    // GPU frame timing ring.
    static constexpr size_t kRing = 8;
    std::array<QuerySet, kRing> ring_;
    size_t ring_write_ = 0;
    bool frame_open_ = false;
    ID3D11Device* query_device_ = nullptr;
    ID3D11DeviceContext* query_ctx_ = nullptr;   // context the open frame's queries belong to
    ID3D11DeviceContext* present_ctx_ = nullptr; // immediate context of the presenting device
    Microsoft::WRL::ComPtr<IDXGIAdapter3> query_adapter_; // adapter of query_device_ (for VRAM)
    bool end_marked_ = false;                    // end timestamp already issued by OnFlush
    std::vector<float> capture_ms_;
    std::atomic<int64_t> capture_qpc_{0};
    std::atomic<uint64_t> capture_srvs_{0};
    uint64_t capture_srvs_prev_ = 0;
    uint64_t dispatches_ = 0, replaced_ = 0, dispatches_prev_ = 0, replaced_prev_ = 0;

    uint64_t ls2_frames_ = 0, lsfg4_frames_ = 0, ls2_prev_ = 0, lsfg4_prev_ = 0;
    int active_variants_ = 0;
    bool header_written_ = false;

public:
    // Dedicated-GPU VRAM sampled by a detached background thread (PDH can block for tens of ms).
    // The thread owns a shared_ptr, so the state outlives Configure(false) and DLL teardown.
    struct VramState {
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> used_mb{0};
        std::atomic<uint64_t> total_mb{0};
        std::atomic<uint32_t> cpu_pct{0};  // whole-system CPU busy %
        std::atomic<uint32_t> disk_pct{0}; // whole-system disk busy % (100 - idle)
    };

private:
    std::shared_ptr<VramState> vram_;
};

} // namespace lsmod
