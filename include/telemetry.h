#pragma once

#include <d3d11.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace lsmod {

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
    void SetCounters(uint64_t ls2_frames, uint64_t lsfg4_frames, int active_variants);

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

    // GPU frame timing ring.
    static constexpr size_t kRing = 8;
    std::array<QuerySet, kRing> ring_;
    size_t ring_write_ = 0;
    bool frame_open_ = false;
    ID3D11Device* query_device_ = nullptr;

    uint64_t ls2_frames_ = 0, lsfg4_frames_ = 0, ls2_prev_ = 0, lsfg4_prev_ = 0;
    int active_variants_ = 0;
    bool header_written_ = false;
};

} // namespace lsmod
