#include "telemetry.h"

#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <cstdio>
#include <cwchar>
#include <cwctype>
#include <thread>

namespace lsmod {

bool PdhInstanceMatchesLuid(std::wstring_view instance, LUID luid) {
    wchar_t prefix[40]{};
    std::swprintf(prefix, 40, L"luid_0x%08X_0x%08X", static_cast<unsigned>(luid.HighPart),
                  static_cast<unsigned>(luid.LowPart));
    const size_t n = std::wcslen(prefix);
    if (instance.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::towlower(instance[i]) != std::towlower(prefix[i])) return false;
    }
    return true;
}

int ClassifyHitch(float interval_ms, float p50_ms, float gpu_ms, float block_ms) {
    if (gpu_ms > p50_ms) return 1;                // LS cannot finish a frame within the normal interval
    if (block_ms > 0.5f * interval_ms) return 2;  // Present itself waited: swap chain queue full
    return 3;                                     // late input: game / CPU / disk
}

namespace {

// Background loop, every 2 s: dedicated-memory usage of the adapter with the most VRAM (the dGPU
// running the game), summed over its PDH instances, plus whole-system CPU and disk busy %.
// Leaves zeros for any counter that is missing (no dGPU, counters disabled).
void SampleSystem(std::shared_ptr<Telemetry::VramState> state) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    LUID luid{};
    SIZE_T best = 0;
    {
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) {
            Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
            for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 d{};
                if (FAILED(adapter->GetDesc1(&d)) || (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
                if (d.DedicatedVideoMemory > best) {
                    best = d.DedicatedVideoMemory;
                    luid = d.AdapterLuid;
                }
            }
        }
    }

    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return;
    PDH_HCOUNTER vram = nullptr, cpu = nullptr, disk_idle = nullptr;
    if (best == 0 || PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &vram) != ERROR_SUCCESS) {
        vram = nullptr;
    }
    if (PdhAddEnglishCounterW(query, L"\\Processor(_Total)\\% Processor Time", 0, &cpu) != ERROR_SUCCESS) cpu = nullptr;
    if (PdhAddEnglishCounterW(query, L"\\PhysicalDisk(_Total)\\% Idle Time", 0, &disk_idle) != ERROR_SUCCESS) disk_idle = nullptr;
    if (!vram && !cpu && !disk_idle) {
        PdhCloseQuery(query);
        return;
    }
    // Total only once usage can be measured: "0 used of N" must never mean "counter missing".
    if (vram) state->total_mb = static_cast<uint64_t>(best) >> 20;
    std::vector<uint8_t> buf;
    while (!state->stop.load()) {
        // Stored every pass, so a failed sample (TDR, adapter removed) reads 0, never a stale value.
        uint64_t sum = 0;
        uint32_t cpu_pct = 0, disk_pct = 0;
        if (PdhCollectQueryData(query) == ERROR_SUCCESS) {
            DWORD size = 0, count = 0;
            if (vram && PdhGetFormattedCounterArrayW(vram, PDH_FMT_LARGE, &size, &count, nullptr) == static_cast<PDH_STATUS>(PDH_MORE_DATA)) {
                buf.resize(size);
                auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
                if (PdhGetFormattedCounterArrayW(vram, PDH_FMT_LARGE, &size, &count, items) == ERROR_SUCCESS) {
                    for (DWORD i = 0; i < count; ++i) {
                        const DWORD st = items[i].FmtValue.CStatus;
                        if ((st == PDH_CSTATUS_VALID_DATA || st == PDH_CSTATUS_NEW_DATA) && items[i].FmtValue.largeValue > 0 &&
                            PdhInstanceMatchesLuid(items[i].szName, luid)) {
                            sum += static_cast<uint64_t>(items[i].FmtValue.largeValue);
                        }
                    }
                }
            }
            // Rate counters read 0/invalid on the first pass (they need two samples).
            PDH_FMT_COUNTERVALUE v{};
            if (cpu && PdhGetFormattedCounterValue(cpu, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v) == ERROR_SUCCESS &&
                v.CStatus == PDH_CSTATUS_VALID_DATA) {
                cpu_pct = static_cast<uint32_t>(std::clamp(v.doubleValue, 0.0, 100.0) + 0.5);
            }
            if (disk_idle && PdhGetFormattedCounterValue(disk_idle, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v) == ERROR_SUCCESS &&
                v.CStatus == PDH_CSTATUS_VALID_DATA) {
                disk_pct = static_cast<uint32_t>(100.0 - std::clamp(v.doubleValue, 0.0, 100.0) + 0.5);
            }
        }
        state->used_mb = sum >> 20;
        state->cpu_pct = cpu_pct;
        state->disk_pct = disk_pct;
        for (int i = 0; i < 20 && !state->stop.load(); ++i) Sleep(100);
    }
    PdhCloseQuery(query);
}

// This process's VRAM use (local + non-local segments) on `adapter`.
uint64_t ProcessVramMb(IDXGIAdapter3* adapter) {
    if (!adapter) return 0;
    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, non_local{};
    if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non_local))) {
        return 0;
    }
    return (local.CurrentUsage + non_local.CurrentUsage) >> 20;
}

float Percentile(std::vector<float> v, float p) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<float>(v.size() - 1) + 0.5f));
    return v[idx];
}

float Mean(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    double s = 0.0;
    for (float f : v) s += f;
    return static_cast<float>(s / static_cast<double>(v.size()));
}


} // namespace

Telemetry& Telemetry::Instance() {
    static Telemetry t;
    return t;
}

void Telemetry::Configure(bool enabled, const std::wstring& data_dir) {
    std::lock_guard lock(mutex_);
    enabled_ = enabled && !data_dir.empty();
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    qpc_freq_ = f.QuadPart > 0 ? f.QuadPart : 10000000LL;
    // Detached, not joined: joining could run under the loader lock at DLL unload and deadlock.
    if (vram_) vram_->stop = true;
    vram_.reset();
    if (!enabled_) return;
    vram_ = std::make_shared<VramState>();
    std::thread(SampleSystem, vram_).detach();
    CreateDirectoryW(data_dir.c_str(), nullptr);
    file_ = data_dir + L"\\telemetry.csv";
    // Keep the file small: start fresh when it exceeds 4 MB.
    WIN32_FILE_ATTRIBUTE_DATA fa{};
    if (GetFileAttributesExW(file_.c_str(), GetFileExInfoStandard, &fa) && fa.nFileSizeLow > (4u << 20)) {
        DeleteFileW(file_.c_str());
    }
    header_written_ = false;
}

void Telemetry::SetAdapterDescription(const std::wstring& desc) {
    std::lock_guard lock(mutex_);
    adapter_ = desc;
}

void Telemetry::NoteSettings(const std::string& settings) {
    if (!enabled_) return;
    WriteLine("# " + settings, false);
}

void Telemetry::SetCounters(uint64_t ls2_frames, uint64_t lsfg4_frames, int active_variants,
                            uint64_t dispatches, uint64_t replaced) {
    ls2_frames_ = ls2_frames;
    lsfg4_frames_ = lsfg4_frames;
    active_variants_ = active_variants;
    // Per-device counters restart when the presenting device changes: restart the deltas too.
    if (dispatches < dispatches_prev_) dispatches_prev_ = 0;
    if (replaced < replaced_prev_) replaced_prev_ = 0;
    dispatches_ = dispatches;
    replaced_ = replaced;
}

void Telemetry::OnCaptureSrv() {
    if (!enabled_) return;
    capture_srvs_.fetch_add(1, std::memory_order_relaxed);
    if (capture_qpc_.load(std::memory_order_relaxed) == 0) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        int64_t expected = 0; // keep the oldest capture not yet presented
        capture_qpc_.compare_exchange_strong(expected, now.QuadPart, std::memory_order_relaxed);
    }
}

void Telemetry::OnFlush(ID3D11DeviceContext* ctx) {
    // LS flushes right after submitting its frame: end the GPU span here so the time the
    // context then waits in Present (vsync / queue) is not counted as LS GPU work.
    if (!enabled_ || !ctx || !frame_open_ || ctx != query_ctx_) return;
    ctx->End(ring_[ring_write_].end.Get());
    end_marked_ = true;
}

void Telemetry::OnDispatch(ID3D11DeviceContext* ctx) {
    // Only time the device that presents (LS may also own a capture device).
    if (!enabled_ || frame_open_ || !ctx || ctx != present_ctx_) return;
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    ctx->GetDevice(dev.GetAddressOf());
    if (!dev) return;
    if (query_device_ != dev.Get()) {
        for (auto& q : ring_) q = QuerySet{};
        query_device_ = dev.Get();
        // Owned reference: Flush reads VRAM through it, never through the raw query_device_.
        query_adapter_.Reset();
        Microsoft::WRL::ComPtr<IDXGIDevice> dxgi;
        Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(dev.As(&dxgi)) && SUCCEEDED(dxgi->GetAdapter(adapter.GetAddressOf()))) adapter.As(&query_adapter_);
    }
    QuerySet& q = ring_[ring_write_];
    if (q.pending) return; // ring full (GPU far behind): skip this frame rather than stall
    if (!q.disjoint) {
        D3D11_QUERY_DESC dj{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        D3D11_QUERY_DESC ts{D3D11_QUERY_TIMESTAMP, 0};
        if (FAILED(dev->CreateQuery(&dj, q.disjoint.GetAddressOf())) ||
            FAILED(dev->CreateQuery(&ts, q.begin.GetAddressOf())) ||
            FAILED(dev->CreateQuery(&ts, q.end.GetAddressOf()))) {
            q = QuerySet{};
            return;
        }
    }
    ctx->Begin(q.disjoint.Get());
    ctx->End(q.begin.Get());
    query_ctx_ = ctx;
    frame_open_ = true;
    end_marked_ = false;
}

void Telemetry::BeforePresent(ID3D11DeviceContext* ctx) {
    if (!enabled_ || !ctx) return;
    if (ctx == query_ctx_) {
        if (frame_open_) {
            QuerySet& q = ring_[ring_write_];
            if (!end_marked_) ctx->End(q.end.Get());
            ctx->End(q.disjoint.Get());
            q.pending = true;
            ring_write_ = (ring_write_ + 1) % kRing;
            frame_open_ = false;
            end_marked_ = false;
        }
    } else {
        // The presenting device changed: queries of the old one can never be read here.
        for (auto& q : ring_) q = QuerySet{};
        ring_write_ = 0;
        frame_open_ = false;
        end_marked_ = false;
        query_ctx_ = nullptr;
        query_device_ = nullptr;
        query_adapter_.Reset();
    }
    present_ctx_ = ctx;
    CollectGpu(ctx);
}

void Telemetry::CollectGpu(ID3D11DeviceContext* ctx) {
    for (auto& q : ring_) {
        if (!q.pending) continue;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
        if (ctx->GetData(q.disjoint.Get(), &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) continue;
        UINT64 t0 = 0, t1 = 0;
        if (ctx->GetData(q.begin.Get(), &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK ||
            ctx->GetData(q.end.Get(), &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) {
            continue;
        }
        q.pending = false;
        if (!dj.Disjoint && dj.Frequency && t1 >= t0) {
            last_gpu_ms_ = static_cast<float>(double(t1 - t0) * 1000.0 / double(dj.Frequency));
            gpu_ms_.push_back(last_gpu_ms_);
        }
    }
}

void Telemetry::AfterPresent(int64_t present_begin_qpc, int64_t present_end_qpc) {
    if (!enabled_) return;
    const int64_t capture = capture_qpc_.exchange(0, std::memory_order_relaxed);
    if (capture != 0 && capture <= present_end_qpc) {
        capture_ms_.push_back(static_cast<float>(double(present_end_qpc - capture) * 1000.0 / double(qpc_freq_)));
    }
    const float block = static_cast<float>(double(present_end_qpc - present_begin_qpc) * 1000.0 / double(qpc_freq_));
    if (last_present_begin_ != 0) {
        intervals_ms_.push_back(static_cast<float>(double(present_begin_qpc - last_present_begin_) * 1000.0 / double(qpc_freq_)));
        // shortcut: GPU time arrives a few frames late (async queries), so a hitch is judged by the
        // newest finished frame; per-frame query matching would only matter for single-frame GPU spikes.
        frame_gpu_ms_.push_back(last_gpu_ms_);
        frame_block_ms_.push_back(block);
    }
    last_present_begin_ = present_begin_qpc;
    block_ms_.push_back(block);
    if (window_start_ == 0) window_start_ = present_end_qpc;
    if (present_end_qpc - window_start_ >= 2 * qpc_freq_) {
        Flush(present_end_qpc);
    }
}

void Telemetry::Flush(int64_t now_qpc) {
    const double secs = double(now_qpc - window_start_) / double(qpc_freq_);
    const float p50 = Percentile(intervals_ms_, 0.50f);
    int hitches = 0, causes[4] = {};
    for (size_t i = 0; i < intervals_ms_.size(); ++i) {
        if (p50 <= 0.0f || intervals_ms_[i] <= 1.5f * p50) continue;
        ++hitches;
        ++causes[ClassifyHitch(intervals_ms_[i], p50, frame_gpu_ms_[i], frame_block_ms_[i])];
    }

    const uint64_t srvs = capture_srvs_.load(std::memory_order_relaxed);
    SYSTEMTIME st{};
    GetLocalTime(&st);
    const uint64_t dgpu_used = vram_ ? vram_->used_mb.load() : 0;
    const uint64_t dgpu_total = vram_ ? vram_->total_mb.load() : 0;
    char line[512];
    std::snprintf(line, sizeof(line),
                  "%02u:%02u:%02u,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%llu,%llu,%d,%llu,%llu,%llu,%.2f,%.2f,%llu,%llu,%llu,%d,%d,%d,%u,%u",
                  st.wHour, st.wMinute, st.wSecond,
                  secs > 0.0 ? double(block_ms_.size()) / secs : 0.0,
                  Mean(intervals_ms_), p50, Percentile(intervals_ms_, 0.95f), Percentile(intervals_ms_, 0.99f),
                  intervals_ms_.empty() ? 0.0f : *std::max_element(intervals_ms_.begin(), intervals_ms_.end()),
                  hitches,
                  Mean(block_ms_), Percentile(block_ms_, 0.95f),
                  Mean(gpu_ms_), Percentile(gpu_ms_, 0.95f),
                  gpu_ms_.empty() ? 0.0f : *std::max_element(gpu_ms_.begin(), gpu_ms_.end()),
                  static_cast<unsigned long long>(ls2_frames_ - ls2_prev_),
                  static_cast<unsigned long long>(lsfg4_frames_ - lsfg4_prev_),
                  active_variants_,
                  static_cast<unsigned long long>(dispatches_ - dispatches_prev_),
                  static_cast<unsigned long long>(replaced_ - replaced_prev_),
                  static_cast<unsigned long long>(srvs - capture_srvs_prev_),
                  Percentile(capture_ms_, 0.50f), Percentile(capture_ms_, 0.95f),
                  static_cast<unsigned long long>(dgpu_used), static_cast<unsigned long long>(dgpu_total),
                  static_cast<unsigned long long>(ProcessVramMb(query_adapter_.Get())),
                  causes[1], causes[2], causes[3],
                  vram_ ? vram_->cpu_pct.load() : 0u, vram_ ? vram_->disk_pct.load() : 0u);
    ls2_prev_ = ls2_frames_;
    lsfg4_prev_ = lsfg4_frames_;
    dispatches_prev_ = dispatches_;
    replaced_prev_ = replaced_;
    capture_srvs_prev_ = srvs;
    capture_ms_.clear();
    WriteLine(line, false);
    intervals_ms_.clear();
    frame_gpu_ms_.clear();
    frame_block_ms_.clear();
    block_ms_.clear();
    gpu_ms_.clear();
    window_start_ = now_qpc;
}

void Telemetry::WriteLine(const std::string& line, bool) {
    std::lock_guard lock(mutex_);
    HANDLE h = CreateFileW(file_.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD w = 0;
    if (!header_written_) {
        char adapter[256]{};
        WideCharToMultiByte(CP_UTF8, 0, adapter_.c_str(), -1, adapter, sizeof(adapter), nullptr, nullptr);
        std::string hdr = std::string("# session start, adapter: ") + adapter + "\r\n" +
                          "time,presents_per_s,interval_avg_ms,interval_p50_ms,interval_p95_ms,interval_p99_ms,"
                          "interval_max_ms,hitches,present_block_avg_ms,present_block_p95_ms,ls_gpu_avg_ms,"
                          "ls_gpu_p95_ms,ls_gpu_max_ms,ls2_frames,lsfg4_frames,variants,dispatches,replaced,"
                          "capture_srvs,capture_to_present_p50_ms,capture_to_present_p95_ms,"
                          "dgpu_vram_used_mb,dgpu_vram_total_mb,ls_vram_mb,hitch_gpu,hitch_queue,hitch_ext,sys_cpu_pct,sys_disk_pct\r\n";
        WriteFile(h, hdr.data(), static_cast<DWORD>(hdr.size()), &w, nullptr);
        header_written_ = true;
    }
    const std::string out = line + "\r\n";
    WriteFile(h, out.data(), static_cast<DWORD>(out.size()), &w, nullptr);
    CloseHandle(h);
}

} // namespace lsmod
