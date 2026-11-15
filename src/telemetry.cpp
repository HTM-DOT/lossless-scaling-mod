#include "telemetry.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>

namespace lsmod {

namespace {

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
    if (!enabled_) return;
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

void Telemetry::SetCounters(uint64_t ls2_frames, uint64_t lsfg4_frames, int active_variants) {
    ls2_frames_ = ls2_frames;
    lsfg4_frames_ = lsfg4_frames;
    active_variants_ = active_variants;
}

void Telemetry::OnDispatch(ID3D11DeviceContext* ctx) {
    if (!enabled_ || frame_open_ || !ctx) return;
    Microsoft::WRL::ComPtr<ID3D11Device> dev;
    ctx->GetDevice(dev.GetAddressOf());
    if (!dev) return;
    if (query_device_ != dev.Get()) {
        for (auto& q : ring_) q = QuerySet{};
        query_device_ = dev.Get();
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
    frame_open_ = true;
}

void Telemetry::BeforePresent(ID3D11DeviceContext* ctx) {
    if (!enabled_ || !ctx) return;
    if (frame_open_) {
        QuerySet& q = ring_[ring_write_];
        ctx->End(q.end.Get());
        ctx->End(q.disjoint.Get());
        q.pending = true;
        ring_write_ = (ring_write_ + 1) % kRing;
        frame_open_ = false;
    }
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
            gpu_ms_.push_back(static_cast<float>(double(t1 - t0) * 1000.0 / double(dj.Frequency)));
        }
    }
}

void Telemetry::AfterPresent(int64_t present_begin_qpc, int64_t present_end_qpc) {
    if (!enabled_) return;
    if (last_present_begin_ != 0) {
        intervals_ms_.push_back(static_cast<float>(double(present_begin_qpc - last_present_begin_) * 1000.0 / double(qpc_freq_)));
    }
    last_present_begin_ = present_begin_qpc;
    block_ms_.push_back(static_cast<float>(double(present_end_qpc - present_begin_qpc) * 1000.0 / double(qpc_freq_)));
    if (window_start_ == 0) window_start_ = present_end_qpc;
    if (present_end_qpc - window_start_ >= 2 * qpc_freq_) {
        Flush(present_end_qpc);
    }
}

void Telemetry::Flush(int64_t now_qpc) {
    const double secs = double(now_qpc - window_start_) / double(qpc_freq_);
    const float p50 = Percentile(intervals_ms_, 0.50f);
    int hitches = 0;
    for (float v : intervals_ms_) hitches += (p50 > 0.0f && v > 1.5f * p50) ? 1 : 0;

    SYSTEMTIME st{};
    GetLocalTime(&st);
    char line[512];
    std::snprintf(line, sizeof(line),
                  "%02u:%02u:%02u,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%llu,%llu,%d",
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
                  active_variants_);
    ls2_prev_ = ls2_frames_;
    lsfg4_prev_ = lsfg4_frames_;
    WriteLine(line, false);
    intervals_ms_.clear();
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
                          "ls_gpu_p95_ms,ls_gpu_max_ms,ls2_frames,lsfg4_frames,variants\r\n";
        WriteFile(h, hdr.data(), static_cast<DWORD>(hdr.size()), &w, nullptr);
        header_written_ = true;
    }
    const std::string out = line + "\r\n";
    WriteFile(h, out.data(), static_cast<DWORD>(out.size()), &w, nullptr);
    CloseHandle(h);
}

} // namespace lsmod
