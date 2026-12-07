#include "faults.hpp"

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <evntcons.h>
#include <evntrace.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstddef>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_set>

#include "winutil.hpp"

namespace xray {
namespace {

// Kernel "PageFault_V2" MOF class; opcode 32 is PageFault_HardFault.
constexpr GUID kPageFaultGuid = {0x3d6fa8d3, 0xfe05, 0x11d0, {0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c}};
// Kernel "Thread_V2" MOF class; opcodes 1/3 are Start/DCStart, 2/4 are End/DCEnd.
constexpr GUID kThreadGuid = {0x3d6fa8d1, 0xfe05, 0x11d0, {0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c}};
constexpr UCHAR kOpHardFault = 32;
constexpr UCHAR kOpThreadStart = 1;
constexpr UCHAR kOpThreadEnd = 2;
constexpr UCHAR kOpThreadDcStart = 3;
constexpr UCHAR kOpThreadDcEnd = 4;
constexpr std::size_t kMaxPending = 1u << 20;

#ifndef EVENT_TRACE_SYSTEM_LOGGER_MODE
#define EVENT_TRACE_SYSTEM_LOGGER_MODE 0x02000000
#endif

// QueryPerformanceCounter ticks to nanoseconds without overflow: whole seconds and the
// remainder are converted separately (the remainder is below freq, so remainder * 1e9
// fits in 64 bits for any frequency under 18.4 GHz).
std::uint64_t qpc_to_ns(LONGLONG ticks, std::uint64_t freq) {
    if (ticks <= 0 || freq == 0) return 0;
    const auto t = static_cast<std::uint64_t>(ticks);
    return (t / freq) * 1000000000ull + (t % freq) * 1000000000ull / freq;
}

std::uint64_t qpc_frequency() {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);  // cannot fail on Windows XP and later
    return f.QuadPart > 0 ? static_cast<std::uint64_t>(f.QuadPart) : 0;
}

struct Props {
    EVENT_TRACE_PROPERTIES p;
    wchar_t name[64];
};

void init_props(Props& pr) {
    std::memset(&pr, 0, sizeof pr);
    pr.p.Wnode.BufferSize = sizeof pr;
    pr.p.Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    pr.p.Wnode.ClientContext = 1;  // QPC timestamps (kept raw by PROCESS_TRACE_MODE_RAW_TIMESTAMP below)
    pr.p.LogFileMode = EVENT_TRACE_REAL_TIME_MODE | EVENT_TRACE_SYSTEM_LOGGER_MODE;
    pr.p.EnableFlags = EVENT_TRACE_FLAG_MEMORY_HARD_FAULTS | EVENT_TRACE_FLAG_THREAD;
    pr.p.BufferSize = 256;  // KiB
    pr.p.MinimumBuffers = 16;
    pr.p.MaximumBuffers = 64;
    pr.p.FlushTimer = 1;
    pr.p.LoggerNameOffset = offsetof(Props, name);
}

class EtwTracer final : public FaultTracer {
public:
    explicit EtwTracer(std::uint32_t pid)
        : pid_(pid), qpc_freq_(qpc_frequency()), session_name_(etw_session_name(GetCurrentProcessId())) {}

    ~EtwTracer() override {
        stopping_ = true;
        if (session_ != 0) {
            Props pr;
            init_props(pr);
            ControlTraceW(session_, nullptr, &pr.p, EVENT_TRACE_CONTROL_STOP);
            session_ = 0;
        }
        if (trace_ != INVALID_PROCESSTRACE_HANDLE) {
            CloseTrace(trace_);
            trace_ = INVALID_PROCESSTRACE_HANDLE;
        }
        if (consumer_.joinable()) consumer_.join();
        if (refresher_.joinable()) refresher_.join();
    }

    bool start(std::string& err) {
        Props pr;
        init_props(pr);
        // Stop only any stale session from an earlier crashed process with our own PID.
        ControlTraceW(0, session_name_.c_str(), &pr.p, EVENT_TRACE_CONTROL_STOP);
        init_props(pr);
        const ULONG st = StartTraceW(&session_, session_name_.c_str(), &pr.p);
        if (st != ERROR_SUCCESS) {
            err = st == ERROR_ACCESS_DENIED ? "hard-fault tracing needs an elevated (Administrator) X-ray"
                                            : "StartTrace failed: " + last_error_text(st);
            return false;
        }
        refresh_threads();
        EVENT_TRACE_LOGFILEW lf{};
        lf.LoggerName = const_cast<wchar_t*>(session_name_.c_str());
        // RAW_TIMESTAMP: without it ETW converts EVENT_HEADER::TimeStamp to system time
        // (FILETIME, 100 ns since 1601); with it the value stays in the clock the session
        // was started with, which is QPC (ClientContext = 1), so it compares with now_ns().
        lf.ProcessTraceMode =
            PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD | PROCESS_TRACE_MODE_RAW_TIMESTAMP;
        lf.EventRecordCallback = &EtwTracer::on_event;
        lf.Context = this;
        trace_ = OpenTraceW(&lf);
        if (trace_ == INVALID_PROCESSTRACE_HANDLE) {
            err = "OpenTrace failed: " + last_error_text();
            Props stop_pr;
            init_props(stop_pr);
            ControlTraceW(session_, nullptr, &stop_pr.p, EVENT_TRACE_CONTROL_STOP);
            session_ = 0;
            return false;
        }
        consumer_ = std::thread([this] {
            const ULONG rc = ProcessTrace(&trace_, 1, nullptr, nullptr);
            if (!stopping_.load()) {
                {
                    std::lock_guard<std::mutex> l(fail_mu_);
                    failure_reason_ = rc == ERROR_SUCCESS ? "ETW session stopped externally"
                                                          : "ProcessTrace failed: " + last_error_text(rc);
                }
                alive_.store(false);
            }
        });
        refresher_ = std::thread([this] {
            while (!stopping_) {
                for (int i = 0; i < 20 && !stopping_; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                if (!stopping_) refresh_threads();
            }
        });
        return true;
    }

    std::vector<HardFault> drain() override {
        std::lock_guard<std::mutex> l(mu_);
        std::vector<HardFault> out;
        out.swap(pending_);
        return out;
    }

    std::uint64_t dropped() const override { return dropped_.load(); }

    std::uint64_t now_ns() const override {
        LARGE_INTEGER c{};
        QueryPerformanceCounter(&c);
        return qpc_to_ns(c.QuadPart, qpc_freq_);
    }

    bool alive() const override { return alive_.load(); }

    std::string failure_reason() const override {
        std::lock_guard<std::mutex> l(fail_mu_);
        return failure_reason_;
    }

private:
    static void WINAPI on_event(PEVENT_RECORD r) {
        auto* self = static_cast<EtwTracer*>(r->UserContext);
        if (!self) return;
        const auto op = r->EventHeader.EventDescriptor.Opcode;
        if (IsEqualGUID(r->EventHeader.ProviderId, kPageFaultGuid) && op == kOpHardFault) {
            self->hard_fault(r);
        } else if (IsEqualGUID(r->EventHeader.ProviderId, kThreadGuid) &&
                   (op == kOpThreadStart || op == kOpThreadEnd || op == kOpThreadDcStart || op == kOpThreadDcEnd)) {
            self->thread_event(r, op == kOpThreadStart || op == kOpThreadDcStart);
        }
    }

    void thread_event(PEVENT_RECORD r, bool started) {
        if (r->UserDataLength < 8) return;
        const auto* d = static_cast<const unsigned char*>(r->UserData);
        std::uint32_t proc_id = 0, tid = 0;
        std::memcpy(&proc_id, d, 4);
        std::memcpy(&tid, d + 4, 4);
        std::lock_guard<std::mutex> l(tmu_);
        if (started) {
            if (proc_id == pid_) threads_.insert(tid);
        } else {
            threads_.erase(tid);
        }
    }

    void hard_fault(PEVENT_RECORD r) {
        const bool p64 = (r->EventHeader.Flags & EVENT_HEADER_FLAG_64_BIT_HEADER) != 0;
        const std::size_t ptr = p64 ? 8 : 4;
        const std::size_t need = 8 + 8 + ptr + ptr + 4 + 4;
        if (r->UserDataLength < need) return;
        const auto* d = static_cast<const unsigned char*>(r->UserData);
        std::uint64_t va = 0;
        std::memcpy(&va, d + 16, ptr);
        std::uint32_t tid = 0, bytes = 0;
        std::memcpy(&tid, d + 16 + 2 * ptr, 4);
        std::memcpy(&bytes, d + 16 + 2 * ptr + 4, 4);
        const bool mine = etw_fault_matches_target(r->EventHeader.ProcessId, pid_, owns_thread(tid));
        if (!mine) return;
        std::lock_guard<std::mutex> l(mu_);
        if (pending_.size() >= kMaxPending) {
            ++dropped_;
            return;
        }
        pending_.push_back({va, bytes, qpc_to_ns(r->EventHeader.TimeStamp.QuadPart, qpc_freq_)});
    }

    bool owns_thread(std::uint32_t tid) {
        std::lock_guard<std::mutex> l(tmu_);
        return threads_.count(tid) != 0;
    }

    void refresh_threads() {
        std::unordered_set<std::uint32_t> t;
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snap == INVALID_HANDLE_VALUE) return;
        THREADENTRY32 te{};
        te.dwSize = sizeof te;
        for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te))
            if (te.th32OwnerProcessID == pid_) t.insert(te.th32ThreadID);
        CloseHandle(snap);
        std::lock_guard<std::mutex> l(tmu_);
        threads_.swap(t);
    }

    std::uint32_t pid_;
    const std::uint64_t qpc_freq_;  // set once before the consumer thread starts; read-only after
    const std::wstring session_name_;
    TRACEHANDLE session_ = 0;
    TRACEHANDLE trace_ = INVALID_PROCESSTRACE_HANDLE;
    std::thread consumer_, refresher_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> alive_{true};
    mutable std::mutex fail_mu_;
    std::string failure_reason_;
    std::mutex mu_, tmu_;
    std::vector<HardFault> pending_;
    std::unordered_set<std::uint32_t> threads_;
    std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace

std::wstring etw_session_name(std::uint32_t self_pid) {
    return L"SonderXrayHardFaults-" + std::to_wstring(self_pid);
}

bool etw_fault_matches_target(std::uint32_t event_pid, std::uint32_t target_pid, bool tid_in_target) {
    if (event_pid == target_pid) return true;
    // Only fall back to TID matching when the kernel event carries no specific user PID
    // (Idle=0, System=4, or unknown=0xFFFFFFFF). A different valid PID must not match a recycled TID.
    if (event_pid != 0 && event_pid != 4 && event_pid != 0xFFFFFFFFu) return false;
    return tid_in_target;
}

std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t pid, std::string& err) {
    auto t = std::make_unique<EtwTracer>(pid);
    if (!t->start(err)) return nullptr;
    return t;
}

}  // namespace xray

#else

namespace xray {
std::wstring etw_session_name(std::uint32_t self_pid) {
    return L"SonderXrayHardFaults-" + std::to_wstring(self_pid);
}

bool etw_fault_matches_target(std::uint32_t event_pid, std::uint32_t target_pid, bool tid_in_target) {
    if (event_pid == target_pid) return true;
    if (event_pid != 0 && event_pid != 4 && event_pid != 0xFFFFFFFFu) return false;
    return tid_in_target;
}

std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t, std::string& err) {
    err = "hard-fault tracing is implemented for Windows (ETW) only";
    return nullptr;
}
}  // namespace xray

#endif
