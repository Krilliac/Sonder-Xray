// Linux probe: /proc/<pid>/maps for file mappings, /proc/<pid>/pagemap for
// page presence. Used for CI and for Linux hosts; Windows is the primary target.
#if !defined(_WIN32)

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>

#include "probe.hpp"

namespace xray {
namespace {

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string read_comm(std::uint32_t pid) {
    std::ifstream f("/proc/" + std::to_string(pid) + "/comm");
    std::string s;
    std::getline(f, s);
    return s;
}

class LinuxProbe final : public Probe {
public:
    LinuxProbe(std::uint32_t pid, int pagemap_fd) : fd_(pagemap_fd) {
        info_.pid = pid;
        info_.name = read_comm(pid);
        info_.page_size = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
        info_.large_page_minimum = 2ull << 20;
    }
    ~LinuxProbe() override {
        if (fd_ >= 0) close(fd_);
    }
    const ProcessInfo& info() const override { return info_; }
    bool alive() override { return kill(static_cast<pid_t>(info_.pid), 0) == 0 || errno == EPERM; }

    std::vector<MappedFile> mapped_files() override {
        std::vector<MappedFile> out;
        std::ifstream f("/proc/" + std::to_string(info_.pid) + "/maps");
        std::string line;
        while (std::getline(f, line)) {
            unsigned long long lo = 0, hi = 0, off = 0, inode = 0;
            char perms[8] = {}, dev[32] = {};
            int consumed = 0;
            if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %31s %llu %n", &lo, &hi, perms, &off, dev, &inode,
                            &consumed) < 6 || inode == 0)
                continue;
            std::string path = line.substr(static_cast<std::size_t>(consumed));
            while (!path.empty() && std::isspace(static_cast<unsigned char>(path.front()))) path.erase(0, 1);
            if (path.empty() || path[0] != '/') continue;
            // Merge adjacent pieces of one mapping of the same file (the kernel splits
            // a view where protections differ).
            if (!out.empty() && out.back().path == path && out.back().base + out.back().bytes == lo &&
                out.back().file_offset + out.back().bytes == off) {
                out.back().bytes += hi - lo;
                continue;
            }
            out.push_back({path, lo, hi - lo, off});
        }
        return out;
    }

    bool query_pages(std::uint64_t base, std::uint64_t bytes, PageMap& pm, std::string& err) override {
        const std::uint64_t ps = info_.page_size;
        if (bytes == 0 || ps == 0) {
            err = "invalid page query range";
            return false;
        }
        if (bytes > std::numeric_limits<std::uint64_t>::max() - base) {
            err = "page query range overflow";
            return false;
        }
        const std::uint64_t end_addr = base + bytes;
        if (end_addr > std::numeric_limits<std::uint64_t>::max() - (ps - 1)) {
            err = "page query range overflow";
            return false;
        }
        const std::uint64_t first = base / ps;
        const std::uint64_t last = (end_addr + ps - 1) / ps;
        const std::uint64_t count = last - first;
        if (count == 0 || count > kMaxQueryPages) {
            err = "page query span exceeds limit";
            return false;
        }
        pm.base = first * ps;
        pm.page_size = ps;
        try {
            pm.flags.assign(static_cast<std::size_t>(count), 0);
            pm.node.assign(pm.flags.size(), 0);
        } catch (const std::bad_alloc&) {
            pm.flags.clear();
            pm.node.clear();
            err = "out of memory allocating page map";
            return false;
        }
        std::vector<std::uint64_t> buf(8192);
        for (std::uint64_t p = first; p < last;) {
            const std::uint64_t n = std::min<std::uint64_t>(buf.size(), last - p);
            const ssize_t got = pread(fd_, buf.data(), n * 8, static_cast<off_t>(p * 8));
            if (got < 0 || static_cast<std::uint64_t>(got) != n * 8) {
                err = "pagemap read failed";
                return false;
            }
            for (std::uint64_t i = 0; i < n; ++i) {
                const std::uint64_t e = buf[i];
                std::uint8_t fl = 0;
                if (e >> 63 & 1) fl |= kResident;
                if (e >> 62 & 1) fl |= kSwapped;
                if ((e >> 63 & 1) && !(e >> 56 & 1)) fl |= kShared;  // present but not exclusively mapped
                pm.flags[static_cast<std::size_t>(p - first + i)] = fl;
            }
            p += n;
        }
        return true;
    }

    bool counters(ProcessCounters& c) override {
        const std::string base = "/proc/" + std::to_string(info_.pid);
        std::ifstream st(base + "/stat");
        std::string s((std::istreambuf_iterator<char>(st)), std::istreambuf_iterator<char>());
        const auto rp = s.rfind(')');
        if (rp == std::string::npos) return false;
        std::istringstream is(s.substr(rp + 2));
        std::vector<std::string> fields;
        std::string tok;
        while (is >> tok) fields.push_back(tok);
        // After ')': state(0) ppid pgrp session tty tpgid flags minflt(7) cminflt majflt(9)
        if (fields.size() < 10) return false;
        c.page_faults = std::stoull(fields[7]) + std::stoull(fields[9]);
        std::ifstream status(base + "/status");
        std::string line;
        auto kb = [](const std::string& l) {
            std::istringstream ls(l.substr(l.find(':') + 1));
            std::uint64_t v = 0;
            ls >> v;
            return v * 1024;
        };
        while (std::getline(status, line)) {
            if (line.rfind("VmRSS:", 0) == 0) c.working_set = kb(line);
            else if (line.rfind("VmHWM:", 0) == 0) c.peak_working_set = kb(line);
            else if (line.rfind("RssAnon:", 0) == 0) c.private_bytes = kb(line);
            else if (line.rfind("VmSwap:", 0) == 0) c.pagefile_bytes = kb(line);
        }
        return true;
    }

    GpuSample gpu() override { return {}; }

private:
    ProcessInfo info_;
    int fd_;
};

}  // namespace

std::unique_ptr<Probe> open_probe(std::uint32_t pid, std::string& err) {
    const std::string path = "/proc/" + std::to_string(pid) + "/pagemap";
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + " (is the process yours, and does ptrace policy allow it?)";
        return nullptr;
    }
    return std::make_unique<LinuxProbe>(pid, fd);
}

std::vector<std::uint32_t> find_processes(const std::string& name) {
    std::vector<std::uint32_t> out;
    std::string want = lower(name);
    if (want.size() > 4 && want.substr(want.size() - 4) == ".exe") want.resize(want.size() - 4);
    DIR* d = opendir("/proc");
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        char* end = nullptr;
        const unsigned long pid = std::strtoul(e->d_name, &end, 10);
        if (!end || *end != '\0' || pid == 0) continue;
        struct stat st {};
        const std::string pdir = "/proc/" + std::string(e->d_name);
        if (::stat(pdir.c_str(), &st) != 0) continue;
        if (st.st_uid != getuid() && st.st_uid != geteuid()) continue;
        if (lower(read_comm(static_cast<std::uint32_t>(pid))) == want.substr(0, 15)) out.push_back(static_cast<std::uint32_t>(pid));
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

std::string platform_name() { return "linux"; }

}  // namespace xray

#endif
