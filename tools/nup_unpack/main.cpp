// nup_unpack: desktop (macOS / Linux / Windows) pre-decompressor for .nup archives.
//
// Runs the exact NupArchive::PrewarmLargeZstd() path the console runs at boot and writes the
// same nup_<ProgramId>_<file>_<size>.{bin,sNN} spill shards. Copy them to
// /data/mariachii/nup_cache/ on the console and the boot-time decompression is skipped.

// Standard headers first: on Windows the archive reader's headers pull in the POSIX stand-ins
// under win/, whose macros must not reach <filesystem>.
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "loader/nup_archive.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

namespace fs = std::filesystem;

namespace {

bool g_verbose = false;
bool g_progress_line = false;

void EndProgressLine() {
    if (g_progress_line) {
        std::fputc('\n', stderr);
        std::fflush(stderr);
        g_progress_line = false;
    }
}

} // namespace

namespace mariachii::platform {

void Log(const char* fmt, ...) {
    if (!g_verbose) return;
    EndProgressLine();
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

} // namespace mariachii::platform

namespace {

using mariachii::loader::NupArchive;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;

void Usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options] <file.nup> [more.nup ...]\n"
                 "\n"
                 "Pre-decompresses the large zstd RomFS members of each .nup into console-ready\n"
                 "cache shards (same names and contents the console writes at boot).\n"
                 "\n"
                 "Options:\n"
                 "  -o, --out DIR   Output cache directory (default: ./nup_cache)\n"
                 "  -v, --verbose   Print the archive reader's internal log\n"
                 "  -h, --help      Show this help\n"
                 "\n"
                 "Afterwards upload every file in DIR to /data/mariachii/nup_cache/ on the console.\n"
                 "Build this tool from the same source tree as the console build, or the console\n"
                 "will not recognize the shards and will decompress again.\n",
                 argv0);
}

void Progress(void*, uint64_t done, uint64_t total, double rate_mibs, const char* name) {
    if (total == 0) return;
    const double pct = 100.0 * static_cast<double>(done) / static_cast<double>(total);
    std::fprintf(stderr, "\r  [%5.1f%%] %6.2f / %6.2f GiB  %7.1f MiB/s  %-40.40s", pct,
                 static_cast<double>(done) / kGiB, static_cast<double>(total) / kGiB, rate_mibs,
                 name ? name : "");
    std::fflush(stderr);
    g_progress_line = true;
}

bool EnsureDir(const std::string& dir) {
    std::error_code ec;
    if (fs::is_directory(dir, ec)) return true;
    if (fs::create_directories(dir, ec)) return true;
    std::fprintf(stderr, "error: cannot create %s: %s\n", dir.c_str(), ec.message().c_str());
    return false;
}

// Lists finished shards for one program in the output dir (ignores in-progress .part files).
uint64_t ListShards(const std::string& dir, uint64_t program_id, unsigned* out_count) {
    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "nup_%016" PRIX64 "_", program_id);
    const size_t plen = std::strlen(prefix);
    std::vector<std::pair<std::string, uint64_t>> shards;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.compare(0, plen, prefix) != 0) continue;
        if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".part") == 0) continue;
        std::error_code sec;
        const uint64_t size = e.file_size(sec);
        if (!sec) shards.emplace_back(name, size);
    }
    std::sort(shards.begin(), shards.end());
    uint64_t total = 0;
    unsigned count = 0;
    for (const auto& [name, size] : shards) {
        std::printf("    %s  (%.1f MiB)\n", name.c_str(), static_cast<double>(size) / kMiB);
        total += size;
        ++count;
    }
    *out_count = count;
    return total;
}

bool UnpackOne(const char* path, const std::string& out_dir) {
    std::printf("%s\n", path);
    std::error_code ec;
    const fs::file_status st = fs::status(path, ec);
    if (!fs::exists(st)) {
        std::fprintf(stderr, "  error: file not found (check the path; quote names with spaces or brackets)\n");
        return false;
    }
    if (!fs::is_regular_file(st)) {
        std::fprintf(stderr, "  error: not a regular file\n");
        return false;
    }
    NupArchive nup;
    if (!nup.Open(path, out_dir.c_str())) {
        std::fprintf(stderr, "  error: not a valid/bootable .nup (run with -v for details)\n");
        return false;
    }
    const uint64_t pid = nup.Selected().program_id;
    std::printf("  program %016" PRIX64 ", %zu package(s)\n", pid, nup.Packages().size());

    const uint64_t t0 = mariachii::platform::NowNs();
    const bool ok = nup.PrewarmLargeZstd(&Progress, nullptr);
    EndProgressLine();
    const double sec = static_cast<double>(mariachii::platform::NowNs() - t0) / 1e9;
    if (!ok) {
        std::fprintf(stderr, "  error: decompression failed (disk full? run with -v for details)\n");
        return false;
    }

    unsigned count = 0;
    const uint64_t bytes = ListShards(out_dir, pid, &count);
    if (count == 0) {
        std::printf("  nothing to do: no zstd RomFS member is large enough to be pre-warmed\n");
    } else {
        std::printf("  %u shard file(s), %.2f GiB, in %.1f s\n", count, static_cast<double>(bytes) / kGiB, sec);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    std::setvbuf(stdout, nullptr, _IONBF, 0); // the Windows CRT has no line buffering
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    std::string out_dir = "nup_cache";
    std::vector<const char*> inputs;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) {
            Usage(argv[0]);
            return 0;
        } else if (!std::strcmp(a, "-v") || !std::strcmp(a, "--verbose")) {
            g_verbose = true;
        } else if (!std::strcmp(a, "-o") || !std::strcmp(a, "--out")) {
            if (++i >= argc) {
                std::fprintf(stderr, "error: %s needs a directory\n", a);
                return 2;
            }
            out_dir = argv[i];
        } else if (a[0] == '-' && a[1] != '\0') {
            std::fprintf(stderr, "error: unknown option %s\n\n", a);
            Usage(argv[0]);
            return 2;
        } else {
            inputs.push_back(a);
        }
    }
    if (inputs.empty()) {
        Usage(argv[0]);
        return 2;
    }
    while (out_dir.size() > 1 && (out_dir.back() == '/' || out_dir.back() == '\\')) out_dir.pop_back();
    if (!EnsureDir(out_dir)) return 1;

    int failed = 0;
    for (const char* in : inputs) {
        if (!UnpackOne(in, out_dir)) ++failed;
    }
    if (failed == 0) {
        std::printf("\nDone. Upload the files in %s/ to /data/mariachii/nup_cache/ on the console.\n",
                    out_dir.c_str());
    }
    return failed == 0 ? 0 : 1;
}
