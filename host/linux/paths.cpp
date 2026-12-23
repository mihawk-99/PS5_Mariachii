// SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
// SPDX-License-Identifier: GPL-3.0-only

// The title names its files by console path. On Linux those paths live elsewhere:
//   /data/mariachii/...  ->  $MARIACHII_DATA, or $XDG_DATA_HOME/mariachii (~/.local/share/mariachii)
//   /app0/...            ->  ../share/mariachii beside the executable, or $MARIACHII_APP
// The linker sends every file call of the executable through here (--wrap in title.cmake).
#include "host/linux/paths.h"

#include <cerrno>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

extern "C" {
int __real_open(const char*, int, ...);
FILE* __real_fopen(const char*, const char*);
FILE* __real_fopen64(const char*, const char*);
int __real_stat(const char*, struct stat*);
int __real_stat64(const char*, struct stat64*);
int __real_access(const char*, int);
int __real_chmod(const char*, mode_t);
int __real_mkdir(const char*, mode_t);
int __real_rmdir(const char*);
int __real_unlink(const char*);
int __real_remove(const char*);
int __real_rename(const char*, const char*);
int __real_statvfs(const char*, struct statvfs*);
DIR* __real_opendir(const char*);
}

namespace {

constexpr char kData[] = "/data/mariachii";
constexpr char kApp[] = "/app0";

struct Roots {
    std::string data, app;
    Roots() {
        const char* env = std::getenv("MARIACHII_DATA");
        const char* xdg = std::getenv("XDG_DATA_HOME");
        const char* home = std::getenv("HOME");
        if (env && *env) data = env;
        else if (xdg && *xdg == '/') data = std::string(xdg) + "/mariachii";
        else data = std::string(home && *home ? home : ".") + "/.local/share/mariachii";
        while (data.size() > 1 && data.back() == '/') data.pop_back();
        for (size_t at = data.find('/', 1); at != data.npos; at = data.find('/', at + 1))
            __real_mkdir(data.substr(0, at).c_str(), 0755);
        __real_mkdir(data.c_str(), 0755);
        __real_mkdir((data + "/roms").c_str(), 0755);

        env = std::getenv("MARIACHII_APP");
        char exe[PATH_MAX];
        const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (env && *env) app = env;
        else if (n > 0) {
            app.assign(exe, static_cast<size_t>(n));
            app.resize(app.rfind('/'));
            app += "/../share/mariachii";
        }
    }
};

const Roots& GetRoots() {
    static const Roots roots;
    return roots;
}

// Resolves one path into its own storage. Anything outside the two roots passes through untouched.
class Path {
public:
    explicit Path(const char* path) : path_(path) {
        if (!path || path[0] != '/') return;
        if (!Map(path, kData, GetRoots().data)) Map(path, kApp, GetRoots().app);
    }
    operator const char*() const { return path_; }

private:
    bool Map(const char* path, const char* prefix, const std::string& root) {
        const size_t len = std::strlen(prefix);
        if (std::strncmp(path, prefix, len) != 0 || (path[len] != '/' && path[len] != '\0')) return false;
        const int n = std::snprintf(buffer_, sizeof(buffer_), "%s%s", root.c_str(), path + len);
        // Too long: keep the console path, which doesn't exist here, so the call fails cleanly.
        if (n > 0 && static_cast<size_t>(n) < sizeof(buffer_)) path_ = buffer_;
        return true;
    }
    const char* path_;
    char buffer_[PATH_MAX];
};

} // namespace

namespace mariachii::host {

std::string DisplayPath(const char* path) {
    std::string out = static_cast<const char*>(Path(path));
    const char* home = std::getenv("HOME");
    const size_t len = home ? std::strlen(home) : 0;
    if (len > 1 && out.compare(0, len, home) == 0 && out[len] == '/') out.replace(0, len, "~");
    return out;
}

} // namespace mariachii::host

extern "C" {

int __wrap_open(const char* path, int flags, ...) {
    mode_t mode = 0;
    if (flags & (O_CREAT | __O_TMPFILE)) {
        va_list args;
        va_start(args, flags);
        mode = va_arg(args, mode_t);
        va_end(args);
    }
    return __real_open(Path(path), flags, mode);
}
// Hardened compilers turn open() into this when the flags aren't a constant.
int __wrap___open_2(const char* path, int flags) { return __real_open(Path(path), flags); }
FILE* __wrap_fopen(const char* path, const char* mode) { return __real_fopen(Path(path), mode); }
FILE* __wrap_fopen64(const char* path, const char* mode) { return __real_fopen64(Path(path), mode); }
int __wrap_stat64(const char* path, struct stat64* st) { return __real_stat64(Path(path), st); }
int __wrap_stat(const char* path, struct stat* st) { return __real_stat(Path(path), st); }
int __wrap_access(const char* path, int mode) { return __real_access(Path(path), mode); }
int __wrap_chmod(const char* path, mode_t mode) { return __real_chmod(Path(path), mode); }
int __wrap_mkdir(const char* path, mode_t mode) { return __real_mkdir(Path(path), mode); }
int __wrap_rmdir(const char* path) { return __real_rmdir(Path(path)); }
int __wrap_unlink(const char* path) { return __real_unlink(Path(path)); }
int __wrap_remove(const char* path) { return __real_remove(Path(path)); }
int __wrap_rename(const char* from, const char* to) { return __real_rename(Path(from), Path(to)); }
int __wrap_statvfs(const char* path, struct statvfs* st) { return __real_statvfs(Path(path), st); }
DIR* __wrap_opendir(const char* path) { return __real_opendir(Path(path)); }

} // extern "C"
