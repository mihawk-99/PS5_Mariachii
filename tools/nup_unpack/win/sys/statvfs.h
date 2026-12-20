#pragma once

// Windows stand-in for <sys/statvfs.h> (free-space query only), for Windows builds of nup_unpack.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

struct statvfs {
    unsigned long long f_bavail = 0;
    unsigned long long f_blocks = 0;
    unsigned long long f_frsize = 1;
};

inline int statvfs(const char* path, struct statvfs* out) {
    ULARGE_INTEGER avail{}, total{};
    if (!GetDiskFreeSpaceExA(path, &avail, &total, nullptr)) return -1;
    out->f_bavail = avail.QuadPart;
    out->f_blocks = total.QuadPart;
    out->f_frsize = 1;
    return 0;
}
