#pragma once

// Windows stand-in for <unistd.h>, on the include path only for Windows builds of nup_unpack.
// Maps the POSIX file I/O that loader/nup_archive.cpp uses onto the CRT / Win32 API, so the
// archive reader compiles unmodified on MSVC and MinGW-w64.

#if defined(__MINGW32__)
#include_next <unistd.h>
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// Pull in every header that declares a name redefined below, before the macros exist.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef _MSC_VER
typedef std::intptr_t ssize_t;
#endif

// Binary mode: the CRT's default text mode would rewrite 0x0A bytes as 0x0D 0x0A.
#undef O_RDONLY
#undef O_WRONLY
#define O_RDONLY (_O_RDONLY | _O_BINARY)
#define O_WRONLY (_O_WRONLY | _O_BINARY)

// 64-bit sizes and offsets: archives are far beyond 2 GiB, Windows off_t / struct stat are 32-bit.
#undef stat
#undef fstat
#undef off_t
#define stat _stat64
#define fstat _fstat64
#define off_t std::int64_t

#define mkdir(path, mode) _mkdir(path)

// Positioned read with no shared file-pointer state (safe across threads).
inline ssize_t pread(int fd, void* buf, std::size_t count, std::int64_t offset) {
    const HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(static_cast<std::uint64_t>(offset) & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(static_cast<std::uint64_t>(offset) >> 32);
    const DWORD want = count > 0x40000000u ? 0x40000000u : static_cast<DWORD>(count);
    DWORD got = 0;
    if (!ReadFile(h, buf, want, &got, &ov)) {
        if (GetLastError() == ERROR_HANDLE_EOF) return 0;
        errno = EIO;
        return -1;
    }
    return static_cast<ssize_t>(got);
}

// Callers release with std::free(), so this must be plain malloc (not _aligned_malloc). The
// alignment only serves O_DIRECT writes, which do not exist on Windows.
inline int posix_memalign(void** out, std::size_t, std::size_t size) {
    *out = std::malloc(size);
    return *out ? 0 : ENOMEM;
}
