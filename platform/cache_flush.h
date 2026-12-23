// SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <emmintrin.h>
#ifdef __CLFLUSHOPT__
#include <immintrin.h>
#else
#include <cpuid.h>
#endif

namespace mariachii::platform {

// Flush one cache line. Builds for a generic processor use CLFLUSHOPT only where it exists.
#ifdef __CLFLUSHOPT__
inline void FlushCacheLine(const void* line) { _mm_clflushopt(const_cast<void*>(line)); }
#else
inline const bool kHasClflushopt = [] {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 23)) != 0;
}();

inline void FlushCacheLine(const void* line) {
    if (kHasClflushopt) __asm__ volatile("clflushopt (%0)" : : "r"(line) : "memory");
    else _mm_clflush(line);
}
#endif

} // namespace mariachii::platform
