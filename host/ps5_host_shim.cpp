// Linux host implementation of PS5 Direct Memory, virtual range reservation,
// protection query, thread scheduling, and controller stubs for headless NRO testing.

#include "platform/memory_account.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/falloc.h>
#include <malloc.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <x86intrin.h>

namespace {

constexpr uint64_t kUnitBytes = PS5_KERNEL_PAGE_SIZE;
constexpr uint64_t kMaxDmBytes = 16ull << 30; // 16 GiB max physical window
constexpr size_t kMaxDmUnits = static_cast<size_t>(kMaxDmBytes / kUnitBytes);
constexpr size_t kBitmapWords = kMaxDmUnits / 64u;

pthread_mutex_t g_dm_mtx = PTHREAD_MUTEX_INITIALIZER;
int g_dm_fd = -1;
uint64_t g_dm_pool_bytes = 12ull << 30; // Default 12 GiB simulated Direct Memory pool
uint64_t g_dm_used_bytes = 0;
uint64_t g_dm_bitmap[kBitmapWords]{};

bool EnsureDmFdLocked() {
    if (g_dm_fd >= 0) return true;
    g_dm_fd = memfd_create("mariachii_dm", 0);
    if (g_dm_fd < 0) return false;
    if (ftruncate(g_dm_fd, static_cast<off_t>(kMaxDmBytes)) != 0) {
        close(g_dm_fd);
        g_dm_fd = -1;
        return false;
    }
    return true;
}

int ToLinuxProt(int ps5_prot) {
    int p = 0;
    if (ps5_prot & PS5_KERNEL_PROT_CPU_READ) p |= PROT_READ;
    if (ps5_prot & PS5_KERNEL_PROT_CPU_WRITE) p |= PROT_WRITE;
    if (ps5_prot & PS5_KERNEL_PROT_CPU_EXEC) p |= PROT_EXEC;
    return p;
}

inline bool BitTest(size_t idx) {
    return (g_dm_bitmap[idx >> 6] & (1ull << (idx & 63u))) != 0ull;
}
inline void BitSet(size_t idx) {
    g_dm_bitmap[idx >> 6] |= (1ull << (idx & 63u));
}
inline void BitClear(size_t idx) {
    g_dm_bitmap[idx >> 6] &= ~(1ull << (idx & 63u));
}

} // namespace

extern "C" {

void mariachii_host_set_dm_pool_bytes(uint64_t bytes) {
    pthread_mutex_lock(&g_dm_mtx);
    const uint64_t clamped = std::max<uint64_t>(256ull << 20, std::min<uint64_t>(bytes, kMaxDmBytes));
    g_dm_pool_bytes = (clamped + kUnitBytes - 1ull) & ~(kUnitBytes - 1ull);
    pthread_mutex_unlock(&g_dm_mtx);
}

int64_t sceKernelGetDirectMemorySize(void) {
    pthread_mutex_lock(&g_dm_mtx);
    const int64_t sz = static_cast<int64_t>(g_dm_pool_bytes);
    pthread_mutex_unlock(&g_dm_mtx);
    return sz;
}

int32_t sceKernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t length,
                                      size_t alignment, int /*memory_type*/, int64_t* physical_start) {
    if (physical_start == nullptr || length == 0 || (length & (kUnitBytes - 1ull)) != 0) {
        return -1;
    }
    const size_t align_bytes = std::max<size_t>(alignment, PS5_KERNEL_DIRECT_ALIGNMENT);
    if ((align_bytes & (align_bytes - 1u)) != 0u) return -1;

    pthread_mutex_lock(&g_dm_mtx);
    if (!EnsureDmFdLocked()) {
        pthread_mutex_unlock(&g_dm_mtx);
        return -1;
    }
    const uint64_t lo_b = (search_start > 0) ? static_cast<uint64_t>(search_start) : 0ull;
    const uint64_t hi_b = (search_end > 0 && static_cast<uint64_t>(search_end) < g_dm_pool_bytes)
                              ? static_cast<uint64_t>(search_end)
                              : g_dm_pool_bytes;
    if (hi_b <= lo_b || hi_b - lo_b < length) {
        pthread_mutex_unlock(&g_dm_mtx);
        return -1;
    }

    const size_t lo_u = static_cast<size_t>((lo_b + kUnitBytes - 1ull) / kUnitBytes);
    const size_t hi_u = static_cast<size_t>(hi_b / kUnitBytes);
    const size_t need_u = length / static_cast<size_t>(kUnitBytes);
    const size_t step_u = align_bytes / static_cast<size_t>(kUnitBytes);

    size_t start_u = ((lo_u + step_u - 1u) / step_u) * step_u;
    while (start_u + need_u <= hi_u) {
        size_t conflict = need_u;
        for (size_t i = 0; i < need_u; ++i) {
            if (BitTest(start_u + i)) {
                conflict = i;
                break;
            }
        }
        if (conflict == need_u) {
            for (size_t i = 0; i < need_u; ++i) {
                BitSet(start_u + i);
            }
            g_dm_used_bytes += length;
            *physical_start = static_cast<int64_t>(start_u * kUnitBytes);
            mariachii::platform::MemoryAccount::HostDirectAlloc(
                *physical_start, length, reinterpret_cast<uintptr_t>(__builtin_return_address(0)));
            pthread_mutex_unlock(&g_dm_mtx);
            return 0;
        }
        const size_t next_min = start_u + conflict + 1u;
        start_u = ((next_min + step_u - 1u) / step_u) * step_u;
    }
    pthread_mutex_unlock(&g_dm_mtx);
    return -1;
}

int32_t sceKernelAllocateDirectMemoryForApp(int64_t search_start, int64_t search_end, size_t length,
                                            size_t alignment, int memory_type, int64_t* physical_start) {
    return sceKernelAllocateDirectMemory(search_start, search_end, length, alignment, memory_type, physical_start);
}

int32_t sceKernelReleaseDirectMemory(int64_t start, size_t length) {
    if (start < 0 || !length || length % kUnitBytes || start % kUnitBytes ||
        length > kMaxDmBytes || static_cast<uint64_t>(start) > kMaxDmBytes - length) return -1;
    const uint64_t s = static_cast<uint64_t>(start);
    const uint64_t e = s + length;

    pthread_mutex_lock(&g_dm_mtx);
    const size_t su = static_cast<size_t>(s / kUnitBytes);
    const size_t eu = static_cast<size_t>(e / kUnitBytes);
    size_t freed_u = 0;
    for (size_t u = su; u < eu;) {
        if (!BitTest(u)) {
            ++u;
            continue;
        }
        const size_t begin = u;
        while (u < eu && BitTest(u)) BitClear(u++);
        freed_u += u - begin;
        mariachii::platform::MemoryAccount::HostDirectFree(
            static_cast<int64_t>(begin * kUnitBytes), (u - begin) * kUnitBytes);
    }
    const uint64_t freed_b = static_cast<uint64_t>(freed_u) * kUnitBytes;
    g_dm_used_bytes = (g_dm_used_bytes >= freed_b) ? (g_dm_used_bytes - freed_b) : 0ull;
    const int fd = g_dm_fd;
    // Do not let another thread reuse this range before its old contents are discarded.
    if (fd >= 0) {
        (void)fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                        static_cast<off_t>(s), static_cast<off_t>(e - s));
    }
    pthread_mutex_unlock(&g_dm_mtx);
    return 0;
}

int32_t sceKernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end, size_t alignment,
                                           int64_t* physical_start, size_t* available) {
    pthread_mutex_lock(&g_dm_mtx);
    const uint64_t lo_b = (search_start > 0) ? static_cast<uint64_t>(search_start) : 0ull;
    const uint64_t hi_b = (search_end > 0 && static_cast<uint64_t>(search_end) < g_dm_pool_bytes)
                              ? static_cast<uint64_t>(search_end)
                              : g_dm_pool_bytes;
    const size_t step_u = std::max<size_t>(1u, alignment / static_cast<size_t>(kUnitBytes));
    const size_t lo_u = static_cast<size_t>((lo_b + kUnitBytes - 1ull) / kUnitBytes);
    const size_t hi_u = static_cast<size_t>(hi_b / kUnitBytes);
    size_t best_start = 0;
    size_t best_len = 0;
    size_t u = ((lo_u + step_u - 1u) / step_u) * step_u;
    while (u < hi_u) {
        if (BitTest(u)) {
            u = ((u + 1u + step_u - 1u) / step_u) * step_u;
            continue;
        }
        size_t run = 0;
        while (u + run < hi_u && !BitTest(u + run)) ++run;
        if (run > best_len) {
            best_len = run;
            best_start = u;
        }
        u = ((u + run + 1u + step_u - 1u) / step_u) * step_u;
    }
    pthread_mutex_unlock(&g_dm_mtx);
    if (physical_start) *physical_start = static_cast<int64_t>(best_start * kUnitBytes);
    if (available) *available = best_len * static_cast<size_t>(kUnitBytes);
    return best_len > 0 ? 0 : -1;
}

int32_t sceKernelReserveVirtualRange(void** address, size_t length, int flags, size_t alignment) {
    if (address == nullptr || length == 0) return -1;
    if ((flags & PS5_KERNEL_MAP_FIXED) != 0) {
        if (*address == nullptr) return -1;
        void* r = mmap(*address, length, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
        return (r == *address) ? 0 : -1;
    }

    const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t align = std::max<size_t>(alignment, page_sz);
    const size_t over = length + align;
    void* raw = mmap(nullptr, over, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED || raw == nullptr) return -1;

    const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_u = (raw_u + align - 1u) & ~(align - 1u);
    const size_t lead = aligned_u - raw_u;
    const size_t trail = over - lead - length;
    if (lead > 0) (void)munmap(reinterpret_cast<void*>(raw_u), lead);
    if (trail > 0) (void)munmap(reinterpret_cast<void*>(aligned_u + length), trail);
    *address = reinterpret_cast<void*>(aligned_u);
    return 0;
}

int32_t sceKernelMapDirectMemory(void** address, size_t length, int protection, int flags,
                                 int64_t direct_start, size_t alignment) {
    if (address == nullptr || length == 0 || direct_start < 0) return -1;
    pthread_mutex_lock(&g_dm_mtx);
    const bool ok_fd = EnsureDmFdLocked();
    const int fd = g_dm_fd;
    pthread_mutex_unlock(&g_dm_mtx);
    if (!ok_fd || fd < 0) return -1;

    void* target = *address;
    bool reserved_temp = false;
    if ((flags & PS5_KERNEL_MAP_FIXED) == 0 && target == nullptr) {
        if (sceKernelReserveVirtualRange(&target, length, 0, alignment) != 0) {
            return -1;
        }
        reserved_temp = true;
    }
    if (target == nullptr) return -1;

    void* r = mmap(target, length, ToLinuxProt(protection), MAP_SHARED | MAP_FIXED,
                   fd, static_cast<off_t>(direct_start));
    if (r == MAP_FAILED || r != target) {
        if (reserved_temp) (void)munmap(target, length);
        return -1;
    }
    *address = r;
    return 0;
}

int32_t sceKernelMprotect(const void* address, size_t length, int protection) {
    if (address == nullptr || length == 0) return -1;
    return (mprotect(const_cast<void*>(address), length, ToLinuxProt(protection)) == 0) ? 0 : -1;
}

int32_t sceKernelMunmap(void* address, size_t length) {
    if (address == nullptr || length == 0) return -1;
    return (munmap(address, length) == 0) ? 0 : -1;
}

int32_t sceKernelQueryMemoryProtection(void* address, void** start, void** end, uint32_t* protection) {
    const size_t page_sz = 4096u;
    const uintptr_t page = reinterpret_cast<uintptr_t>(address) & ~(page_sz - 1u);
    if (msync(reinterpret_cast<void*>(page), page_sz, MS_ASYNC) != 0) {
        return -1;
    }
    if (start) *start = reinterpret_cast<void*>(page);
    if (end) *end = reinterpret_cast<void*>(page + page_sz);
    if (protection) *protection = PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE;
    return 0;
}

int32_t sceKernelAvailableFlexibleMemorySize(size_t* available) {
    if (available) *available = 512ull << 20;
    return 0;
}

int32_t sceKernelConfiguredFlexibleMemorySize(size_t* configured) {
    if (configured) *configured = 1024ull << 20;
    return 0;
}

int32_t sceKernelJitCreateSharedMemory(const char* name, size_t length, int /*max_protection*/, int* fd) {
    if (!fd || length == 0) return -1;
    const int mfd = memfd_create(name ? name : "mariachii_jit", 0);
    if (mfd < 0) return -1;
    if (ftruncate(mfd, static_cast<off_t>(length)) != 0) {
        close(mfd);
        return -1;
    }
    *fd = mfd;
    return 0;
}

int32_t sceKernelJitCreateAliasOfSharedMemory(int fd, int /*max_protection*/, int* alias_fd) {
    if (!alias_fd || fd < 0) return -1;
    const int dfd = dup(fd);
    if (dfd < 0) return -1;
    *alias_fd = dfd;
    return 0;
}

int32_t sceKernelJitMapSharedMemory(int fd, int protection, void** address) {
    if (!address || fd < 0) return -1;
    const off_t sz = lseek(fd, 0, SEEK_END);
    if (sz <= 0) return -1;
    void* p = mmap(*address, static_cast<size_t>(sz), ToLinuxProt(protection), MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return -1;
    *address = p;
    return 0;
}

uint64_t sceKernelReadTsc(void) {
    return __rdtsc();
}

int32_t sceKernelGetCurrentCpu(void) {
    return sched_getcpu();
}

int32_t scePthreadGetaffinity(pthread_t /*thread*/, uint64_t* mask) {
    if (mask) *mask = 0xFFFFull;
    return 0;
}

int32_t scePthreadSetaffinity(pthread_t /*thread*/, uint64_t /*mask*/) {
    return 0;
}

int32_t scePthreadSetprio(pthread_t /*thread*/, int /*prio*/) {
    return 0;
}

int32_t sceKernelUsleep(uint32_t microseconds) {
    return usleep(microseconds);
}

bool ps5_memory_query(struct ps5_memory_stats* stats) {
    if (!stats) return false;
    pthread_mutex_lock(&g_dm_mtx);
    const uint64_t total = g_dm_pool_bytes;
    const uint64_t used = std::min<uint64_t>(g_dm_used_bytes, total);
    const size_t total_u = static_cast<size_t>(total / kUnitBytes);
    size_t best_run = 0;
    size_t cur_run = 0;
    unsigned ranges = 0;
    // Skip uniformly allocated/free 1 MiB runs under the allocator lock.
    for (size_t start = 0; start < total_u; start += 64) {
        const size_t count = std::min<size_t>(64, total_u - start);
        const uint64_t word = g_dm_bitmap[start >> 6];
        if (word == 0) {
            if (cur_run == 0) ++ranges;
            cur_run += count;
            if (cur_run > best_run) best_run = cur_run;
        } else if (word == UINT64_MAX) {
            cur_run = 0;
        } else {
            for (size_t i = 0; i < count; ++i) {
                if (word & (1ull << i)) {
                    cur_run = 0;
                } else {
                    if (cur_run == 0) ++ranges;
                    if (++cur_run > best_run) best_run = cur_run;
                }
            }
        }
    }
    pthread_mutex_unlock(&g_dm_mtx);

    stats->total_bytes = total;
    stats->free_bytes = total - used;
    stats->largest_bytes = static_cast<uint64_t>(best_run) * kUnitBytes;
    stats->flexible_bytes = 512ull << 20;
    stats->free_ranges = ranges;
    return true;
}

void ps5_heap_trim(void) {
    (void)malloc_trim(0);
}

void ps5_heap_stats(struct ps5_heap_stats* stats) {
    if (stats) std::memset(stats, 0, sizeof(*stats));
}

void* ps5_heap_malloc(size_t bytes) { return std::malloc(bytes); }
void* ps5_heap_calloc(size_t count, size_t bytes) { return std::calloc(count, bytes); }
void* ps5_heap_memalign(size_t alignment, size_t bytes) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, std::max<size_t>(alignment, sizeof(void*)), bytes) != 0) return nullptr;
    return ptr;
}
void* ps5_heap_realloc(void* pointer, size_t bytes) { return std::realloc(pointer, bytes); }
void ps5_heap_free(void* pointer) { std::free(pointer); }
size_t ps5_heap_usable_size(const void* pointer) { return malloc_usable_size(const_cast<void*>(pointer)); }
bool ps5_heap_owns(const void* pointer) { return pointer != nullptr; }

// Headless controller & user service stubs (with optional host test simulator up to 8 pads)
struct HostMockPadSlot {
    int32_t user_id = -1;
    int32_t port_type = 0;
    int32_t index = 0;
    bool open = false;
    bool enabled = false;
    bool motion = false; // scePadSetMotionSensorState: the sample's sensors read 0 while off
    uint8_t sample[120]{};
};
static HostMockPadSlot g_host_mock_pads[8]{};
static bool g_host_mock_active = false;
static int32_t g_host_mock_init_uid = 1;

void mariachii_host_reset_mock_pads(void) {
    for (auto& s : g_host_mock_pads) s = HostMockPadSlot{};
    g_host_mock_active = false;
    g_host_mock_init_uid = 1;
}
void mariachii_host_set_mock_pad(uint32_t slot, int32_t user_id, int32_t port_type,
                                 const void* sample120, bool enabled) {
    if (slot >= 8u) return;
    g_host_mock_active = true;
    auto& s = g_host_mock_pads[slot];
    s.user_id = user_id;
    s.port_type = port_type;
    s.index = 0;
    s.enabled = enabled;
    if (!enabled) s.open = false;
    if (sample120) std::memcpy(s.sample, sample120, 120);
    else std::memset(s.sample, 0, 120);
    if (slot == 0u && enabled && user_id >= 0) g_host_mock_init_uid = user_id;
}

int sceUserServiceInitialize(const void* /*params*/) { return 0; }
int sceUserServiceGetInitialUser(int32_t* user_id) {
    if (user_id) *user_id = g_host_mock_active ? g_host_mock_init_uid : 1;
    return 0;
}
int sceUserServiceGetLoginUserIdList(void* login_user_id_list) {
    if (!login_user_id_list) return -1;
    auto* ids = static_cast<int32_t*>(login_user_id_list);
    for (int i = 0; i < 8; ++i) ids[i] = -1;
    if (!g_host_mock_active) {
        ids[0] = 1;
        return 0;
    }
    int out = 0;
    for (int i = 0; i < 8 && out < 8; ++i) {
        if (!g_host_mock_pads[i].enabled || g_host_mock_pads[i].user_id < 0) continue;
        bool dup = false;
        for (int j = 0; j < out; ++j) {
            if (ids[j] == g_host_mock_pads[i].user_id) { dup = true; break; }
        }
        if (!dup) ids[out++] = g_host_mock_pads[i].user_id;
    }
    return 0;
}
int scePadInit(void) { return 0; }
int scePadOpen(int32_t user_id, int32_t port_type, int32_t index, const void* /*params*/) {
    if (!g_host_mock_active) return -1;
    for (int i = 0; i < 8; ++i) {
        auto& s = g_host_mock_pads[i];
        if (s.enabled && s.user_id == user_id && s.port_type == port_type && s.index == index) {
            if (s.open) return static_cast<int>(0x80920004u); // SCE_PAD_ERROR_ALREADY_OPENED
            s.open = true;
            return 100 + i;
        }
    }
    return -1;
}
int scePadGetHandle(int32_t user_id, int32_t port_type, int32_t index) {
    if (!g_host_mock_active) return -1;
    for (int i = 0; i < 8; ++i) {
        const auto& s = g_host_mock_pads[i];
        if (s.enabled && s.open && s.user_id == user_id && s.port_type == port_type && s.index == index) {
            return 100 + i;
        }
    }
    return -1;
}
int scePadReadState(int32_t handle, void* sample) {
    if (!g_host_mock_active || !sample) return -1;
    const int idx = handle - 100;
    if (idx < 0 || idx >= 8) return -1;
    const auto& s = g_host_mock_pads[idx];
    if (!s.enabled || !s.open) return -1;
    std::memcpy(sample, s.sample, 120);
    if (!s.motion) std::memset(static_cast<uint8_t*>(sample) + 0x1C, 0, 24); // accel + gyro
    return 0;
}
int scePadRead(int32_t handle, void* samples, int32_t capacity) {
    if (capacity <= 0) return 0;
    return (scePadReadState(handle, samples) == 0) ? 1 : -1;
}
int scePadClose(int32_t handle) {
    const int idx = handle - 100;
    if (g_host_mock_active && idx >= 0 && idx < 8) {
        g_host_mock_pads[idx].open = false;
        g_host_mock_pads[idx].motion = false;
    }
    return 0;
}
int scePadSetMotionSensorState(int32_t handle, bool enable) {
    const int idx = handle - 100;
    if (!g_host_mock_active || idx < 0 || idx >= 8 || !g_host_mock_pads[idx].open) return -1;
    g_host_mock_pads[idx].motion = enable;
    return 0;
}
int scePadSetTiltCorrectionState(int32_t handle, bool /*enable*/) {
    const int idx = handle - 100;
    return (g_host_mock_active && idx >= 0 && idx < 8 && g_host_mock_pads[idx].open) ? 0 : -1;
}
int scePadSetAngularVelocityDeadbandState(int32_t handle, bool /*enable*/) {
    const int idx = handle - 100;
    return (g_host_mock_active && idx >= 0 && idx < 8 && g_host_mock_pads[idx].open) ? 0 : -1;
}

} // extern "C"

namespace mariachii::platform::MemoryAccount {

void ReleaseHostGpuDm(HostDmExtent& extent) {
    if (extent.offset >= 0) sceKernelReleaseDirectMemory(extent.offset, extent.bytes);
    for (const auto& run : extent.pieces) sceKernelReleaseDirectMemory(run.offset, run.bytes);
    extent = {};
}

// Mirror the ordinary, non-window BO path in radv_ps5_platform.c. A fragmented
// fallback commits whole 2 MiB pieces even when the last piece is only partly used.
bool ReserveHostGpuDm(size_t requested, HostDmExtent& out) {
    constexpr size_t large = 2ull << 20;
    constexpr size_t page = PS5_KERNEL_PAGE_SIZE;
    if (!requested || requested > kMaxDmBytes || out.bytes) return false;
    const size_t bytes = (requested + page - 1) & ~(page - 1);
    const size_t alignment = bytes >= large ? large : PS5_KERNEL_DIRECT_ALIGNMENT;
    int64_t offset = -1;
    if (!sceKernelAllocateDirectMemory(0, 0, bytes, alignment, 0, &offset)) {
        out.offset = offset;
        out.bytes = bytes;
        return true;
    }
    if (bytes <= large) return false;
    const size_t span = (bytes + large - 1) & ~(large - 1);
    unsigned misses = 0;
    while (out.bytes < span && out.pieces.size() < 256 && misses < 4) {
        size_t largest = 0;
        if (sceKernelAvailableDirectMemorySize(0, 0, large, nullptr, &largest)) break;
        const size_t take = std::min(span - out.bytes, largest & ~(large - 1));
        if (!take) break;
        if (sceKernelAllocateDirectMemory(0, 0, take, large, 0, &offset)) {
            ++misses;
            continue;
        }
        out.pieces.push_back({offset, take});
        out.bytes += take;
    }
    if (out.bytes == span) return true;
    ReleaseHostGpuDm(out);
    return false;
}

} // namespace mariachii::platform::MemoryAccount
