// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "gpu/index_bounds.h"
#include "gpu/mframe.h"

#include <array>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

using mariachii::gpu::IndexBounds;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d\n", __LINE__); return false; } } while (0)

template<class T>
static bool Exercise() {
    constexpr uint64_t cpu = 0x103ffdu;
    std::array<T, 9> data{4, 3, 2, 7, 4, 1, 3, 5, 6};
    uint8_t bytes[sizeof(data) + 1]{};
    IndexBounds entry{};
    uint64_t first = 0, length = 0;
    bool dirty = false;
    auto resolve = [&](uint64_t frame, uint64_t mapping = 5) {
        std::memcpy(bytes + 1, data.data(), sizeof(data));
        return entry.Resolve<T>(bytes + 1, cpu, data.size(), frame, mapping,
            [&](uint64_t p, uint64_t n) { first = p; length = n; return !dirty; });
    };
    CHECK(!resolve(5));
    CHECK(entry.minimum == 1 && entry.maximum == 7);
    CHECK(resolve(5) && first == 0);
    CHECK(resolve(6) && first == cpu && length == sizeof(data));
    // The changed word is outside the three sampled positions.
    data[2] = 99;
    dirty = true;
    CHECK(!resolve(7) && entry.maximum == 99);
    dirty = false;
    CHECK(resolve(8));
    data[2] = 0;
    CHECK(!resolve(10) && entry.minimum == 0 && entry.maximum == 7);
    data[2] = 33;
    CHECK(!resolve(11, 6) && entry.maximum == 33);
    data.back() = 44;
    CHECK(!resolve(12, 6) && entry.maximum == 44);
    data[3] = static_cast<T>(-1);
    dirty = true;
    CHECK(!resolve(13, 6) && entry.maximum == (sizeof(T) == 1 ? 255u : 44u));
    return true;
}

static bool SharedRanges() {
    using mariachii::gpu::IndexPlan;
    auto plan = std::make_unique<IndexPlan>();
    const uint64_t cpu = 0x812001;
    uint16_t ids[4]{};
    std::array<std::array<uint16_t, 6>, 4> bytes{};
    for (auto& values : bytes) values = {5, 3, 4, 6, 2, 9};
    for (uint32_t frame = 1; frame <= 4; ++frame) {
        plan->Begin();
        if (frame == 3) bytes[2][1] = 31;
        for (unsigned i = 0; i < 128; ++i) {
            const unsigned j = i % 4;
            auto idx = plan->Append(cpu + 64 * j, 6, 2);
            CHECK(idx != IndexPlan::kNone);
            if (i < 4) ids[j] = idx;
            CHECK(ids[j] == idx);
        }
        CHECK(plan->count == 4);
        std::vector<std::thread> workers;
        for (uint32_t i = 0; i < 4; ++i) workers.emplace_back([&, i] {
            auto* data = reinterpret_cast<uint8_t*>(bytes[i].data());
            plan->Validate(plan->work[i], data, frame, 3, [&](uint64_t, uint64_t) {
                return frame != 3 || i != 2;
            });
        });
        for (auto& w : workers) w.join();
        for (unsigned i = 0; i < 4; ++i) {
            const auto& value = plan->slots[ids[i]];
            CHECK(value.unchanged == (frame > 1 && (i != 2 || frame != 3)));
            CHECK(value.bounds.maximum == ((i == 2 && frame >= 3) ? 31u : 9u));
        }
        CHECK(plan->Append(cpu, 6, 1) != ids[0]);
        CHECK(plan->Append(cpu, 5, 2) != ids[0]);
    }
    plan->epoch = UINT32_MAX;
    plan->Begin();
    CHECK(plan->count == 0 && plan->epoch == 1);
    // Overfill the bounded table. Every accepted range must still be reachable.
    std::vector<std::pair<uint64_t, uint16_t>> accepted;
    for (uint64_t i = 0; i < IndexPlan::kSlots * 2; ++i) {
        const auto address = cpu + i * 65536;
        const auto id = plan->Append(address, 3, 4);
        if (id != IndexPlan::kNone) accepted.emplace_back(address, id);
    }
    CHECK(plan->count == accepted.size() && plan->count <= IndexPlan::kSlots);
    for (const auto& [address, id] : accepted) CHECK(plan->Append(address, 3, 4) == id);
    return true;
}

static bool SplitMapping() {
    // The second U16 straddles the boundary. The last index is on a different CPU page.
    constexpr uint64_t gpu_va = 0x200ffd;
    const uint8_t head[]{0x04, 0x00, 0x34};
    const uint8_t tail[]{0x12, 0xff, 0xff, 0x01, 0x00};
    auto translate = [&](uint64_t va, uint64_t* span) -> const uint8_t* {
        if (va == gpu_va) {
            *span = sizeof(head);
            return head;
        }
        if (va == gpu_va + sizeof(head)) {
            *span = sizeof(tail);
            return tail;
        }
        return nullptr;
    };
    IndexBounds bounds{};
    CHECK(bounds.ScanMapped<uint16_t>(gpu_va, 4, translate));
    CHECK(bounds.minimum == 1 && bounds.maximum == 0x1234);
    CHECK(!bounds.ScanMapped<uint16_t>(gpu_va, 5, translate));
    CHECK(bounds.minimum == 1 && bounds.maximum == 0x1234);
    CHECK(bounds.ScanMapped<uint32_t>(gpu_va, 2, translate));
    CHECK(bounds.minimum == 0x0001ffff && bounds.maximum == 0x12340004);
    CHECK(bounds.ScanMapped<uint8_t>(gpu_va, 8, translate));
    CHECK(bounds.minimum == 0 && bounds.maximum == 255);
    CHECK(!bounds.ScanMapped<uint32_t>(UINT64_MAX - 1, 1, translate));
    CHECK(!bounds.ScanMapped<uint16_t>(gpu_va, 0, translate));
    return true;
}

// The captured host ring contains the exact bytes consumed by direct indexed
// draws. Use those bytes as an independent oracle for both cold and hot plans.
static bool Capture(const char* path) {
    using namespace mariachii::gpu;
    MframeData frame;
    CHECK(LoadMframeFromFile(path, &frame));
    CHECK(frame.draws.size() == frame.draw_res.size());
    const auto& slices = frame.vertex_slices;
    CHECK(std::is_sorted(slices.begin(), slices.end(), [](const auto& a, const auto& b) {
        return a.gpu_va < b.gpu_va;
    }));
    struct Reference {
        const uint8_t* data;
        uint32_t minimum, maximum;
        uint16_t id;
    };
    std::vector<Reference> refs;
    auto plan = std::make_unique<IndexPlan>();
    for (unsigned seq = 1; seq <= 2; ++seq) {
        refs.clear();
        plan->Begin();
        size_t missing = 0, bytes = 0;
        for (size_t i = 0; i < frame.draws.size(); ++i) {
            const auto& d = frame.draws[i];
            const auto& r = frame.draw_res[i];
            if (!d.pipeline_id || !d.vertex_count || !r.indexed || r.ib_in_ssbo ||
                r.host_ib_off == UINT64_MAX || r.indirect_gpu_va) continue;
            const uint32_t width = r.ib_format == 2 ? 4 : 2;
            const uint64_t size = static_cast<uint64_t>(d.vertex_count) * width;
            const uint64_t offset = r.host_ib_off;
            auto it = std::upper_bound(slices.begin(), slices.end(), offset,
                [](auto off, const auto& slice) { return off < slice.gpu_va; });
            if (it == slices.begin() || size > (--it)->data.size() ||
                offset - it->gpu_va > it->data.size() - size) {
                ++missing;
                continue;
            }
            const auto* data = it->data.data() + (offset - it->gpu_va);
            const auto id = plan->Append(offset, d.vertex_count, width);
            CHECK(id != IndexPlan::kNone);
            uint32_t minimum = UINT32_MAX, maximum = 0;
            for (size_t j = 0; j < size; j += width) {
                uint32_t n = 0;
                for (unsigned b = 0; b < width; ++b) n |= uint32_t(data[j + b]) << (8 * b);
                if (n == (width == 4 ? UINT32_MAX : UINT16_MAX)) continue;
                if (n < minimum) minimum = n;
                if (n > maximum) maximum = n;
            }
            // Replay the same draw with the first index crossing two mappings.
            const uint8_t first = data[0];
            auto split = [&](uint64_t va, uint64_t* span) -> const uint8_t* {
                if (va < offset || va - offset >= size) return nullptr;
                *span = va == offset ? 1u : size - (va - offset);
                return va == offset ? &first : data + (va - offset);
            };
            IndexBounds mapped{};
            CHECK(width == 4 ? mapped.ScanMapped<uint32_t>(offset, d.vertex_count, split)
                             : mapped.ScanMapped<uint16_t>(offset, d.vertex_count, split));
            CHECK(mapped.minimum == minimum && mapped.maximum == maximum);
            bytes += size;
            refs.push_back({data, minimum, maximum, id});
        }
        std::printf("index replay %u: %zu draws, %u ranges, %zu bytes, %zu missing\n",
                    seq, refs.size(), plan->count, bytes, missing);
        CHECK(!missing && !refs.empty());
        std::vector<bool> done(IndexPlan::kSlots);
        for (const auto& r : refs) {
            if (!done[r.id]) {
                const bool hit = plan->Validate(r.id, r.data, seq, 1, [](auto, auto) { return true; });
                CHECK(hit == (seq == 2));
                done[r.id] = true;
            }
            const auto& b = plan->slots[r.id].bounds;
            CHECK(b.minimum == r.minimum && b.maximum == r.maximum);
        }
    }
    return true;
}

template<class T>
static bool ExerciseWide() {
    constexpr uint64_t cpu = 0x204000u;
    constexpr T kRestart = static_cast<T>(-1);
    // Test vector + scalar tail sizes, all-restart, single non-restart, zero min, near-max.
    for (uint32_t n : {15u, 16u, 17u, 31u, 32u, 35u, 129u}) {
        std::vector<T> data(n, kRestart);
        IndexBounds entry{};
        CHECK(!entry.Resolve<T>(reinterpret_cast<const uint8_t*>(data.data()), cpu, n, 1, 1,
                                [](uint64_t, uint64_t) { return true; }));
        if constexpr (sizeof(T) == 1) {
            CHECK(entry.minimum == 255u && entry.maximum == 255u);
        } else {
            CHECK(entry.minimum == UINT32_MAX && entry.maximum == 0u);
        }
        // Place min and max across both vector body and scalar tail with restart indices interspersed.
        for (uint32_t i = 0; i < n; ++i) {
            if (i % 5 == 0) data[i] = kRestart;
            else data[i] = static_cast<T>(100u + (i * 13u) % 500u);
        }
        data[3] = 0;
        data[n - 1] = static_cast<T>(kRestart - 1);
        uint32_t exp_lo = UINT32_MAX, exp_hi = 0;
        for (T v : data) {
            if (sizeof(T) > 1 && v == kRestart) continue;
            exp_lo = std::min<uint32_t>(exp_lo, v);
            exp_hi = std::max<uint32_t>(exp_hi, v);
        }
        CHECK(!entry.Resolve<T>(reinterpret_cast<const uint8_t*>(data.data()), cpu + n * 16u, n, 2, 1,
                                [](uint64_t, uint64_t) { return false; }));
        CHECK(entry.minimum == exp_lo && entry.maximum == exp_hi);
    }
    return true;
}

int main(int argc, char** argv) {
    if (!Exercise<uint8_t>() || !Exercise<uint16_t>() || !Exercise<uint32_t>() ||
        !ExerciseWide<uint8_t>() || !ExerciseWide<uint16_t>() || !ExerciseWide<uint32_t>() ||
        !SharedRanges() || !SplitMapping()) return 1;
    for (int i = 1; i < argc; ++i) if (!Capture(argv[i])) return 1;
    return 0;
}
