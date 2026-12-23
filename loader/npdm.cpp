// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/npdm.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace mariachii::loader {

namespace {

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

} // namespace

NpdmInfo ParseNpdmBuffer(const uint8_t* data, size_t size) {
    NpdmInfo info{};
    // META header (0x80 bytes)
    if (!data || size < 0x80 || std::memcmp(data, "META", 4) != 0) return info;
    info.main_thread_priority = data[0x0E];
    info.main_thread_core = data[0x0F];
    info.system_resource_size = ReadU32(&data[0x14]);
    info.main_thread_stack_size = ReadU32(&data[0x1C]);
    std::memcpy(info.name, &data[0x20], 16);
    info.name[16] = '\0';

    // Detect Switch 2 ACID layout (0x300-byte signature/modulus prefix vs 0x200 on Switch 1).
    const uint32_t acid_off = ReadU32(&data[0x78]);
    const uint32_t acid_size = ReadU32(&data[0x7C]);
    if (acid_size >= 0x304u && static_cast<uint64_t>(acid_off) + 0x304u <= size &&
        std::memcmp(&data[acid_off + 0x200u], "ACID", 4) != 0 &&
        std::memcmp(&data[acid_off + 0x300u], "ACID", 4) == 0) {
        info.is_switch2 = true;
    }

    // ACI0: magic, 0xC reserved, then u64 program id
    const uint32_t aci_off = ReadU32(&data[0x70]);
    const uint32_t aci_size = ReadU32(&data[0x74]);
    if (aci_size < 0x18 || static_cast<uint64_t>(aci_off) + 0x18 > size ||
        std::memcmp(&data[aci_off], "ACI0", 4) != 0) {
        return info;
    }
    std::memcpy(&info.program_id, &data[aci_off + 0x10], 8);
    info.ok = info.program_id != 0;

    // Kernel capabilities: a ThreadInfo entry ends in 0b0111 and holds the lowest and highest core in its top 16 bits.
    if (aci_size < 0x38 || static_cast<uint64_t>(aci_off) + 0x38 > size) return info;
    const uint64_t caps_off = static_cast<uint64_t>(aci_off) + ReadU32(&data[aci_off + 0x30]);
    const uint32_t caps_size = ReadU32(&data[aci_off + 0x34]);
    if (caps_off + caps_size > size) return info;
    for (uint32_t i = 0; i + 4 <= caps_size; i += 4) {
        const uint32_t cap = ReadU32(&data[caps_off + i]);
        if ((cap & 0xFu) != 0x7u) continue;
        const uint32_t low = (cap >> 16) & 0xFFu, high = cap >> 24;
        if (low <= high && high < 64u) info.core_mask = (~0ull >> (63u - high)) & (~0ull << low);
        break;
    }
    return info;
}

NpdmInfo ParseNpdmFile(const char* path) {
    NpdmInfo info{};
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return info;
    std::vector<uint8_t> buf;
    uint8_t chunk[4096];
    size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0 && buf.size() < (1u << 20)) {
        buf.insert(buf.end(), chunk, chunk + n);
    }
    std::fclose(fp);
    return ParseNpdmBuffer(buf.data(), buf.size());
}

} // namespace mariachii::loader
