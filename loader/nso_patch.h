// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::loader {

// Applies a user-supplied .pchtxt to a module image. Text addresses count the 0x100-byte NSO header, so files written
// with plain memory offsets carry "@flag offset_shift 0x100". Returns the patch count, or -1 leaving the image untouched
// when any enabled line is malformed or out of bounds.
inline int ApplyNsoPatch(std::istream& in, uint8_t* image, uint64_t size) {
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> writes;
    bool enabled = true;
    uint64_t shift = 0;
    for (std::string line; std::getline(in, line);) {
        line.erase(std::min(line.find("//"), line.size()));
        size_t b = 0;
        while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
        while (line.size() > b && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
        line.erase(0, b);
        if (line.empty() || line[0] == '#') continue;
        if (line[0] == '@') {
            constexpr const char* kShift = "@flag offset_shift ";
            if (line == "@stop") break;
            if (line == "@enabled") enabled = true;
            else if (line == "@disabled") enabled = false;
            else if (line == "@little-endian") return -1;
            else if (line.rfind(kShift, 0) == 0) shift = std::strtoull(line.c_str() + std::strlen(kShift), nullptr, 0);
            continue;
        }
        if (!enabled) continue;
        char* end = nullptr;
        const uint64_t offset = std::strtoull(line.c_str(), &end, 16) + shift - 0x100u;
        std::vector<uint8_t> bytes;
        auto digit = [](char c) {
            return std::isxdigit(static_cast<unsigned char>(c)) ? (c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10) : -1;
        };
        if (*end != ' ' && *end != '\t') return -1;
        while (*end) {
            if (std::isspace(static_cast<unsigned char>(*end))) { ++end; continue; }
            const int hi = digit(end[0]), lo = hi < 0 ? -1 : digit(end[1]);
            if (lo < 0) return -1;
            bytes.push_back(static_cast<uint8_t>(hi * 16 + lo));
            end += 2;
        }
        if (bytes.empty() || offset > size || bytes.size() > size - offset) return -1;
        writes.emplace_back(offset, std::move(bytes));
    }
    for (const auto& [offset, bytes] : writes) std::memcpy(image + offset, bytes.data(), bytes.size());
    return static_cast<int>(writes.size());
}

// The file is named after the module's build id, so a patch can never reach another version of the title.
inline std::string NsoPatchName(const uint8_t (&build_id)[0x20]) {
    size_t n = sizeof(build_id);
    while (n > 0 && build_id[n - 1] == 0) --n;
    std::string name;
    for (size_t i = 0; i < n; ++i) {
        name += "0123456789ABCDEF"[build_id[i] >> 4];
        name += "0123456789ABCDEF"[build_id[i] & 15];
    }
    return name + ".pchtxt";
}

} // namespace mariachii::loader
