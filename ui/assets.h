// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <cstdio>
#include <string>
#include <vector>
#include <cstdint>
namespace mariachii::ui {

// Allow wide artwork while retaining the 64 MiB limit for decoded RGBA pixels.
constexpr bool ValidImageDimensions(int width, int height) {
    return width > 0 && height > 0 && width <= 8192 && height <= 8192 &&
           width * height <= 4096 * 4096;
}

inline bool ReadBytes(const char* path, std::vector<uint8_t>& bytes, size_t limit = 16u << 20) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    const long size = std::fseek(f, 0, SEEK_END) ? -1 : std::ftell(f);
    const bool fits = size > 0 && static_cast<size_t>(size) <= limit;
    bool ok = false;
    if (fits && !std::fseek(f, 0, SEEK_SET)) {
        bytes.resize(static_cast<size_t>(size));
        ok = std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
    }
    std::fclose(f);
    if (!ok) bytes.clear();
    return ok;
}

inline bool ReadAsset(const char* name, std::vector<uint8_t>& bytes) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    return ReadBytes((std::string("ui/assets/") + name).c_str(), bytes);
#else
    return ReadBytes((std::string("/app0/ui/") + name).c_str(), bytes) ||
           ReadBytes((std::string("/data/homebrew/PPSA99021/ui/") + name).c_str(), bytes);
#endif
}
} // namespace mariachii::ui
