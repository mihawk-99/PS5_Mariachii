// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::loader {

// Fields read from an ExeFS main.npdm (META header + ACI0).
struct NpdmInfo {
    bool ok = false;
    bool is_switch2 = false;
    uint64_t program_id = 0;
    uint8_t main_thread_priority = 44;
    uint8_t main_thread_core = 0;
    uint64_t core_mask = 0; // CPU cores the kernel capabilities allow; 0 when they do not say
    uint32_t system_resource_size = 0;
    uint32_t main_thread_stack_size = 0;
    char name[17] = {};
};

// Returns ok=false (and defaults) when the file/buffer is missing or malformed.
NpdmInfo ParseNpdmBuffer(const uint8_t* data, size_t size);
NpdmInfo ParseNpdmFile(const char* path);

} // namespace mariachii::loader
