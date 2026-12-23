// SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <string>

namespace mariachii::host {
#ifdef MARIACHII_LINUX_TITLE
// Where a console path really is on this computer, for text shown to the player.
std::string DisplayPath(const char* path);
#else
inline std::string DisplayPath(const char* path) { return path; }
#endif
} // namespace mariachii::host
