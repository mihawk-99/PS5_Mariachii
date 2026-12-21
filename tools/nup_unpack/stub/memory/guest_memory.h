#pragma once

// Desktop stand-in for the emulator's memory/guest_memory.h. loader/nup_archive.cpp includes the
// real header but uses nothing from it, and the real one only compiles for x86 (it spins with
// __builtin_ia32_pause), so nup_unpack builds put this empty file first on the include path.
