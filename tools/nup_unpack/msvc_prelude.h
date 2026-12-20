#pragma once

// Force-included on MSVC only: the shared platform headers use GCC/Clang attribute syntax.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
