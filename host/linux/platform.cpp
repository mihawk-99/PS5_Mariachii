// SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
// SPDX-License-Identifier: GPL-3.0-only

// Linux front end for the title build: X11 window, audio output and thread placement.
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <vulkan/vulkan_xlib.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>

namespace {

Display* g_display = nullptr;
Window g_window = 0;

VkResult CreateSurface(VkInstance instance, PFN_vkGetInstanceProcAddr load, VkSurfaceKHR* surface) {
    const auto create = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(load(instance, "vkCreateXlibSurfaceKHR"));
    if (!create) return VK_ERROR_EXTENSION_NOT_PRESENT;
    VkXlibSurfaceCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
    info.dpy = g_display;
    info.window = g_window;
    return create(instance, &info, nullptr, surface);
}

mariachii::gpu::HostSurfaceProvider g_provider{VK_KHR_XLIB_SURFACE_EXTENSION_NAME, CreateSurface, {1920, 1080}, 60000};

// libpulse-simple is loaded at run time. Without it the stream is still consumed in real time.
struct PulseSpec { int format; uint32_t rate; uint8_t channels; };
struct PulseAttr { uint32_t maxlength, tlength, prebuf, minreq, fragsize; };
using PulseNew = void* (*)(const char*, const char*, int, const char*, const char*, const PulseSpec*, const void*,
                           const PulseAttr*, int*);
using PulseWrite = int (*)(void*, const void*, size_t, int*);
using PulseFree = void (*)(void*);

struct AudioPort {
    void* stream = nullptr;
    PulseWrite write = nullptr;
    PulseFree free = nullptr;
    uint32_t grain = 256, rate = 48000;
    timespec next{};
} g_audio;

} // namespace

namespace mariachii::host {

bool OpenWindow() {
    XInitThreads();
    g_display = XOpenDisplay(nullptr);
    if (!g_display) {
        platform::Log("linux: cannot open X display");
        return false;
    }
    if (const char* hz = std::getenv("MARIACHII_REFRESH_HZ")) {
        const unsigned long rate = std::strtoul(hz, nullptr, 10);
        if (rate >= 30ul && rate <= 240ul) g_provider.refresh_mhz = static_cast<uint32_t>(rate) * 1000u;
    }
    const int screen = DefaultScreen(g_display);
    g_window = XCreateSimpleWindow(g_display, RootWindow(g_display, screen), 0, 0, g_provider.extent.width,
                                   g_provider.extent.height, 0, 0, BlackPixel(g_display, screen));
    XStoreName(g_display, g_window, "Mariachii");
    // Fixed size keeps the swapchain valid. The compositor does the scaling.
    XSizeHints hints{};
    hints.flags = PMinSize | PMaxSize;
    hints.min_width = hints.max_width = static_cast<int>(g_provider.extent.width);
    hints.min_height = hints.max_height = static_cast<int>(g_provider.extent.height);
    XSetWMNormalHints(g_display, g_window, &hints);
    // Gamescope focuses windows by Steam application ID.
    if (const char* id = std::getenv("MARIACHII_STEAM_GAME")) {
        const long value = std::strtol(id, nullptr, 10);
        XChangeProperty(g_display, g_window, XInternAtom(g_display, "STEAM_GAME", False), XA_CARDINAL, 32,
                        PropModeReplace, reinterpret_cast<const unsigned char*>(&value), 1);
    }
    XMapRaised(g_display, g_window);
    XSync(g_display, False);
    gpu::g_host_surface = &g_provider;
    return true;
}

} // namespace mariachii::host

extern "C" {

int sceAudioOutInit(void) { return 0; }

int sceAudioOutOpen(int, int, int, uint32_t length, uint32_t frequency, uint32_t) {
    g_audio.grain = length;
    g_audio.rate = frequency;
    clock_gettime(CLOCK_MONOTONIC, &g_audio.next);
    if (std::getenv("MARIACHII_NO_AUDIO")) return 1;
    void* lib = dlopen("libpulse-simple.so.0", RTLD_NOW);
    if (!lib) return 1;
    const auto open = reinterpret_cast<PulseNew>(dlsym(lib, "pa_simple_new"));
    g_audio.write = reinterpret_cast<PulseWrite>(dlsym(lib, "pa_simple_write"));
    g_audio.free = reinterpret_cast<PulseFree>(dlsym(lib, "pa_simple_free"));
    if (!open || !g_audio.write || !g_audio.free) return 1;
    const PulseSpec spec{3 /* S16LE */, frequency, 2};
    const uint32_t bytes = length * 4u;
    const PulseAttr attr{UINT32_MAX, bytes * 8u, bytes * 4u, UINT32_MAX, UINT32_MAX};
    int error = 0;
    g_audio.stream = open(nullptr, "Mariachii", 1, nullptr, "Game", &spec, nullptr, &attr, &error);
    mariachii::platform::Log("linux: audio %s (error=%d)", g_audio.stream ? "PulseAudio" : "timed sink", error);
    return 1;
}

int sceAudioOutOutput(int, const void* samples) {
    if (!samples) return 0;
    if (g_audio.stream) {
        int error = 0;
        if (g_audio.write(g_audio.stream, samples, g_audio.grain * 4u, &error) >= 0) return 0;
        g_audio.free(g_audio.stream);
        g_audio.stream = nullptr;
        clock_gettime(CLOCK_MONOTONIC, &g_audio.next);
    }
    g_audio.next.tv_nsec += static_cast<long>(1'000'000'000ull * g_audio.grain / g_audio.rate);
    if (g_audio.next.tv_nsec >= 1'000'000'000l) {
        g_audio.next.tv_nsec -= 1'000'000'000l;
        ++g_audio.next.tv_sec;
    }
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &g_audio.next, nullptr);
    return 0;
}

int sceAudioOutSetVolume(int, int, const int*) { return 0; }

int sceAudioOutClose(int) {
    if (g_audio.stream) g_audio.free(g_audio.stream);
    g_audio.stream = nullptr;
    return 0;
}

int32_t scePthreadGetaffinity(pthread_t, uint64_t* mask) {
    if (mask) *mask = 0xFFFFull;
    return 0;
}

// The PS5 masks depend on its strict real-time priorities. Linux keeps its own placement
// unless MARIACHII_PIN=1 asks for the console layout.
int32_t scePthreadSetaffinity(pthread_t thread, uint64_t mask) {
    static const bool pin = std::getenv("MARIACHII_PIN") != nullptr;
    if (!pin || !mask) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu = 0; cpu < 64; ++cpu)
        if (mask & (1ull << cpu)) CPU_SET(cpu, &set);
    return pthread_setaffinity_np(thread, sizeof(set), &set) == 0 ? 0 : -1;
}

int32_t scePthreadSetprio(pthread_t, int) { return 0; }

} // extern "C"
