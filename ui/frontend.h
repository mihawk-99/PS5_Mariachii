#pragma once

#include "gpu/vk_context.h"
#include "platform/ps5/pad_state.h"
#include "ui/config.h"
#include "ui/library.h"
#include "ui/ui_renderer.h"

#include <cstdint>
#include <string>

namespace mariachii::ui {

struct LaunchSelection {
    bool launch = false;
    bool record_session = false;
    int32_t fanart = -1, wheel = -1;
    bool dark = false;
    std::string id_key;
    std::string title;
    std::string exefs_dir;
    uint64_t program_id = 0;
    int32_t cover_tex_id = -1;
    uint32_t quit_hotkey = 0;
    uint32_t interface_language = 0;
    int32_t game_language = -1; // Control-data language slot, or -1 for automatic
    float accent_a[3] = {1.0f, 0.22f, 0.38f};
    float accent_b[3] = {1.0f, 0.56f, 0.18f};
    char monogram[4] = "NX";
};

enum class FrontendMode { Normal, TestLaunch, TestMenu, TestArtwork, TestMotion, TestHome, HomeOnce };

class MariachiiFrontend {
public:
    ~MariachiiFrontend() { ShutdownPad(); }
    static FrontendMode ReadMode();
    static bool SkipShortcut();
    LaunchSelection Run(gpu::VkContext* vk_ctx, UiRenderer* ren, MariachiiConfig& cfg,
                        const char* launch_error = nullptr, FrontendMode mode = FrontendMode::Normal,
                        const char* initial_toast = nullptr, const LaunchProblem& problem = {});

    static bool BackUpAfterPlay(UiRenderer* renderer, const MariachiiConfig& cfg, uint64_t program);
    static void PresentLoadingFrame(UiRenderer* ren, const LaunchSelection& sel, const char* stage_text,
                                    float progress_01, float elapsed_sec,
                                    const char* capture_ppm_path = nullptr,
                                    const char* detail_text = nullptr);

private:
    bool InitPad();
    void ShutdownPad();
    struct MenuInput PollPad(uint64_t now_ns);

    platform::MultiPadSet pads_{};
    bool connected_ = false;
    uint32_t previous_ = 0, repeat_ = 0;
    uint64_t next_repeat_ = 0, retry_at_ = 0;
};

} // namespace mariachii::ui
