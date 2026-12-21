// HD rumble on the DualSense: the synthesizer (platform/hd_haptics.h) and hid's vibration
// commands as IpcHle decodes them (mariachii-run-nro --hd-haptics-self-test).
#include "gpu/debug_server.h"
#include "kernel/ipc_hle.h"
#include "platform/hd_haptics.h"
#include "platform/ps5/pad_state.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

extern "C" {
void mariachii_host_reset_mock_pads(void);
void mariachii_host_set_mock_pad(uint32_t slot, int32_t user_id, int32_t port_type,
                                 const void* sample120, bool enabled);
}

using namespace mariachii;
using platform::haptics::VibrationValue;

namespace {

#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            std::fprintf(stderr, "FAIL: " __VA_ARGS__);                                                     \
            std::fprintf(stderr, "\n");                                                                      \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)

bool Near(float a, float b, float tol = 1e-3f) { return std::fabs(a - b) <= tol; }

bool SameValue(const VibrationValue& a, const VibrationValue& b) {
    return a.amp_low == b.amp_low && a.freq_low == b.freq_low && a.amp_high == b.amp_high &&
           a.freq_high == b.freq_high;
}

int TestAmplitudeLaws() {
    using platform::haptics::Law;
    using platform::haptics::ShapeAmplitude;
    CHECK(ShapeAmplitude(0.0005f, Law::Switch2) == 0.0f, "Switch 2 floor");
    CHECK(Near(ShapeAmplitude(0.01f, Law::Switch2), 0.1107f), "Switch 2 law at 0.01: %f",
          ShapeAmplitude(0.01f, Law::Switch2));
    CHECK(Near(ShapeAmplitude(0.05f, Law::Switch2), 0.3701f), "Switch 2 law at 0.05");
    CHECK(ShapeAmplitude(0.2f, Law::Switch2) == 1.0f, "Switch 2 law tops at 1");
    CHECK(Near(ShapeAmplitude(0.25f, Law::Switch1), 0.5f), "Switch 1 law is sqrt");
    CHECK(ShapeAmplitude(std::nanf(""), Law::Switch1) == 0.0f, "NaN is silence");
    CHECK(platform::haptics::LawForMode(2) == Law::Switch2 && platform::haptics::LawForMode(0) == Law::Switch1,
          "mode 2 picks the Switch 2 law");

    const auto side = platform::haptics::MakeSide({0.5f, 0.0f, 0.5f, 5000.0f}, Law::Switch1);
    CHECK(Near(side.amp_low, 0.5f) && Near(side.amp_high, 0.5f), "bands normalised to a sum of 1: %f %f",
          side.amp_low, side.amp_high);
    CHECK(side.freq_low == platform::haptics::kDefaultLowHz && side.freq_high == platform::haptics::kMaxHz,
          "frequencies defaulted and clamped: %f %f", side.freq_low, side.freq_high);
    std::printf("PASS: TestAmplitudeLaws\n");
    return 0;
}

int TestSlotMailbox() {
    using platform::haptics::Law;
    platform::haptics::SlotMailbox box;
    platform::haptics::SideTarget t[2];
    CHECK(!box.TakeSlot(t), "silent before any value");

    // Switch 2: a one-packet tick then a zero in the same slot still plays the tick.
    box.Push(0, {0.05f, 160.0f, 0.0f, 320.0f}, Law::Switch2);
    box.Push(0, {0.0f, 160.0f, 0.0f, 320.0f}, Law::Switch2);
    CHECK(box.TakeSlot(t) && t[0].amp_low > 0.3f && t[1].amp_low == 0.0f, "Switch 2 tick held for its slot");
    CHECK(!box.TakeSlot(t), "the zero plays next");

    // Switch 1: the latest value wins.
    box.Push(1, {0.25f, 160.0f, 0.0f, 320.0f}, Law::Switch1);
    box.Push(1, {0.0f, 160.0f, 0.0f, 320.0f}, Law::Switch1);
    CHECK(!box.TakeSlot(t), "Switch 1 latest value");

    // A value goes on until a second without one.
    box.Push(1, {0.3f, 100.0f, 0.0f, 320.0f}, Law::Switch2);
    uint32_t slots = 0;
    while (box.TakeSlot(t) && slots < 1000u) ++slots;
    CHECK(slots == platform::haptics::kSilenceAfterFrames / platform::haptics::kSlotFrames, "silence after %u slots",
          slots);
    std::printf("PASS: TestSlotMailbox\n");
    return 0;
}

int TestSynthChannels() {
    using platform::haptics::Law;
    platform::haptics::SlotMailbox box;
    platform::haptics::Synth synth;
    box.Push(0, {0.2f, 160.0f, 0.0f, 320.0f}, Law::Switch2); // left actuator only, 160 Hz, full strength
    std::vector<float> pcm(platform::haptics::kSampleRate * 2u);
    for (uint32_t f = 0; f < platform::haptics::kSampleRate; f += platform::haptics::kSlotFrames) {
        platform::haptics::SideTarget t[2];
        box.TakeSlot(t);
        const uint32_t n = std::min(platform::haptics::kSlotFrames, platform::haptics::kSampleRate - f);
        synth.Render(t, pcm.data() + 2u * f, n);
    }
    float left_peak = 0.0f, right_peak = 0.0f;
    uint32_t crossings = 0;
    for (uint32_t f = 1; f < platform::haptics::kSampleRate; ++f) {
        left_peak = std::max(left_peak, std::fabs(pcm[2u * f]));
        right_peak = std::max(right_peak, std::fabs(pcm[2u * f + 1u]));
        if (f > 4800u && (pcm[2u * (f - 1u)] < 0.0f) != (pcm[2u * f] < 0.0f)) ++crossings;
    }
    CHECK(right_peak == 0.0f, "right actuator still: %f", right_peak);
    CHECK(left_peak > 0.79f && left_peak <= platform::haptics::kOutputCeiling + 1e-6f, "left peak %f", left_peak);
    // 0.9 s of 160 Hz: about 288 zero crossings.
    CHECK(crossings >= 284u && crossings <= 292u, "160 Hz tone: %u crossings", crossings);

    // Silence fades out instead of stopping dead.
    box.Push(0, {0.0f, 160.0f, 0.0f, 320.0f}, Law::Switch2);
    platform::haptics::SideTarget t[2];
    box.TakeSlot(t);
    float block[platform::haptics::kSlotFrames * 2u];
    synth.Render(t, block, platform::haptics::kSlotFrames);
    CHECK(std::fabs(block[0]) > 0.0f && !synth.Quiet(), "fade-out under way");
    for (int i = 0; i < 20; ++i) synth.Render(t, block, platform::haptics::kSlotFrames);
    CHECK(synth.Quiet(), "quiet after 100 ms");

    const platform::haptics::SideTarget motors_in[2] = {{0.4f, 160.0f, 0.1f, 320.0f}, {0.2f, 160.0f, 0.6f, 320.0f}};
    const auto m = platform::haptics::MotorsFor(motors_in);
    CHECK(m.large == 102u && m.small == 153u, "motors from bands: %u %u", m.large, m.small);
    std::printf("PASS: TestSynthChannels\n");
    return 0;
}

int TestHandles() {
    uint32_t player = 9u, side = 9u;
    CHECK(platform::haptics::PlayerAndSide(0x00010003u, &player, &side) && player == 0u && side == 1u, "P1 right");
    CHECK(platform::haptics::PlayerAndSide(0x00000203u, &player, &side) && player == 2u && side == 0u, "P3 left");
    CHECK(platform::haptics::PlayerAndSide(0x00012006u, &player, &side) && player == 0u && side == 1u,
          "handheld is P1");
    CHECK(!platform::haptics::PlayerAndSide(0x00001003u, &player, &side), "npad 0x10 has no pad");
    std::printf("PASS: TestHandles\n");
    return 0;
}

struct XBuf {
    uint64_t va;
    uint64_t size;
};

// A CMIF request with X (pointer) buffers; domain_obj != 0 sends it to that domain object.
void BuildReqX(uint32_t* tls, uint32_t domain_obj, uint32_t cmd_id, const uint32_t* args, uint32_t arg_cnt,
               const XBuf* xs, uint32_t x_cnt) {
    std::memset(tls, 0, 256);
    tls[0] = 4u | (x_cnt << 16);
    uint32_t w = 2;
    for (uint32_t i = 0; i < x_cnt; ++i) {
        tls[w++] = (i & 0x3Fu) | (static_cast<uint32_t>((xs[i].va >> 36) & 0x7u) << 6) |
                   (static_cast<uint32_t>((xs[i].va >> 32) & 0xFu) << 12) |
                   (static_cast<uint32_t>(xs[i].size & 0xFFFFu) << 16);
        tls[w++] = static_cast<uint32_t>(xs[i].va & 0xFFFFFFFFu);
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    if (domain_obj != 0u) {
        tls[w++] = 1u | ((16u + arg_cnt * 4u) << 16);
        tls[w++] = domain_obj;
        tls[w++] = 0u;
        tls[w++] = 0u;
    }
    tls[w++] = 0x49434653u; // SFCI
    tls[w++] = 0u;
    tls[w++] = cmd_id;
    tls[w++] = 0u;
    for (uint32_t i = 0; i < arg_cnt; ++i) tls[w++] = args[i];
    tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
}

uint32_t ReadSfcoWord(const uint32_t* tls, uint32_t offset_from_sfco) {
    for (uint32_t w = 2; w < 48; ++w) {
        if (tls[w] == 0x4F434653u) return tls[w + offset_from_sfco]; // SFCO
    }
    return 0xDEADBEEFu;
}

uint32_t ReadMoveHandle(const uint32_t* tls) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    if (((sh >> 5) & 0xFu) == 0u) return 0u;
    return tls[3u + ((sh >> 1) & 0xFu)];
}

int TestIpcVibrationCommands() {
    mariachii_host_reset_mock_pads();
    platform::PadSample p1 = platform::NeutralPadSample();
    p1.connected = 1;
    mariachii_host_set_mock_pad(0, 100, platform::kPadPortStandard, &p1, true);

    std::vector<uint8_t> guest_ram(0x100000, 0);
    constexpr uint64_t kHidVa = 0x10000;
    constexpr uint64_t kTlsVa = 0x80000;
    constexpr uint64_t kBufVa = 0x90000;
    constexpr uint64_t kHandlesVa = 0x91000;
    constexpr uint64_t kValuesVa = 0x92000;

    auto ipc = std::make_unique<kernel::IpcHle>();
    ipc->Init(guest_ram.data(), nullptr, nullptr, nullptr, nullptr);
    gpu::DebugControlState dbg{};
    ipc->SetDebugState(&dbg);
    ipc->PopulateSharedMemory(kernel::IpcHle::kHidShmemHandle, kHidVa, kernel::IpcHle::kHidShmemSize);

    std::memcpy(guest_ram.data() + kBufVa, "sm:", 4);
    uint32_t sm_h = 0u;
    CHECK(ipc->ConnectToNamedPort(&sm_h, kBufVa) == 0 && sm_h != 0u, "ConnectToNamedPort(sm:)");
    uint32_t* tls = reinterpret_cast<uint32_t*>(guest_ram.data() + kTlsVa);
    uint32_t name[2]{};
    std::memcpy(name, "hid", 3);
    BuildReqX(tls, 0u, 1u /*GetService*/, name, 2, nullptr, 0);
    ipc->SendSyncRequest(sm_h, kTlsVa);
    const uint32_t hid_h = ReadMoveHandle(tls);
    CHECK(hid_h != 0u, "GetService(hid)");
    const auto& haptics = ipc->PadHapticsState();

    // 214 SendVibrationValuesInMode: mode 2, both sides of P1, as Switch 2 software sends them.
    const uint32_t handles[2] = {0x00000003u, 0x00010003u};
    const VibrationValue values[2] = {{0.05f, 120.0f, 0.02f, 280.0f}, {0.0f, 160.0f, 0.3f, 320.0f}};
    std::memcpy(guest_ram.data() + kHandlesVa, handles, sizeof(handles));
    std::memcpy(guest_ram.data() + kValuesVa, values, sizeof(values));
    const XBuf xs[2] = {{kHandlesVa, sizeof(handles)}, {kValuesVa, sizeof(values)}};
    const uint32_t mode2[4] = {2u, 0u, 0x51u, 0u}; // u64 mode, u64 aruid
    BuildReqX(tls, 0u, 214u, mode2, 4, xs, 2);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(ReadSfcoWord(tls, 2) == 0u, "214 result 0x%x", ReadSfcoWord(tls, 2));
    CHECK(SameValue(haptics.Last(0, 0), values[0]) && SameValue(haptics.Last(0, 1), values[1]),
          "214 values reach P1's left and right");
    CHECK(haptics.LastMode(0) == 2u && haptics.ValueCount(0) == 2u, "214 mode %llu count %llu",
          static_cast<unsigned long long>(haptics.LastMode(0)),
          static_cast<unsigned long long>(haptics.ValueCount(0)));

    // 202 GetActualVibrationValue answers the last value.
    uint32_t get_args[4] = {0x00010003u, 0u, 0x51u, 0u};
    BuildReqX(tls, 0u, 202u, get_args, 4, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    VibrationValue got;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t word = ReadSfcoWord(tls, 4u + i);
        std::memcpy(reinterpret_cast<uint8_t*>(&got) + 4u * i, &word, 4);
    }
    CHECK(SameValue(got, values[1]), "202 answers P1 right's last value");

    // 201 SendVibrationValue (Switch 1 layout) for P2's left side.
    const VibrationValue v201{0.4f, 90.0f, 0.1f, 300.0f};
    uint32_t args201[8]{};
    args201[0] = 0x00000103u;
    std::memcpy(&args201[1], &v201, sizeof(v201));
    args201[6] = 0x51u;
    BuildReqX(tls, 0u, 201u, args201, 8, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(SameValue(haptics.Last(1, 0), v201) && haptics.LastMode(1) == 0u, "201 reaches P2 left in mode 0");

    // 213 SendVibrationValueInMode: a plausible value is taken, an implausible one is not.
    const VibrationValue v213{0.1f, 150.0f, 0.0f, 320.0f};
    uint32_t args213[8]{};
    args213[0] = 0x00010003u;
    args213[1] = 2u;
    std::memcpy(&args213[2], &v213, sizeof(v213));
    BuildReqX(tls, 0u, 213u, args213, 8, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(SameValue(haptics.Last(0, 1), v213), "213 reaches P1 right");
    const uint64_t before = haptics.ValueCount(0);
    const VibrationValue bad{5.0f, 150.0f, 0.0f, 320.0f};
    std::memcpy(&args213[2], &bad, sizeof(bad));
    BuildReqX(tls, 0u, 213u, args213, 8, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(haptics.ValueCount(0) == before, "213 with an amplitude of 5 is dropped");

    // 205 IsVibrationPermitted / 204 PermitVibration / 211 IsVibrationDeviceMounted.
    BuildReqX(tls, 0u, 205u, nullptr, 0, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK((ReadSfcoWord(tls, 4) & 0xFFu) == 1u, "vibration permitted by default");
    uint32_t no = 0u;
    BuildReqX(tls, 0u, 204u, &no, 1, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    BuildReqX(tls, 0u, 214u, mode2, 4, xs, 2);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(haptics.Last(0, 1).amp_high == 0.0f, "not permitted: the pad stays still");
    BuildReqX(tls, 0u, 205u, nullptr, 0, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK((ReadSfcoWord(tls, 4) & 0xFFu) == 0u, "205 follows PermitVibration(false)");
    uint32_t yes = 1u;
    BuildReqX(tls, 0u, 204u, &yes, 1, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    uint32_t mounted_args[4] = {0x00000003u, 0u, 0x51u, 0u};
    BuildReqX(tls, 0u, 211u, mounted_args, 4, nullptr, 0);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK((ReadSfcoWord(tls, 4) & 0xFFu) == 1u, "211 mounted for P1");

    // The same 214 through a domain (ConvertCurrentObjectToDomain first).
    BuildReqX(tls, 0u, 0u, nullptr, 0, nullptr, 0);
    tls[0] = 5u;
    ipc->SendSyncRequest(hid_h, kTlsVa);
    const VibrationValue dom_values[2] = {{0.07f, 110.0f, 0.0f, 320.0f}, {0.0f, 160.0f, 0.08f, 250.0f}};
    std::memcpy(guest_ram.data() + kValuesVa, dom_values, sizeof(dom_values));
    BuildReqX(tls, 1u, 214u, mode2, 4, xs, 2);
    ipc->SendSyncRequest(hid_h, kTlsVa);
    CHECK(ReadSfcoWord(tls, 2) == 0u, "domain 214 result");
    CHECK(SameValue(haptics.Last(0, 0), dom_values[0]) && SameValue(haptics.Last(0, 1), dom_values[1]),
          "domain 214 values reach P1");

    ipc->Shutdown();
    mariachii_host_reset_mock_pads();
    std::printf("PASS: TestIpcVibrationCommands\n");
    return 0;
}

} // namespace

int RunHdHapticsSelfTest() {
    if (TestAmplitudeLaws() != 0) return 1;
    if (TestSlotMailbox() != 0) return 1;
    if (TestSynthChannels() != 0) return 1;
    if (TestHandles() != 0) return 1;
    if (TestIpcVibrationCommands() != 0) return 1;
    return 0;
}
