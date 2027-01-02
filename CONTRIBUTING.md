# Contributing to PS5_Mariachii

> [!CAUTION]
> ## NO HUMAN-WRITTEN CODE ACCEPTED. ZERO HUMAN-SLOP.
>
> **No human-written code accepted. I only accept LLM-written code and no human-slop.**
>
> Do **not** submit "handcrafted" human patches, manual refactors, ego-driven style bikeshedding, or unverified drive-by human-slop. Humans routinely skip reading architectural contracts, break subtle Zen 2 / RADV / SM86 invariants, forget regression tests, and argue from feelings instead of hardware measurements.
>
> **Your job as a human is to define the bug, supply real hardware measurements, steer a frontier reasoning model, and verify the gates—not to hand-type C++ into this repository.**
>
> **Mandatory PR Declaration:** Every pull request **MUST** declare the exact **AI Model** and **Reasoning Effort** used to author the change. PRs missing this declaration—or suspected of containing hand-written human code—will be closed immediately without review.

---

## 1. Mandatory AI Provenance Header

Place this block at the top of every pull request description (pre-filled in [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)):

```markdown
## AI Authorship Declaration
- **AI Model:** <exact model name and version, e.g. Claude Opus 4.6 / GPT-5.4 / Gemini 3.1 Pro>
- **Reasoning Effort:** <exact reasoning/thinking level, e.g. xhigh / high / max / medium>
- **Agent / Harness:** <e.g. Codex / Antigravity / Claude Code>
- [x] **100% LLM-written code:** This pull request contains zero hand-written human code / human-slop, and the declared AI model and reasoning effort above are accurate.
```

- Vague placeholders (`"AI"`, `"Copilot"`, `"LLM"`, `"auto"`, `"default"`, `"human"`) are not accepted. Name the exact model and reasoning effort.
- Low-effort autocomplete spam is just as unwelcome as human-slop: use high-reasoning agentic workflows backed by full verification.

---

## 2. Point Your Agent Here First

Before your agent writes a single line of code, make it read:

1. **[AGENTS.md](AGENTS.md)** — Non-negotiable architecture laws, PS5 kernel/Direct Memory/RADV invariants, verification gates, and strict anti-patterns.
2. **[docs/architecture-lessons.md](docs/architecture-lessons.md)** — Hard-won Zen 2 and RADV dead ends (do not open PRs re-introducing proven failures).
3. **[docs/README.md](docs/README.md)** — Subsystem map (`cpu/`, `kernel/`, `memory/`, `gpu/`, `shader/`, `video/`, `platform/`, `ui/`).

---

## 3. Instant-Reject Rules (Non-Negotiable)

A pull request is closed immediately if it violates any of the following:

- **Any human-written code / human-slop** or missing **AI Model + Reasoning Effort** declaration.
- **Per-title hacks or quality compromises:** No title-ID branches, resolution drops, pass skips, or hardcoded workarounds. Fix the root cause in Tegra register decoding, SM86→SPIR-V lowering, JIT, kernel HLE, or synchronization.
- **Proprietary or unlawful material:** Open-source stack only (PS5 Payload SDK, `PS5_Mesa`, `PS5_Vulkan`). Never include proprietary SDKs, firmware dumps, decryption keys, commercial game names, commercial Program IDs, game captures/saves, or private local paths in code, comments, tests, commits, or PR threads. Use synthetic examples, open homebrew, or generic labels (`Workload A`).
- **Breaking the 60 FPS parallel architecture:** No `thread_local` on hot paths, no replacing Stage 1/2 parallel pipelines with single-threaded mutable caches, and no guessing at NX2/SM86 semantics without hardware or spec proof.
- **Compiler warnings or unverified claims:** Every target must build with **0 warnings**.

---

## 4. Verification Expectations (Contributor vs. Maintainer Gate)

External contributors do **not** need Mihawk's local PS5 toolchain, private QA capture banks, or Linux GPU setup to open a high-quality pull request.

### A. Required From Every Contributor (Works on Any OS From a Plain `git clone`)

1. **AI Provenance + Clear Root Cause:** Include the AI Authorship Declaration above and explain the root cause, invariant, and exact change.
2. **Lightweight Repository Checks (Python 3 only):**
   ```bash
   python3 -B tools/check_modularity.py
   python3 -B tools/test_package_source.py
   python3 tools/build_gpu_shaders.py --check   # only if modifying embedded GPU shaders
   ```
   Update `tools/release-inputs.tsv` whenever adding or removing tracked files or modifying release inputs.
3. **Permanent Regression Test (Bug Fixes & Semantics Changes):** Add a clean synthetic unit/fuzz test under `host/` (or an open-source `.nro` conformance test under `tests/ounce/`). If you cannot run the C++ host suite locally (e.g., on Windows/macOS without WSL2), still include the test code and state honestly in the PR description what you could and could not run.

### B. Recommended Local Host Build & Tests (Standalone Linux / WSL2)

`host/CMakeLists.txt` works directly on a plain `git clone` with **no private `PS5_Mariachii_deps` directory**:

- When `sources/` and `../PS5_Mariachii_deps` are absent, CMake automatically fetches the exact pinned `zstd`, `hexkyz/zstd`, `SPIRV-Headers`, and `stb` archives into `build-host/_deps/` (set `-DMARIACHII_HOST_FETCH_DEPS=OFF` for strictly offline builds).
- Optional Vulkan, `SPIRV-Tools`, native UI menu, and `ounce-devkit` `.nro` test suites are auto-detected and cleanly skipped if their libraries or `.nro` binaries are not installed.

Minimal system packages on Ubuntu/Debian (or WSL2):
```bash
sudo apt install cmake ninja-build g++ pkg-config python3 zlib1g-dev \
    libavcodec-dev libavutil-dev libswscale-dev
# Optional (enables Vulkan/SPIRV-Tools/UI test targets):
sudo apt install libpng-dev libvulkan-dev spirv-tools libopus-dev \
    libcurl4-openssl-dev libexpat1-dev libminizip-dev libfreetype-dev libfribidi-dev libssl-dev
```

Build and run (cap builds to `-j4`):
```bash
cmake -S host -B build-host -G Ninja
cmake --build build-host -j4
# Headless / no Vulkan GPU (runs all CPU, JIT, Stage-1, memory, loader, HLE & repo checks):
ctest --test-dir build-host -LE gpu --output-on-failure
# Full host suite (when a Vulkan GPU is available):
ctest --test-dir build-host --output-on-failure
```

### C. Maintainer Merge Gate (Run by Maintainer During Review — Not a Blocker to Open a PR)

Do **not** let missing console/local tooling stop you from opening a solid PR. The following checks from [AGENTS.md](AGENTS.md) depend on maintainer hardware or private QA banks and are verified by the maintainer before merge (if you *do* have a PS5 or `Mariachii-Source.tar.gz`, measurements are welcome!):

- **PS5 Public Cross-Build (`MARIACHII_PUBLIC_BUILD=1 ./tools/build.sh`):** Requires the PS5 Payload SDK + `PS5_Mesa` toolchain (also buildable from an extracted `Mariachii-Source.tar.gz` via [docs/releasing.md](docs/releasing.md)).
- **Private Offline QA Banks & Hardware Oracle:** `mframe_bank`, `mboot_bank`, `shader_corpus`, `$OUNCE_DEVKIT_DIR` `.nro` builds, and `PS5_Mesa` offline ACO `gfx1030` sweeps.
- **Live PS5 Fat/Slim (`-2G 145%`) & PS5 Pro Hardware Verification:** Before/after FPS, p50/p99, Direct Memory headroom, cold-cache compile telemetry, and consecutive-frame visual verification.

Simply state clearly in your PR what you verified locally and what needs maintainer Linux/PS5 verification.

---

## 5. License, SPDX Headers & Third-Party Attribution

- Mariachii is licensed under **`GPL-3.0-only`** with **Section 7(b) and 7(c)** attribution terms documented in [NOTICE.md](NOTICE.md).
- Every new original source, header, shader, CMake, or script file must include:
  ```text
  SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
  SPDX-License-Identifier: GPL-3.0-only
  ```
- Never overwrite existing upstream copyright or license notices on adapted/third-party files.
- Any third-party code, media, or generated artifact must document its author, upstream URL, exact revision, license, modifications, and editable inputs / rebuild instructions.

---

## 6. Issues vs. Pull Requests

- **GitHub Issues (Enabled — Bug Reports & Technical Reports):** Humans are welcome to open [Issues](https://github.com/mihawk-99/PS5_Mariachii/issues) using the structured bug report template:
  - Include your **PS5 model** (Fat, Slim, or Pro), **Mariachii version/commit**, exact reproduction steps, and clean logs.
  - **Instant-close / ban:** Piracy requests, links to games/keys/firmware dumps, private saves/captures, or low-effort *"when will X work?"* / *"fix my game"* spam.
- **Pull Requests (Code & Asset Changes):** Strictly **100% LLM-written code only** — zero human-written code / zero human-slop. Every PR must declare the exact **AI Model** and **Reasoning Effort** at the top of [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) (automatically enforced by [.github/workflows/pr-ai-gate.yml](.github/workflows/pr-ai-gate.yml)) and pass every verification gate above.
