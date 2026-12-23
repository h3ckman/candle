# Agent guide: h3ckman/candle

Alex's public fork of [FerrisMind/candle](https://github.com/FerrisMind/candle), which is itself a fork of [huggingface/candle](https://github.com/huggingface/candle) (MIT OR Apache-2.0). FerrisMind adds native Vulkan and wgpu backends to Candle. **The default branch is `wgpu/vulkan`, not `main`:** cut every branch from `origin/wgpu/vulkan` and open every PR into it.

**What Thingforge uses it for:** the wgpu backend only. [h3ckman/Lux3D](https://github.com/h3ckman/Lux3D) runs TripoSR on it: the Rust route for photo to 3D in the Thingforge app. Lux3D pins Candle by commit (FerrisMind's 3cc6736 on 2026-12-22, through `candle-core`, `candle-nn` and `candle-transformers`), so a merge here changes nothing until the Lux3D session points its pin at this fork.

**The first job: wgpu 29 → 31,** so this backend and Sampo3D share one wgpu, and one GPU device, in the app. It's stop iii of the Rust spike, https://github.com/h3ckman/sampo-3d/issues/73. Sampo3D is on wgpu 31.0.1, patched to a gfx-rs/wgpu commit for the iOS Simulator (its `rust/Cargo.toml`; https://github.com/h3ckman/sampo-3d/issues/52). Require a semver range here (`wgpu = "31"`), so the app's workspace `[patch]` picks the exact commit for both.

## The backend
- **`candle-core/src/wgpu_backend.rs`:** about 979 KB, one author. Every wgpu API call in the repo is in this file (286 lines name `wgpu::`). `vulkan_backend.rs` beside it is FerrisMind's raw-Vulkan backend, which we don't use.
- **`candle-wgpu-kernels/src/shaders/`:** 71 WGSL shaders, embedded by `build.rs` and compiled when wgpu creates each pipeline. They derive from llama.cpp's WebGPU backend under ggml's MIT license. **Its notice, `src/shaders/LICENSE` ("Copyright (c) 2023-2026 The ggml authors"), stays with the shaders,** and reaches Thingforge's Licenses screen if this code ships.
- **Parity tests:** `.github/workflows/ci_wgpu.yaml` checks every shader with `naga-cli`, then runs the correctness tests in `candle-core`, `candle-nn` and `candle-transformers`. `docs/backend-parity.md` and `docs/backend-parity-manifest.json` give each op's status. Every op TripoSR needs has a kernel (the research, below).
- **Tested by FerrisMind** only on an NVIDIA RTX 3060 under Windows, over Vulkan. On desktop, wgpu runs 3 to 5.9 times slower than CUDA, blamed on its matrix-multiply shaders.
- **16-bit:** native only when the adapter reports `SHADER_F16` (check it at run time and in the hardware references below; wgpu 31's docs list it for Metal), otherwise emulated in 32-bit. bf16 is always emulated. On Android only about 42% of devices, and no Adreno GPU, have what wgpu needs for 16-bit: check the hardware references below.
- **8-bit:** the packed quantized matmul is about 10 times slower than the dense GEMM, so Lux3D expands 8-bit weights to 32-bit at load and saves no memory. On wgpu, K-quants at TripoSR's size exceed the 65,535-workgroup dispatch limit. Fast true 8-bit is possible later work, not needed for 1.0.
- **No Apple or mobile CI exists.** No workflow runs the wgpu backend on macOS, Metal, iOS, Android or a browser; macOS CI only checks the `metal` feature and runs CPU tests. Our runs on Metal are the first: record the adapter, the macOS version and the results on the spike issue.

## wgpu 30 and 31: the starting checklist for stop iii
Counted at 3cc6736 (2026-12-22) with `rg -c` over `wgpu_backend.rs`: lines, not exact calls. It's where to start; the compiler finds the rest. Each change, with its PR, is in wgpu's changelog: https://github.com/gfx-rs/wgpu/blob/trunk/CHANGELOG.md (30.0 on 2026-07-01, 31.0 on 2026-12-04).

| Change | wgpu | Where | Count |
|---|---|---|---|
| The version pins | — | workspace `Cargo.toml` (native backends); `candle-core/Cargo.toml` (the `wasm32` target) | 2 |
| `get_mapped_range` returns a `Result`, errors on the wrong mapping mode; buffer views must not live across `poll` or `submit` | 30, 31 | `get_mapped_range`, `map_async`, `.poll(` | 3, 3, 11 |
| `Queue::submit` returns `Option<SubmissionIndex>` | 31 | `.submit(` | 8 |
| `DeviceDescriptor` gains `default_queue` | 31 | `DeviceDescriptor`, `request_device` | 2, 3 |
| Immediates follow the WebGPU spec; pipeline layouts declare a large enough `immediate_size` | 30, 31 | `set_immediates`; the `var<immediate>` shader rewrite; `immediate_size` (75 lines mention immediates) | 4 calls |
| `BufferBinding` comes from a buffer slice through `TryFrom` | 30 | `BufferBinding`, `BindingResource::Buffer` | 9, 6 |
| A zero-size `write_buffer` errors on a bad offset or a missing `COPY_DST` | 30 | `write_buffer(` | 8 |
| Metal is capped at 29 buffers per type | 30 | bind group layouts | to count |
| WGSL needs `enable wgpu_f64;` for `f64` | 31 | `mul_mat_f64.wgsl`, `set_rows_f64.wgsl` | 2 shaders |
| Shader-module errors drop the compiler's messages | 31 | `create_shader_module`; validate with `naga-cli` instead | 1 |
| Not confirmed: what wgpu 30's rename "to `dispatch_workgroups`" covers, and whether `enable wgpu_cooperative_matrix;` in `mul_mat_coop_64.wgsl` still parses | 30, 31 | `dispatch_workgroups` | 7 |

Outside this repo, `lux3d-core` also depends on wgpu 29 directly, to check for `SHADER_F16`: that's the Lux3D session's.

## Rules
- **Nothing secret in git:** no tokens, keys or personal paths in code, tests or fixtures.
- **No weights, models or large data in git.** Tests that need TripoSR's weights or golden outputs read them from a local path given at run time. The golden files come from the private `forge-private` repo: name it, never quote it.
- **Licenses:** check anything new (a crate, a shader, a snippet) against forge [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) before it's used. Never RMBG-1.4, RMBG-2.0 or rembg's default model: their weights are non-commercial.
- **ggml's notice travels with the shaders,** including any shader newly taken from llama.cpp.
- **New files** start with `SPDX-License-Identifier: MIT OR Apache-2.0`, the workspace's license.
- **Upstream's files keep upstream's text,** apart from the lines a change needs: workflows, `.gitignore`, `.cargo/config.toml`, the README, formatting. Every other edit becomes a conflict at the next merge from FerrisMind.
- **No Claude attribution** in commits, PRs or issues. American English in our own text.
- **One session per repo, one worktree per session.**

## How work runs
- **The clone** is `~/Development/candle` (blob-less), with remotes `origin` (h3ckman/candle), `upstream` (FerrisMind/candle) and `huggingface` (huggingface/candle). Its main checkout stays on `wgpu/vulkan`, clean.
- **Worktrees** go in `~/Development/candle/.claude/worktrees/<name>`, cut from `origin/wgpu/vulkan`. The clone's `.git/info/exclude` ignores that folder, so upstream's `.gitignore` stays as it is.
- **This file is tracked although upstream's `.gitignore` lists `AGENTS.md`** (FerrisMind's local agent notes): it was added once with `git add -f`, and edits to it stage normally.
- **Branches:** `feat/`, `fix/`, `docs/`, `chore/`. Push with `git push origin HEAD:refs/heads/<branch>`; a bare `git push` is refused.
- **PRs** go into h3ckman/candle's `wgpu/vulkan`, as drafts while they change. Our own work squash-merges; a sync from upstream keeps a merge commit (below).
- **Commits:** Conventional Commits with a scope, as FerrisMind writes them (`fix(wgpu): …`), and a `Refs h3ckman/forge#336` trailer, or the step's own issue.
- **Tracking:** forge's `track.py` doesn't know this repo, so notes go on the step's issue (stop iii: https://github.com/h3ckman/sampo-3d/issues/73) through forge's `track-work` skill.
- **CI:** upstream's `rust-ci.yml` runs on every pull request, macOS included. Whether Actions run on this fork is Alex's setting (forge [D-70](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-70-mac-ci-for-releases-weekly-and-dispatch.md): Mac CI only for releases, weekly and on demand). Run the checks on the Mac before marking a PR ready, and list each command and its result in the PR body.

## Keeping up with upstream
- **FerrisMind's `wgpu/vulkan` comes in by a PR into the fork:**
  1. `git -C ~/Development/candle fetch upstream`
  2. a worktree on `chore/sync-ferrismind-<YYYY-MM-DD>` cut from `origin/wgpu/vulkan`, then `git -C <worktree> merge upstream/wgpu/vulkan`;
  3. the tests below on Metal, then a PR, merged with `gh pr merge <n> --repo h3ckman/candle --merge` so FerrisMind's history stays a parent.
- **Sync before porting:** FerrisMind changes `wgpu_backend.rs` almost daily, so merge their tip first and keep the wgpu 31 branch short-lived.
- **Hugging Face's `main`** comes in only through FerrisMind, when they merge it (their README keeps CPU and CUDA in step with it). The `huggingface` remote is for reading.
- **Never push to either upstream.** Offering our port to FerrisMind, as a PR or an issue there, is Alex's call.
- **On 2026-12-22** the fork matched FerrisMind commit for commit: `wgpu/vulkan` at 3cc6736, 586 commits ahead of Hugging Face's `main` and 12 behind.

## Commands
Plain commands: no `cd`, paths through `git -C` and `--manifest-path`. Builds and tests hold a build slot, need 20 GB free and run in the background (`run_in_background`). This Mac's default Rust is 1.100.1, Sampo3D's pin; the repo has no toolchain file of its own.

~~~
git -C ~/Development/candle fetch origin
git -C ~/Development/candle worktree add ~/Development/candle/.claude/worktrees/<name> -b <branch> origin/wgpu/vulkan
cargo check -p candle-core --features wgpu --manifest-path <worktree>/Cargo.toml
cargo test -p candle-core --features wgpu --manifest-path <worktree>/Cargo.toml
~~~
- **`worktree add` runs with the sandbox off,** as the first clone did: the sandbox can't write `.git/hooks`.
- **To confirm:** the `cargo test` line hasn't been run here yet (2026-12-22). Note what it prints the first time, and fix this guide if it's wrong.
- **CI's parity suite** is the `cargo test` lines in `ci_wgpu.yaml`'s `gpu-correctness-wgpu` job; run them with `--manifest-path`.
- **Make a missing GPU fail:** set `CANDLE_REQUIRE_WGPU_TEST_DEVICE=1`, and `CANDLE_EXPECTED_WGPU_BACKEND=metal` to prove the test ran on Metal. Without them, a test that finds no device prints "skipping … device unavailable" and passes. To confirm: cargo's `--config 'env.CANDLE_REQUIRE_WGPU_TEST_DEVICE="1"'` sets one while keeping `cargo` the command's first word.
- **Adapter choice:** `CANDLE_WGPU_BACKENDS` (default `vulkan,primary`) tries Vulkan first, then all backends; `CANDLE_WGPU_ADAPTER_NAME` picks one by name. The README's `WGPU_BACKEND` isn't read by the Rust code at 3cc6736; only CI sets it.
- **Shaders:** CI validates each WGSL file, templates aside, with `naga-cli` (`cargo install naga-cli --locked`). A local script for it: not built yet.
- **Format and lint:** `cargo fmt --all --manifest-path <worktree>/Cargo.toml -- --check`, then `cargo clippy -p candle-core --features wgpu --tests --manifest-path <worktree>/Cargo.toml -- -D warnings`.
- **`.cargo/config.toml`** builds with `target-cpu=native`, and macOS CI deletes it ("ring crate fix"). If a Mac build fails in `ring`, that's the likely cause: report it, and keep the file.

## Hardware references
Check a GPU feature here before relying on it:
- https://vulkan.gpuinfo.org: the public Vulkan device database, for Android and desktop GPUs, filterable by platform;
- Apple's Metal feature set tables: https://developer.apple.com/metal/capabilities/;
- wgpu's https://docs.rs/wgpu/latest/wgpu/struct.Features.html and https://docs.rs/wgpu/latest/wgpu/struct.Limits.html;
- forge `docs/platforms.md`, *Hardware references*, once it lands.

## Where the plan, issues and decisions live
- **The tracking issue:** https://github.com/h3ckman/forge/issues/336.
- **The spike,** whose stop iii is this repo's: https://github.com/h3ckman/sampo-3d/issues/73. Around it: Sampo3D's meshing https://github.com/h3ckman/sampo-3d/issues/72, the conversion https://github.com/h3ckman/forge-ios/issues/408, the trial https://github.com/h3ckman/forge-ios/issues/409.
- **The plan:** https://github.com/h3ckman/forge/blob/main/docs/plans/photo-to-3d.md (landing).
- **The research,** with every source for this file's numbers: https://github.com/h3ckman/forge/blob/main/docs/research/photo-to-3d.md#b-lux3d-and-the-candle-fork-in-depth.
- **Decisions:** [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) (licenses), [D-56](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-56-one-wgpu-viewport-renderer.md) (one wgpu renderer; Sampo3D on wgpu 31 since 2026-12-20), [D-70](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-70-mac-ci-for-releases-weekly-and-dispatch.md) (Mac CI).
- **A separate wgpu backend** for Hugging Face's Candle, open and unmerged: https://github.com/huggingface/candle/pull/3379.

## Who to ask
- **Your parent,** Manager · AI models; above it, Thingforge · Director.
- **Alex, first,** for: anything pushed, posted or proposed upstream; Actions, branch protection or other settings on this fork; new repos; paid compute.
