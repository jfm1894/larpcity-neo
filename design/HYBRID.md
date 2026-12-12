# Hybrid build: the Rust GPU layer under the C++ runtime

The C++ `larp.exe` runs titles before the C++ GPU port is finished: the Rust
`larp-gpu` (the released source by default, or the pinned reference in
`ref/src`; see "Which Rust source the bridge builds against") is linked into it
as a static library behind a C ABI, and answers everything the C++ side has
not taken over yet. Parts move from Rust to C++ one at a time (strangler
fig); the hybrid is the default `larp.exe` until the last one has moved.

## What is Rust, what is C++

| Part | Runs as | Where |
|---|---|---|
| CLI, config, log, loader, PE, formats, game tables | C++ | `apps/larp`, `larp_core`, `larp_loader`, `larp_pe`, `larp_formats`, `larp_game` |
| Console system API (kernel, files, xmem, input, audio, storage, ...) | C++ | `larp_hle` |
| `d3d12_xs.dll` imports | C++ functions that pass on to the installed layer | `hle/modules/d3d12x.h` (`GpuEntry`) |
| What the runtime tells and asks the GPU layer | C++ table of function pointers | `hle/gpu_hooks.h` (`GpuHooks`) |
| The device and every object it creates (queues, lists, resources, heaps, descriptors, pipelines, shader translation, presentation, upscalers, overlay) | **Rust** | `ref/src/crates/larp-gpu` (+ `larp-shader`, `larp-formats`, `larp-pipeline`, `larp-tracy`) |
| C++ `larp_gpu`, `larp_shader` ports | C++, checked against the Rust by refdiff and unit tests; **not on the title's path** in the hybrid until a slot is flipped | `src/gpu`, `src/shader` |

The cut is clean because `larp-gpu` does not depend on `larp-hle`: the Rust
runtime reached it through about a hundred plain functions, and the title
reaches it through object tables (the device's 160 slots and the tables of
the objects it hands out), which are Win64 function pointers either way.

## The pieces

- `ffi/larp-gpu-ffi` — Rust crate, `crate-type = ["staticlib"]`, path
  dependency on `ref/src/crates/larp-gpu`. Its own workspace root with a
  copy of the reference's `Cargo.lock` and release profile (thin LTO, line
  tables). Exports `larp_rs_*` functions: thin calls with C types. Where the
  Rust takes a closure, an `Option`, a `String` or a guard, the wrapper takes
  a callback, a flag plus a value, the caller's buffer, or keeps the guard
  per thread. Nothing in `ref/src` is edited; where the layer's item is
  private the wrapper goes through a public one.
- `include/larp/ffi/gpu_rust.h` — the C declarations, kept in step by hand.
- `include/larp/ffi/rust_gpu.h`, `src/ffi/rust_gpu_win.cpp` — the adapter
  (library `larp_rust_gpu`). `ffi::rust_gpu::install()` sends the layer's log
  to the C++ log, tells it the console model, and sets both tables
  (`hle::d3d12x::set_gpu_entry`, `hle::set_gpu_hooks`). What the C++ runtime
  keeps on its own side (the window-input handler, the every-report and
  present callbacks, xmem's mapped-pages answer) is registered with the Rust
  as functions that ask the runtime at each call.
- `src/ffi/rust_gpu_app.cpp` — `larp::app::install_gpu()` for a `larp` built
  with the option; `apps/larp/gpu.cpp` defines the pure C++ one otherwise.
- `include/larp/ffi/gpu_rust_runtime.h`, `ffi/larp-gpu-ffi/src/{opus,upscale}.rs` —
  what the C++ runtime takes from the library that is not the GPU layer's own
  interface: Opus decoding for `xapu.dll` (the `opus-pure` crate, as the Rust
  runtime; `hle::apu::set_decoder`) and the frame generators' lines for the
  upscaler import hook. `apps/larp/imports.cpp` installs them and the layer's
  side of the settings (`hle::settings::set_layer`), and hooks the upscaler's
  and the ray-tracing builder's imports. `tools/apu_smoke.cpp` checks the
  decoding against the Rust's output (`--target apu_smoke`).
- `cmake/RustGpu.cmake` — option `LARP_RUST_GPU` (default ON, affects only
  `larp.exe` and `rust_gpu_smoke`). Runs `cargo build --release --offline
  -j 4` with `RUSTUP_TOOLCHAIN=1.98.1` and imports the `.lib`. `larp_unit`,
  `refdiff` and the other tools never link it.
- `tools/rust_gpu_smoke.cpp` — the bridge with no title: installs the layer,
  makes the console device through `D3D12XboxCreateDevice`, calls the Rust
  device's table, calls the hooks, and checks that both sides' lines are in
  one log file. `cmake --build --preset <p> --target rust_gpu_smoke`.

### Build details

- Target folders beside the build trees, shared by the presets:
  `<build root>\ffi-target` (release C runtime: `msvc-release`) and
  `ffi-target-mdd` (debug C runtime: `msvc-debug`). Two, because the Rust
  crate compiles C++ (D3D12 Memory Allocator through `cc`), and MSVC does
  not link `/MD` and `/MDd` objects together; the Debug flavour passes
  `CXXFLAGS=-MDd` to `cc` and links with `/NODEFAULTLIB:msvcrt`. The Rust
  code is optimized in both.
- First build of a flavour: about 1.5 minutes at `-j 4`; afterwards cargo
  runs only when a file under `ffi/larp-gpu-ffi` changed.
- System libraries (from `rustc --print native-static-libs`): user32,
  shcore, wintrust, kernel32, ntdll, userenv, ws2_32, dbghelp (+ bcrypt,
  advapi32). D3D12 and DXGI are bound by name by the `windows` crates.
- A test release is `-DNEO_RELEASE=ON`: the build is named `neo-t<NEO_TEST>` and its window title ends in
  `Test <NEO_TEST>`. `NEO_TEST` (CMakeLists.txt, default 2) is the one place the number is written, so Test N
  is `-DNEO_TEST=N` or a new default, with no edit in the code. `-DLARP_BUILD` and `-DLARP_BUILD_TITLE` name a
  build by hand and are taken instead when given.
- A named build, `-DLARP_BUILD=<name>` (a release, as `neo-t2`), is also given to cargo as `LARP_BUILD`: the
  layer's window caption and its `larp build` line then say that name instead of `dev`, and over the released
  source the program writes no second `larp build` line of its own. `-DLARP_BUILD_TITLE=<text>` is the release's
  name in the window title (`apps/larp/edition.h`: `LarpCity Neo`, the edition's name everywhere a user looks;
  the adapter sets the text of the layer's own window at its first message, before the layer reads it for its
  caption).
- `-DLARP_RUST_GPU=OFF` gives the pure C++ `larp.exe` (the C++ layer as far
  as it is ported; unported methods fail with E_NOTIMPL).
- A diagnostics build of the Rust (`--features diagnostics`) is not wired
  into CMake yet; the pass recorder and `texevents::mips` exports need it.

### Third-party sources

- `third_party/nis`: NVIDIA Image Scaling SDK 1.0.3 (MIT, Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES; `LICENSE.txt`), `NIS_Main.hlsl` and `NIS_Scaler.h` unchanged with their headers, as the release's `larp-gpu/src/nis/`. `src/gpu/sharpen_nis.cpp` holds their text as sharpen.rs embeds it, for the sharpening pass on DLSS's picture (`gpu/sharpen.h`).

### Log

The Rust layer logs with `tracing`. `larp_rs_log_init` installs a small
subscriber of our own (no `tracing-subscriber`): each event becomes one line,
`message key=value ...`, handed with its level and target to the C++
`larp::log_text`, which writes it in the C++ line form to the same file
(`play.log`), under the same level cap. A panic's message is sent as an error
first. Rust lines are written by the calling thread, C++ records by the
writer thread, so neighbours can be a few lines out of order; the times
tell.

## Which Rust source the bridge builds against

`cmake -DLARP_RUST_SRC=release|pinned|amd` (`cmake/RustGpu.cmake`; default `release`; `amd` is the AMD flavor,
in its own section below).

| | `release` (default) | `pinned` |
|---|---|---|
| Source | the released Rust source, commit 06c7b857, checked out at `LARP_RUST_RELEASE_DIR` (default the tree's `third_party/larp` when it is there, else `<build root>/rel-src`; never edited) | `ref/src`, the snapshot the C++ ports were checked against |
| Manifest | written at configure time to `<build root>/ffi-manifest-rel/Cargo.toml`: the crate's own `Cargo.toml` with larp-gpu's path and the library's source path replaced, the release's `Cargo.lock` beside it | `ffi/larp-gpu-ffi/Cargo.toml` |
| Target folders | `<build root>/ffi-target-rel`, `ffi-target-rel-mdd` | `<build root>/ffi-target`, `ffi-target-mdd` |
| Crate feature | `release-src` | none |

The crate's sources are the same files for both; where the layer's interface
differs the wrapper is under `#[cfg(feature = "release-src")]`. Without the
release checkout the configure step warns and uses the pinned source. By hand:
`RUSTUP_TOOLCHAIN=1.98.1 CARGO_TARGET_DIR=<build root>/ffi-target-rel cargo build --release --offline -j 4 --manifest-path <build root>/ffi-manifest-rel/Cargo.toml --features release-src`.
Every crate the release needs is in the local registry (it adds `larp-core`
with `tracing-subscriber` and `thiserror` to larp-gpu's dependencies).

Why: with the pinned source the hybrid's shader cache matched no Rust cache
(the cache key hashes the translator's sources), so a user of the released
build would compile everything again. With the release source and the
Agility SDK exports below, a copy of the released build's cache is taken
whole: 19,391 shader cache hits, 0 misses, 5,938 pipelines loaded from their
blobs, 0 made without.

### What differs between the two sources, and what was adapted

Of the 193 layer functions the wrappers call, 5 no longer compiled and 24
compile unchanged with a changed body. The `#[repr(C)]` mirrors, `GpuHooks`
and the `d3d12_xs.dll` entry points (`d3d12x::exports`, `device::create`,
`root::*`) are unchanged in signature.

| Item | Pinned | Release | Adaptation |
|---|---|---|---|
| Window messages of the layer's own window | `on_window_input(fn -> Option<isize>)`, first call wins; the procedure returns the handler's result | `on_presenter_message(Option<fn -> bool>) -> Option<fn>`, replaceable; the procedure returns 0 for a handled message. Before it, the procedure now swallows `SC_KEYMENU` and Alt+Enter | `larp_rs_on_window_input` registers a `bool` handler that drops the C++ handler's result. Its only result is 1, for `WM_SETCURSOR`, which stops a parent window's handling; the layer's window has no parent |
| `fsr::prepare`, `ffx::prepare` | no argument | `(ffx::Library)`: `Amd` or `Ditto` (a second FidelityFX runtime, upscaler number 3) | `larp_rs_upscaler_prepare`: 1 and 2 pass `Amd`; 3 is new and passes `Ditto`. `apps/larp/imports.cpp` readies all three, each by itself, as run.rs's `dlss` |
| `mips::Loaded` | 4 fields | + `row_prefix_len` (the start of the placed bytes kept for the title's row reader, read back with `mips::placed_row_prefix`) | `larp_rs_mip_loaded_t` has the field and `larp_rs_mips_placed_row_prefix` reads the kept bytes back (the released source only; with the pinned one nothing is kept and the rows are rebuilt). `apps/larp/mips.cpp` follows mips.rs: the row reader takes the placed prefix while the layer has it |
| `nvprofile` (the driver's shader heap setting) | a module of larp-gpu, applied at the host device's start; `nvprofile::command` | moved to the program (`apps/larp/src/nvprofile.rs`: `own_name`, `query_heap_mb`, `install`, `remove`, `status`; `advisor.rs`); the layer no longer touches the driver's profile | `larp_rs_nvprofile_command` returns 3 (nothing to do here). The command is the C++ program's own (`apps/larp/nvprofile.cpp`), and `larp run` reads the heap size at its start, read only (`nvprofile::read_at_start`) |
| Output size | the swap chain has the size of the largest presented plane | `set_present_size(w, h)` from the settings' output size, else the largest plane, capped by `set_default_present_cap` | new export `larp_rs_set_present_size`; the adapter (`src/ffi/rust_gpu_win.cpp`, `create_device`) gives it `hle::settings::output_size()`. Without it the picture is 3840x2160 (the UI plane) scaled down where the Rust build shows 2560x1440 |
| Agility SDK runtime | not in the C++ program (neither source: it is `apps/larp/src/agility.rs`) | the same, plus `agility::choose` | new `apps/larp/agility.cpp`: the program exports `D3D12SDKVersion` (620) and `D3D12SDKPath` (`.\D3D12\`), `d3d12.dll` is delay-loaded and `choose_agility` runs first in `main` (`LARP_AGILITY=0`, a missing folder or another version handled as in the Rust). Without it the layer ran on Windows' own runtime: no `ID3D12Device15`, and the host refused 5,334 of 5,938 cached pipeline blobs |

Exports added for the release, and where the C++ start calls each as run.rs does (each does nothing with the
pinned source):

- `larp_rs_set_default_present_cap`: `apps/larp/run.cpp`, 1920x1080 for the smaller console when no size is
  named (`hle::d3d12x::set_default_present_cap`).
- `larp_rs_configure_graphics_pipeline_residency`: `run.cpp`, the settings' `keep_graphics_pipelines` or
  `LARP_KEEP_GRAPHICS_PIPELINES` (`start::keep_graphics_pipelines`), before the shader cache is named.
- `larp_rs_render_phases_hooked`: `apps/larp/hooks.cpp`, after the detour of the render phases' build is
  placed. Only read with `LARP_KEEP_WORLD_LOAD=1`.
- `larp_rs_set_native_output`: `run.cpp`, where run.rs sets `larp_core::NATIVE_OUTPUT`, after the native
  ultrawide output (3440x1440, 5120x1440) is hooked into the title. The same call sets the C++ layer's own
  (`gpu::dxgi::set_native_output`). In the crate it is the feature `native-output` with an optional dependency
  on larp-core, which `cmake/RustGpu.cmake` turns on for `LARP_RUST_SRC=release` and `amd` (v1.2.4-amd has
  `NATIVE_OUTPUT` and its run.rs sets it) and whose path it rewrites with larp-gpu's.
- `larp_rs_hdr_display_info`: `hle/modules/display` reports HDR mode when the layer says the display shows it.
- `larp_rs_mips_placed_row_prefix`: see the table above.
- `larp_rs_exposure_ask` (`planes::ask_exposure`): `hle::settings` gives the layer the `exposure` option (the
  file's or `LARP_EXPOSURE`, 0 without one), where settings.rs does. `apps/larp/imports.cpp` puts it into the
  settings' table only when the bridge is built from the released or the AMD source
  (`LARP_RUST_SRC_RELEASE`): with the pinned source the layer has no such part, the slot stays empty and the
  load names `exposure` among the options without effect (larpcity-neo#8).

What the release's front end tells the layer that has no export yet (none is
needed to reach the world):

- `on_alt_enter` (the settings keep the window mode), `set_borderless`,
  `hud_layout::*`, `nvapi::ask`,
  `overlay::perf::{key, size, set_size}`, `overlay::panels::set`,
  `overlay::show_painted`, `mfg`, `slfg` (the settings menu's rows and the
  frame generators of the release).
- `larp_core::i18n::initialize` (the layer's status texts are English
  without it).
- `hud_layout::virtual_hud` and its sizes (`LARP_EXPERIMENTAL_VIRTUAL_HUD=1`): the virtual HUD of
  hud_virtual.rs is not ported, so the legacy UI plane of a native ultrawide output stays 3840x2160 and the
  map's hover hook of mapmouse.rs is not placed.

(No longer here: the pipelines folder, which `start::pipelines_dir` chooses as run.rs does,
`LARP_PIPELINE_CACHE_DIR` before `pipeline_cache_dir` before `<cache>/pipelines`, and gives to
`use_pipeline_cache`; `hdr::display_info`; `larp_core::NATIVE_OUTPUT`.)
- `Counting<A>` (the program's allocator counted for the F9 panel's memory
  row).

Behaviour that changed inside functions the wrappers call unchanged:
`dlss::*` and `dlssfg::*` (DLSS frame generation through NGX, not
Streamline, which is gone: no `streamline\` folder is looked for; a third
upscaler), `shader_replace::open` (logs the folder taken; variant folders),
`regions::reserved` and `slotfree::defer` (new tables, same meaning),
`pager::alloc_map`, `pieces::make`, `mips::hand_out_loaded`,
`overlay::perf::toggle` (the panel now has sizes), `reflex::*`,
`alt_enter` (also the layer's own borderless messages), the status texts
(through `larp_core::i18n`).

### Ported C++ modules whose Rust file differs between the two sources

For a later re-check; nothing was re-ported. Changed lines (both sides, tests
inside the file included) between `ref/src` and the release, for every Rust
file a C++ module was ported from:

| Crate | Rust files (changed lines) |
|---|---|
| `larp-shader` | `emit/lower.rs` 2304, `emit/bitcode/opt.rs` 943, `emit/shader.rs` 180, `emit/mod.rs` 128, `lib.rs` 2: ported since from the release itself (the lowering, the clean-up passes, the shader builder, the translate driver), so nothing here is left to re-check but the list of sources |
| `larp-gpu` | `host.rs` 7379, `draw.rs` 1106, `shadow.rs` 672, `mips.rs` 151, `barriers.rs` 69, `queues.rs` 20, `texevents.rs` 8: what is left is not ported yet, or is ported only as the hooks the C++ modules call (`descriptor/stage.rs` 22, and the recording half of `query.rs` 55) |
| `larp-hle` | `modules/audio.rs` 2092, `modules/xasync.rs` 1485, `settings/menu.rs` 1312, `modules/apu.rs` 1086, `modules/dstorage/store.rs` 864, `modules/xmem.rs` 842, `modules/dstorage.rs` 834, `settings.rs` 797, `modules/gameinput.rs` 760, `modules/dsp.rs` 432, `modules/files.rs` 404, `modules/gameinput/stats.rs` 379, `modules/lifecycle.rs` 357, `modules/waits.rs` 334, `modules/xgamesave.rs` 204, `modules/placement.rs` 169, `settings/file.rs` 112, `modules/gameinput/script.rs` 84, `modules/media.rs` 74, `lib.rs` 59, `modules/gameinput/sdl.rs` 52, `modules/xstore.rs` 42, `modules/d3d12x.rs` 26, `modules/display.rs` 18, `runtime.rs` 10, `modules/kernel.rs` 4 |
| `larp-loader` | `crash.rs` 472, `detour.rs` 162, `callhook.rs` 130, `stacks.rs` 125, `relocate.rs` 103, `windows.rs` 88, `replay.rs` 70, `tls.rs` 58, `hooks.rs` 24, `lib.rs` 9, `after.rs` 7 |
| `larp-pe` | `image.rs` 177 |
| `larp-game` | `hooks.rs` 355, `settings.rs` 270, `lib.rs` 14 |
| `larp-core` | `config.rs` 182, `policy.rs` 56 |
| `apps/larp` | `hooks.rs` 777, `run.rs` 695, `main.rs` 277, `heap_events.rs` 173, `mips.rs` 83, `copyback.rs` 7 |

Brought to the release since (the C++ re-ported from the release's file and
checked against it again; design/PROGRESS.md has the numbers per row):
`larp-shader` `ir.rs`, `structure.rs`, `emit/by_hash.rs` with `by_hash/code.rs`,
`idle_lds_reads.rs` and `whole.rs`, `emit/bitcode.rs` (`existing_dx_op`); and, changed
in the Rust without a change in what they compute (run again, identical),
`gfx10/mod.rs`, `gfx10/fields.rs`, `emit/container.rs`, `emit/sites.rs`,
`resource.rs` (rows 18a to 18p). Of `emit/mod.rs` and `lib.rs` the ported items
are as in the release.
`larp-gpu` `object.rs`, `dxgi.rs`, `fence.rs`, `heaps.rs`, `resource.rs`, `queue.rs`,
`list.rs`, `descriptor.rs`, `descriptor/host.rs`, `pipeline.rs`, `pipeline/make.rs`,
`pipeline/created.rs`, `pipeline/blobs.rs`, `pipeline/host.rs`, with the release's new
`residency.rs`, `perf_flags.rs`, `pipeline/manifest.rs`, `pipeline/samplers.rs` and the
types of `pix/` (its module behind `PixHooks`); `frame.rs`, `shader_cache.rs` and the
heap half of `query.rs` needed no change (rows 17a to 17s; the unit tests of each, the
real-device ones through the host d3d12.dll included, were brought to the release's
behaviour, and `design/GPU-PORT-ORDER.md` is made from the release).
`larp-pipeline` `cache.rs` (row 14).
`larp-formats` `xma.rs`, `texture.rs`, `bcpack.rs` (rows 8, 9, 9b).
`larp-core` `config.rs`, `policy.rs` (row 4), with the release's `pad.rs` and `switch.rs`.
`larp-pe` `image.rs` (row 7).
`larp-loader` `crash.rs`, `stacks.rs`, `detour.rs`, `callhook.rs`, `replay.rs`, `relocate.rs`, `tls.rs`,
`windows.rs`, `hooks.rs`, `after.rs` (rows 10d to 10h, 10).
`larp-game` `hooks.rs`, `settings.rs`, `lib.rs` (row 13b), with the release's `prompts.rs`, `prompts/font.rs`
and `prompts/hook.rs` (row 13c).
`larp-hle`: every file of the table above (rows 16a to 16h, 19, 19a), `settings/menu.rs` excepted (not ported:
the menu draws with the layer's panel types), and the release's new `modules/gameinput/mouse.rs`, `taps.rs`,
`mapmouse.rs`, `mousehook.rs`, `inputnames.rs`, `modules/dstorage/destinations.rs`, `dsp/fft.rs`,
`dsp/convolution.rs` and `theme.rs`.
`apps/larp` `run.rs`, `main.rs`, `hooks.rs`, `heap_events.rs`, `mips.rs`, `copyback.rs` (rows 19 to 19d).
So of the table above only the `larp-shader` and `larp-gpu` rows still name files whose port is behind the
release, and those are the files not ported yet.

Removed in the release, and their C++ ports retired with them:
`larp-hle` `modules/gameinput/mnk.rs`, `modules/gameinput/menumouse.rs` and
`mouselook.rs` (the release has `modules/gameinput/mouse.rs`, `mapmouse.rs`,
`mousehook.rs`, `inputnames.rs` instead, all ported). Removed from larp-gpu:
`nvprofile.rs`, `streamline.rs`, `pix.rs` (now `pix/`).

Unchanged, so their checks stand: every file of `larp-tracy`; in
`larp-shader` `dxbc.rs`, `dxil.rs`, `native.rs`, `spill.rs`, `gfx10/sp3.rs`,
`emit/wave.rs`, `emit/counted.rs`, `emit/threading.rs`,
`emit/bitcode/pairs.rs`, `emit/sampler.rs`; in larp-gpu `primitive.rs`,
`sampler.rs`, `root.rs`, `device.rs`, `signature.rs`, `console.rs`.

The shader port and the released cache: the ported part of `larp_shader` is
the release's now. With the release's sources as the translator's identity,
`refdiff emit key` (tools/refdiff_rules.cpp) names the entries the released
build wrote: for 3 of the 10 containers in the title's executable the file is
there in a v1.2.5 cache (`cache/shaders/<hex[..2]>/<hex[2..]>`; key = BLAKE3 of
`shader.dxil`, 0, version 2, then the build, the wave mode, the diagnostics
mark, `rules_for` and the container). Two things stand between the C++ and a
shared cache still: `shader::sources()` lists the C++ library's sources, so a
C++ build names itself differently from every Rust build (by design, until
the translator is one), and the hybrid still translates with the Rust. The
translation itself (`emit/lower.rs`, `emit/shader.rs`, `emit/bitcode/opt.rs`,
the driver of `emit/mod.rs`) is ported: `refdiff translate-cache` holds what
the C++ makes of a container against the released build's entry, and for those 3
containers it is the cache's file byte for byte. The rest of that cache was
written from shaders inside the title's archives and is not checked yet.

## The AMD flavor (`-DLARP_RUST_SRC=amd`)

The regular AMD builds come from their own line of the Rust source. `cmake -DLARP_RUST_SRC=amd` builds Neo
for AMD cards: the bridge is compiled against that line, and the C++ is compiled with `LARP_FLAVOR_AMD`
(`include/larp/core/flavor.h`), which every library, tool and test gets through `larp_core`. What the AMD
line does differently outside the GPU layer is chosen by that definition, when the program is compiled; the
C++ never looks at the card to decide it. The NVIDIA flavor (`release`, the default) compiles none of it.

| | `amd` |
|---|---|
| Source | the commit of `v1.2.4-amd`, 15c6efcd (the newest AMD release: `v1.2.4` plus the AMD branch, 88 commits), checked out at `LARP_RUST_AMD_DIR` (default `<build root>/amd-src`; never edited). The older date-named `amd-4.x` tags are another line of 5 and 6 December whose fixes (`heap_first_lane` among them) are in this one; `release/amd-v1.2.4` has two commits after the tag that no release was built from |
| Manifest | `<build root>/ffi-manifest-amd/Cargo.toml`, made as the release's, with the AMD line's `Cargo.lock` (the same as the release's: no crate to fetch) |
| Target folders | `<build root>/ffi-target-amd`, `ffi-target-amd-mdd` |
| Crate features | `release-src` and `amd-src` |
| Without the checkout | the configure step stops; an AMD program is never built over another source |

### What differs between the release and the AMD line in the bridge

The AMD line is older than the release (06c7b857) in everything but the AMD changes, yet of all the layer
functions the wrappers call, one does not exist in it; the rest compile unchanged under `release-src`
(`set_present_size`, `hdr::display_info`, `ffx::Library`, `mips::Loaded::row_prefix_len` and the others
were in `v1.2.4` already). Their bodies are the AMD line's.

| Item | Release | AMD line | Adaptation |
|---|---|---|---|
| Messages of the layer's own window | `on_presenter_message(handler)`: the window's procedure refuses the keyboard's menu mode, takes Alt+Enter, asks the handler, then does the default | no handler: the procedure takes Alt+Enter and does the default | `amd::window_class` (ffi/larp-gpu-ffi/src/amd.rs): the layer registers its window class `larp` just before it creates the window and goes on when the class exists, so `larp_rs_on_window_input` registers that class first, the same but with the release's procedure written out over the public `larp_gpu::alt_enter`. The layer's window is then created with it: the C++ window input (mouse and keyboard, the edition's window title at the first message) works as over the release. Nothing of the layer is edited or patched |
| Anti-Lag 2 | none | `antilag::{set, status, tick_start}` | exports `larp_rs_antilag_set`, `larp_rs_antilag_status`, `larp_rs_antilag_tick_start` (amd.rs, declared in `include/larp/ffi/gpu_rust_amd.h`, which only the AMD flavor may include) |
| FidelityFX version pin | none | `ffx::OVERRIDE_VERSION` (5) and `ffx::OverrideVersion` (a header and a version id, chained to a creation to pin the effect to one version) | not in `gpu/ffx.h`, which is the release's ffx.rs; to add with the AMD line's `fsr`/`fsrfg` |
| The frame clock under a cap above 60 | none | `frame::setting_rate` | export `larp_rs_frame_setting_rate` |

The AMD changes inside the layer need no wrapper and are in the program as they are in `v1.2.4-amd`: the
shader translation (`heap_first_lane`, coherent views, the quads fix, loop exits, joined edges, deferred
discards), the pipeline workers' compiler guard and `warm-bad.txt`, the FSR frame generation version pin,
even pacing. The layer picks the defaults that depend on the card from the adapter it made its device on,
as the regular AMD build does.

### What the C++ does differently in the AMD flavor

| Part | NVIDIA flavor (the release) | AMD flavor (the AMD line) | Where |
|---|---|---|---|
| `LARP_CORES` | `fast`, `title`, `free`; `fast` binds the title to one die of a symmetric processor of several | also `ccd`; `fast` takes such a processor's cores as all alike and binds nothing, `ccd` binds to the first die that holds the console's processors | `hle/modules/placement.h` (`parse_mode`, `one_domain`, `largest_cache_mask`) |
| Settings table | 103 options | 104: `antilag2` (`LARP_ANTILAG2`, off or on, also 0 and 1) after `reflex`; `frame_rate` also takes 120 and 240 | `src/game/settings.cpp`, `src/hle/settings_win.cpp` |
| The layer's side of the settings | | `antilag::set`, and `frame::setting_rate` with the cap the title's settings block takes | `hle::settings::Layer` (`antilag_set`, `frame_setting_rate`), `apps/larp/imports.cpp` |
| The tick hook | Reflex's markers | the Anti-Lag 2 update first, then Reflex's markers | `apps/larp/hooks.cpp` (`ingame_ticking`), `apps/larp/layer.h` |
| A mip branch that is not transcribed | stops at once | waits 5 s first, so a lost device is logged by the thread that saw it | `apps/larp/mips.cpp` (`unreached`) |
| Start options of the settings file | | `heap_first_lane`, `coherent_views`, `no_live_quads`, `cores`, `fsr_fg_version`: each sets the variable the layer reads unless the environment has it; `default` sets nothing. Not written into a new file; the settings reader passes over them | `apps/larp/flavor_amd.h` (`larp run` calls `amd::start_options`), `hle::settings::flavor_key` |

The two refdiff tests over the settings table (`refdiff_game_dump`, `refdiff_settings_file`) compare with
`tests/unit/game_dump_golden.amd.txt` and `hle_settings_golden.amd.txt` in the AMD flavor
(`cmake/RefdiffGolden.cmake`, `LARP_GOLDEN_FLAVOR`). Both files are the C++ AMD flavor's own output, not the Rust's (refdiff-rs, the Rust side of these tests, is built over the pinned table and was not rebuilt over the AMD one). `game_dump_golden.amd.txt` was compared line by line with the release's file: it differs in the `frame_rate` line (two more choices) and the two lines of `antilag2`, whose texts are those of the AMD line's `settings.rs`, and in nothing else. `hle_settings_golden.amd.txt` has one more `setting` line (`antilag2`) and the default file's text with its block; its 396 `case` lines differ too, because the corpus picks options by their number in the table, so they pin the AMD flavor's reading against later changes and prove nothing against the Rust.

Not in the AMD flavor: the settings menu's `antilag2` row and its status line (Neo has no menu), and the
C++ ports of `larp-gpu` and `larp-shader` files that the AMD line changes (`pipeline/make.rs`,
`pipeline/created.rs`, `frame.rs`, `shader_cache.rs`, `emit/*`): those ports follow the release and are
not on the title's path, the AMD line's Rust is.

## Neo's changes on top of the released Rust

The released source is linked as it is, with one exception that is kept in the open: the patch queue
`patches/rust` (its `README.md` has the layout and the rules). `cmake/RustPatches.cmake` copies the checkout
into the build folder (`<build root>/ffi-src-release`, `ffi-src-amd`; `git archive HEAD`, so only committed
files), applies the flavor's series there (`series.release`, `series.amd`) with `git apply --check` before
each `git apply`, and the bridge is built against the copy. The checkout (`third_party/larp` in the public
repository, `rel-src` and `amd-src` beside the build here) is never written to. The copy is keyed by the
checkout's commit and a hash of the series and its patches, so it is made again, and cargo run again, only
when one of them changed; a patch that does not apply stops the configure step and nothing is built.
`-DLARP_RUST_PATCHES=OFF` builds the release as it is.

Rules (the queue's README has them in full):

- Every patch has a header: `Purpose`, `Roadmap`, `Switch` (name and default), `Quality`, `Cache`, `Measured`.
  The build refuses a patch without one.
- What is Neo's own is behind a `LARP_NEO_*` switch, said once in the log (as the layer's `LARP_OPT_*`), and
  is **off until its in-game gate has measured it**. The gates are prepared and pending the free PC.
- A patch that touches a file the shader cache key hashes (`crates/larp-shader/src`, larp-gpu's
  `shader_cache.rs`) must say `Cache: FULL`: it costs every user one re-translation of all shaders, and the
  released build's cache is no longer shared. FULL patches are batched into one release.
- **When the C++ port takes over a module, its patch moves into the C++ module and leaves the series.** A
  carried upstream fix leaves when the pin moves to a commit that has it. The queue is meant to shrink.

### Neo's own patches (`patches/rust/common`, both flavors)

| Patch | Switch, default | What and why | Quality | Cache | Measured |
|---|---|---|---|---|---|
| `0001-pipelines-ahead` | `LARP_NEO_PIPELINES_AHEAD`, **off**; `LARP_NEO_PIPELINES_AHEAD_MB` (64 MiB for each GiB of memory past 16, at most 4096), `LARP_NEO_PIPELINES_AHEAD_THREADS` (2); `LARP_NEO_PIPELINE_MISS_WORKER`, **off** | Roadmap item 1. The release releases a graphics pipeline nothing asked for and makes it again at its first draw on the title's thread, with no limit (5 of 32 driven runs stood 1.8 to 8.7 s in one such call). With the switch, two threads of the layer's own make the likely ones after the menu's hold, below normal priority, and keep them: warmed-and-released pipelines whose blob is on disk, those sharing a pixel program with a resident pipeline first. They stand back for the title (hold, a title thread waiting, a worker queue). The commit guard of the drawn pipelines holds and, with the switch, lifts again when headroom is back. The second switch gives a miss in play to an idle worker. | None: the same `Pending::make` from the same blob, earlier | None | No-input start, 150 s at the menu, warm cache, 32 GB PC (budget 960 MB): the threads started when the hold ended (42 s after launch); of 57,941 warmed-and-released pipelines 7,680 were made and kept in 6.4 s (blobs from disk); the process's committed private memory rose by 1,653 MB in those seconds, its resident private memory at the menu was 3,987 MB against 3,816 MB with the switch off; 60.0 fps both; no error. 1,653 MB is 1.7 times the count's estimate (128 KiB each), so the measured growth now ends the making too: a unit test runs the loop at the measured cost of a pipeline and shows it ends at the budget, past it by less than one check interval of each thread (not run in the game again). The switch stays **off**. At the menu only 5 pixel programs are resident, so 428 of the 7,680 were chosen by a shared program and the rest by key: whether the ones made are the ones drawn is `of_them_made_ahead` of the log line, and only the gate says. 11 unit tests. In play: **pending**, gate A |
| `0002-card-memory-reserve-trim` | `LARP_NEO_CARD_RESERVE` (1 or MB), **off**; `LARP_NEO_CARD_TRIM`, **off** | Roadmap item 2, the part that changes no picture: the layer's target is reserved with the system (`SetVideoMemoryReservation`; the release reserves nothing), and while the use is over the target no streamed texture is kept for later. Reading the source showed the roadmap's "no reaction to a budget change" to be half right: `mips` `Store::trim` already goes by the frame's figures at every submission; what it does not do is give its kept textures up whole, and nothing reserves. The live stream budget is **not** carried: it changes texture detail and needs item 6 first. | None | None | 4 unit tests (the reservation's size, when it is set again, the kept limit). Never run with the switch on: **pending**, gate B. Uncertain value: the gate decides |
| `0003-card-budget-advisor` | `LARP_NEO_BUDGET_ADVISOR`, **on** (a log line only) | Quick win Q4: an info line in the player's words when the system's budget is 256 MB under its first figure (again at each 128 MB), and a warning once when the use passes the budget. | None | None | Unit test of the steps; no run here had the budget fall outside the world |
| `0004-no-build-folder` | none | The folder the layer was compiled in is not written into the program (`env!("CARGO_MANIFEST_DIR")` in larp-core's policy.rs). | None | None | Not applicable |
| `0005-blob-writer-keeps-up` | `LARP_NEO_BLOB_WRITER`, **on** (when files are written, not what); `LARP_NEO_BLOB_FLUSH_S` (90) | Test 3: the pipeline blobs' writer (below normal priority) is starved by the workers during a first start's warm-up (about 100 blobs a minute with 44,861 queued; 54,000 in the two minutes after), and the end waits 2 s for its queue while the list of creations is saved whole, so a run closed early has its pipelines compiled again at the next start (a tester: 8,432 blobs for 83,635 pipelines). The writer runs at normal priority while 1,024 or more are queued (until 64), and the end waits for the queue up to 90 s, saying how many and whether all were written. | None (closing can take longer) | None | Write rate from the Test 3 run's file times; the effect PENDING the next tester logs |
| `0006-manifest-runtime-vars` | none | The warm manifest's identity hashes every `LARP_` variable not listed as runtime-only; Neo's launchers and start set more (data folder, frame-rate cap, the menu's display, panel, prompts and pad choices), so a menu change dropped the whole manifest at the next start, said at debug level. Those, `LARP_ASYNC_PIPELINES` and `LARP_NEO_*` are runtime-only too. | None | None | Unit tests; not applicable in a run |

The C++ start's side is `apps/larp/neo_switches.h`:

- **`neo-switches.txt` beside `larp.exe`**: `LARP_NAME=value` lines, read first thing in `main`, each set
  unless the environment has it. The package's launcher and the run scripts clear `LARP_*`, so this file is
  how a measurement leg gets its switches, the layer's own included (`LARP_CARD_TIMES=1`,
  `LARP_LOG=info,larp_gpu::host=debug`, `LARP_ONE_QUEUE=1` for the roadmap's item 3). A release has no such
  file. Every line taken is said in the log, and so is every `LARP_NEO_*` switch with its value.
- `LARP_NEO_KEEP_WORLD_LOAD=1` (quick win Q5, **off**): sets the release's `LARP_KEEP_WORLD_LOAD=1`. What that
  does (read in `pipeline/make.rs`): graphics pipelines the title creates between the end of the menu's hold
  and the end of its render-phase build are marked, at most 256, and kept once made, under the same 4 GiB
  commit guard as the drawn ones; it needs the render-phase detour, which `apps/larp/hooks.cpp` places and
  reports. It is safe: the same pipelines, bounded (about 30 MB), and the title already waits at that point
  for every queued pipeline, so the cost is a load longer by the making of up to 256. Off until its gate.
- `LARP_NEO_KEEP_ALL_RAM_GB=N` (quick win Q6, **off**; `1` is 64): on a PC with that much memory **and** 64 GiB
  of Windows commit headroom, sets `LARP_KEEP_GRAPHICS_PIPELINES=1` (no first-use creation at all). The
  headroom test is there because the release's own resident run took about 65 GiB of commit; a 64 GB PC
  without a large page file is told why it is not done. `keep_graphics_pipelines = on` of the settings file
  was wired before (`start::keep_graphics_pipelines`); this adds the automatic form.
- `LARP_NEO_CARD_BUDGET_MB=N`: the budget of `--card-budget` for a measurement leg (quick win Q3).

Measurement, pending the free PC: `<dev machine>\larp-v125\neo-bench\PLAN-perf1.md` (gates A to D, about 1 h 40 min of
driven legs: item 1 on/off, item 2 on/off, the two legs of Q1, the Q3 budget). `neo-gate-metrics.py` there
prints the roadmap's Q7 figures after its old columns: waits for a pipeline in play and the longest, the
median frame-to-frame step, the lowest budget and highest use of the card's memory.

### Upstream fixes the pin lacks (`patches/rust/upstream`)

Fixes merged in upstream larp after `06c7b857` (design/LESSONS-FROM-LARP.md, part (d)), each its own patch
taken whole from its merged commit, with no switch of Neo's: a correctness fix is on, as upstream has it.

| Patch | Upstream | What it fixes | Cache |
|---|---|---|---|
| `0101-ssr-reciprocal-3251` | #3251, `9b3d8db9` | reflections resolved in 4x4 squares | **FULL** |
| `0102-stale-sampler-blobs-2206` | #2206, `70807aab` | stale static-sampler pipeline blobs (NVIDIA) passed over once | pipelines with static samplers made once more; no shader |
| `0103-tiled-shadow-lane-pairs-2586` | #2586, `d0522978` | stair-stepped tiled shadow edges on 32-lane hosts | **FULL** |
| `0104-descriptor-sweep-3986` | #3986, `e33e3692` | descriptor stage tables swept incrementally, outside the submit lock | none |
| `0105-black-flicker-2811` | #2811, `038c34ec` | black and flickering objects on NVIDIA | **FULL** |
| `0106` to `0109-scoped-keys` | #3099 `0b9ef62b`, #3683 `93f04897`, #3875 `03fc8171`, #3755 `2f52011b` | scoped shader cache keys: after them an edit of the translator re-translates only the shaders that use the edited part | **FULL** once |
| `0110-slfg-camera-3838` | #3838, `5ad87b68` (in v1.3.0; on main by #4420) | a driven car's bumper and wheels flicker in DLSS frame generation's generated frames (Neo issue #32): DLSS-G gets the title's camera again | none |
| `common/0007-fg-missing-runtime-4191` (adapted) | #4191, `f2d29fea` (in v1.3.0; on main by #4420) | the menu's frame generation status says that the generator's runtime (the `fsr` or `dlss` folder) is missing; the play.log lines of the same fix are in `apps/larp/imports.cpp` | none |
| `common/0008-table-list-records-3844` (adapted) | #3844 (in #4512), `adeaab51` + `fe21e45c` | a panic ("index out of bounds") in `State::stand` that ended the run: a table's list is built whole when the list before is short of records, words or places. Made with `-U1`, the same file for both flavors. The C++ port of `stand` (`gpu/draw_lists.cpp`) must take the same check when it is used at run time | none |
| `0113-buffer-view-formats-4179` | #4179, `0c5a9eb4` | a typed buffer SRV/UAV in a format the host cannot use for buffers reached the driver; the layer now checks each format's buffer support (asked once, cached) and refuses the view itself | none |
| `0114-pipeline-cache-sync-4355` | #4355, `15e1720e` | a pipeline cache entry torn by a crash or power loss (zero bytes) was served as a hit on every start; entries are now synced before the rename, and an empty one is a miss | none |
| `0115-dlssfg-give-up-3280` | #3280 (by #4418), `791bc32a` | where NGX refuses DLSS frame generation (FeatureNotSupported/NotFound), every frame was shown without generation and the menu still said DLSS; now it is given up for the run and FSR takes over, as upstream | none |
| `0116-rectangles-vertex-range-u64` (adapted) | `fab4a9d7` | `State::rectangles` added `first + count` in u32 before widening: a wrapped range passed the bound and the GPU was given vertices past the buffer; now added in u64 and the product checked. The AMD line has the same change as `amd/0116` | none |
| `0117-rect-f16-ties-to-even-5323` | #5323, `d7af4569` | the fourth corner of an expanded rectangle in a 16-bit float format was rounded half away from zero and a NaN became infinity; now ties-to-even and a quiet NaN, as the card converts. In both series (the file is the same in both) | none |
| `0118-relay-reference-stored-only-5122` | #5122, `cdaa2a70` | a run of shader writes whose store into title memory failed was still taken into the relay's reference, so the write was lost; the reference now takes only the runs stored. In both series | none |
| `0119-commit-headroom-guarded-builds-4499` | #4499, `8f49177b` | the Windows commit guard on speculatively kept pipelines was sampled on a counter ordinary draws filled, so it could go unsampled while commit ran low; guarded builds now have their own counter, and a pause found during a build releases it. Adapted to `common/0001`; the AMD line has `amd/0119` | none |
| `0120-wcheap-read-unlock-5466` | #5466, `323edde0` | unlocking a read lock decremented or removed a write lock open at the same pointer, so that write's range was not marked final; read unlocks now leave it alone. In both series | none |
| `0121-rt-update-checks-barriers-5464` | #5464, `86ae4598` | an in-place `PERFORM_UPDATE` of a ray-tracing structure was allowed whatever its flags and geometry, which D3D12 requires to match the original build (now built whole if they differ), and builds in one batch sharing scratch or destination memory had no barrier between them (now a UAV barrier where they overlap). In both series | none |
| `0122-shadow-retire-outside-lock-5470` | #5470, `db1f46be` | a shadow removed from or replaced in the buffer table was dropped, its host resources released, while the table's write lock (taken by every buffer lookup) was held; such shadows are now dropped after the lock is let go. In both series | none |
| `0123-stream-bytecode-unaligned-5473` | #5473, `e221ce2a` | `create_stream` read a shader subobject's bytecode through a reference the title's stream need not align (undefined behaviour); now read unaligned. In both series | none |
| `0124-shifts-keep-buffer-5488` | #5488, `e40a9ebf` | a host view heap's shift table was mapped from a buffer only the heap owned, so a clone of its handle (`stage::REGION`) could write into released memory; the table now owns its buffer. In both series | none |
| `0125-rt-copy-barriers-5484` | #5484, `7d8c67e1` | a ray-tracing structure copy had a UAV barrier on its source only; its destination and the positions pool now get one too. The AMD line has `amd/0125` (adapted) | none |
| `0126-typed-views-past-last-element-5522` | #5522, `e9ff69c1` | the console lets a typed buffer access run past the view's last element; the fog's ray-tile list does in open sky, and on the host those writes were dropped, leaving stale fog and clouds. Views now reach 4 KiB past their last element within their copy. In both series | none |
| `0127-rt-cross-queue-order-5507` | #5507, `06f513b8` | ray-tracing structure writes on one queue were not ordered against ray-tracing reads on the other; submissions with ray-tracing work now wait for the other queue's. The AMD line has `amd/0127` (adapted) | none |
| `0128-streamed-windows-seqlock-5538` | #5538, `fcf0591e` | the streamed windows' three fields were separate relaxed atomics, so a reader could combine two windows' fields mid-update; they are now one seqlocked slot. In both series | none |
| `0129-stated-layouts-saturate-5557` | #5557, `c9aa30a6` | a texture's per-subresource layouts were sized and ranged in wrapping u32 (a barrier's count of `u32::MAX` is "all remaining"), so large shapes or such ranges set the wrong subresources; bounds now saturate. In both series | none |
| `0130-tablefill-writes-bounds-order-5556` | #5556, `bf9ae05f` | persistent descriptor table write counts: zero-length writes moved them, bounds wrapped near the top of the address space, and Relaxed counts did not order the descriptors before them; fixed. In both series | none |
| `0131-carded-before-published-5561` | #5561, `1af474ed` | a shadow copy with a card-side copy joined the dirty-range sweep's list only after it was published, so a title write in between never reached the card; it is now registered first. In both series | none |
| `0132-twin-copy-range-clamped-5576` | #5576, `17ee07f4` | a depth texture's twin copy added a barrier range's start to an "all that remain" count of `u32::MAX` and wrapped, copying the wrong subresources; the range is now clamped to the texture. In both series | none |
| `0133-commit-guard-resumes-2469` | #2469, `c55691ca` `9935c25d` `7d809b73` | the drawn-pipeline commit guard paused for good after one low reading and ignored the page file's room to grow; it now resumes from 6 GiB and counts that room. In both series | none |
| `0134-fg-4x-title-deadline-2577` | #2577, `1b477d94` `ffe33492` `b05906fa` `92455bce` | at 4x frame generation the generated frames' deadlines could push the title frame late; its deadline is kept. Release line only | none |
| `0135-indirect-split-four-716` | #716, `2c855224` and three test commits | the indirect-light final gather above 1440p render size needs more than two parts' groups; tiles past them kept stale patches. Four parts now. In both series | none |
| `0136-dxvk-nvidia-not-amd-3541` | #3541, `c64d77b3` | under Wine, an NVIDIA card DXVK reports with AMD's vendor id got AMD's breakable-glass prepass workaround (the prepass left out); a card is AMD only if its description does not name NVIDIA. In both series | none |
| `0137-frame-cap-live-change-3556` | #3556 `8a3e1714`, #3563 `f93e8f74` | a frame-rate cap changed in F10 kept the old pacing until a restart, as the title goes on asking for its old interval; the clock now paces by the cap the settings apply (passed from C++ through `larp_rs_frame_setting_rate`). Release line only: the AMD line has `frame::setting_rate` | none |
| `0138-interface-bars-ultrawide-1266` | #1266 `a15a7278`, #2668 `3e01edd8` | on native ultrawide output the interface's cinematic bars stopped at the 16:9 edges; the plane is drawn full width and only its opaque black edge rows are carried to the sides (16:10 crops). Both lines | none |
| `0139-wine-blobs-off-keeps-vkd3d-cache-732` | #732 `edfac308` | under Wine, `LARP_PIPELINE_BLOBS=0` also turned vkd3d-proton's own shader cache off; it now stays on. Both lines | none |
| `0140-host-barrier-retains-twins-4011` | #4011, `9b517e6d` | an aliasing or UAV barrier on a depth texture's colour twin or an owned texture did not keep it on the host list, so a title release before the list ran freed what the barrier named; it is now retained until reset. In both series | none |
| `0141-pages-past-directory-unmapped-4974` | #4974, `bc1f1dbb` | a page past the 32-bit directory offsets of its copy wrapped to a wrong offset; it now stays unmapped (the fault path). In both series | none |
| `0142-meshlet-decode-bounds-nan-2004` | #2004, `c5f9a1d1` | the ray-tracing DECODE pass read meshlet indices without bounds, and NaN/Inf vertices reached BLAS builds; indices are now bounded by the index buffer and such vertices become inactive triangles. In both series | none |
| `0143-bvh-prebuild-guards-4927` | #4927, `de4ae5b4` | the console BVH prebuild with nothing bound left the title's out-parameter unwritten; it now answers zero sizes. Release line only (does not apply to the AMD line as it is) | none |
| `0144-through-layouts-checked-1998` | #1998, `5345a1c9` | a cached alias layout was reused after its textures changed shape; it is now checked against both textures' current description. In both series | none |
| `0145-wcheap-write-locks-balanced-5591` | #5591, `bbebd794` | a write unlock on a null resource or of a buffer object that left the class did not close its open write lock, so later locks of the range were never marked final; fixed. In both series | none |
| `0146-copyback-subresource-footprints-5681` | #5681, `5b7bb08e` | an item readback's subresource was computed unchecked and GetCopyableFootprints' failure sentinels were used as sizes; both are now validated. In both series | none |
| `0147-slfg-kept-inputs-retired-4409` | #4409, `c682b660` | Streamline frame generation kept tagged inputs past their use, and logged a Wine-only MFG failure every present; kept inputs are now bounded and retired, and the line suppressed. Release line only (does not apply to the AMD line as it is) | none |
| `0148-last-two-static-samplers-3431` | #3431, `46f4dd76` | a pipeline with either of the title's last two static samplers (27 in its shaders, 25 listed) was compiled again at every start; both are appended, append-only, so existing blob names stay. Release line only (does not apply to the AMD line as it is) | none |
| `0149-global-barrier-common-2911` | #2911, `fcd49b93` | a global barrier from a non-common texture access to `ACCESS_COMMON` reached the host (debug layer id 1331); it is now rewritten to COMMON on both sides. Release line only (does not apply to the AMD line as it is) | none |
| `0150-wcdemand-failed-allocations-3328` | #3328, `c69a290a` | the write-combined demand handler's committed-page count went wrong for failed or page-sharing allocations, so a free could decommit a page still in use; pages are now tracked per live range. In both series | none |
| `0151-graphics-queue-lock-5673` | #5673, `278c8452` | with frame generation on, the pacer's Present and own submissions and the title's submissions used the graphics queue unlocked, a crash in `nvwgf2umx.dll` after 11 to 34 minutes (#282); they now take one lock. Release line only (does not apply to the AMD line as it is) | none |
| `0152-descriptor-retired-slots-5145` | #5145, `3fe1d518` | a retired staging slot went back to the free list still naming the released resource, so a shader reading it first read freed memory (#158 fits it); a null view is written first. The AMD line has `amd/0152` (the same code, without the device test) | none |

**For the release notes.** 0101, 0103, 0105 and 0106 to 0108 change files the shader cache key hashes. They
are one batch on purpose: the first start of the first Neo build that has them translates every shader again
(the cost of a first start), 0102 makes the pipelines with static samplers once more, and from then Neo's
cache is no longer the one the regular v1.2.6-rc.2 uses (the two builds each keep their own entries in the
same folder). No later patch of this kind should be added alone: batch it with the next pin move.

**The AMD flavor** (`series.amd`) carries of these only `0101` (#3251, a fault of the lowering on every
card). Left out there: `0102` and `0103` (NVIDIA-only faults: static-sampler blobs, 32-lane hosts; both do
apply), `0104` (does not apply to `15c6efcd`), `0105` (NVIDIA-only and does not apply), `0106` to `0109`
(they apply as text, but the scoping lists sources by name and was never checked against the files only the
AMD line has: a source left out of a key would be a stale cache entry, so not carried without that check). `0110` is left out too: DLSS frame
generation runs on NVIDIA cards only, and `15c6efcd`'s Streamline path has an older shape it does not apply to. Since Test 5 it
also carries `0111` (#4191, words only) and `0112` (#3844, the same code is there). `0113` and `0114` do not apply to `15c6efcd` as they are, so the AMD line has its own `amd/0113` and `amd/0114`, the same changes made on its source (one hunk of `0114` is for a path `15c6efcd` does not have). `0115` is DLSS frame generation (NVIDIA only), so the AMD flavor does not have it.

Checked without the game: the whole series applies in order to `06c7b857` and the AMD series to
`15c6efcd`; both flavors build; the translator's own tests pass on the patched release source (83, the tiled
shadow test and the completeness test of the hashed sources among them); a no-input start on an empty
cache reaches the menu with no error. The pictures (black objects, shadow edges, reflections) need a driven
run: **pending**, gate F.

**The C++ port.** `refdiff` compares the C++ translator with `ref/src`, which has none of these: a ported
translator module is brought to the patched behaviour when it takes over (tools/shader-rules.py lists what
changed), and the patch is dropped then.

### Open upstream changes, opt-in (`patches/rust/upstream-open`)

Changes that are open (not merged) upstream, with gains measured there and no cache change
(LESSONS-FROM-LARP.md D.4). Each is its own patch, **off by default** behind a switch, to be gated here
before any becomes a default. Release flavor only. Where upstream has no switch, the patch adds a
`LARP_NEO_*` one at the change's point of decision (marked `LarpCity Neo` in the code).

| Patch | Upstream | Switch (default off) | Off is exactly the release? | Upstream's figure |
|---|---|---|---|---|
| `0201-rt-counts-on-card` | #2335 | `LARP_NEO_RT_COUNTS_ON_CARD=1` | yes | graphics-queue time 40.20 to 35.59 ms (16 GB card) |
| `0202-pager-park` (open-extra) | #3746 | `LARP_NEO_PAGER_PARK=1` | no wait is made; the frees' wake bookkeeping runs | refusals a minute 41.9 M to 71; frame p95 66.65 to 56.85 ms (8 GB) |
| `0203-workers-in-play-cap` (open-extra) | #3740 | `LARP_NEO_WORKERS_IN_PLAY_CAP=1` | the same worker counts; the workers' loop is upstream's rewritten one | longest frame 6,960 to 253 ms (8 GB laptop) |
| `0204-stream-small-reserve` | #4097 | `LARP_NEO_STREAM_SMALL_RESERVE=1` (and an explicit `--stream-budget`) | yes (a ceiling of 0) | longest frame 3,940 to 611 ms |
| `0205-split-late-submissions` (open-extra) | #3326 | `LARP_NEO_SPLIT_LATE_SUBMISSIONS=1` | sent whole; through upstream's reshaped submit call | p99 96.1 to 87.7 ms; longest 601 to 291 ms |
| `0206-heap-coalesce` | #936 | `LARP_HEAP_COALESCE=1` (upstream: on; inverted here) | yes | "preparing" 10.85 to 6.55 ms; 1% low 13.71 to 15.13 fps |
| `0207-record-priority` | #3751 | `LARP_OPT_RECORD_PRIORITY=1` or `ab` (upstream's, opt-in) | yes | 3.6 ms a frame less on 8 cores, 6.1 on 6; untested on 12 or more |
| `0208-async-pipelines` | #2673 | `LARP_ASYNC_PIPELINES=1` (upstream's, opt-in) | **no** (see below) | removes in-play waits of 274 to 2,652 ms; drops draws until their pipeline is made: changes the picture. **On in the NVIDIA package's launchers from Test 3.1** (`pipeline_misses = worker` in options.ini; `wait` is the earlier behaviour) |

**0208 with its switch off is not the release** (found for Test 3.1): its `should_skip_wait_in_play` drops the
first draw of a non-lasting graphics pipeline not made yet once the world is loaded (`dropped_once`), and the
next draw waits in full, so Test 3 already dropped one draw per such pipeline and then held the frame for it
anyway: the freeze came one frame later. With `LARP_ASYNC_PIPELINES=1` the draw is dropped at each ask until a
worker has made it; compute and the skin bake (`lasting()`) and the world's load (until 120 frames of 500 or
more draws after the render phases) still wait. `LARP_NEO_PIPELINE_MISS_WORKER` (0001) is no alternative: the
title's thread still waits as long, only another thread makes the pipeline (a diagnostic). Test 3.1's NVIDIA
launchers set `LARP_ASYNC_PIPELINES=1` by default (options.ini `pipeline_misses`, apps/launcher/launch.cpp);
the AMD series does not carry 0208.

**The default series has only those that are exactly the release while their switch is off**: 0201, 0204,
0206, 0207, and 0208 but for the one drop above. The other three (0202, 0203, 0205) run upstream's reshaped, unmerged code on the default
path even with the switch off (the pager's wake bookkeeping at every free, the rewritten worker loop, the
reshaped submit call), and the rule here is that the default path of a Neo build is the release's, or a fix
merged upstream, until a change is measured. They are in `patches/rust/series.release-open-extra`, applied
after `series.release` only with `-DLARP_NEO_OPEN_EXTRA=ON`: a separate build for gate G, never a release.
Both builds compile and pass their tests. Not carried: #3863 (as asked).

### The allocator

The released `larp.exe` sets mimalloc as the Rust global allocator of the whole process (its
`apps/larp/src/main.rs`), so that the translator and the recording threads do not queue on the heap's
locks. The bridge library had none: in Neo up to Test 2 every Rust allocation of the GPU layer went to the
Windows process heap. This is a difference between Neo and the regular build inside "the same GPU layer",
and the first suspect for a report of uneven frame pacing at the same frame rate.

`ffi/larp-gpu-ffi/src/heap.rs` sets it (the crate's default feature `mimalloc`; the crate and its version
are those of the released `Cargo.lock`, so the offline build has them; `-DLARP_RUST_MIMALLOC=OFF` builds
without). `LARP_SYSTEM_HEAP=1` keeps the process heap for one run, for a comparison: it is read once, at the
first Rust allocation, by a call that allocates nothing, so no block is ever freed by the other heap. The
start says which heap is in use (`larp::neo: the Rust layer's heap: ...`).

mimalloc is built without its `malloc` override: the C++ runtime's `malloc` and `new` stay the CRT's.
What the C++ side wants from the same heap it asks for by name: `larp_rs_alloc(size, align)` and
`larp_rs_free(block, size, align)` (`larp/ffi/gpu_rust_runtime.h`) are `std::alloc::alloc` and `dealloc`,
which is what the released program's `XMemAllocDefault` calls; the title's default heap is wired to them on
the C++ side (`hle::xmem`). Measured so far: builds offline; four no-input starts on an empty cache (two with mimalloc, two with
`LARP_SYSTEM_HEAP=1`) reach the menu at 60 fps with no error and say the heap they use. Those starts
translate too little to time the translator, so there is no translation-time figure; the effect on pacing
is **pending** (gate H of the plan, which goes first).

## What the release's program does that this one does not

The C++ start (`apps/larp/run.cpp`, `main.cpp`) follows run.rs and main.rs at 06c7b857 line for line; each
place where it stops short is a comment there. Together:

| The release | Here |
|---|---|
| The movie skipper (`larp-hle` `modules/bink.rs`, `LARP_SKIP_BINK`, `LARP_SKIP_INTRO`) | not ported: the title's movie imports are bound as they are |
| The driver's shader heap (`apps/larp` `nvprofile.rs`, `advisor.rs`; `larp nv-profile`) | `larp nv-profile` is ported (apps/larp/nvprofile.cpp); `larp run` reads the heap at its start (read only), logs it and gives the advisor's two lines; not ported: the advisor's memory-speed check, the menu's heap row |
| `larp zip-logs` | ported (apps/larp/ziplogs.cpp): streamed, entries dated 1980-01-01 |
| The trainer's menu | not ported |
| Mods and the mod alias (`mods.rs`, `host_name.rs`) | ported whole (`apps/larp/mods.h`, `host_name.h`): the `.dll` / `.asi` files of the mods folders, a `winmm.dll` proxy beside the program (delay-loaded, `cmake/Mods.cmake`), an external MFG Unlocker with Streamline picked for it (the layer's `mfg` and `slfg` through `larp/ffi/gpu_rust_mods.h`), `LARP_HOST_NAME`, at main.rs's places in `main.cpp`. Neo's own: the third folder is `%LOCALAPPDATA%\larp-neo\mods` (the release's `larp` is never read), and the plugin hosts whose `.asi` files are left to them are read at configure time from the `ASI_HOSTS` line of the Rust source the flavor builds (none in the AMD line). The switches (`LARP_NO_MODS`, `LARP_HOST_NAME`, `LARP_MFG_UNLOCKER_DLL`) are lines of `neo-switches.txt` under the launchers. Not run with a mod in game yet |
| The settings menu over the game (`settings/menu.rs`, F10) | not ported. Its file is read: `start::menu_choices` sets each start variable the environment leaves from the menu's choice (`controls` to `LARP_CONTROLS`, `prompts` to `LARP_PROMPTS`, the pad, panel and display rows) and the budgets the command line leaves, before the title starts |
| Languages (`larp_core::i18n`, `--lang`) | `--lang` is taken; the texts are English |
| The virtual HUD (`hud_virtual.rs`) and the staged legacy size of a native ultrawide output | not ported: the native output is hooked and told to the layer, the legacy UI plane stays 3840x2160 |
| The spatial audio initializer's detour (`larp-hle` `spatial_fallback.rs`) | not ported: the install says so |
| Seat and weapon reads (`larp-hle` `vehicle.rs`): keyboard driving, the vehicle camera's auto-center | `hle/vehicle.h` answers "on foot"; the `controls.ini` keys that need it are read and named as without effect |
| PlayStation pads (`modules/gameinput/playstation.rs`, `haptics.rs`), their button symbols (`prompts/playstation.rs`) | not ported: pads are XInput's and SDL's; where `LARP_PROMPTS` picks the PlayStation style the title's own pictures stay and the run says so |
| Keyboard key caps for the button prompts (`LARP_PROMPTS`, `prompts.rs`) | ported and placed by `larp run` (`apps/larp/prompts.cpp`): `auto` picks key caps when mouse and keyboard is asked for or no pad is connected |
| The frame capture's PNG compression (`larp-gpu` `capture.rs`, `LARP_CAPTURE`: zlib-rs at level 3) | the C++ capture (`gpu/capture.h`, gpu-mods-d-5) writes the picture's zlib stream in stored (uncompressed) deflate blocks: the PNGs are valid and larger. The level-3 encoder (gpu-mods-d-6) comes after the switch-on |

Two things kept as the release has them, although they look like mistakes:

- **The LOD scale's hold asks for nothing.** `settings::applying` hands the hold the value of the option whose
  key is `"lod_scale"` (settings.rs, `if o.def.key == "lod_scale"`). The option was renamed
  `object_detail_distance` in the same release (the file reader still takes the old name and writes the new
  one), so no option carries that key and `lod_want` is never called: `lod_scale_once` runs every frame and
  returns at once, and the title's LOD start-up value stands. The option itself still reaches the title
  through its settings block. The C++ (`src/hle/settings_win.cpp`) compares with `"lod_scale"` too, so both
  builds behave the same; when the release corrects the key, this is one word here.
- **`DARNER_CONTROLS`** is read wherever `LARP_CONTROLS` is unset, an older name the release still takes
  (`gameinput/mouse.rs` `controls_mode`). The C++ reads the pair in the mouse engine and, through
  `mouse::controls_mode()`, in the prompt style's choice.

One thing goes beyond the release on purpose:

- **`.` and `..` in a path of a virtual drive never leave the drive's folder.** The release resolves them
  itself only where it writes the long (`\\?\`) form (a path that came with that prefix, or one of 248
  characters and more); a short path is handed to the host as it is, and the host's own clean-up takes
  `G:\..\x` above the mounted folder. Here `files::detail::rewrite_with_root` resolves the two for every path
  (`..` stops at the folder) and gives a short path back in the root's own form (larpcity-neo#6). Only `.` and
  `..` themselves are resolved: a name the host merely trims (`.. `, `...`) cannot climb and goes to the host
  as before. A path without either component, every ordinary one, is rewritten as in the release, after
  one scan for a dot that makes nothing.

What ends a run lets the pads go, as the release: `run`'s return (`PadReleaseGuard`), the lifecycle's end,
`exit`, `abort`, `terminate` and `TerminateProcess` of the process (`hle/modules/kernel`), and a host GPU
failure (`d3d12x` `host_gpu_failed`, before the crash line is written).

## Performance switches of the C++ runtime

The runtime's own optimisations (the console services in `src/hle` and the start in `apps/larp`) follow the
method of `design/LESSONS-FROM-LARP.md` B.3: one switch an optimisation (`include/larp/hle/perf_switch.h`),
read once and said in the log where the modules are registered (`perf: <what> (<VARIABLE>) on=<bool>
(default|set)`), the old path kept beside the new one and compared with it by the unit tests, and the
measurement written here. A switch takes `1`, `on`, `true`, `yes` or `0`, `off`, `false`, `no`; unset, empty or
another word is its default. Numbers: `larp_hle_bench` (`tools/larp_hle_bench.cpp`, built only when asked
for), on the development PC (Ryzen 5 5600X, 6 cores, NVMe), RelWithDebInfo; the in-game legs are in
`<dev machine>\larp-v125\neo-bench\PLAN-hle-perf.md` and are not run yet.

| Switch | Default | What it does | Oracle (unit tests) | Measured | For the default to change |
|---|---|---|---|---|---|
| `LARP_AUDIO_DECODE_THREAD` | off | `xapu.dll`'s commands and `chad.dll`'s convolutions run on one worker a connection (a single-producer ring, no allocation in the call; upstream #2791, #3858) | the worker path's results and samples against the inline path's, bit for bit, over generated packet streams of the three kinds of connection and over 300 convolution blocks (`apu_worker_*`, `dsp_worker_*`) | on the caller's thread, a second of play: convolution 8.30 to 0.11 ms (6 streams), 22.46 to 0.15 ms (15 streams), 78.55 to 0.25 ms (15 streams, 2.7 s response); longest call 167 to 419 us inline, 6 to 10 us on the worker path. Packets (a stand-in decoder of 74 us a packet; the tool does not link the Rust Opus): 59.0 to 0.08 ms (16 streams), 239.4 to 0.26 ms (64 streams). The work itself moves to the worker (9 to 72 ms a second of convolution); a block waits 76 to 701 us in the queue on average, 2.4 ms at worst (a quantum is 5.33 ms). Same samples on both paths in every case | gate H1 and a listening test |
| `LARP_DSTORAGE_WORKER_HANDLES` | off | a storage read takes a handle of its own (`ReOpenFile`, kept for the next read) on a drive that says it does not seek; one handle otherwise, and if the file cannot be opened again (upstream #3951) | concurrent reads against the file's bytes on both paths, a drive that seeks, an unknown drive, a file not shared (`dstorage_reads_take_a_handle_of_their_own_*`) | 64 KiB reads of a 256 MiB file in the system's cache, MiB a second, one handle against a handle a read (three runs): 1 reader 4,761 to 4,898 against 4,712 to 4,750 (0.97x to 0.99x: a small loss, which is why the default is off); 2 readers 3,220 to 4,248 against 5,389 to 7,450 (1.7x to 1.8x); 4: 3,168 to 4,192 against 7,568 to 9,698 (2.3x to 2.4x); 6: 2.2x to 2.4x; 8: 2.2x to 2.3x; 12: 2.2x to 2.4x. The same bytes | gate H2 |
| `LARP_DSTORAGE_STORE_ZLIB` | off | zlib-only results are kept in the decoded-result store (upstream #3629). The store's key already has the decoding bits, so its identity and format do not change; the index has a limit of 917,504 entries beside the size cap, said in the log when reached | the same request with the switch off, on (kept), on (from the store) and off again: the same bytes, and the store untouched while off (`dstorage_zlib_only_results_*`, `dstorage_store_stops_adding_at_its_entry_limit`); refdiff's zlib-dstorage mode passes | a zlib-only request, inflated against read from the store (literal-only streams, the best of 5 passes of 48 requests): 16 KiB 9 to 3 us, 128 KiB 53 to 9 us, 1 MiB 408 to 103 us, 4 MiB 2453 to 678 us (3.1x to 5.9x); the same bytes | gate H3: it trades disk space and reads for CPU time, and upstream saw no gain on 16 cores |
| `LARP_RESIDENCY_BY_CARD` | off | the start sets `LARP_RESIDENCY_PRIORITY=0` before the layer reads it when the card has under 7 GiB and the user has not set the variable (blank counts as not set); the line `residency priority by card size:` says the card, its memory, its budget now and the decision, whatever the switch says (upstream #3764: 18.35 to 21.64 fps on 6 GiB cards; closed there as superseded by #4211, which keys on the budget of 8 GiB AMD cards) | the rule alone, with the switch off as the old behaviour (`start_residency_priority_*`) | not measurable here (the card has 8 GiB) | gate H4 on a 6 GiB card |
| `LARP_CCD_PIN` | unset: the flavor's rule (no default changed) | `1` binds the title to one die of a processor of several in every binding mode of `LARP_CORES`, `0` never does, in both flavors; the placement line says the choice, where it came from, the dies found and the effect | `hle1_placement_ccd_pin_switch` | none on this PC (one die) | gate H5 on two processors of two dies |
| `LARP_SOUND_THREADS` | off | the XMA decoder, the title's mixer thread (where it first advances an XMA read) and the thread that queues APU commands join Windows' "Pro Audio" class (`include/larp/hle/sound_class.h`; upstream #2022, without its pacing-thread detection) | off: a thread is left as it is; on: it joins once and keeps its priority (`sound_threads_join_the_class_only_when_asked`) | nothing to measure outside the game | gate H6 |

Not behind a switch, because it is a port mismatch and the fix is the release's behaviour: **the millisecond
timers** (`hle::runtime::use_console_timers`). The release calls winmm's `timeBeginPeriod(1)`; this port asked
ntdll (`NtSetTimerResolution`) so as not to link winmm. A process has one request in the kernel and winmm
counts its callers on top of it, so the first `timeBeginPeriod`/`timeEndPeriod` pair of any other component
ended the request, and every `Sleep` and timed wait went back to 15.6 ms ticks for the rest of the run.
Measured on Windows 11 build 26300 in one process: `Sleep(1)` 1.94 ms after the ntdll request, 14.35 ms after
a pair by winmm, 1.93 ms with winmm's own request held through the same pairs. That is larpcity-neo#14 (the
same frame rate as the release, the change between present intervals 34.8 ms against 9.1 at the 95th
percentile: a generated frame shown a tick late). Now winmm's request, loaded from the system's folder, with
the line `timers: the console's millisecond timers asked for` in the log; test
`hle1_console_timers_are_winmm_s_and_outlive_another_caller`.

Also not behind a switch of its own, for the same reason: **the heap behind `XMemAllocDefault`**. The release
takes these blocks from its global allocator (`std::alloc::alloc`, which is mimalloc for the whole process:
per-thread heaps, so the title's threads and the layer's do not queue on the process heap's lock); this
runtime took them from the C runtime's heap. `hle::xmem::set_default_heap` takes the bridge's allocator
(`larp_rs_alloc`, `larp_rs_free`: the bridge's global allocator, mimalloc unless `LARP_SYSTEM_HEAP=1`), installed
by `apps/larp/imports.cpp` where the bridge is linked. A block's header says which heap it came from, so none
is freed by the other. `LARP_XMEM_SYSTEM_HEAP=1` keeps the C runtime's heap for these blocks alone, for a
comparison (gate H7). Test `xmem_default_blocks_come_from_the_installed_heap_and_go_back_to_their_own`.

Checked for larpcity-neo#14 and found the same as the release (by reading both sources, not by a run): thread
placement (on a processor of one die nothing is bound in either), the title's `Sleep` and the opt-in wait spin
(`LARP_WAIT_SPIN_US`), the async queues (condition-variable waits, no polling), the storage workers (count,
below-normal priority, wakes), the XMA decoder's priority, the first-chance exception handler, the exports
(no time or thread function is taken from the host in one and not the other), and the bridge's hooks. The
frame clock's wait in `src/gpu/frame.cpp` (a `sleep_for`) is not reached in a build with the Rust layer: the
device's table is the layer's own (`larp_rs_device_create`), whose wait is Rust's `thread::sleep`. Left as
differences: the input poll threads sleep with `sleep_for` (bound to the timer tick, 8 ms asked) where Rust's
sleep uses a high-resolution timer; the bridge boxes a guard a title-memory read and a mip destination
(`ffi/larp-gpu-ffi/src/lib.rs`); the C++ is built without link-time optimisation across the C boundary.

## Moving a module from Rust to C++

1. **Port** it in `src/gpu` (or `src/shader`), following
   `design/GPU-PORT-ORDER.md`.
2. **Refdiff** it against the Rust (`tools/refdiff.cpp`, a CTest pin) or,
   for host-bound code, unit-test it against the real host API.
3. **Flip its slots.** After `ffi::rust_gpu::install()`, take the table,
   replace the entries the port answers, and set it again:

   ```cpp
   ffi::rust_gpu::install();
   auto entry = hle::d3d12x::gpu_entry();
   entry.serialize_root_signature = &cxx_serialize;   // gpu/root.h
   hle::d3d12x::set_gpu_entry(entry);
   ```

   Same for `hle::gpu_hooks()` / `hle::set_gpu_hooks`. Keep the list of
   flipped slots in `src/ffi/rust_gpu_app.cpp`, so the state of the hybrid is
   one file.
4. **Run the title** on the hybrid and compare with the run before the flip.
5. When nothing calls a `larp_rs_*` function any more, delete it from the
   crate and the header.

What can flip today without touching the Rust: the runtime-facing entries
(`GpuEntry`, `GpuHooks`) whose state the port owns whole. What cannot flip
slot by slot: **methods of objects the Rust creates.** The title calls those
through the Rust objects' own tables, and a C++ method would need the Rust
object's private state. Objects move as whole families instead:

- A family whose objects are self-contained (root signature blobs, fences
  without host waits, query heaps, command signatures) can move when the
  Rust device hands out the C++ object for that creation slot. That needs one
  new seam: a `larp_rs_device_slot_set(slot, function)` export that patches
  the Rust device's table. The table is a private `static` in `device.rs`,
  so this is the first place the "do not edit `ref/src`" rule has to give
  (a small patch kept in `ffi/`, applied to a copy), or the device itself
  moves first.
- The other direction is the cheaper one for the big families: **the C++
  device in front, Rust behind.** `gpu/device.h` already has the 160-slot
  table with ported slots filled; its unported slots can forward to the Rust
  device's slots (`larp_rs_device_create` gives the Rust device, whose table
  is readable). That only holds while both sides agree on the objects passed
  between families (a C++ fence given to a Rust queue will not work), so
  flip a family together with everything that takes its objects.
- The host device is the Rust's (`larp_rs_host_device` gives the
  `ID3D12Device`); a C++ family that needs host objects takes it from there
  until `host.rs` itself has moved, which is last.

## Not covered yet

Rust items the Rust front end calls that have no `larp_rs_*` export, because
their arguments are Rust structures that need a C layout first. All are the
app's title hooks (`apps/larp/src/hooks.rs`, `mips.rs`, `pieces.rs`,
`heap_events.rs`, `copyback.rs`), none is needed to reach the device:

- `pager::install` (`Title`), `streamed::{placed, filled, released}`
  (`Windows`, `Release`), `wcheap::{created, created_borrowed,
  buffer_releasing, locked, unlocking, watch_rings, watched_ring_locked}`
  (`Resource`, `Lock`, `RingWatch`).
- `texevents::{video_written, video_skipped}`, `texevents::mips::hooked`
  (`Globals`), `mips::{hand_out, hand_out_loaded, read_into, set_levels,
  ...}` (`Range`, `Loaded`, `Content`).
- `dlssfg::{prepare, set_camera_source}` (`Camera`), `heapfeed::{written,
  cards_own, regions}`, `copyback::buffers::*`, `copyback::check::*`,
  `cardzones::title_records`, `tableslots` (diagnostics), `regions::pool_pages`.
- `shader_replace::{apply, without_translation, untranslated, counts}` and
  the offline translator (`larp translate`): they take `larp-shader` types.
- The settings menu's new look (`larp-hle` `settings/look.rs`, painted through
  `overlay::show_painted`), its export and import (`settings/share.rs`) and
  the Controls tab's writes to `controls.ini` (`mouse.rs` `set_*`,
  `rebind_control`, `set_profile`). The classic panel is ported
  (`hle/settings_menu.h`, `src/hle/settings_menu.inc`): F10 opens it, a change
  is written to `settings.ini` and given to the layer or queued for the
  title's settings manager. It draws through `larp_rs_overlay_show` /
  `larp_rs_overlay_hide` (`ffi/larp-gpu-ffi/src/overlay.rs`: `overlay::show`
  with the rows and spans as C structures) and reads `larp_rs_status` and
  `larp_rs_dlss_live`; `apps/larp/menu_host.cpp` is the adapter. Its texts are
  English (`src/hle/settings_texts.inc`, made by `tools/menu-texts.py` from the
  release's `locales/en.json`).
- The timed wrappers `mapping_call` / `mapping_call_of` (diagnostics
  timings around xmem's map calls): the C++ xmem calls the host directly.

Add each when the C++ hook that needs it is written: a `#[repr(C)]` mirror
in the crate, the declaration in `gpu_rust.h`.

Added since for apps/larp hooks.cpp, pieces.cpp and copyback.cpp (declared in
`include/larp/ffi/gpu_rust_hooks.h`): `pager::install`, `streamed::*`, `wcheap`'s
`Resource` and `Lock` functions, `texevents::video_*`,
`dlssfg::set_camera_source`, `copyback::buffers::*`. Still open from the list
above: `wcheap::watch_rings` / `watched_ring_locked` and `copyback::check::*`
(diagnostics), `cardzones::title_records` (profiler builds).

