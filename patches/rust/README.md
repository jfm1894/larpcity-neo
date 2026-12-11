# Neo's patch queue for the Rust GPU layer

LarpCity Neo links the released Rust GPU layer (the `larp` source at a pinned commit) behind its C++
runtime. That source is never edited: not the submodule `third_party/larp`, not a checkout beside the
build. What Neo changes in it is here, as an ordered series of patches. `cmake/RustPatches.cmake` copies
the source into the build folder (`<build root>/ffi-src-release` or `ffi-src-amd`), applies the series
there and builds the layer from the copy. `design/HYBRID.md`, "Neo's changes on top of the released
Rust", lists every patch with its reason and its measurement.

## Layout

| Path | What |
|---|---|
| `series.release` | the patches of the NVIDIA flavor (`-DLARP_RUST_SRC=release`, the default), in order |
| `series.amd` | the patches of the AMD flavor (`-DLARP_RUST_SRC=amd`), in order |
| `series.release-open-extra` | applied after `series.release` only with `-DLARP_NEO_OPEN_EXTRA=ON`: open upstream changes whose code runs on the default path even with their switch off. Never in a release build |
| `common/` | Neo's own patches that apply to both lines |
| `release/`, `amd/` | patches for one line only (`amd/0113`, `amd/0114`, `amd/0116`, `amd/0119`, `amd/0125`, `amd/0127`, `amd/0152`: upstream fixes adapted to the AMD line's source) |
| `upstream/` | fixes merged in upstream `larp` after the pinned commit, each taken whole from its commit |

A series file has one patch path a line, relative to this folder; `#` starts a comment. A flavor with no
series file, or an empty one, is built from the source as released, with no copy.

## What the build does

1. The key of the copy is the source's commit and a hash of the series file and of every patch in it. It
   is kept in `<copy>/.larp-patched`. While it matches, nothing is copied and cargo is not run again.
2. On a change the copy is removed and made again with `git archive HEAD` of the checkout (the committed
   files only; without git, the folder as it is), and every patch is applied in order: `git apply --check`
   first, then `git apply`.
3. A patch that does not apply stops the configure step with git's message. The key is written last, so
   a half-patched copy is never built.
4. `-DLARP_RUST_PATCHES=OFF` builds the released source as it is.

By hand, to try a series on a clean copy:

    git -C third_party/larp archive --format=tar -o ../copy.tar HEAD   # or your checkout of the source
    mkdir copy && tar -xf copy.tar -C copy && cd copy
    git apply --check ../patches/rust/common/0001-pipelines-ahead.patch

The layer's own unit tests run in the copy, the patches' tests among them:

    RUSTUP_TOOLCHAIN=1.98.1 cargo test --offline -j 4 --manifest-path <build root>/ffi-src-release/Cargo.toml -p larp-gpu --lib neo
    ... -p larp-gpu --lib pipeline::make::ahead

## The header every patch has

Text before the first `diff --git` line. The build refuses a patch without these lines:

    Purpose:   what it changes and why
    Roadmap:   the item of design/PERF-ROADMAP.md, or `none` with where it comes from
    Switch:    the LARP_* variable that turns it on or off and its default, or `none`
    Quality:   what it changes of the picture or the sound; `none` only if nothing
    Cache:     `none`, or what is made again; `FULL` if every shader is translated again
    Measured:  the numbers, how they were taken, and what is still pending

and, by convention, `Applies-to:` (the commits it was made on), `Upstream:` (for a carried fix) and
`Moves-to-C++:` (the port that replaces it).

## Rules

- **A switch for everything that is Neo's own.** A patch that changes what the layer does reads a
  `LARP_NEO_*` variable (`crates/larp-gpu/src/neo.rs`, added by `common/0001`), said once in the log as
  the layer's own `LARP_OPT_*` switches are, and is OFF until its in-game gate has measured it. A fix
  carried from upstream has the switch upstream gave it, usually none.
- **The shader cache.** The cache key hashes `crates/larp-shader/src/**` and
  `crates/larp-gpu/src/shader_cache.rs`. A patch that touches either makes every user's shaders compile
  again, and the released build's cache is no longer shared. The build refuses such a patch unless its
  header says `Cache: FULL`. Batch FULL patches into one release and say so in its notes.
- **One patch, one reason.** Small hunks in the released files, new code in new files (`neo.rs`,
  `neo/*.rs`, `pipeline/make/ahead.rs`): the AMD line's files differ from the release's, and a small hunk
  applies to both. Patches are made with one line of context (`git diff -U1`) for the same reason.
  With so little context a hunk must sit beside a line that occurs once in the file: put a hook directly
  after (or change) a distinctive line, never between two closing braces. One hunk of 0001 once applied to
  the AMD line in another function for that reason: after making a patch, look where each hunk landed in
  both sources (`grep -n` for the added line), not only that it applied.
- **A patch ends when its module is ported.** When the C++ port takes over a module (its slots are
  flipped, design/HYBRID.md "Moving a module from Rust to C++"), the change moves into the C++ module and
  the patch is deleted from the series. A carried upstream fix is dropped when the pin moves to a commit
  that has it.
- **Line ends.** `*.patch` is `-text` (`.gitattributes` here): a patch is applied byte for byte.
