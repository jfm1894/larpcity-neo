#pragma once
// shader_replace.rs (Rust 06c7b857): our own compiled shaders in place of the translator's output, chosen by the
// title program's hash. The folder holds `<hash>.<stage>.dxil` (16 lower-case hex digits; vertex, pixel, compute or
// mesh), beside it `<hash>.<stage>.views` (the structure views a replacement traces with ray queries) and
// `<hash>.<stage>.interface` (the interface of a program that does not translate).
//
// Here (gpu-mods-d-1): the declarations' side, which needs no device and no folder listing: the stages, a
// binding's text, the hash and file name keys, the `.views` and `.interface` files (read through
// `ReplaceCalls::read_text`), the views added to a translation's interface (with_views), what the host declares
// (declared, interface), the log's texts, vkd3d-proton's FNV-1 and the NVIDIA shadow policy. The folder's reading,
// the containers' checks, open/identity and apply come with later steps. report() is diagnostics-only: not ported.
#include <array>
#include <map>
#include <memory>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_shader.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/native.h"

namespace larp::gpu::shader_replace {

// The stages a replacement can be for, as the layer names them (STAGES).
struct Stage {
  std::string_view name;
  shader::ShaderKind kind;
};
inline constexpr std::array<Stage, 4> kStages{{{"vertex", shader::ShaderKind::Vertex},
                                               {"pixel", shader::ShaderKind::Pixel},
                                               {"compute", shader::ShaderKind::Compute},
                                               {"mesh", shader::ShaderKind::Mesh}}};

// The layer's name of a translated program's stage.
[[nodiscard]] std::optional<std::string_view> stage_name(shader::HwStage stage) noexcept;

// A resource bound by register, as `PSV0` lists it. kind: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw, structured), 6 to
// 9 UAV (the same, and structured with a counter); structure: a RaytracingAccelerationStructure (DXIL resource kind
// kKindStructure, a raw SRV by its type).
struct Binding {
  u32 kind = 0;
  u32 space = 0;
  u32 lower = 0;
  u32 upper = 0;
  bool structure = false;
};
inline constexpr u32 kKindStructure = 16;
// Binding's Display: "<what> <class><lower>[..<upper>] space<space>".
[[nodiscard]] std::string binding_text(const Binding& b);

// A structure view a replacement declares: `t<kSlotRtas + k> space1` is the title's view at dword `dword` of the
// table at root parameter `slot`; with `positions` also its instance array, the positions' pool and the counters.
struct View {
  u8 k = 0;
  u8 slot = 0;
  u32 dword = 0;
  bool positions = false;
  friend constexpr bool operator==(const View&, const View&) = default;
};

// rt.rs's slots of a view's instance array and of the positions' pool (draw_bind.h has the same).
inline constexpr u8 kSlotPool = 254;
inline constexpr u8 kSlotInstances = kSlotRtas;

// ReplacementHash::parse: exactly 16 lower-case hex digits, as a u64.
[[nodiscard]] std::optional<u64> parse_hash(std::string_view hash) noexcept;

// key(name, suffix): `<hash>.<stage><suffix>` with a valid hash and stage.
struct Key {
  std::string hash;
  std::string_view stage;  // one of kStages' names
  shader::ShaderKind kind{};
};
[[nodiscard]] std::optional<Key> key(std::string_view name, std::string_view suffix);

// What `<hash>.<stage>.interface` declares: `user <index> group-base`, `strides`, `sampler <n> <four hex words>
// [compare]`.
struct Interface {
  std::optional<u32> group_base;
  bool strides = false;
  std::vector<std::pair<std::array<u32, 4>, bool>> samplers;
};

// What shader_replace asks outside itself.
struct ReplaceCalls {
  // std::fs::read_to_string(path): the text, or the error's Display.
  std::expected<std::string, std::string> (*read_text)(std::string_view path) = nullptr;
  // std::fs::read_dir(dir): its entries' names (WTF-8; "." and ".." and entries that fail left out), or the error's
  // Display.
  std::expected<std::vector<std::string>, std::string> (*read_dir)(std::string_view dir) = nullptr;
  // Path::is_dir / is_file (the target of a link).
  bool (*is_dir)(std::string_view path) = nullptr;
  bool (*is_file)(std::string_view path) = nullptr;
  // std::fs::read(path): the bytes, or the error's kind (ErrorKind's Debug) and Display.
  struct ReadError {
    std::string kind;
    std::string text;
  };
  std::expected<std::vector<u8>, ReadError> (*read)(std::string_view path) = nullptr;
  // std::env::current_exe (or the error's Display), current_dir (none on an error), var_os (WTF-8).
  std::expected<std::string, std::string> (*current_exe)() = nullptr;
  std::optional<std::string> (*current_dir)() = nullptr;
  std::optional<std::string> (*env)(std::string_view name) = nullptr;
  // A tracing line of target larp_gpu::shader_replace: the message, then ` field=value` for each field.
  void (*log)(bool warn, std::string_view text) = nullptr;
  // A tracing::debug line (as log's).
  void (*log_debug)(std::string_view text) = nullptr;
  // initialized_nvidia_shadow_info: the host's NVIDIA driver version and whether it is Blackwell, only if the host
  // is made already (an offline translation must not make it): (none, false) when it is not.
  std::pair<std::optional<u32>, bool> (*nvidia_shadow_info)() = nullptr;
};
[[nodiscard]] const ReplaceCalls& replace_calls() noexcept;
// Sets the table; null entries take the real ones.
void set_replace_calls(const ReplaceCalls& calls) noexcept;
[[nodiscard]] ReplaceCalls real_replace_calls() noexcept;

// views(path): the structure views a `.views` file declares and whether it has a `heap` line, or why not.
struct Views {
  std::vector<View> views;
  bool heap = false;
};
[[nodiscard]] std::expected<Views, std::string> views(std::string_view path);
// read_interface(path).
[[nodiscard]] std::expected<Interface, std::string> read_interface(std::string_view path);

// Whether the host declares binding `b` at `register` for a stage translated as `host`.
[[nodiscard]] bool declared(const HostShader& host, const Binding& b, u32 register_) noexcept;
// What the host declares for a stage translated as `host`, for the log.
[[nodiscard]] std::string interface(const HostShader& host);
// The declared structure views, for the log.
[[nodiscard]] std::string views_text(std::span<const View> views);
// vkd3d-proton's hash of a shader (FNV-1 over the bytes).
[[nodiscard]] u64 fnv1(std::span<const u8> bytes) noexcept;
// `host` with the structure views declared as the translation of a substituted walk declares them, or why not.
[[nodiscard]] std::expected<HostShader, std::string> with_views(const HostShader& host, std::span<const View> views);

enum class NvidiaShadowPolicy : u8 { UseO3, UseOd, SkipByOverride, SkipMissingOd };
// How the tiled cascades' shadow compute program is loaded on NVIDIA (the -Od sidecar on Blackwell 616.00..621.00,
// LARP_NVIDIA_SHADOW_REPLACE overriding).
[[nodiscard]] NvidiaShadowPolicy nvidia_shadow_policy(std::string_view hash, std::string_view stage,
                                                      std::optional<std::string_view> env_override,
                                                      std::optional<u32> driver_version, bool is_blackwell,
                                                      bool has_od);

// Whether a LARP_SHADER_REPLACE value is an off value: 0, off or none, any case, spaces around it left out.
[[nodiscard]] bool off_value(std::string_view value) noexcept;
// Whether `name` is an HLSL source, by its extension in any case.
[[nodiscard]] bool is_hlsl(std::string_view name) noexcept;
// Why a folder that gave no usable replacement deserves a warning (none when something is usable).
[[nodiscard]] std::optional<std::string> nothing_usable(usize usable, std::span<const std::string> names);

// Rust's Debug of a RootType: Constants .. SamplerHeap, else Other(n).
[[nodiscard]] std::string root_debug(shader::RootType root);

// ---- The folder (gpu-mods-d-2).

// Rust's std::path::Path on Windows over WTF-8 text, as far as the folder's paths use it: the prefixes (`C:`,
// `\\server\share`, `\\?\`, `\\?\UNC\`, `\\?\C:`, `\\.\`), components, parent, file_name, extension,
// push of a relative path (a verbatim path's `.` and `..` resolved), equality by components and display (lossy).
namespace wpath {
[[nodiscard]] std::optional<std::string_view> parent(std::string_view p);
[[nodiscard]] std::optional<std::string_view> file_name(std::string_view p);
[[nodiscard]] std::optional<std::string_view> extension(std::string_view p);
// p.join(rel) for a relative `rel` without prefix or root.
[[nodiscard]] std::string join(std::string_view p, std::string_view rel);
[[nodiscard]] bool same(std::string_view a, std::string_view b);
[[nodiscard]] std::string display(std::string_view p);
// OsStr::to_str: whether the WTF-8 text is UTF-8.
[[nodiscard]] bool is_str(std::string_view p) noexcept;
}  // namespace wpath

// A usable file of the folder.
struct File {
  std::string path;
  // The container, its digest set if the file's did not match.
  std::vector<u8> bytes;
  bool digest_set = false;
  std::vector<Binding> bindings;
  // The structure views its `.views` file declares, and its `heap` line.
  std::vector<View> views;
  bool heap = false;
  // Its `.interface` file, for a program that does not translate.
  std::optional<Interface> interface;
  // The same program for the 2M-slot descriptor heap; the -Od sidecar for drivers whose compiler fails on -O3.
  std::unique_ptr<File> wide;
  std::unique_ptr<File> od;
};
// read()'s files by (hash text, stage) and open()'s by (hash, stage); a stage is one of kStages' names. (The Rust's
// HashMaps: their order is never shown but by the variants' warnings, whose order the Rust leaves unspecified.)
using ReadFiles = std::map<std::pair<std::string, std::string_view>, File>;
using Files = std::map<std::pair<u64, std::string_view>, File>;

// The folders looked for from the executable's folder `at`, in order: `at\shader-replace`,
// `<at's parent>\shader-replace`
// when that parent is `target` (any case), `<at's grandparent>\shader-replace`.
[[nodiscard]] std::vector<std::string> candidates(std::string_view at);
[[nodiscard]] std::optional<std::string> first_folder(std::span<const std::string> looked);
// The sets that exist and are not `taken`: the later candidates, and the checkout's build output under `cwd`.
[[nodiscard]] std::vector<std::string> other_sets(std::string_view taken, std::span<const std::string> looked,
                                                  std::optional<std::string_view> cwd);
[[nodiscard]] std::optional<std::string> checkout_build_output(std::string_view cwd);
// The folder a LARP_SHADER_REPLACE value (WTF-8) names: trimmed when it is text, none when only spaces.
[[nodiscard]] std::optional<std::string> named_folder(std::string_view value);
// LARP_SHADER_REPLACE is an off value.
[[nodiscard]] bool switched_off();
// The replacements' folder: LARP_SHADER_REPLACE's, else the first candidate that exists (logged, with the others).
[[nodiscard]] std::expected<std::string, std::string> folder();
[[nodiscard]] std::vector<std::string> file_names(std::span<const std::string> paths);
// A container's bindings by register (its PSV0 part).
[[nodiscard]] std::expected<std::vector<Binding>, std::string> bindings(const shader::Container& c);
// One `.dxil` file, checked: its key and the file, or why it is refused.
[[nodiscard]] std::expected<std::pair<std::pair<std::string, std::string_view>, File>, std::string> load(
    std::string_view path);
// The folder's usable files, every refusal logged and counted, or why the folder cannot be read.
[[nodiscard]] std::expected<ReadFiles, std::string> read(std::string_view dir);
[[nodiscard]] Files compact(ReadFiles files);
// BLAKE3 of the folder's path and of its files' and its variant folders' names and bytes, sorted.
[[nodiscard]] std::array<u8, 32> folder_identity(std::string_view dir);
// Reads the folder, once; the error names the folders looked for.
[[nodiscard]] std::expected<void, std::string> open();
// What identifies the replacements this run uses (the pipelines' warm manifest).
[[nodiscard]] std::array<u8, 32> identity();
// Active replacements without a wide-heap variant.
[[nodiscard]] usize missing_wide_variants();
// The usable files, read by open() at the start (open() must have succeeded).
[[nodiscard]] const Files& files();
// The file of program `hash` of `stage` (no heap variant picked).
[[nodiscard]] const File* entry(std::string_view hash, std::string_view stage);
// Files refused since the start.
[[nodiscard]] u64 refused_count() noexcept;

// ---- Their use (gpu-mods-d-3).

// Whether a container binds the positions' pool (`u<kSlotPool> space1`).
[[nodiscard]] bool reads_positions(const File& file) noexcept;
// The file for the host's view heap: the wide variant when the heap has 2M slots (none without one).
[[nodiscard]] const File* pick_heap_variant(const File& file) noexcept;
// The usable file for program `hash` of `stage`.
[[nodiscard]] const File* file(std::string_view hash, std::string_view stage);
// Puts the replacement for program `hash` of `stage`, if the folder has a usable one, in place of `host`'s code,
// with the structure views it declares added to the interface: the file's path when it did (null: not).
const std::string* apply(std::string_view hash, std::string_view stage, HostShader& host);
// Program `hash` of `stage` does not translate: said if the folder has a replacement for it, then not used.
void untranslated(std::string_view hash, std::string_view stage);
// For a program that does not translate, the interface its replacement's `.interface` file asks for, made from
// the console layout `native`; none without both, or when refused (a spilled user-data table, a layout
// parameter of another kind, a root descriptor not read as one view kind, a group base on a layout dword).
[[nodiscard]] std::optional<HostShader> without_translation(std::string_view hash, std::string_view stage,
                                                            const shader::NativeProgram& native);
// Whether the replacement in use for program `hash` picks structures from the view heap.
[[nodiscard]] bool heap_structures(std::string_view hash);
// Programs replaced, files refused and files for programs that do not translate, since the start.
[[nodiscard]] std::array<u64, 3> counts() noexcept;
// Programs replaced without a translation, since the start (the Rust's WITHOUT, read by its report).
[[nodiscard]] u64 without_count() noexcept;
// Fills PipelineHooks' replace_* entries and descriptor::host HostHooks::shader_replace_missing_wide_variants.
void install();

namespace detail {
// str::trim (Unicode white space).
[[nodiscard]] std::string_view trim_text(std::string_view s) noexcept;
// Forgets what open() read and the folder's identity, for tests.
void forget_folder_for_tests();
// One more file refused (the folder's counter).
void count_refused() noexcept;
// Takes `files` as what open() read (no identity), for tests.
void set_files_for_tests(Files files);
// Forgets the replacements in use that pick structures from the view heap, for tests.
void forget_heap_for_tests();
}  // namespace detail

}  // namespace larp::gpu::shader_replace
