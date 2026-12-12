// Pipeline states (port of larp-gpu pipeline.rs and its submodules; the
// parts under pipeline/ are gpu/pipeline_parts.h and gpu/pipeline_state.h).
// Both descriptions start as on PC: the root signature, then the shader
// stages (five for graphics, one for compute); streams carry the rest of the
// graphics state as subobjects of the standard types.
//
// Every pipeline the title creates is queued for the workers that make host
// pipelines (pipeline_parts.h, `make`); shader containers are shared by
// content hash and translated once, on first use.
//
// shortcut: only vertex or mesh plus pixel pipelines from streams and compute
// pipelines get host pipelines; tessellation and geometry stages, and the
// plain graphics description, keep their containers only. The 32-byte packet
// after the header stays zero: titles only copy it inline, which our null
// command-list limits keep from running.
//
// What a pipeline asks of parts not ported yet goes through PipelineHooks
// (the host device, shader_replace, halves, rt, indirect, pix, overlay,
// stall, descriptor) and, for the translator, shader_cache::TranslatorHooks
// (gpu/shader_cache.h): with none set no shader translates and no host
// pipeline is made, and the title's pipelines keep their containers.
//
// Not ported: what the Rust builds only with its `diagnostics` feature (the
// drops by reason, the dropped-while-made notes, the live-quad, lane-read
// and LDS-meeting counts, the blobs' report line), and `stacks_at_stall`,
// which only hands a function to `stall`.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/platform.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"

struct ID3D12Device;
struct ID3D12PipelineState;
struct ID3D12RootSignature;

namespace larp::gpu::pipeline {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kPipelineIids = {
    object::guid(0x765a30f3, 0xf624, 0x4c6f, {0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

struct Bytecode {
  const u8* code;
  usize size;
};
struct GraphicsHead {
  This root;
  // Vertex, pixel, domain, hull, geometry.
  std::array<Bytecode, 5> stages;
};
struct ComputeHead {
  This root;
  Bytecode stage;
};
// A pipeline described as a stream: its size and the subobjects, each a type
// then its data, padded to 8 bytes before the next subobject.
struct StreamDesc {
  usize size;
  const u8* stream;
};
static_assert(sizeof(GraphicsHead) == 88 && sizeof(ComputeHead) == 24 && sizeof(StreamDesc) == 16);

namespace detail {
// A value set once (Rust's OnceLock): `get` without waiting, `get_or_init`
// running `init` on one thread while the others wait for it.
template <class T>
class OnceCell {
 public:
  [[nodiscard]] const T* get() const noexcept { return set_.load(std::memory_order_acquire) ? &value_ : nullptr; }
  template <class F>
  const T& get_or_init(F&& init) {
    std::call_once(flag_, [&] {
      value_ = init();
      set_.store(true, std::memory_order_release);
    });
    return value_;
  }
  // False (and `value` dropped) if it was set already.
  bool set(T value) {
    bool did = false;
    std::call_once(flag_, [&] {
      value_ = std::move(value);
      set_.store(true, std::memory_order_release);
      did = true;
    });
    return did;
  }

 private:
  std::once_flag flag_;
  std::atomic<bool> set_{false};
  T value_{};
};
}  // namespace detail

// A translated shader and the console resources its code reads.
struct Translated {
  HostShader host;
  std::vector<shader::UsedResource> used;
  // Whether the shader's code can store to buffer memory, through raw
  // addresses, and to textures through unordered access; each true when its
  // code is not known.
  bool stores = false;
  bool stores_by_address = false;
  bool stores_images = false;
  // A compute program's thread-group size on the console (`numthreads`).
  std::optional<std::array<u32, 3>> threads;
  // Its code is a replacement's (shader_replace), not the translation's.
  bool replaced = false;
};

// A shader container a title passed, shared by every pipeline with the same
// bytes.
class Shader {
 public:
  // `stage`: one of the stage names (a string that lives for the run).
  Shader(std::string_view stage, std::string hash, std::vector<u8> container)
      : stage(stage), hash(std::move(hash)), container_(std::move(container)) {}

  const std::string_view stage;
  // The first 8 bytes of its BLAKE3, as logged.
  const std::string hash;
  [[nodiscard]] std::span<const u8> container() const noexcept { return container_; }
  // "<stage> <hash>", as the Rust's Debug.
  [[nodiscard]] std::string text() const;

  // The translation, made on first use; a shader that does not translate is
  // logged once. Null: it does not translate.
  [[nodiscard]] const Translated* translated() const;
  // A pixel program's quad mask variant, made on first use: its translation
  // that begins by killing the pixels the draw's quad sample mask leaves out
  // and is depth-tested after it runs. Null for other stages, for a program
  // that does not translate, and for one whose code is a replacement's: its
  // draws with a quad sample mask are drawn whole. Each is said once.
  [[nodiscard]] const Translated* quad_translated() const;
  // Whether a translation was tried and failed (the makers' reports).
  [[nodiscard]] bool translation_failed() const noexcept {
    const auto* t = translated_.get();
    return t != nullptr && !t->has_value();
  }

  // quad_mask_stage's: a stage that is its translation already.
  void set_translated(Translated t) const { (void)translated_.set(std::optional<Translated>(std::move(t))); }

 private:
  std::vector<u8> container_;
  mutable detail::OnceCell<std::optional<Translated>> translated_;
  mutable detail::OnceCell<std::optional<Translated>> quad_;
};

using Shaders = std::vector<std::shared_ptr<Shader>>;
// "[vertex 0123456789abcdef, pixel ...]": the Rust's `{shaders:?}`.
[[nodiscard]] std::string named(std::span<const std::shared_ptr<Shader>> shaders);

// The shared container for `bytes` (every container seen, by full content hash).
[[nodiscard]] std::shared_ptr<Shader> shader(std::string_view stage, std::span<const u8> bytes);

// What the shader table keeps in memory: containers and their bytes,
// translations and the bytes of their host code. None is ever let go.
[[nodiscard]] std::array<u64, 4> kept() noexcept;

// The time taken to have a shader's translation (or its quad mask variant's),
// in ns since the start: by the thread that made it, and by threads that
// waited for another's to be made.
[[nodiscard]] std::array<u64, 2> translation_ns() noexcept;

// The pixel stage of the quad mask variant of a pipeline that has none, for
// its first stage `first`: it reads nothing of the title's and stores nothing.
[[nodiscard]] std::shared_ptr<Shader> quad_mask_stage(const Shader& first);

// One input element: vertex buffer slot, byte offset, format.
struct Input {
  u32 slot = 0;
  u32 offset = 0;
  u32 format = 0;
  bool per_instance = false;
  friend constexpr bool operator==(const Input&, const Input&) = default;
};

// One table of a Plan.
struct TablePlan {
  u8 slot = 0;
  // Its used-resource entries.
  std::vector<shader::UsedResource> used;
  // The kind the stage names entry k as (its first used-resource entry
  // there), for k up to the highest entry it names.
  std::vector<std::optional<shader::ResourceType>> named;
  // The entries it names, a bit each (entry k: bit k % 64 of word k / 64).
  std::vector<u64> named_bits;
  // The views it picks by a root constant.
  std::vector<shader::resource::RootIndexedView> indexed;
  // The entries the shader moves halves through, in order, each once; and
  // their dwords as the shader gives them.
  std::vector<u32> halves;
  std::vector<u32> half_dwords;
  // The entries whose dword the shader takes as a view's slot alone, as
  // bits; `every_slot`: every entry of the table.
  std::vector<u64> slot_bits;
  bool every_slot = false;
};

// What a bind of a stage reads of its program alone, laid out once when the
// host pipeline is made.
struct Plan {
  // It reads its view tables through lists (t<kSlotTables>).
  bool lists = false;
  // It reads title memory by address (t<kSlotMemory>); it traces a host
  // structure (a structure view's root SRV).
  bool memory = false;
  bool structures = false;
  // The root SRV slots whose raw view's early bytes the shader adds
  // (kUserViewBias), one bit per slot.
  std::array<u64, 4> biased{};
  // The user-data entry that holds structure view k's title address: (root
  // parameter, dword).
  std::array<std::optional<std::pair<u8, u32>>, kRtasViews> structure_user{};
  // The used-resource entries read through tables.
  std::vector<shader::UsedResource> table_used;
  // The tables whose user-data dword the stage reads or whose entries it
  // names, by root parameter in order.
  std::vector<TablePlan> tables;

  [[nodiscard]] static Plan of(const Translated& t);
  // Whether the shader adds the early bytes of root SRV `slot`'s raw view.
  [[nodiscard]] bool is_biased(u8 slot) const noexcept { return (biased[slot / 64] >> (slot % 64) & 1) != 0; }
};

// The cost of the exact root parameters emitted for one stage.
[[nodiscard]] usize root_dwords(const HostShader& t, bool (*positions)(u8));

// One stage of a host pipeline and where its bindings go.
struct Stage {
  std::shared_ptr<Shader> shader;
  // The root parameter of its user data, and its size in dwords.
  std::optional<std::pair<u32, u32>> user_data;
  // Root parameters of its root views: (title root parameter, ours).
  std::vector<std::pair<u8, u32>> root_cbvs;
  std::vector<std::pair<u8, u32>> root_srvs;
  // Root parameter of each space-3 table CBV and, when necessary, the
  // smaller translation chosen for this pipeline's combined root budget.
  std::vector<u32> table_cbvs;
  std::shared_ptr<const Translated> limited;
  // Root UAVs: one-view tables.
  std::vector<std::pair<u8, u32>> root_uavs;
  // The program walks structures by the sites table and binds no host
  // structure view.
  bool walks_listed = false;
  // Its replacement picks structures from the view heap.
  bool heap_structures = false;
  // The stage runs its program's quad mask variant.
  bool quad = false;
  Plan plan;

  // Host pipelines are made from translated shaders.
  [[nodiscard]] const Translated& translated() const;
};

struct GraphicsState;  // gpu/pipeline_state.h

struct HostPipeline {
  // A compute pipeline (else graphics).
  bool compute = false;
  // A mesh pipeline (graphics without vertex input).
  bool mesh = false;
  // References of the pipeline's.
  ID3D12PipelineState* pso = nullptr;
  ID3D12RootSignature* root = nullptr;
  // Vertex, then pixel stage, or the compute stage.
  std::vector<Stage> stages;
  // The vertex buffer slots it reads (bit per slot).
  u32 slots = 0;
  std::vector<Input> inputs;
  // Has the geometry stage that completes the console's rectangles: its
  // rectangle draws go out as the title gives them, three vertices each.
  bool rects = false;
  // Its shaders, for reports of slow submissions.
  std::string name;
  // Its depth, stencil, cull and blend state in short, for the frame listing
  // (empty for compute).
  std::string state;
  // The title's sample count and sample mask for it (1 and all enabled for
  // compute): what the quad sample mask is compared with.
  u32 samples = 1;
  u32 sample_mask = ~u32{0};
  // A quad mask variant of a title pipeline with no pixel stage, which it was given.
  bool quad_stage = false;
  // What the card's time spent in it goes under (cardzones): set at its
  // first mark and kept for the run.
  mutable std::atomic<const char*> card_name{nullptr};

  HostPipeline() = default;
  HostPipeline(const HostPipeline&) = delete;
  HostPipeline& operator=(const HostPipeline&) = delete;
  ~HostPipeline();

  // A host pipeline for vertex or mesh and pixel shaders with the graphics
  // state `g`, or for one compute shader. With `quad`, the quad mask variant
  // of the graphics one. Null: one of its shaders does not translate, or the
  // host refuses it (or has passed it over, blobs::passed_over).
  [[nodiscard]] static std::unique_ptr<HostPipeline> make(std::span<const std::shared_ptr<Shader>> shaders,
                                                         const GraphicsState* g, bool quad);
};

// The progress shown across the top of the picture while pipelines are being
// made (make.rs's progress_panel: the count, and a bar under it). The title is
// the text of `title_key` (larp_core::i18n; here the English one), and the
// overlay widens the panel for a longer one (overlay::Panel::fit).
struct ProgressPanel {
  u16 columns = 40;
  // "overlay.compiling_pipelines", or "overlay.loading_pipelines" while most
  // of the batch is created from its blobs.
  std::string_view title_key = "overlay.compiling_pipelines";
  std::string_view title = "Compiling pipelines";  // at column 0
  std::string count;                               // "<made> / <of>", ending at the last column
  u16 count_column = 0;
  // The bar: how much of it is filled (of 65535), its colour and thickness.
  u16 filled = 0;
  std::array<u8, 3> colour{120, 170, 255};
  u32 thick = 4;
  friend bool operator==(const ProgressPanel&, const ProgressPanel&) = default;
};

// stall.rs's Doing, the two a pipeline notes.
enum class Doing : u8 { PipelineWait, PipelineMake };

// Each is named for the Rust function it stands for; null: the part is not
// there.
struct PipelineHooks {
  // --- host.rs ---
  ID3D12Device* (*host_device)() = nullptr;  // host::host()'s device (null: no host)
  bool (*host_mesh_shaders)() = nullptr;     // Host::mesh_shaders
  bool (*host_depth_bounds)() = nullptr;     // Host::depth_bounds
  void (*host_log_messages)() = nullptr;     // Host::log_messages
  // host::name's SetName, asked only when names are on (ObjectHooks::names_on).
  void (*host_name)(ID3D12PipelineState* pso, std::string_view name) = nullptr;
  void (*host_trail)(std::string what) = nullptr;  // host::trail
  u64 (*host_private_resident)() = nullptr;        // host::private_resident
  bool (*host_is_amd)() = nullptr;                 // Host::is_amd
  // Host::nvidia_driver_version, Host::is_nvidia_blackwell (the warm manifest's identity).
  std::optional<u32> (*host_nvidia_driver_version)() = nullptr;
  bool (*host_is_nvidia_blackwell)() = nullptr;
  // --- descriptor.rs ---
  void (*descriptor_probe_view_limit)() = nullptr;  // descriptor::host::probe_view_limit
  // --- shader_replace.rs ---
  // Whether to provide the original table interface for a replacement.
  bool (*replace_present)(std::string_view hash, std::string_view stage) = nullptr;
  // apply(hash, stage, &mut host).is_some()
  bool (*replace_apply)(std::string_view hash, std::string_view stage, HostShader* host) = nullptr;
  void (*replace_untranslated)(std::string_view hash, std::string_view stage) = nullptr;
  std::optional<HostShader> (*replace_without_translation)(std::string_view hash, std::string_view stage,
                                                           const shader::NativeProgram& native) = nullptr;
  bool (*replace_heap_structures)(std::string_view hash) = nullptr;
  std::array<u8, 32> (*replace_identity)() = nullptr;  // shader_replace::identity
  // --- the rest ---
  void (*halves_translated)(std::string_view hash, std::string_view stage, const HostShader& host) = nullptr;
  bool (*rt_is_positions_slot)(u8 slot) = nullptr;
  ID3D12PipelineState* (*indirect_own_pipeline)() = nullptr;  // borrowed
  bool (*pix_capturing)() = nullptr;
  void (*overlay_show_at_top)(const ProgressPanel& panel) = nullptr;  // overlay::show_at_top(progress_panel(..))
  void (*overlay_hide_top)() = nullptr;
  // stall::doing(what, frame), from true until the note is dropped (false).
  void (*stall_doing)(Doing what, u64 frame, bool begins) = nullptr;
};
// Set at start-up, before any pipeline is created.
void set_pipeline_hooks(const PipelineHooks& hooks) noexcept;
[[nodiscard]] const PipelineHooks& pipeline_hooks() noexcept;

// Device methods: slot 10 (0x50), 11 (0x58), 62 (0x1f0) and 86 (0x2b0).
Hresult create_graphics(This device, const GraphicsHead* desc, const Iid* iid, This* out);
Hresult create_compute(This device, const ComputeHead* desc, const Iid* iid, This* out);
// The plain compute description plus console extensions.
// shortcut: the extensions (console shader settings) are ignored, as is the
// rest of the description.
Hresult create_compute_x(This device, const ComputeHead* desc, u32 extensions, const u8* extended, const Iid* iid,
                         This* out);
// A pipeline from a stream; the shaders are kept, and the graphics state for
// the host pipeline.
Hresult create_stream(This device, const StreamDesc* desc, const Iid* iid, This* out);

// A subobject type's size (type included), and the stage it is if it is a
// shader. The console numbers amplification and mesh shaders 23 and 24 (PC:
// 24 and 25); its own types from 25 on are not sized yet.
struct Subobject {
  usize size;
  std::string_view stage;  // empty: not a shader
};
[[nodiscard]] std::optional<Subobject> subobject(u32 kind) noexcept;
// Bytes of a subobject the reader uses, excluding its trailing alignment.
// Blend and sample-description subobjects are padded to 8 bytes for the next
// subobject, but the final subobject need not include that padding.
[[nodiscard]] usize subobject_data_size(u32 kind, usize padded_size) noexcept;
// The exclusive end of a subobject. A missing alignment tail is allowed only
// when the subobject's data ends exactly at the end of the stream.
[[nodiscard]] std::optional<usize> subobject_end(usize at, usize padded_size, usize data_size, usize total) noexcept;

// List method: logs each pipeline's shaders the first time a list binds it.
void bound(This pipeline);
// The host pipeline of a title pipeline; null if one of its shaders does not
// translate, the host refuses it, or it is still being made (its first use
// starts that).
[[nodiscard]] const HostPipeline* host_pipeline(This pipeline);
// The quad mask variant of a title pipeline's host pipeline. Queued on first
// use; null while it is being made, or if it cannot be made.
[[nodiscard]] const HostPipeline* quad_pipeline(This pipeline);
// Whether the title's pipeline is one of the ray-tracing structure builder's
// (a compute program with a spilled user-data table): never made nor run.
[[nodiscard]] bool is_builder(This pipeline);
// Whether one of its shaders is named in LARP_SKIP_PIPELINES.
[[nodiscard]] bool is_skipped(This pipeline);
// The shaders of a title pipeline (each used stage's container).
[[nodiscard]] std::span<const std::shared_ptr<Shader>> shaders_of(This pipeline);

// Host pipelines queued and not made yet.
[[nodiscard]] u64 making() noexcept;
// Host pipelines, for the performance panel: made (compiled by the driver)
// and loaded from their blobs since the start; being made now, and queued
// and not made yet.
[[nodiscard]] std::array<u64, 4> host_counts() noexcept;

// Has the blobs' writer append to the lists of the title's creations; called
// by the host's sweep.
void save_lists_soon();
// The pipelines' part of the report when the host device is removed.
[[nodiscard]] std::string removal_note();
// Keeps compiled host pipelines, and the list of the pipelines the title
// creates, in `dir` (a folder of the cache) across runs.
void use_pipeline_cache(Path dir);
// The title's watchdog heartbeat is at `at`: while the title's threads wait
// for pipelines it is fed.
void feed_watchdog_at(usize at);
// Whether the title is kept at its menu while its pipelines are made.
[[nodiscard]] bool holding_input() noexcept;
// Holds the calling title thread until every queued pipeline is made.
void wait_until_all_made();
// The detour that calls `wait_until_all_made` is placed.
void render_phases_hooked();
// Sets the startup policy before any host pipelines are created: whether
// graphics pipelines made with nothing asking for them are kept
// (`keep_graphics_pipelines = on`, LARP_KEEP_GRAPHICS_PIPELINES=1).
void configure_graphics_pipeline_residency(bool keep);
// upstream-open/0208 (pipeline.rs note_gameplay_frames / note_non_gameplay_window): the frame meter's word each
// second, a second of play's frames or a second that was not play (make::note_gameplay_frames). For host-21:
// MeterCalls' side() answers Side::PipelineGameplayFrames and Side::PipelineNonGameplayWindow with these.
void note_gameplay_frames(u64 frames) noexcept;
void note_non_gameplay_window() noexcept;
// Before the host device is made.
void prepare_host();
// At the end of a run: the pipelines' blobs still queued are written, and the
// title's creations the lists on disk lack.
void save_pipeline_cache();

// Installs the pipelines into the lists (ListHooks' pipeline_bound), keeping
// the other hooks.
void install() noexcept;

namespace detail {
// Shader hashes as LARP_SKIP_PIPELINES names them: 16 hex digits each,
// comma-separated, lower-cased; others are said and ignored.
[[nodiscard]] std::vector<std::string> parse_skip_hashes(std::string_view value);
// Tests: the hashes skipped, in place of the environment's (read once).
void set_skip_hashes(std::vector<std::string> hashes);
// Whether a console program can store to buffer memory, through a raw
// address, and to a texture through unordered access (each true for code
// that is not all known).
[[nodiscard]] bool stores(const shader::NativeProgram& program);
[[nodiscard]] bool stores_by_address(const shader::NativeProgram& program);
[[nodiscard]] bool stores_images(const shader::NativeProgram& program);
// Tests: title pipelines alive.
[[nodiscard]] u64 alive() noexcept;
}  // namespace detail

}  // namespace larp::gpu::pipeline
