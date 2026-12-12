// A DXIL vertex, pixel, compute or mesh shader under construction: the module,
// the `dx.op` declarations it calls, its signatures and bound resources, and
// the metadata and container that wrap it up (SM 6.6, validator 1.6). Port of
// larp-shader emit/shader.rs.
//
// The module's methods have the names bitcode.h gives them: the Rust's
// `m.void()`, `m.int(n)`, `m.float()`, `m.i32(x)`, `m.i8(x)`, `m.bool(x)`,
// `m.f32(bits)` are `void_ty()`, `int_ty(n)`, `float_ty()`, `i32_const(x)`,
// `i8_const(x)`, `bool_const(x)`, `f32_const(bits)` here.
//
// Not ported: the test hooks (`HEAP_HANDLES`, `record`).
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/container.h"

namespace larp::shader::emit::shader {

using bitcode::Attr;
using bitcode::Md;
using bitcode::Module;
using bitcode::Ty;
using bitcode::V;
using container::SigElement;
using emit::Mesh;

// Where the shader reads its user data: `b0` in this space.
inline constexpr u32 kUserDataSpace = 0;
// Where immediate samplers are bound: `s<n>` in this space.
inline constexpr u32 kSamplerSpace = 0;
// Where root CBVs and SRVs are bound: `b<root parameter index>` and
// `t<root parameter index>` in this space.
inline constexpr u32 kRootCbvSpace = 1;

// The root SRV `t<kSlotStrides>` in kRootCbvSpace of a shader that reads
// buffers through descriptors it picks from the view heap at an index it
// computes (SM 6.6 dynamic resources): a raw buffer of kSlotStridesCount
// dwords the host keeps, dword `i` the bytes per element of the buffer view
// at heap slot `i` (0: none or not a buffer). The console's descriptor holds
// that stride and its hardware multiplies the element index by it; the
// program's code does not say it, and the used-resource list only names what
// tables hold. A shader that has this root SRV also tells the host that the
// buffer views of the whole heap must be ready when it runs, not only those
// its tables name. The dword's top bits say more of a typed buffer view
// (kViewInteger, kViewSigned): a reader of the stride takes kViewStrideBits.
inline constexpr u8 kSlotStrides = 255;
// Dwords of the kSlotStrides buffer: heap indices are clamped to it.
inline constexpr u32 kSlotStridesCount = u32{1} << 21;
// The bits of a kSlotStrides dword that hold the stride.
inline constexpr u32 kViewStrideBits = (u32{1} << 30) - 1;
// In a kSlotStrides dword: a typed buffer view of an integer format (`UINT`
// or `SINT`), whose 16-bit typed accesses (`_d16`) move the channels' low 16
// bits, not halves converted to and from floats (the face network keeps its
// tensors in `R16G16B16A16_UINT` and `R16_UINT` views). After VIctory
// 4243a96a (by cool_fox 9a6c829d6).
inline constexpr u32 kViewInteger = u32{1} << 31;
// With kViewInteger: a signed (`SINT`) format.
inline constexpr u32 kViewSigned = u32{1} << 30;

// The root SRV `t<kSlotShifts>` in kRootCbvSpace of a shader that reads a
// buffer through a descriptor from a table or the view heap: a raw buffer of
// kSlotStridesCount dwords the host keeps, dword `i` the bytes (0, 4, 8 or
// 12) by which the raw view at host view heap slot `i` begins before the
// console's view it was made from (0 for any other kind of view). D3D12
// requires a raw view to begin on 16 bytes; the console's untyped views
// (structured and raw) begin on any dword (the instance culling's index
// lists), so the host makes each from the 16 bytes at or below its start.
// The shader adds the dword to every byte offset through such a view, except
// where the sum passes 2^32 (an offset the console finds outside the view
// stays outside it), and takes it from the bytes a size query reports. Root
// views have their own dword for it (kUserViewBias).
//
// A slot that shows a host ray-tracing structure has kShiftStructure there
// instead.
inline constexpr u8 kSlotShifts = 253;

// The kSlotShifts dword of a host view heap slot that shows a host
// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
// replacement that picks a structure from the view heap by a slot it reads
// from memory (a light record's) traces only a slot with it
// (`shaders/replace/trace_shadow_rays.hlsli` `shows_structure`): any other
// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
// took its bytes as a node address, page-faulted in the descriptor range and
// removed the device, or never ended and hung the GPU, at the world's first
// frames. No raw read goes through such a slot, so no offset takes it.
inline constexpr u32 kShiftStructure = 0x80;

// `t<kSlotTables>` in kRootCbvSpace is a raw buffer of host view slots the
// host binds for the stage: a view table's user-data dword is the byte offset
// of the table's list there times 8, and the descriptor at byte `b` of the
// table (its address as the console code computes it) is the view at the heap
// slot in dword `b / 32` of the list. A stage that reads a view table's
// descriptor lists the slot in HostShader::root_srvs. Sampler tables are not
// read through lists.
//
// The dword of a constant view says where its constants lie, and the shader
// reads them as raw bytes: with kConstantsInHeap set, at the offset in its
// low 28 bits, in units of 16 bytes, of the raw view at heap slot
// heap_view_slot(); otherwise at byte 0 of the raw view at the heap slot the
// dword names.
//
// The dword of a buffer view may say the same of the view's bytes
// (kBytesInHeap), except where the shader takes the dword as a slot alone
// (HostShader::slot_views): the host then makes no view of them.
inline constexpr u8 kSlotTables = 252;

// The bit of a constant view's dword in a table's list (kSlotTables) that
// says its constants lie in title memory the card reads in place.
inline constexpr u32 kConstantsInHeap = u32{1} << 31;

// The bit of a buffer view's dword in a table's list (kSlotTables) that says
// its bytes lie in title memory the card reads in place, in the form of
// kConstantsInHeap: the view's first byte is at the offset in the dword's low
// 28 bits, in units of 16 bytes, of the raw view at heap slot
// heap_view_slot(). The view has no end there: a read past its bytes reads
// what lies after them in the title's memory. At no entry of
// HostShader::slot_views.
inline constexpr u32 kBytesInHeap = kConstantsInHeap;

// The most bytes the view at heap_view_slot() may show: a list's dword names
// an offset in 28 bits of 16 bytes (kConstantsInHeap), and the translation
// keeps the byte offset of every raw load below 2^31 - 64.
inline constexpr u64 kConstantsReach = 0x7fff'0000;

// The view-heap slot of the raw view of the title memory the card reads in
// place (the title's graphics heap), which a table's constants are read
// through by offset (kConstantsInHeap): the first slot past the null slot
// that ends the title's slots (view_title_limit), the same in every shader
// translated under one limit. The host makes the view there once and never
// again.
[[nodiscard]] u32 heap_view_slot() noexcept;

// Entries of the loop report's buffer (loop_report_slot), a power of two; an
// entry is four dwords.
inline constexpr u32 kLoopReportEntries = u32{1} << 16;

// The view-heap slot of the loop report's buffer (emit::loop_report): the
// slot after heap_view_slot(), the same in every shader translated under one
// limit. The host shows the buffer there, writable; where it does not, the
// slot is null and the stores do nothing.
[[nodiscard]] u32 loop_report_slot() noexcept;

// What the loop at console offset `offset` of program `hash` stores when a
// lane of it is stopped by the iteration limit: the entry it stores to, and
// the entry's dwords (the hash's halves, the offset, and the three
// exclusive-ored with a mark, by which loop_report_read tells an entry two
// programs wrote at once from a whole one).
[[nodiscard]] std::pair<u32, std::array<u32, 4>> loop_report_entry(u64 hash, u32 offset) noexcept;

// The program and loop offset of a loop report entry, if it is whole
// (loop_report_entry).
[[nodiscard]] std::optional<std::pair<u64, u32>> loop_report_read(std::array<u32, 4> d) noexcept;

// Title memory by address (`resource::kMemory`): console code reads and
// writes through raw 40-bit addresses it takes from root constants,
// descriptors and other memory (the ray-tracing structure builder and the
// programs that walk its structures). The host keeps copies of the title
// memory shaders use; a shader with such an access finds the copy by the
// address:
//
// - the root SRV `t<kSlotMemory>` in kRootCbvSpace is a directory of
//   kMemoryPages entries of two dwords, one per 64 KiB of title address
//   space: the number of the host copy holding that page (0: none yet) and
//   the page's byte offset in that copy;
// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base` the
//   user-data dword of kind kUserMemoryBase; slot `base` itself reads zeros
//   and drops writes;
// - the root UAV `u<kSlotFaults>` takes the page numbers of accesses that
//   found no copy (kMemoryFaults dwords, dword 0 a sink), which the host
//   reads afterwards to make those copies for the frames to come.
inline constexpr u8 kSlotMemory = 254;
// See kSlotMemory.
inline constexpr u8 kSlotFaults = 253;
// Entries of the kSlotMemory directory: title addresses below 128 GiB.
inline constexpr u32 kMemoryPages = u32{1} << 21;
// Dwords of the kSlotFaults buffer.
inline constexpr u32 kMemoryFaults = 4096;
// `RootType::Other` code of a user-data dword the host computes: the view
// heap slot of the memory copies' views (kSlotMemory).
inline constexpr u32 kUserMemoryBase = 0x100;
// `RootType::Other` code of a user-data dword the host computes: the low 32
// bits of the title address of the buffer view at dword `dword` of the
// descriptor table of root parameter `slot`; kUserViewAddress + 1: its bits
// from 32 up. (Console code reads the address out of a buffer descriptor and
// uses it as a pointer.)
inline constexpr u32 kUserViewAddress = 0x101;
// `RootType::Other` code of a user-data dword the host computes: the bytes (0
// to 15) by which the raw view the host binds for the root view of root
// parameter `slot` begins before the title's address. A raw view begins on 16
// bytes of its host buffer; the console's root views begin anywhere (the
// structure builder's counters sit at addresses ending in 4 and c). The
// shader adds the dword to every byte offset through that view. Asked for
// every root UAV, and for the root SRVs of programs with a spilled user-data
// table.
inline constexpr u32 kUserViewBias = 0x103;
// `RootType::Other` code of a user-data dword the host sets: the number of
// the first thread group in x. The console dispatches any number of groups in
// one dimension; the host at most 65,535, so a larger dispatch runs in parts,
// each with the groups before it here. Asked for by compute programs that are
// told the x number alone (the one-dimensional ones).
inline constexpr u32 kUserGroupBase = 0x104;
// `RootType::Other` code of a user-data dword the host sets: the pixels of a
// 2 x 2 quad the draw enables (the title's quad sample mask), bit
// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked for
// by the quad mask variant of a pixel program (`translate_quad_masked`) and
// by the pixel stage a pipeline without one gets in its variant
// (`quad_mask_ps`). (`sites::kUserRtas` takes 0x105 to 0x108.)
inline constexpr u32 kUserQuadMask = 0x109;
// `RootType::Other` code of a user-data dword the host sets to 0. On NVIDIA,
// every other user-data read of a graphics stage adds it to its row
// (lower.rs `user_at`, `user_zero_wanted`), so the row is one the driver
// cannot know when it compiles the program: NVIDIA drivers (seen on
// generations 20 to 50, drivers 566 to 621) return stale values for some reads
// of root constants at a row the code names, in pixel programs of
// mesh-shader pipelines (objects drawn black or flashing). The same rows read
// at an unknown row are always right. (Neo patch upstream/0105.)
inline constexpr u32 kUserZero = 0x10a;

// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
namespace flags {
inline constexpr u64 kRawBuffers = u64{1} << 4;
inline constexpr u64 kDoubles = u64{1} << 2;
// ForceEarlyDepthStencil (no `SFI0` bit).
inline constexpr u64 kEarlyDepth = u64{1} << 3;
inline constexpr u64 kStencilRef = u64{1} << 11;
inline constexpr u64 kTypedUavLoads = u64{1} << 13;
// LowPrecisionPresent and UseNativeLowPrecision (SM 6.2).
inline constexpr u64 kNative16 = (u64{1} << 5) | (u64{1} << 23);
inline constexpr u64 kWaveOps = u64{1} << 19;
inline constexpr u64 kBarycentrics = u64{1} << 22;
inline constexpr u64 kInt64 = u64{1} << 20;
inline constexpr u64 kAtomicTyped64 = u64{1} << 27;
inline constexpr u64 kAtomicHeap64 = u64{1} << 32;
// Inline ray queries (emit/sites).
inline constexpr u64 kRaytracingTier11 = u64{1} << 25;
// Rasterizer-ordered views (`Shader::ordered_views`).
inline constexpr u64 kRovs = u64{1} << 18;
inline constexpr u64 kResourceHeap = u64{1} << 30;
inline constexpr u64 kSamplerHeap = u64{1} << 31;
}  // namespace flags

// The types every shader uses. `void_` is the Rust's `void`.
struct Types {
  Ty void_{};
  Ty i1{};
  Ty i32{};
  Ty f32{};
  Ty handle{};
  Ty props{};
  Ty bind{};
  Ty cbuf_ret{};
  Ty res_ret{};
};

// What a geometry shader declares: triangles in, triangle strips out on
// stream 0, one instance.
struct Geometry {
  u32 max_vertices = 0;
};

// The null slot every host view heap keeps at its end (0: no limit). Shaders
// translated while it is set read that slot for any view index at or past it.
// A read past a heap's end is undefined: a host that caps its heap (NVIDIA at
// 1 000 000 views; a retail game's heap is larger) hung its GPU (GPU-based
// validation: "descriptor heap index out of bounds"), and AMD RDNA3 took a
// page fault and removed the device.
// `null_slot` is the last slot of the host's view heap, kept null.
void set_view_heap_limit(u32 null_slot) noexcept;
// The null slot shaders translated now clamp view indices to (0: none).
[[nodiscard]] u32 view_heap_limit() noexcept;

// The end of the title's slots in the host's view heap, itself a null slot
// (0: none). The host's own regions lie past it, so an index a program
// computes into the heap (root type `ResourceHeap`) is clamped to it; indices
// read from a table's list are not.
void set_view_title_limit(u32 null_slot) noexcept;
[[nodiscard]] u32 view_title_limit() noexcept;

class Shader {
 public:
  Module m;
  Types t;
  bool pixel = false;
  std::vector<SigElement> inputs;
  std::vector<SigElement> outputs;
  // A mesh shader's per-primitive outputs.
  std::vector<SigElement> prims;
  // A mesh shader (`threads` is its thread-group size).
  std::optional<Mesh> mesh;
  // A geometry shader (the rectangle stage, rect.cpp); `pixel` is false.
  std::optional<Geometry> geometry;
  // Dwords of user data the shader reads (0: no user-data buffer).
  u32 user_data = 0;
  // Immediate samplers, bound as `s0..` in kSamplerSpace.
  u32 samplers = 0;
  // Bit n: immediate sampler n is a comparison sampler.
  u64 cmp_samplers = 0;
  // Root CBVs read, by root parameter index, with their handles.
  std::vector<std::pair<u8, V>> root_cbvs, table_cbvs;
  // Root SRVs (raw buffers) read, likewise.
  std::vector<std::pair<u8, V>> root_srvs;
  // Root UAVs (raw buffers) read or written, likewise.
  std::vector<std::pair<u8, V>> root_uavs;
  u64 flags = 0;
  // Every UAV heap handle is rasterizer ordered (`by_hash` ordered views).
  bool ordered_views = false;
  // A compute shader with this thread-group size.
  std::optional<std::array<u32, 3>> threads;
  // The wave size a compute shader requires (`WaveSize`).
  std::optional<u32> wave_size;
  // Thread-group shared memory, in dwords.
  u32 lds_dwords = 0;
  usize entry = 0;

  // The Rust's `Shader::new`.
  explicit Shader(bool pixel);

  // Whether a compute shader's thread group is declared as one row (see
  // host_threads).
  [[nodiscard]] bool flat_group() const noexcept;

  // The thread group the DXIL declares: the console's, except that a compute
  // shader requiring a wave size its group's width is not a multiple of (8x4
  // threads in waves of 32) declares the same threads in one row, and takes
  // each thread's place in the console's group from its flat index.
  //
  // Such a shader takes a host wave to hold a wave-aligned run of the group's
  // flat thread indices (`Lower::thread_id`). D3D12 drivers form waves that
  // way. Vulkan promises full subgroups only to a compute shader whose group
  // width is a multiple of the subgroup size, and vkd3d-proton asks for them
  // only then (`state.c`: `cs_workgroup_size[0] % subgroup_size_alignment`);
  // otherwise the lanes of a wave are the driver's choice, two threads can
  // take the same place in the group, and the title's ray-tracing programs,
  // which keep a stack per thread in shared memory, never finish (seen under
  // Proton on an NVIDIA GPU: the submission stood on the card until the
  // title's watchdog ended the run).
  [[nodiscard]] std::optional<std::array<u32, 3>> host_threads() const noexcept;

  // A compute shader written for waves of 64 lanes, rewritten for host waves
  // of 32 whose threads each carry console lanes `n` and `n + 32` (bitcode's
  // lane pairs): it then requires waves of 32 and declares half the console's
  // threads, in one row (a width that is a multiple of the wave size, so the
  // host fills its waves). A group of several console waves gets one dword of
  // group memory, from which its host waves take their console wave's number
  // behind a group barrier of `mode` in the entry block.
  // Null when done, else the reason (as Module::pair_lanes).
  [[nodiscard]] const char* pair_lanes(u32 mode);

  // The thread-group shared memory: `[lds_dwords x i32]` in address space 3.
  V lds();

  // One base clamp shared by fixed rows of a table constant view.
  static constexpr bool shared_row_bound(u32 row) {
    return row <= (0x7fff'ffc0u - kConstantsReach) / 16;
  }
  V table_row(usize block, V handle, V base, u32 row);
  V table_slot(usize block, V address);

  // Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
  V op(usize block, std::string_view name, Attr attr, Ty ret, u32 opcode, std::span<const V> args);
  V op(usize block, std::string_view name, Attr attr, Ty ret, u32 opcode, std::initializer_list<V> args) {
    return op(block, name, attr, ret, opcode, std::span<const V>(args.begin(), args.size()));
  }

  // The handle of the user-data constant buffer, made in the entry block.
  V user_data_handle();
  // The handle of the root CBV of root parameter `slot`, made in the entry
  // block.
  V root_cbv_handle(u8 slot, bool table = false);
  // The handle of the root SRV (a raw buffer) of root parameter `slot`.
  V root_srv_handle(u8 slot);
  // The handle of the host ray-tracing structure `t<slot>` in kRootCbvSpace
  // (`sites::kSlotRtas`), made in the entry block.
  V rtas_handle(u8 slot);
  // The handle of the root UAV (a raw buffer) of root parameter `slot`:
  // `u<slot>` in kRootCbvSpace.
  V root_uav_handle(u8 slot);
  // The handle of immediate sampler `n` (a comparison sampler when its bit in
  // `cmp_samplers` is set).
  V sampler_handle(usize block, u32 n);
  V annotate(usize block, V h, u32 props0, u32 props1);
  // A descriptor heap handle, annotated with `props`; `nonuniform` when the
  // index may differ between lanes (`NonUniformResourceIndex`).
  V heap_handle(usize block, V index, bool sampler, bool nonuniform, std::pair<u32, u32> props);

  // Stores, in `block`, the loop report's entry of the loop at console offset
  // `offset` of program `hash` (loop_report_entry) through the view at
  // loop_report_slot(). Every lane that gets here stores the same dwords.
  void report_loop(usize block, u64 hash, u32 offset);

  // Kills the pixel in `block` when its bit of `mask` (a kUserQuadMask dword)
  // is clear: bit `(x & 1) | (y & 1) << 1` of its window position, read from
  // input element `position` (`SV_Position`, the pixel's centre). A killed
  // pixel goes on as a helper of its quad: it writes no target, no depth or
  // stencil and stores nothing.
  void kill_by_quad_mask(usize block, usize position, V mask);

  // The finished container. The shader is used up: call nothing after it.
  // Empty where the Rust panics (a module that failed or cannot be written).
  [[nodiscard]] std::vector<u8> finish();

 private:
  V emit_op(usize block, std::string_view name, Attr attr, Ty ret, u32 opcode, std::span<const V> args);
  // The user-data buffer's annotation carries its size, known only now.
  void fix_user_data_size(u32 size);
  std::optional<Md> signature_md(const std::vector<SigElement>& elements);

  // The Rust's private `lds` and `main`.
  std::optional<V> lds_;
  V main_{};
};

}  // namespace larp::shader::emit::shader
