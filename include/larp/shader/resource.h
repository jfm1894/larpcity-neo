// Resource tracking (port of larp-shader resource.rs, decision 0003): where
// each descriptor a program uses comes from, in terms of the root signature.
//
// Root parameters arrive in user SGPRs (RootParam): a descriptor table as the
// 32-bit heap address of its range (the code sets the high half to 0), a root
// descriptor as a 64-bit buffer address, root constants as themselves. A root
// signature with dynamic resources (SM 6.6) adds the 32-bit base addresses of
// both heaps; a descriptor is then loaded from one of them at an index the
// code computes (from a root constant, say). The code loads table descriptors
// from heap memory with s_load_dword*, and builds a buffer descriptor around
// a root descriptor's address itself. Each descriptor operand and each scalar
// memory address is traced through the SSA values back to those parameters,
// by data flow: copies, phis that agree, and additions.
//
// One deliberate difference from the Rust: a program that reads a value
// nothing defines, or whose phis or per-lane form do not match its blocks
// (never one ir::build made, with the Structured made from it), makes the
// Rust index out of range and panic; here track fails with kMalformedProgram.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/shader/error.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/structure.h"

namespace larp::shader::resource {

// A fixed table descriptor promoted to b<index> in space 3. end is exclusive,
// in bytes. computed counts loads whose offset is only known at run time.
struct TableCbv {
  u8 slot = 0;
  u32 dword = 0;
  u32 end = 0;
  u32 computed = 0;
  friend constexpr bool operator==(const TableCbv&, const TableCbv&) = default;
};
inline constexpr u32 kTableCbvSpace = 3;
inline constexpr u32 kTableCbvLimit = 4;
inline constexpr u32 kTableCbvBytes = 65536;
// Other codes through 0x10a belong to the existing host words.
inline constexpr u32 kUserTableBias = 0x10b;

// An instruction: block and index in ir::Block::insts.
using Site = std::pair<usize, usize>;

// Address::param of the program's own code: a constant table the compiler
// appends after the code and reads through s_getpc_b64; the offset is then
// the byte offset in the code.
inline constexpr usize kCode = ~usize{0};

// Address::param of title memory at an address no root parameter gives: one
// the code computes from root constants, reads out of a descriptor or loads
// from other memory (compute programs only: the ray-tracing structure builder
// and the programs that walk its structures). Offset and computed term are
// not used: lowering takes the 64-bit address from the instruction's operands.
inline constexpr usize kMemory = ~usize{0} - 1;

// A byte address: a root parameter's, plus a constant and at most one value
// the program computes (an index times a stride, say).
struct Address {
  usize param = 0;  // index into the layout, kCode or kMemory
  // Added modulo 2^32 (with carry into the high half of a root descriptor's address).
  u32 offset = 0;
  std::optional<ir::Value> dynamic;
  friend constexpr bool operator==(const Address&, const Address&) = default;
};

struct Source {
  enum Kind : u8 {
    // Dwords `first..` of what the scalar load at `load` reads (see
    // Resources::scalar for its address).
    Loaded,
    // A buffer descriptor built around `address`: `bits` OR-ed into dword 1
    // (stride, swizzle), dwords 2 and 3 as given in `words`.
    Built,
    // Fixed in the code (an immediate sampler, say): `constant`.
    Constant,
    // Chosen by control flow: one source per predecessor of `block`, in
    // ir::Block::preds order.
    Phi,
    // Chosen by SCC (`value`, the value an s_cselect or s_cmov of each dword
    // reads): the source when it is set, then when it is clear.
    Select,
    // Dwords `first..` of what the vector load at `load` (global_load_*)
    // reads, each lane at its own address (see Resources::scalar); the dwords
    // past that load come from loads of the bytes that follow. A descriptor
    // that differs between lanes.
    Fetched,
    // Picked per lane by v_cndmask_b32 reading the lane mask whose low dword
    // is `value`: the source where the lane's bit is set, then where it is clear.
    Lanes,
    // Per-lane dwords chosen by control flow (VGPRs joined where lanes that
    // took different paths meet): one source per predecessor of `block`, in
    // ir::Block::preds order, in `lane_args`; none on an edge no lane that
    // accesses the descriptor takes. A descriptor that differs between lanes.
    LanePhi,
  };
  Kind kind = Constant;
  Site load{};                         // Loaded, Fetched
  u8 first = 0;                        // Loaded, Fetched
  Address address;                     // Built
  u32 bits = 0;                        // Built
  std::array<u32, 2> words{};          // Built
  std::vector<u32> constant;           // Constant
  usize block = 0;                     // Phi, LanePhi
  ir::Value value;                     // Select: the SCC; Lanes: the mask
  std::vector<Source> args;            // Phi, Select, Lanes
  std::vector<std::optional<Source>> lane_args;  // LanePhi

  static Source loaded(Site load, u8 first) {
    Source s;
    s.kind = Loaded, s.load = load, s.first = first;
    return s;
  }
  static Source fetched(Site load, u8 first) {
    Source s;
    s.kind = Fetched, s.load = load, s.first = first;
    return s;
  }
  static Source built(Address address, u32 bits, std::array<u32, 2> words) {
    Source s;
    s.kind = Built, s.address = address, s.bits = bits, s.words = words;
    return s;
  }
  static Source fixed(std::vector<u32> words) {
    Source s;
    s.kind = Constant, s.constant = std::move(words);
    return s;
  }

  // The sources this one picks from (itself unless a phi or a select).
  [[nodiscard]] std::vector<const Source*> leaves() const;
  friend bool operator==(const Source&, const Source&) = default;
};

enum class Role : u8 {
  Resource,  // image, buffer or s_buffer_load resource
  Sampler,
};

struct Descriptor {
  Site site{};
  Role role{};
  Source source;
  friend bool operator==(const Descriptor&, const Descriptor&) = default;
};

// A view-heap descriptor whose byte address can be evaluated when binding the
// draw, using a table base and a root constant.
struct RootIndexedView {
  u8 table_slot = 0;
  u8 constant_slot = 0;
  u32 constant_dword = 0;
  u32 byte_offset = 0;
  u8 shift = 0;
  friend constexpr bool operator==(const RootIndexedView&, const RootIndexedView&) = default;
};

// Where a ray-tracing node test reads its nodes. Its descriptor operand names
// a range of memory, not a texture.
struct BvhNodes {
  enum Kind : u8 {
    // A buffer of the host: the descriptor is loaded from a table (it is
    // among Resources::descriptors), and node pointers count from the
    // buffer's start. Its flags are not known to the shader: boxes are sorted
    // and triangles return barycentrics, as every descriptor the title builds asks.
    Resource,
    // Title memory by address: the code makes the descriptor from numbers
    // (the title: the whole address space, or one structure's address in
    // dword 0). `word1` and `word3` are dwords 1 and 3, which hold its flags.
    Memory,
  };
  Kind kind = Resource;
  u32 word1 = 0, word3 = 0;
  friend constexpr bool operator==(const BvhNodes&, const BvhNodes&) = default;
};

// The descriptor type (dword 3, bits 31:28) of a ray-tracing structure
// (larp-shader bvh.rs DESCRIPTOR_TYPE).
inline constexpr u32 kBvhDescriptorType = 8;

// Waterfall loops over descriptors that differ between lanes: each pass reads
// the first active lane's descriptor with v_readfirstlane_b32, compares it
// with every lane's own (v_cmp_eq), and runs the access with the lanes that
// match. Their accesses take each lane's own descriptor (Source::Fetched,
// Source::Lanes), so the first lane's dwords are each lane's own too: the
// compares hold in every lane and one pass serves all lanes.
struct Waterfall {
  // The compares, true in every lane.
  std::vector<Site> compares;
  // The v_readfirstlane_b32 results they compare, each the lane's own source dword.
  std::vector<ir::Value> reads;
  // Descriptor loads at a table offset among `reads` (the console compiler's
  // form): each lane loads its own entry.
  std::vector<Site> loads;
  friend bool operator==(const Waterfall&, const Waterfall&) = default;
};

struct Resources {
  // Every scalar memory access by address (s_load_*, s_store_*), and every
  // global memory access (global_*, the dynamic term per lane).
  std::vector<std::pair<Site, Address>> scalar;
  std::vector<Descriptor> descriptors;
  // Direct descriptor sources with a draw-evaluable index.
  std::vector<RootIndexedView> root_indexed_views;
  // User SGPRs holding root parameters: value on entry, layout index, dword
  // within the parameter.
  struct Param {
    ir::Value value;
    usize param = 0;
    u32 dword = 0;
    friend constexpr bool operator==(const Param&, const Param&) = default;
  };
  std::vector<Param> params;
  // Scalar loads of one descriptor the code keeps per lane in VGPRs: they
  // read one address, so their dwords stand in for each other.
  std::vector<Site> lane_copied;
  resource::Waterfall waterfall;
  // Every image_bvh_intersect_ray and image_bvh64_intersect_ray: where its nodes are.
  std::vector<std::pair<Site, BvhNodes>> bvh;
  friend bool operator==(const Resources&, const Resources&) = default;
};

// The error for a program the Rust would panic on (see the top).
inline constexpr std::string_view kMalformedProgram = "values or edges out of range";

// Traces every descriptor and scalar address of `p`, which runs as `stage`,
// to the root parameters in `layout`. Fails on the first one it cannot trace.
// `lanes`, `p` as one lane runs it, tells which paths the lanes that access a
// per-lane descriptor took and which writes they ran; without it (null),
// per-lane descriptors chosen by control flow are refused and per-lane writes
// are taken to run in every lane.
[[nodiscard]] std::expected<Resources, ShaderError> track(const ir::Program& p, std::span<const RootParam> layout,
                                                          HwStage stage, const structure::Structured* lanes);

// The 32-bit value of an inline constant operand.
[[nodiscard]] std::optional<u32> inline_constant(u8 code) noexcept;

}  // namespace larp::shader::resource
