// GFX10 machine code (port of larp-shader gfx10/mod.rs): instruction
// boundaries, encodings and opcodes.
//
// Instructions are found by following control flow from offset 0, not by a
// linear sweep: compilers place data (constant tables) in the code region
// after the end of the program.
//
// Encodings by the top bits of the first dword:
//   0xxxxxxx  VOP2; 0111111 VOP1; 0111110 VOPC
//   10        SOP2; 1011 SOPK; 101111101 SOP1; 101111110 SOPC; 101111111 SOPP
//   110010 VINTRP  110011 VOP3P  110101 VOP3  110110 DS  110111 FLAT/GLOBAL/SCRATCH
//   111000 MUBUF   111010 MTBUF  111100 MIMG  111101 SMEM  111110 EXP
//
// Operand fields: gfx10_fields.h. SP3 text: gfx10_sp3.h.
#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::shader::gfx10 {

enum class Encoding : u8 {
  Sop2, Sopk, Sop1, Sopc, Sopp, Smem, Vop2, Vop1, Vopc, Vop3, Vop3p, Vintrp, Ds, Mubuf, Mtbuf, Mimg, Exp,
  Flat, Global, Scratch,
};
[[nodiscard]] std::string_view encoding_name(Encoding e) noexcept;  // the Rust's Debug names

// ShaderError::Isa: where and why the code could not be decoded.
struct IsaError {
  usize offset;
  std::string_view reason;
};

struct Instruction {
  // Byte offset in the program.
  usize offset = 0;
  Encoding encoding{};
  u16 opcode = 0;
  // Every dword of the instruction, including literals and extra dwords.
  std::vector<u32> words;

  // AMD's name for the opcode, if it is in the table.
  [[nodiscard]] std::optional<std::string_view> name() const noexcept;
  friend bool operator==(const Instruction&, const Instruction&) = default;
};

[[nodiscard]] std::optional<std::string_view> name(Encoding encoding, u16 opcode) noexcept;

// Decodes every instruction reachable from offset 0, sorted by offset.
[[nodiscard]] std::expected<std::vector<Instruction>, IsaError> decode(std::span<const u8> code);

// Optional translation subsystems a program's GFX10 code calls for (gfx10/mod.rs CodeFeatures, Neo patch
// upstream/0108): by_hash::rules_for keys a program's translation on the Rust source text of each it has.
struct CodeFeatures {
  bool bvh = false;                   // image_bvh* (emit/intersect.rs)
  bool perm_or_indexed_vgpr = false;  // v_perm_b32, v_movrel* (emit/lower/perm.rs)
  bool backward_branch = false;       // a jump or branch back, or s_setpc_b64 (emit/counted.rs)

  [[nodiscard]] static constexpr CodeFeatures all() noexcept { return {true, true, true}; }
  [[nodiscard]] constexpr bool is_all() const noexcept { return bvh && perm_or_indexed_vgpr && backward_branch; }
  friend bool operator==(const CodeFeatures&, const CodeFeatures&) = default;
};

// The features of `code`, by decode's walk (ended early once all are found); fail-closed: all() when the code
// does not decode. s_setpc_b64 counts as a backward branch: the walk can reach it before the s_getpc_b64 and add
// that make it a far jump, where ir::build, over the whole sorted list, may make it a loop's edge.
[[nodiscard]] CodeFeatures scan_features(std::span<const u8> code);

// Where execution goes after an instruction.
struct Flow {
  enum Kind : u8 { Next, Stop, Jump, Branch } kind = Next;
  usize target = 0;  // Jump and Branch
  friend bool operator==(const Flow&, const Flow&) = default;
};

// Control flow after `inst`, resolving far jumps. `before(at)` returns the
// decoded instruction with the highest offset below `at`, if any.
[[nodiscard]] std::expected<Flow, IsaError> control(
    const Instruction& inst, usize len, const std::function<const Instruction*(usize)>& before);

}  // namespace larp::shader::gfx10
