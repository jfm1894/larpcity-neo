// A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated records
// only (port of larp-shader emit/bitcode.rs; the format DXIL fixes, codes
// from LLVM's LLVMBitCodes.h).
//
// Values are symbolic while the module is built (V) and numbered when it is
// written: globals, functions, then constants (all at module level), then
// the instructions of `main` in block order.
//
// Where the Rust panics (a value of the wrong kind or type, an index out of
// range, an unterminated block, a use before its definition outside a phi)
// the module here fails instead: `failed()` turns true and stays true, the
// call returns a placeholder, and `write` returns nothing. A module the Rust
// builds without a panic is built the same here, byte for byte.
//
// bitcode/pairs.rs is here too (pair_lanes, src/shader/emit/pairs.cpp), and
// bitcode/opt.rs (optimise, usage, int_k; src/shader/emit/opt.cpp).
#pragma once

#include <compare>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::shader::emit::bitcode {

// A type of the module, by index.
struct Ty {
  u32 id = 0;
  friend constexpr auto operator<=>(const Ty&, const Ty&) = default;
};

// A value: a global variable, a function, a module constant, or an
// instruction result. Ordered as the Rust's V.
struct V {
  enum Kind : u8 { Global, Func, Const, Inst };
  Kind kind = Const;
  u32 index = 0;
  static constexpr V global(u32 i) noexcept { return {Global, i}; }
  static constexpr V func(u32 i) noexcept { return {Func, i}; }
  static constexpr V constant(u32 i) noexcept { return {Const, i}; }
  static constexpr V inst(u32 i) noexcept { return {Inst, i}; }
  friend constexpr auto operator<=>(const V&, const V&) = default;
};

// LLVM binary opcodes (the same codes serve the float forms).
enum class Bin : u8 {
  Add = 0,
  Sub = 1,
  Mul = 2,
  UDiv = 3,
  SDiv = 4,
  URem = 5,
  Shl = 7,
  LShr = 8,
  AShr = 9,
  And = 10,
  Or = 11,
  Xor = 12,
};

// `atomicrmw` operations.
enum class Rmw : u8 {
  Xchg = 0,
  Add = 1,
  Sub = 2,
  And = 3,
  Or = 5,
  Xor = 6,
  Max = 7,
  Min = 8,
  UMax = 9,
  UMin = 10,
};

enum class Cast : u8 {
  Trunc = 0,
  ZExt = 1,
  SExt = 2,
  FpToUi = 3,
  FpToSi = 4,
  UiToFp = 5,
  SiToFp = 6,
  FpTrunc = 7,
  Bitcast = 11,
};

// Compare predicates: floats 0-15, integers 32-41.
namespace pred {
// kFalse and kTrue are not emitted: WARP removes its device on them (and DXC
// folds them away), so constant compares lower as constants.
inline constexpr u8 kFalse = 0;
inline constexpr u8 kOeq = 1;
inline constexpr u8 kOgt = 2;
inline constexpr u8 kOge = 3;
inline constexpr u8 kOlt = 4;
inline constexpr u8 kOle = 5;
// Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg` lowers
// as OLT | OGT instead.
inline constexpr u8 kOne = 6;
inline constexpr u8 kOrd = 7;
inline constexpr u8 kUno = 8;
inline constexpr u8 kUeq = 9;
inline constexpr u8 kUgt = 10;
inline constexpr u8 kUge = 11;
inline constexpr u8 kUlt = 12;
inline constexpr u8 kUle = 13;
inline constexpr u8 kUne = 14;
inline constexpr u8 kTrue = 15;
inline constexpr u8 kEq = 32;
inline constexpr u8 kNe = 33;
inline constexpr u8 kIugt = 34;
inline constexpr u8 kIuge = 35;
inline constexpr u8 kIult = 36;
inline constexpr u8 kIule = 37;
inline constexpr u8 kSgt = 38;
inline constexpr u8 kSge = 39;
inline constexpr u8 kSlt = 40;
inline constexpr u8 kSle = 41;
}  // namespace pred

// How a block ends.
struct Term {
  enum Kind : u8 { Br, CondBr, Ret };
  Kind kind = Ret;
  V cond{};
  // Br: `taken`. CondBr: `taken` when the condition holds, else `other`.
  usize taken = 0;
  usize other = 0;
  static constexpr Term br(usize to) noexcept { return {Br, {}, to, 0}; }
  static constexpr Term cond_br(V c, usize t, usize f) noexcept { return {CondBr, c, t, f}; }
  static constexpr Term ret() noexcept { return {Ret, {}, 0, 0}; }
  friend constexpr bool operator==(const Term&, const Term&) = default;
};

// Function attributes of a `dx.op` declaration.
enum class Attr : u8 {
  ReadNone = 1,
  NoUnwind = 2,
  ReadOnly = 3,
  // Barriers.
  NoDuplicate = 4,
};

// A metadata node operand.
struct Md {
  u32 id = 0;
  friend constexpr bool operator==(const Md&, const Md&) = default;
};

// The module's own records; the passes over a module (opt, pairs) read them.
struct TypeDef {
  enum Kind : u8 { Void, Int, Float, Double, Ptr, Struct, Array, Func, Half };
  Kind kind = Void;
  // Int: bits. Ptr: address space. Array: length.
  u32 n = 0;
  // Ptr: pointee. Array: element. Func: return type.
  Ty of{};
  // Struct: its name, if it has one.
  std::optional<std::string> name;
  // Struct: fields. Func: parameters.
  std::vector<Ty> list;
  friend auto operator<=>(const TypeDef&, const TypeDef&) = default;
};

struct Const {
  enum Kind : u8 { Int, Float, Undef, Aggregate };
  Kind kind = Undef;
  // Int: the value. Float: its bits.
  i64 value = 0;
  // Aggregate: constant indices.
  std::vector<u32> fields;
  friend auto operator<=>(const Const&, const Const&) = default;
};

struct Op {
  enum Kind : u8 { Bin, Cast, Cmp, Select, Extract, Call, Phi, Gep, Load, Store, AtomicRmw, CmpXchg };
  Kind kind = Bin;
  // Bin, Cast, AtomicRmw: the opcode. Cmp: the predicate. Extract: the
  // index. Call: the function.
  u32 code = 0;
  // Gep: the pointee type.
  Ty ty{};
  // Operands in the Rust's order: Bin/Cmp (a, b); Cast/Extract/Load (a);
  // Select (condition, then, else); Gep (pointer); Store and AtomicRmw
  // (pointer, value); CmpXchg (pointer, expected, new).
  V a{}, b{}, c{};
  // Call: arguments. Gep: indices.
  std::vector<V> args;
  // Phi: (value, block).
  std::vector<std::pair<V, usize>> incoming;
};

struct Inst {
  Ty ty{};
  Op op;
};

struct Block {
  std::vector<u32> phis;
  std::vector<u32> body;
  std::optional<Term> term;
};

// A global variable declaration (thread-group shared memory).
struct Global {
  std::string name;
  Ty ty{};
  // Its pointer type.
  Ty ptr{};
  u32 space = 0;
  // An internal constant with this initialiser (a constant table).
  std::optional<u32> init;
};

struct Func {
  std::string name;
  Ty ty{};
  std::optional<Attr> attr;
  bool body = false;
};

// What a call does besides returning its result (bitcode/opt.rs).
enum class Effect : u8 {
  // Nothing, and the result depends on the arguments alone for the whole run
  // of the shader (arithmetic, handles, inputs, constant buffers, resource
  // sizes).
  Pure,
  // Nothing, but the result depends on memory a store may change (buffer and
  // texture reads).
  Reads,
  // Nothing, but the result depends on which lanes run the instruction (wave
  // and quad operations).
  Lanes,
  // Stores, atomics, barriers, outputs, discards: always kept.
  Writes,
};
[[nodiscard]] Effect effect(const Func& f) noexcept;

// The clean-up passes of a finished module (bitcode/opt.rs; see opt.cpp).
namespace opt {
// Dead-code elimination.
inline constexpr u32 kDead = 1;
// Constants folded, identities removed.
inline constexpr u32 kFold = 2;
// One instruction for one value.
inline constexpr u32 kReuse = 4;
// What a branch taken says about its condition.
inline constexpr u32 kFacts = 8;
// One read for one place within a block, while nothing is stored.
inline constexpr u32 kLoads = 16;
// One read for one place of a buffer the program cannot change, over the
// blocks above it.
inline constexpr u32 kFixed = 64;
// Not a pass over the module: the lowering of a first-lane read in a wave64
// program run as two host waves skips the exchange that asks which half has
// a lane where every lane is in EXEC (the lowering, `v_readfirstlane_b32`).
inline constexpr u32 kFirst = 32;
// The passes over the module.
inline constexpr u32 kModule = kDead | kFold | kReuse | kFacts | kLoads | kFixed;
// Every pass.
inline constexpr u32 kAll = kModule | kFirst;

// What the instructions a module writes use, of the features a shader
// declares by flag (the validator's "flags must match usage").
struct Usage {
  // A wave or quad operation.
  bool wave_ops = false;
  // A 64-bit integer, as a result or an operand.
  bool int64 = false;
  // A typed load of several components from a UAV.
  bool typed_uav_loads = false;
  // A handle from the view heap.
  bool heap_views = false;
  // A handle from the sampler heap.
  bool heap_samplers = false;
  // A 64-bit atomic.
  bool atomic64 = false;
  bool native16 = false;
  friend constexpr bool operator==(const Usage&, const Usage&) = default;
};
}  // namespace opt

struct MdDef {
  enum Kind : u8 { Str, Value, Node };
  Kind kind = Str;
  std::string str;
  Ty ty{};
  V value{};
  std::vector<std::optional<Md>> ops;
};

// Calls `f` with every value `op` reads, in operand order.
template <class F>
void for_each_operand(const Op& op, F&& f) {
  switch (op.kind) {
    case Op::Bin:
    case Op::Cmp:
    case Op::Store:
    case Op::AtomicRmw:
      f(op.a);
      f(op.b);
      break;
    case Op::Cast:
    case Op::Extract:
    case Op::Load:
      f(op.a);
      break;
    case Op::Select:
    case Op::CmpXchg:
      f(op.a);
      f(op.b);
      f(op.c);
      break;
    case Op::Call:
      for (const V v : op.args) f(v);
      break;
    case Op::Phi:
      for (const auto& x : op.incoming) f(x.first);
      break;
    case Op::Gep:
      f(op.a);
      for (const V v : op.args) f(v);
      break;
  }
}

// Calls `f` with a reference to every value `op` reads, in operand order.
template <class F>
void map_operands(Op& op, F&& f) {
  switch (op.kind) {
    case Op::Bin:
    case Op::Cmp:
    case Op::Store:
    case Op::AtomicRmw:
      f(op.a);
      f(op.b);
      break;
    case Op::Cast:
    case Op::Extract:
    case Op::Load:
      f(op.a);
      break;
    case Op::Select:
    case Op::CmpXchg:
      f(op.a);
      f(op.b);
      f(op.c);
      break;
    case Op::Call:
      for (V& v : op.args) f(v);
      break;
    case Op::Phi:
      for (auto& x : op.incoming) f(x.first);
      break;
    case Op::Gep:
      f(op.a);
      for (V& v : op.args) f(v);
      break;
  }
}

// A block's successors (at most two).
struct Succs {
  usize to[2] = {0, 0};
  usize len = 0;
  [[nodiscard]] const usize* begin() const noexcept { return to; }
  [[nodiscard]] const usize* end() const noexcept { return to + len; }
  [[nodiscard]] bool contains(usize b) const noexcept { return (len > 0 && to[0] == b) || (len > 1 && to[1] == b); }
};
[[nodiscard]] Succs successors(const std::optional<Term>& term) noexcept;

// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
[[nodiscard]] constexpr u64 signed_vbr(i64 v) noexcept {
  const u64 u = static_cast<u64>(v);
  return v >= 0 ? u << 1 : ((u64{0} - u) << 1) | 1;
}

// What pair_lanes returns where the Rust panics (the module has failed).
inline constexpr const char* kPairsPanicked = "lane pairs: panicked";

struct Pairing;
struct Optimiser;

class Module {
 public:
  Ty void_ty();
  Ty int_ty(u32 bits);
  Ty float_ty();
  Ty half_ty();
  Ty double_ty();
  Ty ptr(Ty to);
  Ty ptr_in(Ty to, u32 space);
  Ty array(u32 n, Ty of);
  Ty named_struct(std::string_view name, std::vector<Ty> fields);
  Ty func_ty(Ty ret, std::vector<Ty> params);

  V int_const(Ty ty, i64 v);
  V i32_const(u32 v);
  V i8_const(u8 v);
  V bool_const(bool v);
  V f32_const(u32 bits);
  V undef(Ty ty);
  // A constant struct or array of constants.
  V aggregate(Ty ty, std::span<const V> fields);

  // The value of an integer constant; nothing for anything else.
  [[nodiscard]] std::optional<i64> int_value(V v) const;

  // Gives constant `old` the content of `to` (both stay valid).
  void replace_const(V old, V to);

  // A `dx.op.<name>` function already declared with the signature (`ret`,
  // [`opcode_ty`, the types of `args`...]); none otherwise. Makes no type
  // and no function, so a caller that finds none declares it as before.
  [[nodiscard]] std::optional<V> existing_dx_op(std::string_view name, Ty ret, Ty opcode_ty,
                                                std::span<const V> args) const;

  // A function declaration (or `main` with `body`), found by name.
  V function(std::string_view name, Ty ty, std::optional<Attr> attr, bool body);

  // An external global of type `ty` in address space `space` (DXIL declares
  // thread-group shared memory this way).
  V global(std::string_view name, Ty ty, u32 space);

  // An internal constant global initialised with the constant `init`.
  V constant_global(std::string_view name, V init);

  usize new_block();

  [[nodiscard]] Ty type_of(V v) const;

  V bin(usize block, Bin op, V a, V b);
  V cast(usize block, Cast op, V v, Ty to);
  V cmp(usize block, u8 pred, V a, V b);
  V select(usize block, V c, V t, V f);
  V extract(usize block, V agg, u32 index);
  V call(usize block, V f, std::vector<V> args);
  // A phi at the top of `block`; incoming values come with set_phi.
  V phi(usize block, Ty ty);
  // The address of element `index` of the array `ptr` points to.
  V element(usize block, V ptr, V index);
  V load(usize block, V ptr);
  void store(usize block, V ptr, V value);
  V atomic(usize block, Rmw op, V ptr, V value);
  // The old value of a compare-exchange.
  V cmpxchg(usize block, V ptr, V expected, V to);

  void set_phi(V phi, std::vector<std::pair<V, usize>> incoming);
  void terminate(usize block, Term t);

  // How `block` ends, once it does.
  [[nodiscard]] std::optional<Term> term(usize block) const;

  Md md_str(std::string_view s);
  Md md_value(V v);
  Md md_node(std::vector<std::optional<Md>> ops);
  void named_md(std::string_view name, std::vector<Md> nodes);

  // Gives every loop one latch (split_shared_latches, unify_latches) and
  // changes nothing else: no value is rerouted or left undefined.
  // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) converts
  // programs with several returns and loops of several exits as they are,
  // but never finishes on a header with two back edges. Its legacy
  // structurizer, in older vkd3d-proton builds, got loops leaving both to a
  // return and to the code after them wrong, and the NVIDIA Linux driver
  // crashed compiling what it made of them; the module is not reshaped for
  // those builds.
  void single_latches();

  // A dword of group memory (the array and the index) from which the host
  // waves of a group take their console wave's number, with the mode of the
  // group barrier that orders it.
  struct Counter {
    V memory{};
    u32 slot = 0;
    u32 mode = 0;
  };

  // Lane pairs (bitcode/pairs.rs): rewrites the module, one written for waves
  // of 64 lanes with every branch on a lane mask taken by the whole wave, for
  // host waves of 32 whose threads each run console lanes `n` and `n + 32`
  // (see pairs.cpp). `counter`: none for a group of one console wave. A GPU
  // need not give a host wave consecutive thread indices, so the waves count
  // themselves: every thread zeroes the dword, the group meets, each wave's
  // first lane adds 64 and the wave takes what it found. In the entry block,
  // which every thread runs.
  //
  // Null when done; else the reason the module is refused (a string that
  // lives forever), the module left as far as the rewrite came; or
  // kPairsPanicked where the Rust panics, the module failed.
  [[nodiscard]] const char* pair_lanes(std::optional<Counter> counter);

  // Runs the clean-up passes named in `passes` (opt::kAll: every one;
  // bitcode/opt.rs, opt.cpp). Every pass is exact: the module computes the
  // same values and has the same effects for every input. Where the Rust
  // panics (an index out of range) the module fails, left as far as the
  // passes came.
  void optimise(u32 passes);
  // See opt::Usage: over the blocks reached from the entry.
  [[nodiscard]] opt::Usage usage() const;
  // An integer constant's width and value (the bits of that width).
  [[nodiscard]] std::optional<std::pair<u32, u64>> int_k(V v) const;

  // The `dx.op` code of instruction `i`, if it is such a call.
  [[nodiscard]] std::optional<i64> dx_code(u32 i) const;

  // The module as bitcode; nothing if the module failed or cannot be
  // written (where the Rust panics).
  [[nodiscard]] std::optional<std::vector<u8>> write() const;

  // Whether a call so far was one the Rust panics on.
  [[nodiscard]] bool failed() const noexcept { return failed_; }

 private:
  struct Analysis {
    std::vector<usize> rpo;
    std::vector<std::vector<usize>> preds;
    std::vector<usize> idom;
  };

  Ty ty(TypeDef def);
  [[nodiscard]] const TypeDef* type_def(Ty t) const noexcept;
  V constant(Ty ty, Const c);
  V push(usize block, Ty ty, Op op);
  V fail() const noexcept;
  [[nodiscard]] bool live(std::vector<bool>& out) const;
  [[nodiscard]] bool postorder(std::vector<usize>& post) const;
  [[nodiscard]] bool analyze(Analysis& out) const;
  void split_shared_latches();
  void unify_latches();

  // opt.cpp
  friend struct Optimiser;

  // pairs.cpp
  friend struct Pairing;
  [[nodiscard]] const char* pair(std::optional<Counter> counter);
  const char* pair_panic() const noexcept;
  u32 dx_func(std::string_view name, Attr attr, Ty ret, std::span<const Ty> params);
  V make(std::vector<u32>& out, Ty ty, Op op);
  [[nodiscard]] bool writes(u32 i) const;
  [[nodiscard]] const char* well_formed() const;

  std::vector<TypeDef> types_;
  std::map<TypeDef, u32> type_ids_;
  std::vector<std::pair<Ty, Const>> consts_;
  std::map<std::pair<Ty, Const>, u32> const_ids_;
  std::vector<Global> globals_;
  std::vector<Func> funcs_;
  std::map<std::string, u32, std::less<>> func_ids_;
  std::vector<Inst> insts_;
  std::vector<Block> blocks_;
  std::vector<MdDef> mds_;
  std::vector<std::pair<std::string, std::vector<Md>>> named_;
  mutable bool failed_ = false;
};

}  // namespace larp::shader::emit::bitcode
