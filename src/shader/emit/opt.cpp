// Clean-up of a finished module before it is written (port of larp-shader
// emit/bitcode/opt.rs): the lowering emits one instruction after another as
// the console code names them, and nothing stands between it and the
// driver's compiler. Every pass here is exact: the module computes the same
// values and has the same effects for every input.
//
// - opt::kDead: instructions without an effect whose result nothing reads
//   are left out (the lowering computes every dword of every register a
//   console instruction writes; a guarded write reads the register's old
//   value whether anything reads the new one or not).
// - opt::kFold: integer arithmetic on constants is done here, and identities
//   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//   and back, a join of one value) give their operand. Float arithmetic is
//   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
// - opt::kReuse: an instruction without an effect whose operands are those
//   of an earlier one that every path to it has run gives that one's
//   result (a descriptor handle made again in each block, an index clamped
//   again, a register read as a float again).
// - opt::kFacts: in the blocks only one side of a branch leads to, the
//   branch's condition is that side's constant, and so is what the
//   condition was made of (both terms of an `and` that held, the opposite
//   comparison). The lowering branches on a lane's condition and then
//   guards each instruction behind the branch with the same condition.
// - opt::kLoads: within a block, a read of the same place as an earlier read
//   gives that one's result while no store, atomic, barrier or other call
//   with an effect stands between them (another thread's unsynchronised
//   store may fall between any two reads or before both: the title's code
//   cannot tell which).
// - opt::kFixed: a read of a buffer the program cannot change gives the
//   result of the same read in a block above it (one every path to it has
//   run), as a value without an effect does: in a program that stores to
//   no buffer, every buffer read; in any program, the reads of the host's
//   own tables (the lists of view slots, the views' shifts and strides).
//   The handles and bounds made from a slot so read are then one value
//   for kReuse. A read whose first place is inside a branch or a loop
//   stays there. Not by the view's kind alone: a program can hold a
//   writable view of memory its read-only views lie in (one of the whole
//   graphics heap, where its constants are).
//
// Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
// the translation and so of the shader cache's key.
//
// The Rust's hash containers here (the instruction sets keyed by FxHasher,
// the comparisons' and joins' maps) are only looked up, never walked: an
// instruction set holds at most one instruction of a key, so which hash it
// is filed under does not reach the module. The sets keep the Rust's open
// addressing with another hash; the maps are ordered ones.
//
// Where the Rust panics (an index out of range) `optimise` fails the module
// and leaves it as far as the passes came.
#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#if __has_include("larp/shader/emit/shader.h")
#include "larp/shader/emit/shader.h"
#define LARP_OPT_HAS_SHADER_H 1
#endif

namespace larp::shader::emit::bitcode {

static_assert(opt::kDead == kOptDead && opt::kFold == kOptFold && opt::kReuse == kOptReuse &&
              opt::kFacts == kOptFacts && opt::kLoads == kOptLoads && opt::kFixed == kOptFixed &&
              opt::kFirst == kOptFirst && opt::kAll == kOptAll);

namespace {
using opt::kDead;
using opt::kFacts;
using opt::kFixed;
using opt::kFold;
using opt::kLoads;
using opt::kReuse;
using opt::Usage;

// emit/shader.rs's ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES and SLOT_TABLES
// (the register space and the slots of the host's own tables).
constexpr u32 kRootCbvSpace = 1;
constexpr u8 kSlotShifts = 253;
constexpr u8 kSlotStrides = 255;
constexpr u8 kSlotTables = 252;
#ifdef LARP_OPT_HAS_SHADER_H
static_assert(kRootCbvSpace == shader::kRootCbvSpace && kSlotShifts == shader::kSlotShifts &&
              kSlotStrides == shader::kSlotStrides && kSlotTables == shader::kSlotTables);
#endif

// Thrown where the Rust panics.
struct OptPanic {};

template <class C>
decltype(auto) at(C& c, usize i) {
  if (i >= c.size()) throw OptPanic{};
  return c[i];
}

constexpr u32 kEmptySlot = 0xFFFF'FFFF;
constexpr usize kNoBlock = std::numeric_limits<usize>::max();

// Result of looking up (and inserting on miss) an instruction in InstSet.
struct Lookup {
  enum Kind : u8 {
    // Identical earlier instruction already present in the set (`first`).
    Hit,
    // Newly inserted with this hash (pass `(hash, inst)` to InstSet::remove).
    Inserted,
    // Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
  };
  Kind kind = Unkeyable;
  V first{};
  u64 hash = 0;
};

struct Hasher {
  u64 h = 0;
  void add(u64 x) noexcept { h = (std::rotl(h, 5) ^ x) * 0x517c'c1b7'2722'0a95ull; }
  void add(V v) noexcept {
    add(static_cast<u64>(v.kind));
    add(u64{v.index});
  }
};

constexpr bool commutative(u32 code) noexcept {
  const auto op = static_cast<Bin>(code);
  return op == Bin::Add || op == Bin::Mul || op == Bin::And || op == Bin::Or || op == Bin::Xor;
}

std::optional<u64> inst_key_hash(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 i) {
  const Inst& inst = at(insts, i);
  const Op& op = inst.op;
  Hasher h;
  switch (op.kind) {
    case Op::Bin: {
      // Integer sums, products and bit operations whichever way round;
      // float ones as written (which NaN an operation of two NaNs gives is
      // the hardware's choice by operand).
      const bool commutes = commutative(op.code) && at(types, inst.ty.id).kind == TypeDef::Int;
      const bool swap = commutes && op.b < op.a;
      h.add(0);
      h.add(u64{op.code & 0xFF});
      h.add(swap ? op.b : op.a);
      h.add(swap ? op.a : op.b);
      break;
    }
    case Op::Cast:
      h.add(1);
      h.add(u64{op.code & 0xFF});
      h.add(u64{inst.ty.id});
      h.add(op.a);
      break;
    case Op::Cmp:
      h.add(2);
      h.add(u64{op.code});
      h.add(op.a);
      h.add(op.b);
      break;
    case Op::Select:
      h.add(3);
      h.add(op.a);
      h.add(op.b);
      h.add(op.c);
      break;
    case Op::Extract:
      h.add(4);
      h.add(op.a);
      h.add(u64{op.code});
      break;
    case Op::Call:
      h.add(5);
      h.add(u64{op.code});
      h.add(static_cast<u64>(op.args.size()));
      for (const V a : op.args) h.add(a);
      break;
    case Op::Gep:
      h.add(6);
      h.add(u64{op.ty.id});
      h.add(op.a);
      h.add(static_cast<u64>(op.args.size()));
      for (const V x : op.args) h.add(x);
      break;
    case Op::Load:
      h.add(7);
      h.add(op.a);
      break;
    default:
      return std::nullopt;
  }
  return h.h;
}

bool inst_key_eq(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 a_idx, u32 b_idx) {
  const Inst& ia = at(insts, a_idx);
  const Inst& ib = at(insts, b_idx);
  const Op& x = ia.op;
  const Op& y = ib.op;
  if (x.kind != y.kind) return false;
  switch (x.kind) {
    case Op::Bin: {
      if (x.code != y.code) return false;
      const bool c1 = commutative(x.code) && at(types, ia.ty.id).kind == TypeDef::Int;
      const bool c2 = commutative(y.code) && at(types, ib.ty.id).kind == TypeDef::Int;
      const bool s1 = c1 && x.b < x.a;
      const bool s2 = c2 && y.b < y.a;
      const V x1 = s1 ? x.b : x.a, y1 = s1 ? x.a : x.b;
      const V x2 = s2 ? y.b : y.a, y2 = s2 ? y.a : y.b;
      return x1 == x2 && y1 == y2;
    }
    case Op::Cast:
      return x.code == y.code && ia.ty == ib.ty && x.a == y.a;
    case Op::Cmp:
      return x.code == y.code && x.a == y.a && x.b == y.b;
    case Op::Select:
      return x.a == y.a && x.b == y.b && x.c == y.c;
    case Op::Extract:
      return x.a == y.a && x.code == y.code;
    case Op::Call:
      return x.code == y.code && x.args == y.args;
    case Op::Gep:
      return x.ty == y.ty && x.a == y.a && x.args == y.args;
    case Op::Load:
      return x.a == y.a;
    default:
      return false;
  }
}

// Open-addressed hash set of instruction indices keyed by structural
// value-numbering equality over `insts` and `types`, with backward-shift
// deletion.
struct InstSet {
  std::vector<std::pair<u64, u32>> slots;
  usize len = 0;

  void grow() {
    const usize new_cap = std::max<usize>(slots.size() * 2, 16);
    const usize wrap = new_cap - 1;
    std::vector<std::pair<u64, u32>> grown(new_cap, {0, kEmptySlot});
    for (const auto& [h, cur] : slots) {
      if (cur == kEmptySlot) continue;
      usize idx = static_cast<usize>(h) & wrap;
      while (grown[idx].second != kEmptySlot) idx = (idx + 1) & wrap;
      grown[idx] = {h, cur};
    }
    slots = std::move(grown);
  }

  Lookup get_or_insert(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 i) {
    const std::optional<u64> hashed = inst_key_hash(insts, types, i);
    if (!hashed) return {Lookup::Unkeyable, {}, 0};
    const u64 hash = *hashed;
    if (!slots.empty()) {
      const usize wrap = slots.size() - 1;
      usize idx = static_cast<usize>(hash) & wrap;
      for (;;) {
        const auto [h, cur] = slots[idx];
        if (cur == kEmptySlot) {
          if ((len + 1) * 10 < slots.size() * 7) {
            slots[idx] = {hash, i};
            len += 1;
            return {Lookup::Inserted, {}, hash};
          }
          break;
        }
        if (h == hash && inst_key_eq(insts, types, cur, i)) return {Lookup::Hit, V::inst(cur), hash};
        idx = (idx + 1) & wrap;
      }
    }
    grow();
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    while (slots[idx].second != kEmptySlot) idx = (idx + 1) & wrap;
    slots[idx] = {hash, i};
    len += 1;
    return {Lookup::Inserted, {}, hash};
  }

  void remove(u64 hash, u32 i) {
    if (slots.empty()) return;
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    for (;;) {
      const u32 cur = slots[idx].second;
      if (cur == kEmptySlot) return;
      if (cur == i) break;
      idx = (idx + 1) & wrap;
    }
    usize hole = idx;
    usize next = (hole + 1) & wrap;
    for (;;) {
      const auto [h, cur] = slots[next];
      if (cur == kEmptySlot) break;
      const usize ideal = static_cast<usize>(h) & wrap;
      const usize dist_hole = (hole - ideal) & wrap;
      const usize dist_next = (next - ideal) & wrap;
      if (dist_hole < dist_next) {
        slots[hole] = {h, cur};
        hole = next;
      }
      next = (next + 1) & wrap;
    }
    slots[hole] = {0, kEmptySlot};
    len -= 1;
  }

  void clear() {
    if (len > 0) {
      std::fill(slots.begin(), slots.end(), std::pair<u64, u32>{0, kEmptySlot});
      len = 0;
    }
  }
};

// Precomputed per-function flags for the kFixed pass so instruction loops
// compare integer ids instead of matching `dx.op.` strings.
struct FixedFuncs {
  std::vector<bool> buf_load;
  std::optional<u32> annotate;
  std::optional<u32> binding;
};

// Precomputed per-function category for `usage`.
enum class UsageCall : u8 { Other, Wave, Heap, Atomic64, TypedLoad };

// The blocks reached from the entry, each after the blocks that dominate
// it, and each block's children in the dominator tree.
struct Tree {
  std::vector<usize> order;
  std::vector<std::vector<usize>> children;
  // Per block: the reached blocks that branch to it, once per edge.
  std::vector<std::vector<usize>> preds;
};

// The comparison that holds exactly when `p` does not (floats 0-15,
// integers 32-41).
constexpr u8 opposite(u8 p) noexcept {
  if (p <= 15) return static_cast<u8>(15 - p);
  switch (p) {
    case pred::kEq:
      return pred::kNe;
    case pred::kNe:
      return pred::kEq;
    case pred::kIugt:
      return pred::kIule;
    case pred::kIule:
      return pred::kIugt;
    case pred::kIuge:
      return pred::kIult;
    case pred::kIult:
      return pred::kIuge;
    case pred::kSgt:
      return pred::kSle;
    case pred::kSle:
      return pred::kSgt;
    case pred::kSge:
      return pred::kSlt;
    default:
      return pred::kSge;
  }
}

using CompareKey = std::tuple<u8, V, V>;

// What holds in the block being walked: values that are a known bit there
// (by instruction: 0 unknown, 1 false, 2 true), and comparisons (by their
// operands) with a known outcome, backed by flat undo stacks.
struct Facts {
  std::vector<u8> bits;
  std::vector<u32> bits_undo;
  std::map<CompareKey, bool> compares;
  std::vector<CompareKey> compares_undo;
};

constexpr u64 mask(u32 bits) noexcept { return bits >= 64 ? ~u64{0} : (u64{1} << bits) - 1; }

// `x` of `bits` bits as a signed number.
constexpr i64 signed_of(u32 bits, u64 x) noexcept {
  // (the Rust's release build masks the shift amount)
  if (bits < 64 && ((x >> ((bits - 1) & 63)) & 1) != 0) return static_cast<i64>(x | ~mask(bits));
  return static_cast<i64>(x);
}

// What `v` stands for after the replacements so far.
V resolve(const std::vector<std::optional<V>>& repl, V v) {
  while (v.kind == V::Inst) {
    const std::optional<V>& r = at(repl, v.index);
    if (!r) break;
    v = *r;
  }
  return v;
}

std::string_view short_name(std::string_view name) noexcept {
  if (name.starts_with("dx.op.")) name.remove_prefix(6);
  return name;
}

template <class T, class F>
void retain(std::vector<T>& v, F&& keep) {
  // In order, as Vec::retain (the predicate may throw: what was not yet
  // visited stays).
  usize out = 0;
  usize i = 0;
  try {
    for (; i < v.size(); ++i) {
      if (keep(v[i])) {
        if (out != i) v[out] = std::move(v[i]);
        ++out;
      }
    }
  } catch (...) {
    for (; i < v.size(); ++i, ++out)
      if (out != i) v[out] = std::move(v[i]);
    v.resize(out);
    throw;
  }
  v.resize(out);
}
}  // namespace

struct Optimiser {
  Module& m;

  // Per function: what a call of it does.
  [[nodiscard]] std::vector<Effect> effects() const {
    std::vector<Effect> out;
    out.reserve(m.funcs_.size());
    for (const Func& f : m.funcs_) out.push_back(effect(f));
    return out;
  }

  // The blocks reached from the entry.
  [[nodiscard]] std::vector<bool> reached() const {
    std::vector<bool> seen(m.blocks_.size(), false);
    if (m.blocks_.empty()) return seen;
    std::vector<usize> stack{0};
    seen[0] = true;
    while (!stack.empty()) {
      const usize b = stack.back();
      stack.pop_back();
      for (const usize s : successors(at(m.blocks_, b).term)) {
        if (!at(seen, s)) {
          seen[s] = true;
          stack.push_back(s);
        }
      }
    }
    return seen;
  }

  [[nodiscard]] Tree dominator_tree() const {
    const usize n = m.blocks_.size();
    const auto succs = [&](usize b) { return successors(at(m.blocks_, b).term); };
    // Reverse postorder, as `write` lays the blocks out.
    std::vector<bool> seen(n, false);
    std::vector<usize> post;
    std::vector<std::pair<usize, usize>> stack{{0, 0}};
    at(seen, 0) = true;
    while (!stack.empty()) {
      const auto [b, nth] = stack.back();
      stack.back().second += 1;
      const Succs ss = succs(b);
      if (nth < ss.len) {
        const usize s = ss.to[nth];
        if (!at(seen, s)) {
          seen[s] = true;
          stack.emplace_back(s, 0);
        }
      } else {
        post.push_back(b);
        stack.pop_back();
      }
    }
    std::reverse(post.begin(), post.end());
    std::vector<usize> order = std::move(post);
    std::vector<usize> number(n, kNoBlock);
    for (usize k = 0; k < order.size(); ++k) number[order[k]] = k;
    std::vector<std::vector<usize>> preds(n);
    for (const usize b : order)
      for (const usize s : succs(b)) preds[s].push_back(b);
    // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
    std::vector<usize> idom(n, kNoBlock);
    idom[0] = 0;
    bool changed = true;
    while (changed) {
      changed = false;
      for (usize o = 1; o < order.size(); ++o) {
        const usize b = order[o];
        usize to = kNoBlock;
        for (const usize p : preds[b]) {
          if (idom[p] == kNoBlock) continue;
          if (to == kNoBlock) {
            to = p;
            continue;
          }
          usize x = p, y = to;
          while (x != y) {
            while (at(number, x) > at(number, y)) x = at(idom, x);
            while (at(number, y) > at(number, x)) y = at(idom, y);
          }
          to = x;
        }
        if (idom[b] != to) {
          idom[b] = to;
          changed = true;
        }
      }
    }
    std::vector<std::vector<usize>> children(n);
    for (usize o = 1; o < order.size(); ++o) at(children, idom[order[o]]).push_back(order[o]);
    return {std::move(order), std::move(children), std::move(preds)};
  }

  [[nodiscard]] std::optional<u32> int_bits(Ty ty) const {
    const TypeDef& d = at(m.types_, ty.id);
    if (d.kind == TypeDef::Int) return d.n;
    return std::nullopt;
  }

  // An integer constant's width and value (the bits of that width).
  [[nodiscard]] std::optional<std::pair<u32, u64>> int_k(V v) const {
    if (v.kind != V::Const) return std::nullopt;
    const auto& [ty, c] = at(m.consts_, v.index);
    if (c.kind != Const::Int) return std::nullopt;
    const std::optional<u32> bits = int_bits(ty);
    if (!bits) return std::nullopt;
    return std::pair{*bits, static_cast<u64>(c.value) & mask(*bits)};
  }

  [[nodiscard]] Ty type_of(V v) const {
    const Ty t = m.type_of(v);
    if (m.failed_) throw OptPanic{};
    return t;
  }

  // The constant `x` of the integer type `ty`, kept sign-extended as
  // i32_const and bool_const keep theirs.
  V k(Ty ty, u32 bits, u64 x) { return m.int_const(ty, signed_of(bits, x & mask(bits))); }

  // Notes that `v` (an i1) is `holds` in the block being walked, and what
  // follows from it for the values `v` was made of.
  void learn(V v, bool holds, Facts& facts, u32 depth) const {
    if (v.kind != V::Inst) return;
    const u32 i = v.index;
    if (at(facts.bits, i) != 0) return;
    facts.bits[i] = holds ? 2 : 1;
    facts.bits_undo.push_back(i);
    if (depth == 0) return;
    const Op& op = at(m.insts_, i).op;
    if (op.kind == Op::Bin) {
      const auto code = static_cast<Bin>(op.code);
      const V a = op.a, b = op.b;
      // Both terms of an `and` that holds hold; neither of an `or` that
      // does not.
      if (code == Bin::And && holds) {
        learn(a, true, facts, depth - 1);
        learn(b, true, facts, depth - 1);
      } else if (code == Bin::Or && !holds) {
        learn(a, false, facts, depth - 1);
        learn(b, false, facts, depth - 1);
      } else if (code == Bin::Xor) {
        const auto ka = int_k(a);
        const auto kb = int_k(b);
        V x{};
        u64 kv = 0;
        if (!ka && kb && kb->first == 1) {
          x = a;
          kv = kb->second;
        } else if (ka && ka->first == 1 && !kb) {
          x = b;
          kv = ka->second;
        } else {
          return;
        }
        learn(x, holds != (kv != 0), facts, depth - 1);
      }
    } else if (op.kind == Op::Cmp) {
      // The opposite comparison of the same operands.
      const CompareKey key{opposite(static_cast<u8>(op.code)), op.a, op.b};
      if (facts.compares.emplace(key, !holds).second) facts.compares_undo.push_back(key);
    }
  }

  // The value instruction `i` is known to have without it, if any: a
  // constant or an earlier value. May instead give `i` simpler operands
  // (`changed` says so).
  std::optional<V> simplify(u32 i, bool& changed) {
    const Ty ty = at(m.insts_, i).ty;
    // (a copy: the constants made below do not move instructions, but the
    // select's arm rewrites this one)
    const Op::Kind kind = m.insts_[i].op.kind;
    const u32 code = m.insts_[i].op.code;
    const V a = m.insts_[i].op.a, b = m.insts_[i].op.b, c3 = m.insts_[i].op.c;
    switch (kind) {
      case Op::Bin: {
        const auto op = static_cast<Bin>(code);
        // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for every
        // `x` (a negative zero, a signalling NaN).
        const std::optional<u32> bits_o = int_bits(ty);
        if (!bits_o) return std::nullopt;
        const u32 bits = *bits_o;
        const auto pa = int_k(a);
        const auto pb = int_k(b);
        const std::optional<u64> ka = pa ? std::optional<u64>(pa->second) : std::nullopt;
        const std::optional<u64> kb = pb ? std::optional<u64>(pb->second) : std::nullopt;
        const u64 all = mask(bits);
        if (ka && kb) {
          const u64 x = *ka, y = *kb;
          // A shift by the width or more and a division by zero have no
          // defined result: left as they are.
          const std::optional<u32> amount =
              y <= 0xFFFF'FFFFull && static_cast<u32>(y) < bits ? std::optional<u32>(static_cast<u32>(y)) : std::nullopt;
          u64 r = 0;
          switch (op) {
            case Bin::Add:
              r = x + y;
              break;
            case Bin::Sub:
              r = x - y;
              break;
            case Bin::Mul:
              r = x * y;
              break;
            case Bin::And:
              r = x & y;
              break;
            case Bin::Or:
              r = x | y;
              break;
            case Bin::Xor:
              r = x ^ y;
              break;
            case Bin::Shl:
              if (!amount) return std::nullopt;
              r = x << (*amount & 63);
              break;
            case Bin::LShr:
              if (!amount) return std::nullopt;
              r = x >> (*amount & 63);
              break;
            case Bin::AShr: {
              if (!amount) return std::nullopt;
              const i64 s = signed_of(bits, x);
              const u32 n = *amount & 63;
              // An arithmetic shift, written without shifting a negative number.
              r = s < 0 ? ~(~static_cast<u64>(s) >> n) : static_cast<u64>(s) >> n;
              break;
            }
            case Bin::UDiv:
              if (y == 0) return std::nullopt;
              r = x / y;
              break;
            case Bin::URem:
              if (y == 0) return std::nullopt;
              r = x % y;
              break;
            default:
              return std::nullopt;
          }
          return k(ty, bits, r);
        }
        const bool b0 = kb == u64{0}, a0 = ka == u64{0}, b1 = kb == u64{1}, a1 = ka == u64{1};
        if ((op == Bin::Add || op == Bin::Sub || op == Bin::Or || op == Bin::Xor || op == Bin::Shl ||
             op == Bin::LShr || op == Bin::AShr) &&
            b0)
          return a;
        if ((op == Bin::Add || op == Bin::Or || op == Bin::Xor) && a0) return b;
        if ((op == Bin::Mul || op == Bin::UDiv) && b1) return a;
        if (op == Bin::Mul && a1) return b;
        if ((op == Bin::Mul || op == Bin::And) && b0) return b;
        if ((op == Bin::Mul || op == Bin::And) && a0) return a;
        if (op == Bin::And && kb && *kb == all) return a;
        if (op == Bin::And && ka && *ka == all) return b;
        if (op == Bin::Or && kb && *kb == all) return b;
        if (op == Bin::Or && ka && *ka == all) return a;
        if ((op == Bin::And || op == Bin::Or) && a == b) return a;
        return std::nullopt;
      }
      case Op::Cmp: {
        const u8 p = static_cast<u8>(code);
        if (code <= pred::kTrue) {
          // Two float constants compare one way (`v_mul_legacy` asks
          // whether its constant factor is zero).
          if (a.kind != V::Const || b.kind != V::Const) return std::nullopt;
          const Const& cx = at(m.consts_, a.index).second;
          const Const& cy = at(m.consts_, b.index).second;
          if (cx.kind != Const::Float || cy.kind != Const::Float) return std::nullopt;
          const f32 x = std::bit_cast<f32>(static_cast<u32>(cx.value));
          const f32 y = std::bit_cast<f32>(static_cast<u32>(cy.value));
          const bool unordered = x != x || y != y;
          // Bits 0-2 of a predicate: equal, greater, less; bit 3: or
          // unordered.
          const bool holds = unordered ? (p & 8) != 0
                                       : ((p & 1) != 0 && x == y) || ((p & 2) != 0 && x > y) || ((p & 4) != 0 && x < y);
          return m.bool_const(holds);
        }
        if (!(code >= pred::kEq && code <= pred::kSle)) return std::nullopt;
        const auto holds = [p](u64 x, u64 y, u32 bits) {
          const i64 sx = signed_of(bits, x), sy = signed_of(bits, y);
          switch (p) {
            case pred::kEq:
              return x == y;
            case pred::kNe:
              return x != y;
            case pred::kIugt:
              return x > y;
            case pred::kIuge:
              return x >= y;
            case pred::kIult:
              return x < y;
            case pred::kIule:
              return x <= y;
            case pred::kSgt:
              return sx > sy;
            case pred::kSge:
              return sx >= sy;
            case pred::kSlt:
              return sx < sy;
            default:
              return sx <= sy;
          }
        };
        {
          const auto pa = int_k(a);
          const auto pb = int_k(b);
          if (pa && pb) return m.bool_const(holds(pa->second, pb->second, pa->first));
        }
        if (a == b) return m.bool_const(holds(0, 0, 32));
        // A bit widened and tested again is the bit.
        if (p == pred::kNe) {
          const auto pb = int_k(b);
          if (pb && pb->second == 0 && a.kind == V::Inst) {
            const Op& z = at(m.insts_, a.index).op;
            if (z.kind == Op::Cast && static_cast<Cast>(z.code) == Cast::ZExt) {
              const V x = z.a;
              if (type_of(x) == ty) return x;
            }
          }
        }
        return std::nullopt;
      }
      case Op::Select: {
        const V c = a;
        V t = b, f = c3;
        if (const auto kc = int_k(c)) return kc->second != 0 ? t : f;
        // Under the same condition an inner select is one of its operands
        // (two guarded writes of one register in a row).
        bool inner = false;
        while (t.kind == V::Inst) {
          const Op& o = at(m.insts_, t.index).op;
          if (!(o.kind == Op::Select && o.a == c)) break;
          t = o.b;
          inner = true;
        }
        while (f.kind == V::Inst) {
          const Op& o = at(m.insts_, f.index).op;
          if (!(o.kind == Op::Select && o.a == c)) break;
          f = o.c;
          inner = true;
        }
        if (t == f) return t;
        if (int_bits(ty) == std::optional<u32>(1)) {
          const auto kt = int_k(t);
          if (kt && kt->second == 1) {
            const auto kf = int_k(f);
            if (kf && kf->second == 0) return c;
          }
        }
        if (inner) {
          Op& o = m.insts_[i].op;
          o.a = c;
          o.b = t;
          o.c = f;
          changed = true;
        }
        return std::nullopt;
      }
      case Op::Cast: {
        const auto op = static_cast<Cast>(code);
        const V x = a;
        const Ty from = type_of(x);
        std::optional<std::pair<Cast, V>> through;
        if (x.kind == V::Inst) {
          const Op& o = at(m.insts_, x.index).op;
          if (o.kind == Op::Cast) through = std::pair{static_cast<Cast>(o.code), o.a};
        }
        switch (op) {
          case Cast::Bitcast: {
            if (from == ty) return x;
            // There and back: the bits are the same.
            if (through && through->first == Cast::Bitcast && type_of(through->second) == ty) return through->second;
            if (x.kind != V::Const) return std::nullopt;
            const bool to_float = at(m.types_, ty.id).kind == TypeDef::Float;
            const Const::Kind ck = at(m.consts_, x.index).second.kind;
            const i64 value = m.consts_[x.index].second.value;
            if (ck == Const::Int && to_float && int_bits(from) == std::optional<u32>(32))
              return m.f32_const(static_cast<u32>(static_cast<u64>(value)));
            if (ck == Const::Float && int_bits(ty) == std::optional<u32>(32))
              return m.int_const(ty, i64{static_cast<i32>(static_cast<u32>(static_cast<u64>(value)))});
            return std::nullopt;
          }
          case Cast::ZExt:
          case Cast::SExt:
          case Cast::Trunc: {
            const std::optional<u32> to = int_bits(ty);
            if (!to) return std::nullopt;
            if (const auto kx = int_k(x)) {
              const u64 kv = op == Cast::SExt ? static_cast<u64>(signed_of(kx->first, kx->second)) : kx->second;
              return k(ty, *to, kv);
            }
            // Widened and narrowed again.
            if (op == Cast::Trunc && through && (through->first == Cast::ZExt || through->first == Cast::SExt) &&
                type_of(through->second) == ty)
              return through->second;
            return std::nullopt;
          }
          default:
            return std::nullopt;
        }
      }
      default:
        return std::nullopt;
    }
  }

  // What kind of instruction `i` is for merging.
  [[nodiscard]] Effect class_of(const std::vector<Effect>& fx, u32 i) const {
    const Op& op = at(m.insts_, i).op;
    switch (op.kind) {
      case Op::Bin:
      case Op::Cast:
      case Op::Cmp:
      case Op::Select:
      case Op::Extract:
      case Op::Gep:
        return Effect::Pure;
      case Op::Load: {
        // A constant table reads the same whatever is stored.
        V base = op.a;
        if (op.a.kind == V::Inst) {
          const Op& g = at(m.insts_, op.a.index).op;
          if (g.kind == Op::Gep) base = g.a;
        }
        if (base.kind == V::Global && at(m.globals_, base.index).init.has_value()) return Effect::Pure;
        return Effect::Reads;
      }
      case Op::Store:
      case Op::AtomicRmw:
      case Op::CmpXchg:
        return Effect::Writes;
      case Op::Phi:
        return Effect::Lanes;
      case Op::Call:
        return at(fx, op.code);
    }
    return Effect::Writes;
  }

  // Whether the program holds a store to a buffer or an atomic (texture
  // stores change no buffer).
  [[nodiscard]] bool stores_to_buffers() const {
    std::vector<bool> is_store;
    is_store.reserve(m.funcs_.size());
    bool any = false;
    for (const Func& f : m.funcs_) {
      const std::string_view name = short_name(f.name);
      const bool s = name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic");
      is_store.push_back(s);
      any |= s;
    }
    if (!any) return false;
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.body) {
        const Op& op = at(m.insts_, i).op;
        if (op.kind == Op::Call && at(is_store, op.code)) return true;
      }
    }
    return false;
  }

  [[nodiscard]] FixedFuncs fixed_funcs() const {
    FixedFuncs ff;
    ff.buf_load.reserve(m.funcs_.size());
    for (usize idx = 0; idx < m.funcs_.size(); ++idx) {
      const std::string_view name = m.funcs_[idx].name;
      const std::string_view s = short_name(name);
      ff.buf_load.push_back(s.starts_with("rawBufferLoad") || s.starts_with("bufferLoad"));
      if (name == "dx.op.annotateHandle") {
        ff.annotate = static_cast<u32>(idx);
      } else if (name == "dx.op.createHandleFromBinding") {
        ff.binding = static_cast<u32>(idx);
      }
    }
    return ff;
  }

  // The arguments of the call `v` is, if it is a call of `expected_fn`.
  [[nodiscard]] const std::vector<V>* call_of(V v, std::optional<u32> expected_fn) const {
    if (!expected_fn) return nullptr;
    if (v.kind != V::Inst) return nullptr;
    const Op& op = at(m.insts_, v.index).op;
    if (op.kind != Op::Call) return nullptr;
    return op.code == *expected_fn ? &op.args : nullptr;
  }

  // kFixed: whether `i` reads a buffer the program cannot change: any buffer
  // read where the program stores to none (`every`), else a read of one of
  // the host's own tables, which no view of the title's lies in.
  [[nodiscard]] bool fixed_read(u32 i, bool every, const FixedFuncs& ff) const {
    const Op& op = at(m.insts_, i).op;
    if (op.kind != Op::Call) return false;
    if (!at(ff.buf_load, op.code)) return false;
    if (every) return true;
    // The handle's binding: (first, last, space, class), class 0 an SRV.
    if (op.args.size() < 2) return false;
    const std::vector<V>* annotated = call_of(op.args[1], ff.annotate);
    if (annotated == nullptr || annotated->size() < 2) return false;
    const std::vector<V>* made = call_of((*annotated)[1], ff.binding);
    if (made == nullptr || made->size() < 2) return false;
    const V bind = (*made)[1];
    if (bind.kind != V::Const) return false;
    const Const& agg = at(m.consts_, bind.index).second;
    if (agg.kind != Const::Aggregate) return false;
    const auto field = [&](usize n) -> std::optional<u64> {
      if (n >= agg.fields.size()) return std::nullopt;
      const Const& c = at(m.consts_, agg.fields[n]).second;
      if (c.kind != Const::Int) return std::nullopt;
      return static_cast<u64>(c.value) & 0xFFFF'FFFFull;
    };
    const std::optional<u64> f0 = field(0);
    if (!f0) return false;
    if (!(*f0 == kSlotTables || *f0 == kSlotShifts || *f0 == kSlotStrides)) return false;
    const std::optional<u64> f2 = field(2);
    if (!f2) return false;
    if (*f2 != u64{kRootCbvSpace}) return false;
    const std::optional<u64> f3 = field(3);
    if (!f3) return false;
    return *f3 == 0;
  }

  // kFold, kReuse, kFacts, kLoads and kFixed: one walk over the dominator
  // tree. Returns whether anything changed.
  bool merge(u32 passes) {
    if (m.blocks_.empty()) return false;
    const std::vector<Effect> fx = effects();
    const Tree tree = dominator_tree();
    std::optional<std::pair<bool, FixedFuncs>> fixed;
    if ((passes & kFixed) != 0) {
      const bool every = !stores_to_buffers();
      fixed.emplace(every, fixed_funcs());
    }
    std::vector<std::optional<V>> repl(m.insts_.size());
    bool changed = false;
    // Joins of one value: until none is left (one gone can leave another
    // with one value).
    if ((passes & kFold) != 0) {
      bool again = true;
      while (again) {
        again = false;
        for (const usize b : tree.order) {
          for (const u32 p : m.blocks_[b].phis) {
            if (at(repl, p).has_value()) continue;
            const Op& op = at(m.insts_, p).op;
            if (op.kind != Op::Phi) continue;
            std::optional<V> one;
            bool same = true;
            for (const auto& inc : op.incoming) {
              const V v = resolve(repl, inc.first);
              if (v == V::inst(p)) continue;
              if (!one) {
                one = v;
              } else if (*one != v) {
                same = false;
              }
            }
            if (same && one) {
              repl[p] = *one;
              again = true;
              changed = true;
            }
          }
        }
      }
    }
    // The values every path to the block being walked has computed (those
    // of the blocks above it in the tree, and its own so far).
    InstSet known;
    std::vector<std::pair<u64, u32>> known_undo;
    // The reads of the block being walked since its last store.
    InstSet read;
    Facts facts;
    facts.bits.assign(m.insts_.size(), 0);
    std::map<std::vector<std::pair<usize, V>>, V> joins;
    const V yes = m.bool_const(true);
    const V no = m.bool_const(false);
    struct Step {
      bool enter = true;
      usize b = 0;
      usize known_mark = 0, bits_mark = 0, cmp_mark = 0;
    };
    std::vector<Step> steps{Step{true, 0, 0, 0, 0}};
    const auto known_bit = [&](V v) {
      if (v.kind != V::Inst) return v;
      const u8 bit = at(facts.bits, v.index);
      return bit == 2 ? yes : bit == 1 ? no : v;
    };
    while (!steps.empty()) {
      const Step step = steps.back();
      steps.pop_back();
      if (!step.enter) {
        for (usize n = step.known_mark; n < known_undo.size(); ++n) known.remove(known_undo[n].first, known_undo[n].second);
        known_undo.resize(step.known_mark);
        for (usize n = step.bits_mark; n < facts.bits_undo.size(); ++n) at(facts.bits, facts.bits_undo[n]) = 0;
        facts.bits_undo.resize(step.bits_mark);
        for (usize n = step.cmp_mark; n < facts.compares_undo.size(); ++n) facts.compares.erase(facts.compares_undo[n]);
        facts.compares_undo.resize(step.cmp_mark);
        continue;
      }
      const usize b = step.b;
      const usize known_mark = known_undo.size();
      const usize bits_mark = facts.bits_undo.size();
      const usize cmp_mark = facts.compares_undo.size();
      // Reached from one block alone, by one side of its branch: the
      // condition is that side's, here and in every block below.
      if ((passes & kFacts) != 0 && at(tree.preds, b).size() == 1) {
        const std::optional<Term>& term = at(m.blocks_, tree.preds[b][0]).term;
        if (term && term->kind == Term::CondBr && term->taken != term->other) {
          const V c = resolve(repl, term->cond);
          learn(c, b == term->taken, facts, 8);
        }
      }
      const bool has_bits = !facts.bits_undo.empty();
      read.clear();
      // Two joins of the same values from the same blocks are one.
      if ((passes & kReuse) != 0 && at(m.blocks_, b).phis.size() > 1) {
        joins.clear();
        for (const u32 p : m.blocks_[b].phis) {
          if (at(repl, p).has_value()) continue;
          const Ty ty = at(m.insts_, p).ty;
          const Op& op = m.insts_[p].op;
          if (op.kind != Op::Phi) continue;
          std::vector<std::pair<usize, V>> key;
          key.reserve(op.incoming.size() + 1);
          for (const auto& [v, from] : op.incoming) key.emplace_back(from, resolve(repl, v));
          std::sort(key.begin(), key.end());
          // The type too: an undefined value of one type is not that of
          // another.
          key.emplace_back(usize{ty.id}, V::global(0xFFFF'FFFF));
          const auto [it, fresh] = joins.try_emplace(std::move(key), V::inst(p));
          if (!fresh) {
            repl[p] = it->second;
            changed = true;
          }
        }
      }
      std::vector<u32> body = std::move(at(m.blocks_, b).body);
      m.blocks_[b].body.clear();
      std::vector<u32> kept;
      kept.reserve(body.size());
      for (const u32 i : body) {
        map_operands(at(m.insts_, i).op, [&](V& v) {
          const V r = resolve(repl, v);
          if (!has_bits) {
            v = r;
            return;
          }
          const V bit = known_bit(r);
          changed |= bit != r;
          v = bit;
        });
        if (!facts.compares.empty() && m.insts_[i].op.kind == Op::Cmp) {
          const Op& op = m.insts_[i].op;
          const auto it = facts.compares.find(CompareKey{static_cast<u8>(op.code), op.a, op.b});
          if (it != facts.compares.end()) {
            at(repl, i) = it->second ? yes : no;
            changed = true;
            continue;
          }
        }
        if ((passes & kFold) != 0) {
          if (const std::optional<V> v = simplify(i, changed)) {
            at(repl, i) = *v;
            changed = true;
            continue;
          }
        }
        const Effect cls = class_of(fx, i);
        bool unchanging = false;
        if (cls == Effect::Pure) {
          unchanging = (passes & kReuse) != 0;
        } else if (cls == Effect::Reads) {
          unchanging = fixed.has_value() && fixed_read(i, fixed->first, fixed->second);
        }
        if (unchanging) {
          const Lookup l = known.get_or_insert(m.insts_, m.types_, i);
          if (l.kind == Lookup::Hit) {
            at(repl, i) = l.first;
            changed = true;
            continue;
          }
          if (l.kind == Lookup::Inserted) known_undo.emplace_back(l.hash, i);
        }
        // Reads of memory, and wave operations (the same lanes run the
        // whole block): the block's own earlier one.
        if ((passes & kLoads) != 0 && (cls == Effect::Reads || cls == Effect::Lanes)) {
          const Lookup l = read.get_or_insert(m.insts_, m.types_, i);
          if (l.kind == Lookup::Hit) {
            at(repl, i) = l.first;
            changed = true;
            continue;
          }
        }
        if (cls == Effect::Writes) read.clear();
        kept.push_back(i);
      }
      m.blocks_[b].body = std::move(kept);
      if (std::optional<Term>& term = m.blocks_[b].term; term && term->kind == Term::CondBr) {
        V c = resolve(repl, term->cond);
        if (has_bits) c = known_bit(c);
        term->cond = c;
      }
      steps.push_back(Step{false, 0, known_mark, bits_mark, cmp_mark});
      const std::vector<usize>& children = tree.children[b];
      for (usize n = children.size(); n-- > 0;) steps.push_back(Step{true, children[n], 0, 0, 0});
    }
    if (!changed) return false;
    // Everything that read a replaced value reads its replacement (joins
    // read values from blocks walked after them).
    for (Block& blk : m.blocks_) {
      retain(blk.phis, [&](u32 p) { return !at(repl, p).has_value(); });
      if (blk.term && blk.term->kind == Term::CondBr) blk.term->cond = resolve(repl, blk.term->cond);
    }
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) map_operands(at(m.insts_, i).op, [&](V& v) { v = resolve(repl, v); });
      for (const u32 i : blk.body) map_operands(at(m.insts_, i).op, [&](V& v) { v = resolve(repl, v); });
    }
    return true;
  }

  // kFold: a branch on a constant goes one way. The side not taken loses
  // the branching block's values at its joins, and so do the joins of
  // blocks that nothing reaches any more. Returns whether a branch changed.
  bool prune() {
    bool changed = false;
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      const std::optional<Term> term = m.blocks_[b].term;
      if (!term || term->kind != Term::CondBr) continue;
      const usize t = term->taken, f = term->other;
      // Both sides one block: two edges into it, left as they are.
      if (t == f) continue;
      const auto kc = int_k(term->cond);
      if (!kc) continue;
      const usize taken = kc->second != 0 ? t : f;
      const usize other = kc->second != 0 ? f : t;
      m.blocks_[b].term = Term::br(taken);
      changed = true;
      for (usize n = 0; n < at(m.blocks_, other).phis.size(); ++n) {
        const u32 p = m.blocks_[other].phis[n];
        Op& op = at(m.insts_, p).op;
        if (op.kind == Op::Phi) retain(op.incoming, [&](const std::pair<V, usize>& x) { return x.second != b; });
      }
    }
    if (!changed) return false;
    const std::vector<bool> live_blocks = reached();
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      for (const u32 p : m.blocks_[b].phis) {
        Op& op = at(m.insts_, p).op;
        if (op.kind == Op::Phi)
          retain(op.incoming, [&](const std::pair<V, usize>& x) -> bool { return at(live_blocks, x.second); });
      }
    }
    return true;
  }

  // Whether instruction `i` must stay whatever reads it.
  [[nodiscard]] bool has_effect(const std::vector<Effect>& fx, u32 i) const {
    const Op& op = at(m.insts_, i).op;
    switch (op.kind) {
      case Op::Store:
      case Op::AtomicRmw:
      case Op::CmpXchg:
        return true;
      case Op::Call:
        return at(fx, op.code) == Effect::Writes;
      default:
        return false;
    }
  }

  // kDead: keeps the instructions with an effect, the branch conditions,
  // and what they read, transitively; the rest leave their blocks. Blocks
  // no branch reaches are emptied (they are not written).
  void drop_dead() {
    const std::vector<Effect> fx = effects();
    const std::vector<bool> live_blocks = reached();
    std::vector<bool> live(m.insts_.size(), false);
    std::vector<u32> work;
    const auto mark = [&](V v) {
      if (v.kind == V::Inst && !at(live, v.index)) {
        live[v.index] = true;
        work.push_back(v.index);
      }
    };
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      const Block& blk = m.blocks_[b];
      for (const u32 i : blk.body)
        if (has_effect(fx, i)) mark(V::inst(i));
      if (blk.term && blk.term->kind == Term::CondBr) mark(blk.term->cond);
    }
    while (!work.empty()) {
      const u32 i = work.back();
      work.pop_back();
      for_each_operand(m.insts_[i].op, [&](V v) { mark(v); });
    }
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      Block& blk = m.blocks_[b];
      if (live_blocks[b]) {
        retain(blk.body, [&](u32 i) -> bool { return at(live, i); });
        retain(blk.phis, [&](u32 i) -> bool { return at(live, i); });
      } else {
        blk.body.clear();
        blk.phis.clear();
      }
    }
    drop_unused_functions();
    drop_unused_tables();
  }

  // See opt::Usage: over the blocks reached from the entry.
  [[nodiscard]] Usage usage() const {
    Usage u;
    const std::vector<bool> live_blocks = reached();
    const auto use_type = [&](Ty ty) {
      const TypeDef& d = at(m.types_, ty.id);
      u.int64 |= d.kind == TypeDef::Int && d.n == 64;
      u.native16 |= d.kind == TypeDef::Half || (d.kind == TypeDef::Int && d.n == 16);
    };
    std::vector<UsageCall> call_kind;
    call_kind.reserve(m.funcs_.size());
    std::optional<u32> annotate_id;
    for (usize idx = 0; idx < m.funcs_.size(); ++idx) {
      const std::string_view full = m.funcs_[idx].name;
      if (full == "dx.op.annotateHandle") annotate_id = static_cast<u32>(idx);
      const std::string_view name = short_name(full);
      UsageCall kind = UsageCall::Other;
      if (name.starts_with("wave") || name.starts_with("quad")) {
        kind = UsageCall::Wave;
      } else if (name == "createHandleFromHeap") {
        kind = UsageCall::Heap;
      } else if (name.starts_with("atomic") && name.ends_with(".i64")) {
        kind = UsageCall::Atomic64;
      } else if (name.starts_with("textureLoad") || name.starts_with("bufferLoad")) {
        kind = UsageCall::TypedLoad;
      }
      call_kind.push_back(kind);
    }
    // The first field of a handle's annotation: its kind, with the UAV bit;
    // the second: the component type and count.
    const auto annotation = [&](V h) -> std::optional<std::pair<i64, i64>> {
      const std::vector<V>* args = call_of(h, annotate_id);
      if (args == nullptr || args->size() < 3) return std::nullopt;
      const V props = (*args)[2];
      if (props.kind != V::Const) return std::nullopt;
      const Const& agg = at(m.consts_, props.index).second;
      if (agg.kind != Const::Aggregate) return std::nullopt;
      const Const& kind = at(m.consts_, at(agg.fields, 0)).second;
      const Const& components = at(m.consts_, at(agg.fields, 1)).second;
      if (kind.kind == Const::Int && components.kind == Const::Int) return std::pair{kind.value, components.value};
      return std::nullopt;
    };
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      const Block& blk = m.blocks_[b];
      const auto visit = [&](u32 i) {
        const Inst& inst = at(m.insts_, i);
        use_type(inst.ty);
        for_each_operand(inst.op, [&](V v) { use_type(type_of(v)); });
        if (inst.op.kind != Op::Call) return;
        const std::vector<V>& args = inst.op.args;
        switch (at(call_kind, inst.op.code)) {
          case UsageCall::Wave:
            u.wave_ops = true;
            break;
          case UsageCall::Heap: {
            const auto s = args.size() > 2 ? int_k(args[2]) : std::nullopt;
            if (s && s->second == 0) {
              u.heap_views = true;
            } else {
              u.heap_samplers = true;
            }
            break;
          }
          case UsageCall::Atomic64:
            u.atomic64 = true;
            break;
          case UsageCall::TypedLoad: {
            const auto a = args.size() > 1 ? annotation(args[1]) : std::nullopt;
            u.typed_uav_loads |= !a || ((a->first & 0x1000) != 0 && ((a->second >> 8) & 0xff) > 1);
            break;
          }
          case UsageCall::Other:
            break;
        }
      };
      for (const u32 i : blk.phis) visit(i);
      for (const u32 i : blk.body) visit(i);
    }
    return u;
  }

  // A constant table no remaining load reads leaves the module (the
  // validator refuses an internal declaration nothing uses). Shared memory
  // stays declared whether it is read or not.
  void drop_unused_tables() {
    std::vector<bool> used;
    used.reserve(m.globals_.size());
    for (const Global& g : m.globals_) used.push_back(!g.init.has_value());
    const auto all = [&] { return std::find(used.begin(), used.end(), false) == used.end(); };
    if (all()) return;
    const auto note = [&](V v) {
      if (v.kind == V::Global) at(used, v.index) = true;
    };
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) for_each_operand(at(m.insts_, i).op, note);
      for (const u32 i : blk.body) for_each_operand(at(m.insts_, i).op, note);
    }
    for (const MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Global) at(used, md.value.index) = true;
    if (all()) return;
    std::vector<u32> to(used.size(), 0xFFFF'FFFF);
    u32 next = 0;
    for (usize old = 0; old < used.size(); ++old)
      if (used[old]) to[old] = next++;
    usize old = 0;
    retain(m.globals_, [&](const Global&) {
      old += 1;
      return static_cast<bool>(used[old - 1]);
    });
    const auto renumber = [&](V& v) {
      if (v.kind == V::Global && at(used, v.index)) v = V::global(to[v.index]);
    };
    for (Inst& inst : m.insts_) map_operands(inst.op, renumber);
    for (MdDef& md : m.mds_)
      if (md.kind == MdDef::Value) renumber(md.value);
  }

  // Declarations no remaining call names leave the module (the validator
  // refuses an external function nothing uses); the others keep their
  // order, so `main` stays function 0.
  void drop_unused_functions() {
    std::vector<bool> used;
    used.reserve(m.funcs_.size());
    for (const Func& f : m.funcs_) used.push_back(f.body);
    const auto note = [&](u32 i) {
      const Op& op = at(m.insts_, i).op;
      if (op.kind == Op::Call) at(used, op.code) = true;
    };
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) note(i);
      for (const u32 i : blk.body) note(i);
    }
    for (const MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Func) at(used, md.value.index) = true;
    if (std::find(used.begin(), used.end(), false) == used.end()) return;
    std::vector<u32> to(used.size(), 0xFFFF'FFFF);
    u32 next = 0;
    for (usize old = 0; old < used.size(); ++old)
      if (used[old]) to[old] = next++;
    usize old = 0;
    retain(m.funcs_, [&](const Func&) {
      old += 1;
      return static_cast<bool>(used[old - 1]);
    });
    m.func_ids_.clear();
    for (usize i = 0; i < m.funcs_.size(); ++i) m.func_ids_.insert_or_assign(m.funcs_[i].name, static_cast<u32>(i));
    // Instructions that left their block keep a stale number: nothing reads
    // them again.
    for (Inst& inst : m.insts_)
      if (inst.op.kind == Op::Call && at(used, inst.op.code)) inst.op.code = to[inst.op.code];
    for (MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Func) md.value = V::func(at(to, md.value.index));
  }

  bool remap(std::span<const u32> ids, bool pixel) {
    // Only vertex stores may disappear. An actual read of an omitted
    // input invalidates the whole specialization, even in a dead block.
    for (auto& block : m.blocks_) {
      usize kept = 0;
      for (const auto index : block.body) {
        auto& op = m.insts_[index].op;
        if (op.kind == Op::Call) {
          const auto name = short_name(m.funcs_[op.code].name);
          const bool matches = pixel ? name.starts_with("loadInput.") || name.starts_with("attributeAtVertex.")
                                     : name.starts_with("storeVertexOutput.");
          if (matches) {
            if (op.args.size() < 2) return false;
            const auto old = int_k(op.args[1]);
            if (!old || old->second >= ids.size()) return false;
            const u32 next = ids[static_cast<usize>(old->second)];
            if (next == kOmitted) {
              if (pixel) return false;
              continue;
            }
            op.args[1] = m.i32_const(next);
          }
        }
        block.body[kept++] = index;
      }
      block.body.resize(kept);
    }
    return !m.failed();
  }

  // Runs the clean-up passes named in `passes`.
  void optimise(u32 passes) {
    if ((passes & (kFold | kReuse | kFacts | kLoads | kFixed)) != 0) {
      // Values merged in one round can make two joins the same in the next
      // (a loop's registers that only go round), and a branch that goes one
      // way leaves blocks with one way in.
      for (int round = 0; round < 4; ++round) {
        bool changed = merge(passes);
        if ((passes & kFold) != 0) changed |= prune();
        if (!changed) break;
      }
    }
    if ((passes & kDead) != 0) drop_dead();
  }
};

bool remap_signature(Module& m, std::span<const u32> ids, bool pixel) {
  return !m.failed() && Optimiser{m}.remap(ids, pixel);
}

void Module::optimise(u32 passes) {
  if (failed_) return;
  try {
    Optimiser{*this}.optimise(passes);
  } catch (const OptPanic&) {
    fail();
  }
}

opt::Usage Module::usage() const {
  if (failed_) return {};
  try {
    // (reads only; the cast serves the passes' shared helper)
    return Optimiser{const_cast<Module&>(*this)}.usage();
  } catch (const OptPanic&) {
    fail();
    return {};
  }
}

std::optional<std::pair<u32, u64>> Module::int_k(V v) const {
  if (v.kind != V::Const) return std::nullopt;
  if (v.index >= consts_.size()) {
    fail();
    return std::nullopt;
  }
  const auto& [of, c] = consts_[v.index];
  if (c.kind != Const::Int) return std::nullopt;
  const TypeDef* d = type_def(of);
  if (d == nullptr) {
    fail();
    return std::nullopt;
  }
  if (d->kind != TypeDef::Int) return std::nullopt;
  return std::pair{d->n, static_cast<u64>(c.value) & mask(d->n)};
}

}  // namespace larp::shader::emit::bitcode
