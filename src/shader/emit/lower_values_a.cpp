// The lowering's values (emit/lower.rs, `impl Lower`, `operand` to `steady`):
// operands and float sources, the float helpers, lane booleans, the console's
// lanes in host waves, guards, and the branches a stripped form left out.
#include <algorithm>  // (before lower_impl.h, whose Walked sorts)

#include "lower_impl.h"
#include "larp/shader/emit/compact_half.h"

#include <bit>

namespace larp::shader::emit::lower {

namespace {

using gfx10::Operand;
using structure::Atom;
using structure::Bool;

// `x.div_ceil(y)` (the Rust panics on a zero `y`).
[[nodiscard]] u32 div_ceil(u32 x, u32 y) {
  if (y == 0) panic("attempt to divide by zero");
  return x / y + (x % y != 0 ? 1 : 0);
}

// The product of a group's thread counts, wrapping as the Rust's release build.
[[nodiscard]] u32 group_size(const std::optional<std::array<u32, 3>>& threads) {
  if (!threads) return 0;
  u32 n = 1;
  for (const u32 t : *threads) n *= t;
  return n;
}

}  // namespace

V Lower::operand(const ir::Inst& inst, const gfx10::Operand& op) {
  switch (op.kind) {
    case Operand::Scalar: {
      if (op.code == gfx10::kNull) return s_.m.i32_const(0);
      const ir::Value v = some_or(inst.read(ir::Reg::s(op.code)), "an unread operand");
      return i32_of(v);
    }
    case Operand::Vector: {
      const ir::Value v = some_or(inst.read(ir::Reg::v(op.code)), "an unread operand");
      return i32_of(v);
    }
    case Operand::Const: {
      const std::optional<u32> x = resource::inline_constant(op.code);
      if (!x) fail("a special operand (vccz, execz, scc, lds_direct)");
      return s_.m.i32_const(*x);
    }
    case Operand::Literal:
      return s_.m.i32_const(op.literal);
    case Operand::Attr:
      break;
  }
  fail("an attribute operand");
}

// An operand read as f16 data: GFX10 puts an inline f16 constant in
// the low half of the operand (upstream PR #637, checked there against
// the instruction encodings; the half-and-half reading taken from PR
// #458 gave the high half the constant too).
V Lower::f16_operand(const ir::Inst& inst, const gfx10::Operand& op) {
  if (op.kind == Operand::Const && op.code >= 240 && op.code <= 248) return s_.m.i32_const(inline_f16(op.code));
  return operand(inst, op);
}

V Lower::as_float(V x) { return s_.m.cast(cur_, Cast::Bitcast, x, s_.t.f32); }

V Lower::as_int(V f) { return s_.m.cast(cur_, Cast::Bitcast, f, s_.t.i32); }

// The SDWA operand selection of source `k`: a byte or word of the
// dword, zero- or sign-extended (none: the whole dword).
std::optional<std::pair<u8, bool>> Lower::sdwa_src(const ir::Inst& inst, usize k) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) return std::nullopt;
  if (!v->sdwa) return std::nullopt;
  const gfx10::Sdwa& s = *v->sdwa;
  if (k >= s.src_sel.size()) return std::nullopt;
  const u8 sel = s.src_sel[k];
  const bool sext = (s.sext >> k & 1) != 0;
  if (sel < 6) return std::pair{sel, sext};
  return std::nullopt;
}

// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
V Lower::select_bits(V x, u8 sel, bool sext) {
  const usize c = cur_;
  u8 width, at;
  if (sel < 4) {
    width = 8;
    at = static_cast<u8>(8 * sel);
  } else {
    width = 16;
    at = static_cast<u8>(16 * (sel - 4));
  }
  const V left = s_.m.i32_const(u32{static_cast<u8>(32 - width - at)});
  const V t = s_.m.bin(c, Bin::Shl, x, left);
  const V right = s_.m.i32_const(32 - u32{width});
  const Bin op = sext ? Bin::AShr : Bin::LShr;
  return s_.m.bin(c, op, t, right);
}

// A float source with its abs/neg modifiers.
V Lower::fsrc(const ir::Inst& inst, usize k) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) panic("unreachable");
  if (k >= v->src.size()) fail("a missing operand");
  const Operand op = v->src[k];
  const auto selected = sdwa_src(inst, k);
  V f;
  if (selected) {
    const auto [sel, sext] = *selected;
    V x = operand(inst, op);
    x = select_bits(x, sel, sext);
    f = as_float(x);
  } else if (k == 0 && src0_) {
    const V x = *src0_;
    f = as_float(x);
  } else if ((op.kind == Operand::Vector || op.kind == Operand::Scalar) &&
             !(op.kind == Operand::Scalar && op.code == gfx10::kNull)) {
    const ir::Reg r = op.kind == Operand::Vector ? ir::Reg::v(op.code) : ir::Reg::s(op.code);
    const ir::Value val = some_or(inst.read(r), "an unread operand");
    if (const auto it = floats_.find(val); it != floats_.end()) {
      f = it->second;
    } else {
      const V x = i32_of(val);
      f = as_float(x);
    }
  } else {
    const V x = operand(inst, op);
    f = as_float(x);
  }
  if ((v->abs >> k & 1) != 0) f = unary(6, f);
  if ((v->neg >> k & 1) != 0) {
    const V z = s_.m.f32_const(0x8000'0000);
    f = s_.m.bin(cur_, Bin::Sub, z, f);
  }
  return f;
}

// Whether `fsrc` reads sources `j` and `k` of `inst` as one value: the
// same operand with the same selection and modifiers, neither replaced by
// another lane's value (`src0_`).
bool Lower::same_fsrc(const ir::Inst& inst, usize j, usize k) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) return false;
  const auto replaced = [&](usize i) { return i == 0 && src0_.has_value(); };
  const auto modifiers = [&](usize i) { return std::pair{v->abs >> i & 1, v->neg >> i & 1}; };
  const auto get = [&](usize i) -> std::optional<Operand> {
    return i < v->src.size() ? std::optional<Operand>(v->src[i]) : std::nullopt;
  };
  return get(j).has_value() && get(j) == get(k) && !replaced(j) && !replaced(k) &&
         sdwa_src(inst, j) == sdwa_src(inst, k) && modifiers(j) == modifiers(k);
}

V Lower::src(const ir::Inst& inst, usize k) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) panic("unreachable");
  if (k >= v->src.size()) fail("a missing operand");
  const Operand op = v->src[k];
  if ((v->abs >> k & 1) != 0 || (v->neg >> k & 1) != 0) fail("integer operand modifiers");
  if (src0_ && k == 0) return *src0_;
  const V x = operand(inst, op);
  if (const auto s = sdwa_src(inst, k)) return select_bits(x, s->first, s->second);
  return x;
}

V Lower::unary(u32 op, V f) { return s_.op(cur_, "unary.f32", Attr::ReadNone, s_.t.f32, op, {f}); }

V Lower::binary(u32 op, V a, V b) { return s_.op(cur_, "binary.f32", Attr::ReadNone, s_.t.f32, op, {a, b}); }

// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
// the compare and select DXIL specifies gives either zero.
V Lower::max_min(bool max, V a, V b) {
  const usize c = cur_;
  const V r = binary(max ? 35 : 36, a, b);
  // tools/minmax_probe checks both zero orders through both paths.
  // DXIL alone makes no such guarantee on other hosts.
  if (x_.options.fast_minmax && host_nvidia()) return r;
  const V ia = as_int(a);
  const V ib = as_int(b);
  V either = s_.m.bin(c, Bin::Or, ia, ib);
  const V magnitude = s_.m.i32_const(0x7FFF'FFFF);
  either = s_.m.bin(c, Bin::And, either, magnitude);
  const V zero = s_.m.i32_const(0);
  const V zeros = s_.m.cmp(c, pred::kEq, either, zero);
  // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
  const Bin op = max ? Bin::And : Bin::Or;
  const V sign = s_.m.bin(c, op, ia, ib);
  const V signed_ = as_float(sign);
  return s_.m.select(c, zeros, signed_, r);
}

V Lower::fmad(V a, V b, V c) { return s_.op(cur_, "tertiary.f32", Attr::ReadNone, s_.t.f32, 46, {a, b, c}); }

// Whether a rounding to a whole number (kRcpQuantizers) reads the reciprocal `inst`
// writes after at most kRcpQuantDepth float multiplies or adds (kRcpCarriers);
// moves, selects and phis count none. Only there is a quotient one ULP off a whole step
// off (the title's `ceil(w * rcp(w / 2))`); elsewhere it stays one ULP, which is not worth
// rcp_rounded's cost in every shader. (Neo patch upstream/0101.)
// shortcut: not followed, so left one ULP off where the host is: float compares
// (`x * rcp(y) >= k` steps as `ceil` does), two carriers or more before the rounding, a
// clamp (`v_med3_f32`) before it, the reciprocal as `v_mac`/`v_fmac`'s accumulator, and a
// select with a modifier on either input.
// (The Rust's HashMap of best depths is a map here: the answer does not depend on the
// order, a value is walked again only at a smaller depth.)
bool Lower::rcp_quantized(const ir::Inst& inst) {
  const ir::Program& p = x_.p;
  const Readers& r = readers_;
  std::map<ir::Value, u32> best;
  std::vector<std::pair<ir::Value, u32>> work;
  for (const auto& wr : inst.writes) {
    if (wr.first.is_v()) work.emplace_back(wr.second, 0);
  }
  const auto listed = [](std::string_view name, std::span<const std::string_view> list) {
    return std::find(list.begin(), list.end(), name) != list.end();
  };
  while (!work.empty()) {
    const auto [val, depth] = work.back();
    work.pop_back();
    if (const auto at = best.find(val); at != best.end() && at->second <= depth) continue;
    best.insert_or_assign(val, depth);
    if (const auto phis = r.phis.find(val); phis != r.phis.end()) {
      for (const ir::Value phi : phis->second) work.emplace_back(phi, depth);
    }
    const auto insts = r.insts.find(val);
    if (insts == r.insts.end()) continue;
    for (const auto& [b, i] : insts->second) {
      const ir::Inst& u = p.blocks[b].insts[i];
      const std::vector<ir::Reg> operands = ir::operand_reads(p, u);
      std::vector<ir::Reg> regs;
      for (const auto& rd : u.reads) {
        if (rd.second == val && std::find(operands.begin(), operands.end(), rd.first) != operands.end()) {
          regs.push_back(rd.first);
        }
      }
      if (regs.empty()) continue;
      if (listed(u.name(), kRcpQuantizers)) return true;
      u32 next = 0;
      if (is_type_neutral_passthrough(u, regs)) {
        next = depth;
      } else if (listed(u.name(), kRcpCarriers) && depth < kRcpQuantDepth) {
        next = depth + 1;
      } else {
        continue;
      }
      for (const auto& [wr, w] : u.writes) {
        if (wr.is_v() || wr.is_s()) work.emplace_back(w, next);
      }
    }
  }
  return false;
}

// `r`, the host's quotient `1 / a` (within a few ULP), moved to the reciprocal rounded
// to nearest (lower.rs `rcp_rounded`, which says how). `a` outside exponents 1..=251
// keeps the quotient as it is. (Neo patch upstream/0101.)
V Lower::rcp_rounded(V a, V r) {
  const usize c = cur_;
  const auto k = [&](u32 v) { return s_.m.i32_const(v); };
  const V ab = as_int(a);
  const V r0 = as_int(r);
  const V frac = k(0x7F'FFFF);
  const V hidden = k(0x80'0000);
  const V zero = k(0);
  const V one = k(1);
  const V k23 = k(23);
  const V k255 = k(255);
  V ma = s_.m.bin(c, Bin::And, ab, frac);
  ma = s_.m.bin(c, Bin::Or, ma, hidden);
  V e = s_.m.bin(c, Bin::LShr, ab, k23);
  e = s_.m.bin(c, Bin::And, e, k255);
  const V e1 = s_.m.bin(c, Bin::Sub, e, one);
  const V top = k(kRcpExpMax - 1);
  const V normal = s_.m.cmp(c, pred::kIule, e1, top);
  V mr = s_.m.bin(c, Bin::And, r0, frac);
  mr = s_.m.bin(c, Bin::Or, mr, hidden);
  V d = s_.m.bin(c, Bin::Mul, ma, mr);
  // `1 / ma` = |r| * 2^(e - 127) * 2^-23; `a`'s exponent bits as a float are 2^(e - 127)
  const V abs = k(0x7FFF'FFFF);
  const V exp = k(0x7F80'0000);
  V inv = s_.m.bin(c, Bin::And, r0, abs);
  inv = as_float(inv);
  V scale = s_.m.bin(c, Bin::And, ab, exp);
  scale = as_float(scale);
  inv = s_.m.bin(c, Bin::Mul, inv, scale);
  const V ulp = s_.m.f32_const(0x3400'0000);
  inv = s_.m.bin(c, Bin::Mul, inv, ulp);
  const V df = s_.m.cast(c, Cast::SiToFp, d, s_.t.f32);
  V off = s_.m.bin(c, Bin::Mul, df, inv);
  off = unary(26, off);
  off = s_.m.cast(c, Cast::FpToSi, off, s_.t.i32);
  V rb = s_.m.bin(c, Bin::Sub, r0, off);
  mr = s_.m.bin(c, Bin::And, rb, frac);
  mr = s_.m.bin(c, Bin::Or, mr, hidden);
  d = s_.m.bin(c, Bin::Mul, ma, mr);
  const V d2 = s_.m.bin(c, Bin::Shl, d, one);
  const V nma = s_.m.bin(c, Bin::Sub, zero, ma);
  const V high = s_.m.cmp(c, pred::kSgt, d2, ma);
  const V down = s_.m.select(c, high, one, zero);
  rb = s_.m.bin(c, Bin::Sub, rb, down);
  const V low = s_.m.cmp(c, pred::kSlt, d2, nma);
  const V up = s_.m.select(c, low, one, zero);
  rb = s_.m.bin(c, Bin::Add, rb, up);
  rb = s_.m.select(c, normal, rb, r0);
  return as_float(rb);
}

// `f` narrowed to an f16 in the low bits as the console's 16-bit float results are:
// rounded as MODE's field for them says at this point (`round16`), toward zero
// where the program set that (the title does around its 16-bit interpolation), else
// to nearest even (`f16_bits`). (`f` is an f32 result of halves here;
// rounding it again to 16 bits gives the rounding of the exact result, 24 bits being
// more than twice 11 and two.)
// shortcut: rounding toward +-infinity, or a mode not known at this point (paths that
// set it differently join, or a write of a register), rounds to nearest even; the
// title has neither.
V Lower::f16_narrow(V f) {
  const bool rtz = mode16_ == std::optional<u8>(u8{3});
  return f16_bits(f, rtz);
}

// `f` as an f16 in the low bits, rounded toward zero (`rtz`) or to nearest even, on
// the bits: the host's own conversion rounds as it likes (D3D lets `f32tof16` round
// toward zero; NVIDIA's, AMD's and WARP's do). f32 denormals read as zero (they round
// to a zero either way); an overflow is infinity to nearest, the largest half toward
// zero; a NaN keeps the top of its payload, quieted (as RDNA2 converts).
V Lower::f16_bits(V f, bool rtz) {
  const usize c = cur_;
  const V x = as_int(f);
  const auto k = [&](u32 v) { return s_.m.i32_const(v); };
  // On the tested NVIDIA device the native cast rounds to nearest
  // even, while the legacy conversion rounds toward zero. Keep all
  // intermediate arithmetic in f32. Preserve NaN sign and payload
  // explicitly since neither hardware path promises those bits.
  if (x_.options.convert_half && x_.options.supports_f16 && host_nvidia()) {
    auto& m = s_.m;
    V converted;
    if (rtz) {
      converted = s_.op(c, "legacyF32ToF16", Attr::ReadNone, s_.t.i32, 130, {f});
    } else {
      s_.flags |= flags::kNative16;
      const V half = m.cast(c, Cast::FpTrunc, f, m.half_ty());
      const V bits = m.cast(c, Cast::Bitcast, half, m.int_ty(16));
      converted = m.cast(c, Cast::ZExt, bits, s_.t.i32);
    }
    const V mag = m.bin(c, Bin::And, x, k(0x7fff'ffff));
    const V nan = m.cmp(c, pred::kIugt, mag, k(0x7f80'0000));
    const V sign = m.bin(c, Bin::And, m.bin(c, Bin::LShr, x, k(16)), k(0x8000));
    const V payload = m.bin(c, Bin::And, m.bin(c, Bin::LShr, x, k(13)), k(0x3ff));
    const V quiet = m.bin(c, Bin::Or, m.bin(c, Bin::Or, sign, payload), k(0x7e00));
    return m.select(c, nan, quiet, converted);
  }
  if (x_.options.compact_half) {
    return compact_half_bits(x, rtz, k,
        [&](Bin op, V a, V b) { return s_.m.bin(c, op, a, b); },
        [&](V a, V b, V yes, V no) { return s_.m.select(c, s_.m.cmp(c, pred::kIugt, a, b), yes, no); });
  }
  const V k13 = k(13);
  const V k16 = k(16);
  const V k31 = k(31);
  const V t = s_.m.bin(c, Bin::LShr, x, k16);
  V m = k(0x8000);
  const V sign = s_.m.bin(c, Bin::And, t, m);
  m = k(0x7FFF'FFFF);
  const V a = s_.m.bin(c, Bin::And, x, m);
  // Normal halves: the exponent rebased, the mantissa rounded.
  const V bias = k(0x3800'0000);
  const V rebased = s_.m.bin(c, Bin::Sub, a, bias);
  V normal;
  if (rtz) {
    normal = s_.m.bin(c, Bin::LShr, rebased, k13);
  } else {
    const V one = k(1);
    V lsb = s_.m.bin(c, Bin::LShr, rebased, k13);
    lsb = s_.m.bin(c, Bin::And, lsb, one);
    const V half = k(0xFFF);
    V up = s_.m.bin(c, Bin::Add, rebased, half);
    up = s_.m.bin(c, Bin::Add, up, lsb);
    normal = s_.m.bin(c, Bin::LShr, up, k13);
  }
  const V inf = k(0x7C00);
  const V big = k(rtz ? 0x7BFF : 0x7C00);
  const V over = s_.m.cmp(c, pred::kIuge, normal, inf);
  normal = s_.m.select(c, over, big, normal);
  const V infinity = k(0x7F80'0000);
  const V is_inf = s_.m.cmp(c, pred::kEq, a, infinity);
  normal = s_.m.select(c, is_inf, inf, normal);
  // Denormal halves: the mantissa shifted into units of 2^-24.
  const V k23 = k(23);
  const V e = s_.m.bin(c, Bin::LShr, a, k23);
  const V k126 = k(126);
  V s = s_.m.bin(c, Bin::Sub, k126, e);
  const V far_ = s_.m.cmp(c, pred::kIugt, s, k31);
  s = s_.m.select(c, far_, k31, s);
  const V frac = k(0x7F'FFFF);
  const V hidden = k(0x80'0000);
  const V zero = k(0);
  V mant = s_.m.bin(c, Bin::And, a, frac);
  mant = s_.m.bin(c, Bin::Or, mant, hidden);
  const V f32_denormal = s_.m.cmp(c, pred::kEq, e, zero);
  mant = s_.m.select(c, f32_denormal, zero, mant);
  const V q = s_.m.bin(c, Bin::LShr, mant, s);
  V den;
  if (rtz) {
    den = q;
  } else {
    const V one = k(1);
    const V s1 = s_.m.bin(c, Bin::Sub, s, one);
    V half = s_.m.bin(c, Bin::LShr, mant, s1);
    half = s_.m.bin(c, Bin::And, half, one);
    V below = s_.m.bin(c, Bin::Shl, one, s1);
    below = s_.m.bin(c, Bin::Sub, below, one);
    V rest = s_.m.bin(c, Bin::And, mant, below);
    rest = s_.m.cmp(c, pred::kNe, rest, zero);
    rest = s_.m.cast(c, Cast::ZExt, rest, s_.t.i32);
    const V lsb = s_.m.bin(c, Bin::And, q, one);
    const V tie = s_.m.bin(c, Bin::Or, rest, lsb);
    const V up = s_.m.bin(c, Bin::And, half, tie);
    den = s_.m.bin(c, Bin::Add, q, up);
  }
  const V min_normal = k(0x3880'0000);
  const V small_ = s_.m.cmp(c, pred::kIult, a, min_normal);
  V r = s_.m.select(c, small_, den, normal);
  const V is_nan = s_.m.cmp(c, pred::kIugt, a, infinity);
  V payload = s_.m.bin(c, Bin::LShr, a, k13);
  const V low10 = k(0x3FF);
  const V quiet = k(0x7E00);
  payload = s_.m.bin(c, Bin::And, payload, low10);
  const V nan = s_.m.bin(c, Bin::Or, payload, quiet);
  r = s_.m.select(c, is_nan, nan, r);
  return s_.m.bin(c, Bin::Or, r, sign);
}

// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
// top bit when `signed_`; widths from 32 on take every bit. A signed
// field that runs past bit 31 extends from bit 31, as the hardware
// does: the shift is arithmetic then.
V Lower::bfe(V a, V off, V width, bool signed_) {
  const usize c = cur_;
  const V k31 = s_.m.i32_const(31);
  const V k32 = s_.m.i32_const(32);
  const V zero = s_.m.i32_const(0);
  const V one = s_.m.i32_const(1);
  const V ones = s_.m.i32_const(0xFFFF'FFFF);
  off = s_.m.bin(c, Bin::And, off, k31);
  const Bin shift = signed_ ? Bin::AShr : Bin::LShr;
  const V shifted = s_.m.bin(c, shift, a, off);
  const V full = s_.m.cmp(c, pred::kIuge, width, k32);
  const V w = s_.m.bin(c, Bin::And, width, k31);
  V mask = s_.m.bin(c, Bin::Shl, one, w);
  mask = s_.m.bin(c, Bin::Sub, mask, one);
  mask = s_.m.select(c, full, ones, mask);
  const V r = s_.m.bin(c, Bin::And, shifted, mask);
  if (!signed_) return r;
  // Sign-extend a field narrower than 32 bits (none for width 0).
  V left = s_.m.bin(c, Bin::Sub, k32, w);
  left = s_.m.bin(c, Bin::And, left, k31);
  V t = s_.m.bin(c, Bin::Shl, r, left);
  t = s_.m.bin(c, Bin::AShr, t, left);
  const V is0 = s_.m.cmp(c, pred::kEq, w, zero);
  const V keep = s_.m.bin(c, Bin::Or, full, is0);
  return s_.m.select(c, keep, r, t);
}

// Whether an f32 value is NaN, tested in integer arithmetic so host
// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
V Lower::is_nan_f32(V f) {
  const usize c = cur_;
  const V bits = as_int(f);
  const V mask = s_.m.i32_const(0x7FFF'FFFF);
  const V abs = s_.m.bin(c, Bin::And, bits, mask);
  const V inf = s_.m.i32_const(0x7F80'0000);
  return s_.m.cmp(c, pred::kIugt, abs, inf);
}

// The median of three. With a NaN among them the hardware gives the
// minimum of the three instead (the host's minimum skips NaNs, so that
// is the smallest number among them).
V Lower::med3(V a, V b, V third) {
  const usize c = cur_;
  const V lo = binary(36, a, b);
  const V hi = binary(35, a, b);
  const V t = binary(36, hi, third);
  const V median = binary(35, lo, t);
  const V least = binary(36, lo, third);
  const V nan_a = is_nan_f32(a);
  const V nan_b = is_nan_f32(b);
  const V nan_3 = is_nan_f32(third);
  const V nan_ab = s_.m.bin(c, Bin::Or, nan_a, nan_b);
  const V nan = s_.m.bin(c, Bin::Or, nan_ab, nan_3);
  return s_.m.select(c, nan, least, median);
}

// `a - floor(a)`, which on the hardware never reaches 1.0: where it
// would round to it (a tiny negative `a`), the result is `below_one`,
// the largest value under 1.0 in the operation's width. Hosts differ
// here (some give 1.0). Comparing against a `threshold` distinct from
// `below_one` prevents drivers (observed on NVIDIA) from folding
// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
V Lower::fract(V a, f32 threshold, f32 below_one) {
  const usize c = cur_;
  const V r = unary(22, a);
  const V limit = s_.m.f32_const(std::bit_cast<u32>(threshold));
  const V k = s_.m.f32_const(std::bit_cast<u32>(below_one));
  const V over = s_.m.cmp(c, pred::kOge, r, limit);
  return s_.m.select(c, over, k, r);
}

// Sine, or cosine, of an angle in turns, as the hardware takes it. The
// whole turns are taken off first (`x - round_even(x)`, exact, within
// half a turn), so a large angle keeps its fraction; scaling to radians
// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
// The sine of a half turn and the cosine of a quarter turn are exactly
// +0 on the hardware, where the host's function of the rounded angle
// gives about 1e-7. Infinities and NaN give NaN.
// shortcut: below 2^-12 turns the hardware scales by a slightly
// different constant than 2π (a last-place difference).
V Lower::trig_turns(V x, bool cosine) {
  const usize c = cur_;
  const V zero = s_.m.f32_const(0);
  const V whole = unary(26, x);
  V part = s_.m.bin(c, Bin::Sub, x, whole);
  const V is_zero = s_.m.cmp(c, pred::kOeq, x, zero);
  part = s_.m.select(c, is_zero, x, part);
  const V k = s_.m.f32_const(std::bit_cast<u32>(kTwoPi));
  const V angle = s_.m.bin(c, Bin::Mul, part, k);
  const V r = unary(cosine ? 12 : 13, angle);
  const f32 at_turns = cosine ? 0.25f : 0.5f;
  const V at = s_.m.f32_const(std::bit_cast<u32>(at_turns));
  const V size = unary(6, part);
  const V exact = s_.m.cmp(c, pred::kOeq, size, at);
  return s_.m.select(c, exact, zero, r);
}

// The high dword of a 32 × 32-bit product.
V Lower::mul_hi(V a, V b, bool signed_) {
  const usize c = cur_;
  const bitcode::Ty i64t = s_.m.int_ty(64);
  const Cast ext = signed_ ? Cast::SExt : Cast::ZExt;
  a = s_.m.cast(c, ext, a, i64t);
  b = s_.m.cast(c, ext, b, i64t);
  const V m = s_.m.bin(c, Bin::Mul, a, b);
  const V k32 = s_.m.int_const(i64t, 32);
  const V hi = s_.m.bin(c, Bin::LShr, m, k32);
  s_.flags |= flags::kInt64;
  return s_.m.cast(c, Cast::Trunc, hi, s_.t.i32);
}

// `0 × anything = 0`, as in D3D9: the product of sources 0 and 1 of `inst`, `a`
// and `b` as `fsrc` reads them.
//
// A source multiplied by itself is the plain product, which gives the same bits for
// every value: the legacy rule gives +0 where `x == 0` holds (±0, and a denormal
// where the host's compare flushes it), and there `x × x` is +0 too (a denormal's
// square is below half the least denormal, so +0 to nearest whether the host
// flushes or not); everywhere else the legacy product is the plain one.
V Lower::legacy_mul(const ir::Inst& inst, V a, V b) {
  const usize c = cur_;
  if (same_fsrc(inst, 0, 1)) return s_.m.bin(c, Bin::Mul, a, a);
  const V m = s_.m.bin(c, Bin::Mul, a, b);
  const V zero = s_.m.f32_const(0);
  const V az = s_.m.cmp(c, pred::kOeq, a, zero);
  const V bz = s_.m.cmp(c, pred::kOeq, b, zero);
  const V z = s_.m.bin(c, Bin::Or, az, bz);
  return s_.m.select(c, z, zero, m);
}

// ---- lane booleans ----

// The code of lane boolean `b` in DXIL block `at`, made from its form in
// `Reordered` (where a nested guard is its parent's and one atom more), or as
// the structurisation has it once that table is full.
V Lower::boolean(structure::Bool b, usize at) {
  const structure::Structured& st = x_.st;
  if (const std::optional<Bool> r = reordered_.import(st.bools, b)) return lowered(*r, true, at);
  return lowered(b, false, at);
}

// The code of `b`, a node of `reordered_` (`reordered`) or of the
// structurisation's table, node by node: a node's code is made once per block.
V Lower::lowered(structure::Bool b, bool reordered, usize at) {
  if (b == structure::kTrue || b == structure::kFalse) return s_.m.bool_const(b == structure::kTrue);
  if (const auto it = bools_.find({at, reordered, b}); it != bools_.end()) return it->second;
  const auto node = reordered ? reordered_.node(b) : x_.st.bools.node(b);
  if (!node) panic("not a constant");
  const auto [atom_, lo, hi] = *node;
  const V a = atom(atom_, at);
  V v;
  if (lo == structure::kFalse && hi == structure::kTrue) {
    v = a;
  } else if (lo == structure::kTrue && hi == structure::kFalse) {
    const V t = s_.m.bool_const(true);
    v = s_.m.bin(at, Bin::Xor, a, t);
  } else if (lo == structure::kFalse) {
    const V h = lowered(hi, reordered, at);
    v = s_.m.bin(at, Bin::And, a, h);
  } else if (hi == structure::kTrue) {
    const V l = lowered(lo, reordered, at);
    v = s_.m.bin(at, Bin::Or, a, l);
  } else {
    const V l = lowered(lo, reordered, at);
    const V h = lowered(hi, reordered, at);
    v = s_.m.select(at, a, h, l);
  }
  bools_.insert_or_assign({at, reordered, b}, v);
  return v;
}

V Lower::atom(structure::Atom atom, usize at) {
  switch (atom.kind) {
    case Atom::Lane: {
      if (const auto it = lane_bits_.find(atom.value); it != lane_bits_.end()) return it->second;
      const auto why = lane_fail_.find(atom.value);
      fail(why != lane_fail_.end() ? why->second : Why("a lane mask from a carry"));
    }
    case Atom::Uniform: {
      const Val val = get(atom.value);
      switch (val.kind) {
        case Val::Bit:
          return val.v;
        case Val::I32: {
          const V z = s_.m.i32_const(0);
          return s_.m.cmp(at, pred::kNe, val.v, z);
        }
        case Val::Missing:
          break;
      }
      fail(val.why);
    }
    case Atom::Phi: {
      const ir::Value id = atom.value;
      if (const auto it = mask_phis_.find(id); it != mask_phis_.end()) return it->second;
      const auto where = phi_at_.find(id);
      if (where == phi_at_.end()) fail("a lane-mask join without a phi");
      const auto [b, i] = where->second;
      const usize blk = some_or(block_[b], "an unreachable join");
      const V v = s_.m.phi(blk, s_.t.i1);
      mask_phis_.insert_or_assign(id, v);
      pending_masks_.push_back({v, b, i});
      return v;
    }
    // shortcut: "some lane of the quad is set" is taken as true: the
    // lanes it adds only feed derivatives, and exports keep their own
    // masks. Wrong if such a section had a side effect.
    case Atom::Quad:
      return s_.m.bool_const(true);
    case Atom::QuadLive:
      return quad_live(atom.value);
    // With console lanes, a mask held as a number is the console's:
    // the lane tests its own bit, lanes 32-63 in the high dword the
    // use reads. A dword with no number refuses the program.
    case Atom::Opaque: {
      if (!console_lanes_) fail("an opaque lane mask");
      const auto word = [&](ir::Value v) -> V {
        const Val val = get(v);
        if (val.kind == Val::I32) return val.v;
        fail("an opaque lane mask");
      };
      const V lo = word(atom.value);
      std::optional<V> hi;
      if (x_.native.wave64) hi = word(atom.high);
      return lane_bit(at, lo, hi);
    }
    case Atom::Constant: {
      if (!console_lanes_) fail("a constant lane mask");
      const u64 k = atom.constant;
      const V lo = s_.m.i32_const(static_cast<u32>(k));
      const V hi = s_.m.i32_const(static_cast<u32>(k >> 32));
      return lane_bit(at, lo, hi);
    }
  }
  panic("unreachable");
}

// A console wave64 program in host waves of 32: the first console thread of this host wave
// (0, 32, 64, ...). A GPU need not give a host wave consecutive thread indices (NVIDIA's
// 8 x 8 groups), so each wave takes the next 32 from an LDS counter instead: every thread
// zeroes it, the group meets, each wave's first lane adds 32 and the wave takes what it
// found. Branch-free, in the entry block, which every thread runs.
std::optional<V> Lower::wave_base() {
  if (!halves_) return std::nullopt;
  const u32 slot = *halves_;
  if (wave_base_) return wave_base_;
  const usize e = s_.entry;
  const bitcode::Ty i32t = s_.t.i32;
  const V lds = s_.lds();
  const V k = s_.m.i32_const(slot);
  V ptr = s_.m.element(e, lds, k);
  const V zero = s_.m.i32_const(0);
  s_.m.store(e, ptr, zero);
  group_sync(e);
  const V lane = s_.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
  const V first = s_.m.cmp(e, pred::kEq, lane, zero);
  const V k32 = s_.m.i32_const(32);
  const V add = s_.m.select(e, first, k32, zero);
  ptr = s_.m.element(e, lds, k);
  const V old = s_.m.atomic(e, Rmw::Add, ptr, add);
  const V base = s_.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, {old});
  s_.flags |= flags::kWaveOps;
  wave_base_ = base;
  return base;
}

// The console thread index of this thread in the group: `wave_base` plus the host lane
// (host waves of 32), else the wave's first thread index rounded down plus the lane.
V Lower::console_thread() {
  const usize e = s_.entry;
  const bitcode::Ty i32t = s_.t.i32;
  const V lane = s_.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
  if (const std::optional<V> base = wave_base()) return s_.m.bin(e, Bin::Add, *base, lane);
  const V flat = s_.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, {});
  const V first = s_.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, {flat});
  const u32 wave = s_.wave_size.value_or(32);
  const V mask = s_.m.i32_const(~(wave - 1));
  const V base = s_.m.bin(e, Bin::And, first, mask);
  return s_.m.bin(e, Bin::Add, base, lane);
}

// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
// wave holds a 32-aligned run of console lanes. Without `exchange_`: the host lane.
V Lower::console_lane() {
  if (!exchange_) return lane_index();
  if (clane_) return *clane_;
  const usize e = s_.entry;
  const V f = console_thread();
  const V k63 = s_.m.i32_const(63);
  const V cl = s_.m.bin(e, Bin::And, f, k63);
  s_.flags |= flags::kWaveOps;
  clane_ = cl;
  return cl;
}

// A group barrier with an LDS fence in `block`.
void Lower::group_sync(usize block) {
  meets_.push_back(ir_block(block));
  const V mode = s_.m.i32_const(kMeetingMode);
  const bitcode::Ty void_ = s_.t.void_;
  s_.op(block, "barrier", Attr::NoDuplicate, void_, 80, {mode});
}

// The IR block whose lowering made DXIL block `block`: the block being lowered, or an
// earlier one whose last DXIL block it is (a mask exchanged where it was written).
usize Lower::ir_block(usize block) {
  if (block == cur_) return cur_ir_;
  for (usize b = 0; b < tail_.size(); ++b) {
    if (tail_[b] == std::optional<usize>(block) || block_[b] == std::optional<usize>(block)) return b;
  }
  return cur_ir_;
}

// `exchange_`: each host wave gives `mine` (the same in all its lanes) for its half; both get
// (lower half's, upper half's). A group with no upper half gets 0 for it.
std::pair<V, V> Lower::exchange_halves(usize at, V mine) {
  if (!exchange_) {
    const V z = s_.m.i32_const(0);
    return {mine, z};
  }
  const u32 slot = std::get<0>(*exchange_);
  const bool small_ = std::get<1>(*exchange_);
  if (small_) {
    const V z = s_.m.i32_const(0);
    return {mine, z};
  }
  if (local_) {
    // each host wave on its own: its half holds `mine`, the other nothing
    const V cl = console_lane();
    const V k32 = s_.m.i32_const(32);
    const V z = s_.m.i32_const(0);
    const V upper = s_.m.cmp(at, pred::kIuge, cl, k32);
    const V lo = s_.m.select(at, upper, z, mine);
    const V hi = s_.m.select(at, upper, mine, z);
    return {lo, hi};
  }
  // the pair of dwords of this thread's console wave: its half's, then both
  const V pair = exchange_pair(slot);
  const V cl = console_lane();
  const V five = s_.m.i32_const(5);
  const V half = s_.m.bin(at, Bin::LShr, cl, five);
  const V index = s_.m.bin(at, Bin::Add, pair, half);
  const V lds = s_.lds();
  const V ptr = s_.m.element(at, lds, index);
  s_.m.store(at, ptr, mine);
  group_sync(at);
  const V one = s_.m.i32_const(1);
  const V k1 = s_.m.bin(at, Bin::Add, pair, one);
  const V p0 = s_.m.element(at, lds, pair);
  const V p1 = s_.m.element(at, lds, k1);
  const V lo = s_.m.load(at, p0);
  const V hi = s_.m.load(at, p1);
  // the slots are written again only after every thread read them
  group_sync(at);
  return {lo, hi};
}

// The first of the two exchange dwords of this thread's console wave (made in the entry
// block): a group of several console waves has a pair for each.
V Lower::exchange_pair(u32 slot) {
  if (pair_) return *pair_;
  const usize e = s_.entry;
  const V thread = console_thread();
  const V six = s_.m.i32_const(6);
  const V wave = s_.m.bin(e, Bin::LShr, thread, six);
  const V one = s_.m.i32_const(1);
  const V twice = s_.m.bin(e, Bin::Shl, wave, one);
  const V base = s_.m.i32_const(slot);
  const V v = s_.m.bin(e, Bin::Add, base, twice);
  pair_ = v;
  return v;
}

// The console's decision of the branch closing IR block `b`, which the wave takes
// together (`Structured::wide`): `when` is the lane's own bit, and the branch is taken
// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
// when every lane's does (`execz`, `vccz`, that SCC clear), `Structured::wave_any`.
// Each host wave asks its lanes and the halves exchange the answers, so both go the
// same way and can meet again inside the branch.
// SCC of a mask operation as data (`Structured::scc_some`): whether some lane of the
// console wave has its bit of the result, asked where the operation stands. The lanes
// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
// the console's waves the host wave's answer is the console's; two host waves of 32
// exchange theirs, which needs every lane there.
V Lower::scc_some(ir::Value scc) {
  const auto found = x_.st.scc_some.find(scc);
  if (found == x_.st.scc_some.end()) fail(kLaneMask);
  const Bool m = found->second;
  // (not for a console wave cut into host waves that do not exchange)
  if (!console_lanes_ || local_ || (!exchange_ && halves_)) fail(kLaneMask);
  std::optional<usize> made;
  if (const auto it = def_block_.find(scc); it != def_block_.end()) made = it->second;
  usize at;
  if (!made) {
    at = s_.entry;
  } else if (*made == cur_ir_) {
    at = cur_;
  } else {
    at = some_or(tail_[*made], "a lane mask written after its use");
  }
  const V bit = boolean(m, at);
  const bitcode::Ty i1t = s_.t.i1;
  const bitcode::Ty i32t = s_.t.i32;
  V some = s_.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, {bit});
  s_.flags |= flags::kWaveOps;
  if (!(exchange_ && !std::get<1>(*exchange_))) return some;
  if (!(!made || all_lanes(*made))) {
    need(made.value_or(0));
    fail("a lane mask exchanged where not every lane runs");
  }
  some = s_.m.cast(at, Cast::ZExt, some, i32t);
  const auto [lo, hi] = exchange_halves(at, some);
  const V both = s_.m.bin(at, Bin::Or, lo, hi);
  const V z = s_.m.i32_const(0);
  return s_.m.cmp(at, pred::kNe, both, z);
}

V Lower::wave_wide(usize b, structure::Bool when) {
  constexpr Why kWhy = "a wave-wide branch where not every lane runs";
  std::optional<bool> any_;
  if (b < x_.st.wave_any.size()) any_ = x_.st.wave_any[b];
  const bool any = some_or(any_, "a wave-wide branch on a scalar condition");
  if (!exchange_ && !halves_ && console_lanes_ && mask_data_ == MaskData::Console) {
    // The host's waves are the console's: the wave's own answer. The lanes that are
    // elsewhere have no bit set, as on the console, so "some lane" needs no one but
    // the lanes here, and "every lane's bit is clear" is true of the others anyway.
    const usize c = cur_;
    const V mine = boolean(when, c);
    const bitcode::Ty i1t = s_.t.i1;
    s_.flags |= flags::kWaveOps;
    return any ? s_.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, {mine})
               : s_.op(c, "waveAllTrue", Attr::NoUnwind, i1t, 114, {mine});
  }
  if (local_ || !(exchange_ && !std::get<1>(*exchange_))) fail(kWhy);
  if (!all_lanes(b)) {
    need(b);
    fail(kWhy);
  }
  usize c = cur_;
  const V mine = boolean(when, c);
  // what the halves exchange is "some lane speaks against" either way (for `any`:
  // some lane's `when` holds; else: some lane's does not), so a half with no lane says
  // nothing
  V set;
  if (any) {
    set = mine;
  } else {
    const V t = s_.m.bool_const(true);
    set = s_.m.bin(c, Bin::Xor, mine, t);
  }
  const bitcode::Ty i1t = s_.t.i1;
  const bitcode::Ty i32t = s_.t.i32;
  V some = s_.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, {set});
  s_.flags |= flags::kWaveOps;
  some = s_.m.cast(c, Cast::ZExt, some, i32t);
  const auto [lo, hi] = exchange_halves(c, some);
  c = cur_;
  const V both = s_.m.bin(c, Bin::Or, lo, hi);
  const V z = s_.m.i32_const(0);
  return s_.m.cmp(c, any ? pred::kNe : pred::kEq, both, z);
}

// Whether every lane runs IR block `b` (always true without `exchange_`).
bool Lower::all_lanes(usize b) {
  if (!exchange_) return true;
  const std::vector<bool>& all = std::get<2>(*exchange_);
  return b < all.size() && all[b];
}

// This lane's bit of the mask `lo`, `hi` (wave64), by its console lane: with a console
// wave cut into host waves of 32 (`halves_`), a host wave's lanes are 32 of the console's
// (`console_thread`), not 0..31.
V Lower::lane_bit(usize at, V lo, std::optional<V> hi) {
  s_.flags |= flags::kWaveOps;
  V lane;
  if (exchange_) {
    lane = console_lane();
  } else if (halves_) {
    const V f = console_thread();
    const V k63 = s_.m.i32_const(63);
    lane = s_.m.bin(s_.entry, Bin::And, f, k63);
  } else {
    lane = s_.op(at, "waveGetLaneIndex", Attr::ReadOnly, s_.t.i32, 111, {});
  }
  const V k31 = s_.m.i32_const(31);
  const V k32 = s_.m.i32_const(32);
  const V one = s_.m.i32_const(1);
  const V z = s_.m.i32_const(0);
  V word;
  if (hi) {
    const V low = s_.m.cmp(at, pred::kIult, lane, k32);
    word = s_.m.select(at, low, lo, *hi);
  } else {
    word = lo;
  }
  const V sh = s_.m.bin(at, Bin::And, lane, k31);
  V t = s_.m.bin(at, Bin::LShr, word, sh);
  t = s_.m.bin(at, Bin::And, t, one);
  return s_.m.cmp(at, pred::kNe, t, z);
}

std::optional<V> Lower::guard(usize b, usize i) {
  if (unguarded_) return std::nullopt;
  std::optional<V> g;
  if (const std::optional<Bool> when = x_.st.guards[b][i]) g = boolean(*when, cur_);
  // Behind a branch a stripped form left out, a lane that was not in EXEC there
  // writes and stores nothing, whatever the guard says: no instruction of the region
  // runs such a lane on the console (`settle_left`), and here it may have come by a
  // way (`ir::ways`, the scalars of a wave that skipped its loads) that the guard's
  // path conditions do not describe.
  const std::optional<Gone> gone_ = gone(b);
  if (!gone_) return g;
  const V stays = gone_->stays;
  if (!g) return stays;
  if (const auto it = live_guards_.find({cur_, *g}); it != live_guards_.end()) return it->second;
  const V both = s_.m.bin(cur_, Bin::And, *g, stays);
  live_guards_.insert_or_assign({cur_, *g}, both);
  return both;
}

// Whether this thread's wave is gone in IR block `b`, and its lane (`Gone`): none
// where no branch left out by a stripped form lies before `b` (`ir::left`).
//
// The console's wave takes such a branch when none of its lanes is left in EXEC and
// then runs nothing of the region behind it. Here every lane goes on, so that the
// group's barriers in the region are reached by all of its threads; and what the
// console does not run must not happen. At an early-out a gone wave ends where every
// lane of its host wave stands at the branch together (`Gone::ended`). Else it walks
// the region inert: its memory loads are skipped (`Span`), its writes and stores
// are held off lane by lane (`guard`), and its loops are left at their next
// test (`exit`). The wave's scalars are then not the console's (the loads give
// zero), which nothing sees: no instruction of the region runs a lane that was not in
// EXEC at the branch, and none after it reads a scalar the region wrote
// (`settle_left`, `ir::without_skips`).
//
// Who answers "no lane is left":
// - the host wave, by a ballot of its lanes, where the region holds no meeting of the
//   group. Nothing the wave does or leaves undone there reaches another wave, and its
//   own lanes are all masked, so it may go its own way through the region whether or
//   not the other half of its console wave has lanes.
// - where the region holds a meeting (an exchange between the halves of a console
//   wave, a barrier before an LDS access, the title's own barrier), each host wave puts
//   its ballot in its dword of group memory, the group meets, and every thread reads
//   back; the group meets again before the dwords are written anew. In a group of one
//   console wave that answer is the console's own test. In a group of several, each
//   console wave reads its own two dwords where it ends at the branch (the threads that
//   have not ended meet without it, as on the console) or where every meeting of the
//   region lies on every way through it and in none of its loops (an inert wave meets
//   as often as a live one); elsewhere every thread reads all of them, and a console
//   wave with no lane left walks the region as before while another wave of its group
//   has one: that case is not exact.
//
// A branch nested in the region of another is gone where its own answer says so or
// the outer one's did.
std::optional<Gone> Lower::gone(usize b) {
  if (b >= inner_.size() || !inner_[b]) return std::nullopt;
  return gone_site(*inner_[b]);
}

// `gone` behind branch `k` of `left_`.
std::optional<Gone> Lower::gone_site(usize k) {
  if (const auto it = gone_.find(k); it != gone_.end()) return it->second;
  const usize site = left_[k].block;
  const std::optional<Gone> around = gone(site);
  const usize at = some_or(tail_[site], "a branch left out that is lowered after its region");
  const auto left_mask = x_.st.left.find(site);
  if (left_mask == x_.st.left.end()) fail("a branch left out without its lane mask");
  const Bool left = left_mask->second;
  V leaves = boolean(left, at);
  if (around) leaves = s_.m.bin(at, Bin::Or, leaves, around->leaves);
  const V t = s_.m.bool_const(true);
  const V stays = s_.m.bin(at, Bin::Xor, leaves, t);
  const bitcode::Ty i1t = s_.t.i1;
  V some = s_.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, {stays});
  s_.flags |= flags::kWaveOps;
  // At an early-out a gone wave ends, as the console's does, and walks nothing of the
  // region. Every lane of the host wave must be at the branch together for its answer
  // to speak for all of them. (A branch whose block closes a loop keeps its iteration
  // test: no end there.)
  const bool whole = every_.has_value() && (*every_)[site];
  bool ends = left_[k].ends && whole && !s_.pixel;
  if (ends) {
    const std::optional<Term> term = s_.m.term(at);
    ends = term.has_value() && term->kind == Term::Br;
  }
  if (ask_.contains(site) && gone_slot_) {
    const u32 slot = *gone_slot_;
    if (!whole) {
      need(site);
      fail("a branch left out before a meeting where not every lane runs");
    }
    const u32 group = group_size(s_.threads);
    // Each console wave answers for itself (its two host waves' dwords) where its
    // going differs from the group's in nothing another wave meets: it ends there,
    // or the region's meetings are on every way through it (`settle_left`).
    // Else every host wave of the group answers together.
    const bool console = group > 64 && group % 64 == 0 && (ends || wavewise_.contains(site));
    V own;
    if (gone_own_) {
      own = *gone_own_;
    } else {
      // (host waves of 32 hold threads 32k..32k+31 of the group, `wave_base`)
      const usize e = s_.entry;
      const V thread = console_thread();
      const V five = s_.m.i32_const(5);
      const V wave = s_.m.bin(e, Bin::LShr, thread, five);
      const V base = s_.m.i32_const(slot);
      const V v = s_.m.bin(e, Bin::Add, base, wave);
      gone_own_ = v;
      own = v;
    }
    const bitcode::Ty i32t = s_.t.i32;
    const V lds = s_.lds();
    const V mine = s_.m.cast(at, Cast::ZExt, some, i32t);
    const V ptr = s_.m.element(at, lds, own);
    s_.m.store(at, ptr, mine);
    group_sync(at);
    V all = s_.m.i32_const(0);
    if (console) {
      // (the console wave's host waves are 2c and 2c + 1)
      const V base = s_.m.i32_const(slot);
      const V wave = s_.m.bin(at, Bin::Sub, own, base);
      const V one = s_.m.i32_const(1);
      V other = s_.m.bin(at, Bin::Xor, wave, one);
      other = s_.m.bin(at, Bin::Add, base, other);
      for (const V k : {own, other}) {
        const V ptr = s_.m.element(at, lds, k);
        const V x = s_.m.load(at, ptr);
        all = s_.m.bin(at, Bin::Or, all, x);
      }
    } else {
      const u32 waves = div_ceil(group, 32);
      for (u32 w = 0; w < waves; ++w) {
        const V k = s_.m.i32_const(slot + w);
        const V ptr = s_.m.element(at, lds, k);
        const V x = s_.m.load(at, ptr);
        all = s_.m.bin(at, Bin::Or, all, x);
      }
    }
    // the dwords are written again only after every thread read them
    group_sync(at);
    const V z = s_.m.i32_const(0);
    some = s_.m.cmp(at, pred::kNe, all, z);
  }
  V gone = s_.m.bin(at, Bin::Xor, some, t);
  // A wave gone at a branch around this one is gone here, whoever answered there.
  if (around && !around->ended) gone = s_.m.bin(at, Bin::Or, gone, around->gone);
  const V live = s_.m.bin(at, Bin::Xor, gone, t);
  // The end: it misses no meeting where the host wave answered (its region holds
  // none, and an early-out's region runs to the end of the program), where the group
  // did (every thread of the group ends) or where a console wave did (the threads of
  // the group that have not ended meet without it, as on the console).
  if (ends) {
    const std::optional<Term> term = s_.m.term(at);
    if (term && term->kind == Term::Br) {
      const usize next = term->taken;
      const usize end = s_.m.new_block();
      s_.m.terminate(end, Term::ret());
      s_.m.terminate(at, Term::cond_br(gone, end, next));
      const V f = s_.m.bool_const(false);
      const Gone r{f, t, leaves, stays, true};
      gone_.insert_or_assign(k, r);
      return r;
    }
  }
  const Gone r{gone, live, leaves, stays, false};
  gone_.insert_or_assign(k, r);
  return r;
}

// Opens a `Span` at the current block unless one is open: `live` is "the wave is
// not gone".
void Lower::open_span(V live) {
  if (span_) return;
  const usize then = s_.m.new_block();
  const usize join = s_.m.new_block();
  s_.m.terminate(cur_, Term::cond_br(live, then, join));
  span_ = Span{cur_, join, {}};
  cur_ = then;
}

// Ends the open `Span`, if any: what its loads wrote is, from here on, what they
// loaded or what a wave that skipped them holds.
void Lower::close_span() {
  if (!span_) return;
  const Span span = std::move(*span_);
  span_.reset();
  const usize tail = cur_;
  s_.m.terminate(tail, Term::br(span.join));
  cur_ = span.join;
  for (const auto& [v, other] : span.written) {
    const auto it = vals_.find(v);
    if (it == vals_.end() || (it->second.kind != Val::I32 && it->second.kind != Val::Bit)) continue;
    const V inside = it->second.v;
    const bitcode::Ty ty = s_.m.type_of(inside);
    const V phi = s_.m.phi(span.join, ty);
    s_.m.set_phi(phi, {{inside, tail}, {other, span.head}});
    const Val val = vals_.at(v).kind == Val::Bit ? Val::bit(phi) : Val::i32(phi);
    vals_.insert_or_assign(v, val);
    // (a float made of it inside the span is not there on the other way)
    floats_.erase(v);
  }
}

// One memory load behind `gone`, lowered by `lower` inside the open `Span`.
void Lower::spanned(const ir::Inst& inst, V live, const std::function<void()>& lower) {
  open_span(live);
  // What a wave that skips the load holds in each register it writes.
  std::vector<std::tuple<ir::Value, ir::Reg, std::optional<V>>> others;
  for (const auto& [reg, new_] : inst.writes) {
    const std::optional<ir::Value> old = reg.is_v() ? inst.read(reg) : std::nullopt;
    if (!span_) panic("open");
    const Span& span = *span_;
    std::optional<V> kept;
    if (old) {
      const auto w = std::find_if(span.written.begin(), span.written.end(),
                                  [&](const auto& w) { return w.first == *old; });
      if (w != span.written.end()) {
        kept = w->second;
      } else if (const auto it = vals_.find(*old); it != vals_.end() && it->second.kind == Val::I32) {
        kept = it->second.v;
      }
    }
    others.push_back({new_, reg, kept});
  }
  const usize meets = meets_.size();
  const std::expected<void, Why> r = attempt([&] { lower(); });
  if (meets_.size() != meets) fail("a meeting inside a load that a wave with no lane left skips");
  for (const auto& [new_, reg, kept] : others) {
    const auto it = vals_.find(new_);
    V other;
    if (it != vals_.end() && it->second.kind == Val::Bit) {
      other = s_.m.bool_const(false);
    } else if (it != vals_.end() && it->second.kind == Val::I32) {
      other = kept ? *kept : s_.m.i32_const(0);
    } else {
      continue;
    }
    if (span_) span_->written.push_back({new_, other});
  }
  if (!r) fail(r.error());
}

// After lowering: the branches left out by a stripped form whose answer the lowering
// used and took from the host wave alone, though the region behind them holds a
// meeting of the group (`gone`). They are lowered again with the group's
// answer; a branch whose region the argument of `gone` does not cover stops the form.
void Lower::settle_left() {
  if (left_.empty()) return;
  const ir::Program& p = x_.p;
  const auto offset = [&](usize b) {
    return p.blocks[b].insts.empty() ? p.blocks[b].offset : p.blocks[b].insts.back().machine.offset;
  };
  for (const ir::Left& site : left_) {
    // No lane wakes in the region that was not in EXEC at the branch (what a
    // whole-wave section does to every lane is not seen outside it), and the
    // region hands on no such lane.
    bool woken = false;
    for (const auto& [x, i] : x_.st.revived) {
      if (!site.region[x]) continue;
      bool in_section = false;
      if (const auto s = sections_.find(x); s != sections_.end()) {
        for (const auto& [start, sec] : s->second) {
          if (i >= start && i < sec.end) {
            in_section = true;
            break;
          }
        }
      }
      if (!in_section) {
        woken = true;
        break;
      }
    }
    if (woken || x_.st.leaks.contains(site.block)) {
      throw unsupported(offset(site.block), "a branch left out whose region wakes lanes it had masked");
    }
  }
  std::vector<usize> more;
  for (;;) {
    const usize before = more.size();
    for (usize k = 0; k < left_.size(); ++k) {
      const ir::Left& site = left_[k];
      if (!gone_.contains(k) || ask_.contains(site.block) ||
          std::find(more.begin(), more.end(), site.block) != more.end()) {
        continue;
      }
      // (a branch that will ask the group meets it where it stands)
      bool meets = false;
      for (const usize m : meets_) meets = meets || site.region[m];
      for (const usize m : more) meets = meets || site.region[m];
      if (meets) more.push_back(site.block);
    }
    if (more.size() == before) break;
  }
  // Lanes left loops on their own behind a branch whose region holds a meeting they
  // might then miss, or reach more than once: again, with the wave.
  std::vector<usize> held;
  for (usize k = 0; k < left_.size(); ++k) {
    if (gone_.contains(k) && alone(k) && !steady(k, more)) held.push_back(left_[k].block);
  }
  if (!more.empty() || !held.empty()) throw Stop::ask(std::move(more), std::move(held), {});
  // Branches that ask the group where each console wave may answer for itself: every
  // meeting of the region (its own included) lies on every way through it and in
  // none of its loops, so a console wave gone there, walking the region inert by the
  // ways of its own registers, meets the group as often as one that is not.
  const u32 group = group_size(s_.threads);
  std::vector<usize> own;
  for (usize k = 0; k < left_.size(); ++k) {
    const usize site = left_[k].block;
    if (group > 64 && group % 64 == 0 && gone_.contains(k) && ask_.contains(site) && !wavewise_.contains(site) &&
        steady(k, {})) {
      own.push_back(site);
    }
  }
  if (!own.empty()) throw Stop::ask({}, {}, std::move(own));
}

// Whether a lane that was out of EXEC at branch `k` of `left_` takes the ways out of
// the region's loops on its own (`exit`), rather than with its wave when the
// wave is gone: where the program has no cross-lane code (no ballot or lane read
// could count the lane in by a mask evaluated on the way it took) and every meeting
// in the region is passed exactly once whatever the way (`steady`).
bool Lower::alone(usize k) { return !console_lanes_ && !together_.contains(left_[k].block); }

// Whether every meeting in the region of branch `k` of `left_` (those the lowering made,
// and those the branches of `more` will make where they stand) lies on every way
// through the region and in none of its loops.
bool Lower::steady(usize k, std::span<const usize> more) {
  const ir::Program& p = x_.p;
  const usize n = p.blocks.size();
  const ir::Left& site = left_[k];
  if (p.blocks[site.block].exit.kind != ir::Exit::Jump) return false;
  const usize first = p.blocks[site.block].exit.taken;
  std::vector<usize> meets;
  for (const usize m : meets_) {
    if (site.region[m]) meets.push_back(m);
  }
  for (const usize m : more) {
    if (site.region[m]) meets.push_back(m);
  }
  for (const usize m : meets) {
    // in a loop of the region: the meeting's block reaches itself
    std::vector<bool> seen(n, false);
    std::vector<usize> stack = p.blocks[m].exit.successors();
    while (!stack.empty()) {
      const usize x = stack.back();
      stack.pop_back();
      if (x == m) return false;
      if (seen[x] || !site.region[x]) continue;
      seen[x] = true;
      for (const usize s : p.blocks[x].exit.successors()) stack.push_back(s);
    }
    // missed by some way: the region's end is reached without the block
    seen.assign(n, false);
    stack.assign(1, first);
    while (!stack.empty()) {
      const usize x = stack.back();
      stack.pop_back();
      if (x == m || seen[x]) continue;
      const std::vector<usize> next = p.blocks[x].exit.successors();
      if (!site.region[x] || next.empty()) return false;
      seen[x] = true;
      for (const usize s : next) stack.push_back(s);
    }
  }
  return true;
}

}  // namespace larp::shader::emit::lower
