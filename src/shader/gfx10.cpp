#include "larp/shader/gfx10.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace larp::shader::gfx10 {
namespace {

struct Op {
  u16 opcode;
  std::string_view name;
};

#include "gfx10_opcodes.inc"

std::unexpected<IsaError> isa(usize offset, std::string_view reason) { return std::unexpected(IsaError{offset, reason}); }

template <usize N>
std::optional<std::string_view> find(const Op (&table)[N], u16 op) noexcept {
  const auto it = std::lower_bound(std::begin(table), std::end(table), op,
                                   [](const Op& o, u16 v) { return o.opcode < v; });
  if (it == std::end(table) || it->opcode != op) return std::nullopt;
  return it->name;
}

std::expected<Flow, IsaError> flow(const Instruction& inst, usize next, usize len) {
  const auto target = [&]() -> std::expected<usize, IsaError> {
    const i64 delta = 4 * static_cast<i64>(static_cast<i16>(static_cast<u16>(inst.words[0])));
    const i64 t = static_cast<i64>(next) + delta;
    if (t < 0 || static_cast<u64>(t) >= len) return isa(inst.offset, "branch target outside the code");
    return static_cast<usize>(t);
  };
  const std::string_view n = inst.name().value_or("");
  const auto jump = [&](Flow::Kind k) -> std::expected<Flow, IsaError> {
    auto t = target();
    if (!t) return std::unexpected(t.error());
    return Flow{k, *t};
  };
  switch (inst.encoding) {
    case Encoding::Sopp:
      if (n == "s_endpgm" || n == "s_endpgm_saved" || n == "s_endpgm_ordered_ps_done" || n == "s_code_end")
        return Flow{Flow::Stop};
      if (n == "s_branch") return jump(Flow::Jump);
      if (n.starts_with("s_cbranch_")) return jump(Flow::Branch);
      break;
    case Encoding::Sopk:
      if (n == "s_call_b64") return jump(Flow::Branch);
      break;
    case Encoding::Sop1:
      // Indirect jump; `decode` resolves the compiler's far-jump form.
      if (n == "s_setpc_b64") return Flow{Flow::Stop};
      break;
    default: break;
  }
  return Flow{Flow::Next};
}

// Resolves the far jump compilers emit beyond the reach of a branch offset:
// s_getpc_b64 s[n:n+1], s_add_u32|s_sub_u32 sn, sn, literal, a carry into
// s(n+1), s_setpc_b64 s[n:n+1], looking back over the straight-line run just
// decoded. Any other s_setpc_b64 gives none.
std::expected<std::optional<usize>, IsaError> far_jump(const std::function<const Instruction*(usize)>& before,
                                                       const Instruction& setpc, usize len) {
  const u32 n = setpc.words[0] & 0xFF;
  std::optional<i64> delta;
  usize at = setpc.offset;
  for (int k = 0; k < 4; ++k) {
    const Instruction* prev = before(at);
    if (prev == nullptr) break;
    if (prev->offset + 4 * prev->words.size() != at) break;
    const u32 w = prev->words[0];
    const u32 sdst = (w >> 16) & 0x7F, ssrc0 = w & 0xFF, ssrc1 = (w >> 8) & 0xFF;
    const auto name = prev->name();
    if (prev->encoding == Encoding::Sop2 && name && (*name == "s_add_u32" || *name == "s_sub_u32") && sdst == n &&
        ssrc0 == n && ssrc1 == 0xFF && !delta) {
      // The low dword of a signed 64-bit offset: a backward jump adds a
      // negative one (its high dword is -1).
      const i64 literal = static_cast<i32>(prev->words[1]);
      delta = *name == "s_add_u32" ? literal : -literal;
    } else if (prev->encoding == Encoding::Sop1 && name == std::optional<std::string_view>("s_getpc_b64") &&
               sdst == n) {
      if (!delta) break;
      // s_getpc_b64 yields the address of the instruction after it.
      const i64 t = static_cast<i64>(prev->offset) + 4 + *delta;
      if (t < 0 || static_cast<u64>(t) >= len) return isa(setpc.offset, "far jump target outside the code");
      return std::optional<usize>(static_cast<usize>(t));
    }
    at = prev->offset;
  }
  return std::optional<usize>();
}

bool is_mk_ak(std::optional<std::string_view> n) {
  if (!n) return false;
  static constexpr std::string_view kNames[] = {"v_madmk_f32", "v_madak_f32", "v_fmamk_f32", "v_fmaak_f32",
                                                "v_madmk_f16", "v_madak_f16", "v_fmamk_f16", "v_fmaak_f16"};
  return std::ranges::find(kNames, *n) != std::end(kNames);
}

std::expected<Instruction, IsaError> instruction(std::span<const u8> code, usize offset) {
  const auto word = [&](usize i) -> std::expected<u32, IsaError> {
    const usize at = offset + 4 * i;
    if (at + 4 > code.size() || at + 4 < at) return isa(offset, "instruction runs past the end of the code");
    u32 v;
    std::memcpy(&v, code.data() + at, 4);
    return v;
  };
  const auto w0 = word(0);
  if (!w0) return std::unexpected(w0.error());
  const u32 w = *w0;
  Encoding encoding;
  u32 opcode;
  usize len;
  if (w >> 31 == 0) {
    const u32 src0 = w & 0x1FF;
    // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
    const usize extra = (src0 == 0xFF || src0 == 0xF9 || src0 == 0xFA || src0 == 0xE9 || src0 == 0xEA) ? 1 : 0;
    const u32 op = w >> 25;
    if (op == 0x3F) {
      encoding = Encoding::Vop1, opcode = (w >> 9) & 0xFF, len = 1 + extra;
    } else if (op == 0x3E) {
      encoding = Encoding::Vopc, opcode = (w >> 17) & 0xFF, len = 1 + extra;
    } else {
      const usize mk_ak = is_mk_ak(name(Encoding::Vop2, static_cast<u16>(op))) ? 1 : 0;
      encoding = Encoding::Vop2, opcode = op, len = 1 + std::max(extra, mk_ak);
    }
  } else if (w >> 30 == 0b10) {
    const auto literal = [](std::initializer_list<u32> srcs) -> usize {
      return 1 + (std::ranges::find(srcs, 0xFFu) != srcs.end() ? 1 : 0);
    };
    const u32 top = w >> 23;
    if (top == 0x17D) {
      encoding = Encoding::Sop1, opcode = (w >> 8) & 0xFF, len = literal({w & 0xFF});
    } else if (top == 0x17E) {
      encoding = Encoding::Sopc, opcode = (w >> 16) & 0x7F, len = literal({w & 0xFF, (w >> 8) & 0xFF});
    } else if (top == 0x17F) {
      encoding = Encoding::Sopp, opcode = (w >> 16) & 0x7F, len = 1;
    } else if (w >> 28 == 0b1011) {
      const u32 op = (w >> 23) & 0x1F;
      const bool imm32 = name(Encoding::Sopk, static_cast<u16>(op)) == std::optional<std::string_view>("s_setreg_imm32_b32");
      encoding = Encoding::Sopk, opcode = op, len = 1 + (imm32 ? 1 : 0);
    } else {
      encoding = Encoding::Sop2, opcode = (w >> 23) & 0x7F, len = literal({w & 0xFF, (w >> 8) & 0xFF});
    }
  } else {
    const auto vop3 = [&]() -> std::expected<usize, IsaError> {
      const auto w1 = word(1);
      if (!w1) return std::unexpected(w1.error());
      const bool lit = (*w1 & 0x1FF) == 0xFF || ((*w1 >> 9) & 0x1FF) == 0xFF || ((*w1 >> 18) & 0x1FF) == 0xFF;
      return usize{2} + (lit ? 1 : 0);
    };
    switch (w >> 26) {
      case 0x32: encoding = Encoding::Vintrp, opcode = (w >> 16) & 0x3, len = 1; break;
      case 0x33: {
        const auto l = vop3();
        if (!l) return std::unexpected(l.error());
        encoding = Encoding::Vop3p, opcode = (w >> 16) & 0x7F, len = *l;
        break;
      }
      case 0x35: {
        const auto l = vop3();
        if (!l) return std::unexpected(l.error());
        encoding = Encoding::Vop3, opcode = (w >> 16) & 0x3FF, len = *l;
        break;
      }
      case 0x36: encoding = Encoding::Ds, opcode = (w >> 18) & 0xFF, len = 2; break;
      case 0x37:
        switch ((w >> 14) & 3) {
          case 0: encoding = Encoding::Flat; break;
          case 1: encoding = Encoding::Scratch; break;
          case 2: encoding = Encoding::Global; break;
          default: return isa(offset, "reserved FLAT segment");
        }
        opcode = (w >> 18) & 0x7F, len = 2;
        break;
      case 0x38: encoding = Encoding::Mubuf, opcode = ((w >> 18) & 0x7F) | ((w >> 25) & 1) << 7, len = 2; break;
      case 0x3A: {
        const auto w1 = word(1);
        if (!w1) return std::unexpected(w1.error());
        encoding = Encoding::Mtbuf, opcode = ((w >> 16) & 0x7) | ((*w1 >> 21) & 1) << 3, len = 2;
        break;
      }
      // Bits 2:1 count extra dwords of non-sequential address registers.
      case 0x3C:
        encoding = Encoding::Mimg, opcode = ((w >> 18) & 0x7F) | (w & 1) << 7, len = 2 + ((w >> 1) & 3);
        break;
      case 0x3D: encoding = Encoding::Smem, opcode = (w >> 18) & 0xFF, len = 2; break;
      case 0x3E: encoding = Encoding::Exp, opcode = 0, len = 2; break;
      default: return isa(offset, "unknown encoding");
    }
  }
  Instruction inst;
  inst.offset = offset;
  inst.encoding = encoding;
  inst.opcode = static_cast<u16>(opcode);
  inst.words.reserve(len);
  for (usize i = 0; i < len; ++i) {
    const auto v = word(i);
    if (!v) return std::unexpected(v.error());
    inst.words.push_back(*v);
  }
  return inst;
}

}  // namespace

std::string_view encoding_name(Encoding e) noexcept {
  static constexpr std::string_view kNames[] = {"Sop2", "Sopk", "Sop1", "Sopc", "Sopp", "Smem", "Vop2",
                                                "Vop1", "Vopc", "Vop3", "Vop3p", "Vintrp", "Ds", "Mubuf",
                                                "Mtbuf", "Mimg", "Exp", "Flat", "Global", "Scratch"};
  return kNames[static_cast<usize>(e)];
}

std::optional<std::string_view> name(Encoding encoding, u16 op) noexcept {
  switch (encoding) {
    case Encoding::Sop2: return find(kSop2, op);
    case Encoding::Sopk: return find(kSopk, op);
    case Encoding::Sop1: return find(kSop1, op);
    case Encoding::Sopc: return find(kSopc, op);
    case Encoding::Sopp: return find(kSopp, op);
    case Encoding::Smem: return find(kSmem, op);
    case Encoding::Vop2: return find(kVop2, op);
    case Encoding::Vop1: return find(kVop1, op);
    case Encoding::Vopc: return find(kVopc, op);
    // VOP3 also encodes the VOPC, VOP2 and VOP1 opcodes at fixed bases.
    case Encoding::Vop3:
      if (op < 0x100) return find(kVopc, op);
      if (op >= 0x100 && op < 0x140) return find(kVop2, static_cast<u16>(op - 0x100));
      if (op >= 0x180 && op < 0x200) return find(kVop1, static_cast<u16>(op - 0x180));
      return find(kVop3, op);
    case Encoding::Vop3p: return find(kVop3P, op);
    case Encoding::Vintrp: return find(kVintrp, op);
    case Encoding::Ds: return find(kDs, op);
    case Encoding::Mubuf: return find(kMubuf, op);
    case Encoding::Mtbuf: return find(kMtbuf, op);
    case Encoding::Mimg: return find(kMimg, op);
    case Encoding::Exp: return "exp";
    case Encoding::Flat: return find(kFlat, op);
    case Encoding::Global: return find(kGlobal, op);
    case Encoding::Scratch: return find(kScratch, op);
  }
  return std::nullopt;
}

std::optional<std::string_view> Instruction::name() const noexcept { return gfx10::name(encoding, opcode); }

std::expected<Flow, IsaError> control(const Instruction& inst, usize len,
                                      const std::function<const Instruction*(usize)>& before) {
  auto f = flow(inst, inst.offset + 4 * inst.words.size(), len);
  if (!f) return f;
  if (f->kind == Flow::Stop && inst.name() == std::optional<std::string_view>("s_setpc_b64")) {
    const auto far = far_jump(before, inst, len);
    if (!far) return std::unexpected(far.error());
    return *far ? Flow{Flow::Jump, **far} : Flow{Flow::Stop};
  }
  return f;
}

namespace {

// gfx10/mod.rs walk_code: decode's walk, which `stop` ends early (then the instructions kept so far): it is
// called with each instruction newly reached and its flow, before the instruction is kept.
template <class Stop>
std::expected<std::vector<Instruction>, IsaError> walk_code(std::span<const u8> code, Stop&& stop) {
  if (code.size() % 4 != 0) return isa(code.size(), "code size is not a multiple of 4");
  std::map<usize, Instruction> found;
  std::vector<usize> pending{0};
  const auto before = [&](usize at) -> const Instruction* {
    auto it = found.lower_bound(at);
    if (it == found.begin()) return nullptr;
    return &std::prev(it)->second;
  };
  while (!pending.empty()) {
    usize offset = pending.back();
    pending.pop_back();
    while (!found.contains(offset)) {
      auto inst = instruction(code, offset);
      if (!inst) return std::unexpected(inst.error());
      const usize next = offset + 4 * inst->words.size();
      const auto f = control(*inst, code.size(), before);
      if (!f) return std::unexpected(f.error());
      if (stop(*inst, *f)) {
        std::vector<Instruction> kept;
        kept.reserve(found.size());
        for (auto& [o, i] : found) kept.push_back(std::move(i));
        return kept;
      }
      found.emplace(offset, std::move(*inst));
      if (f->kind == Flow::Next) {
        offset = next;
      } else if (f->kind == Flow::Stop) {
        break;
      } else if (f->kind == Flow::Jump) {
        offset = f->target;
      } else {
        pending.push_back(f->target);
        offset = next;
      }
    }
  }
  std::vector<Instruction> list;
  list.reserve(found.size());
  for (auto& [o, i] : found) list.push_back(std::move(i));
  for (usize k = 1; k < list.size(); ++k)
    if (list[k - 1].offset + 4 * list[k - 1].words.size() > list[k].offset)
      return isa(list[k].offset, "a branch lands inside an instruction");
  return list;
}

}  // namespace

std::expected<std::vector<Instruction>, IsaError> decode(std::span<const u8> code) {
  return walk_code(code, [](const Instruction&, const Flow&) { return false; });
}

CodeFeatures scan_features(std::span<const u8> code) {
  CodeFeatures features;
  const auto walked = walk_code(code, [&](const Instruction& inst, const Flow& flow) {
    const std::optional<std::string_view> name = inst.name();
    if (inst.encoding == Encoding::Mimg && name && name->starts_with("image_bvh")) features.bvh = true;
    if (name && (*name == "v_perm_b32" || name->starts_with("v_movrel"))) features.perm_or_indexed_vgpr = true;
    if ((name && *name == "s_setpc_b64") ||
        ((flow.kind == Flow::Jump || flow.kind == Flow::Branch) && flow.target <= inst.offset))
      features.backward_branch = true;
    return features.is_all();
  });
  return walked ? features : CodeFeatures::all();
}

}  // namespace larp::shader::gfx10
