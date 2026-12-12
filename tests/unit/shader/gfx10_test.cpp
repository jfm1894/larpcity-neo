// GFX10 decoding paths random words rarely reach: far jumps, branches,
// branches into instructions, data after the program.
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/shader/gfx10.h"

using namespace larp;
namespace g = larp::shader::gfx10;

namespace {
std::vector<u8> bytes(std::initializer_list<u32> words) {
  std::vector<u8> b(words.size() * 4);
  std::memcpy(b.data(), words.begin(), b.size());
  return b;
}
std::vector<usize> offsets(const std::vector<g::Instruction>& list) {
  std::vector<usize> o;
  for (const auto& i : list) o.push_back(i.offset);
  return o;
}
// SOP1 s_getpc_b64 s[4:5]; SOP2 s_add_u32 s4, s4, lit; s_sub_u32 s4, s4, lit;
// s_addc_u32 s5, s5, 0; SOP1 s_setpc_b64 s[4:5]; SOPP.
constexpr u32 kGetpc = 0xBE84'1F00, kAdd = 0x8004'FF04, kSub = 0x8084'FF04, kAddc = 0x8205'8005,
              kSetpc = 0xBE80'2004, kEnd = 0xBF81'0000, kData = 0xFFFF'FFFF;
using Offsets = std::vector<usize>;
}  // namespace

TEST(gfx10_far_jumps) {
  // Forward: over a data word to the end.
  auto list = g::decode(bytes({kGetpc, kAdd, 20, kAddc, kSetpc, kData, kEnd}));
  REQUIRE(list.has_value());
  CHECK(offsets(*list) == (Offsets{0, 4, 12, 16, 24}));
  CHECK((*list)[1].words.size() == 2 && (*list)[1].name() == std::optional<std::string_view>("s_add_u32"));
  CHECK((*list)[4].name() == std::optional<std::string_view>("s_endpgm"));
  // Backward (s_sub_u32): to an instruction already decoded.
  list = g::decode(bytes({0xBF82'0001 /* s_branch +1 */, kEnd, kGetpc, kSub, 8, kSetpc}));
  REQUIRE(list.has_value());
  CHECK(offsets(*list) == (Offsets{0, 4, 8, 12, 20}));
  // A far jump past the end of the code.
  const auto out = g::decode(bytes({kGetpc, kAdd, 400, kSetpc}));
  CHECK(!out && out.error().offset == 12 && out.error().reason == "far jump target outside the code");
  // s_setpc_b64 with no far-jump form before it: the program stops there.
  list = g::decode(bytes({kSetpc, kData}));
  REQUIRE(list.has_value());
  CHECK(list->size() == 1);
}

TEST(gfx10_branches_and_errors) {
  // A conditional branch: both ways are decoded.
  auto list = g::decode(bytes({0xBF84'0001 /* s_cbranch_scc0 +1 */, kEnd, kEnd}));
  REQUIRE(list.has_value());
  CHECK(offsets(*list) == (Offsets{0, 4, 8}));
  // A branch into the literal of s_mov_b32 s0, lit.
  const auto into = g::decode(bytes({0xBF84'0001, 0xBE80'03FF, kEnd, kEnd}));
  CHECK(!into && into.error().offset == 8 && into.error().reason == "a branch lands inside an instruction");
  // Branch out of the code; code that is not whole dwords; nothing after a VOP3.
  CHECK(g::decode(bytes({0xBF82'7FFF})).error().reason == "branch target outside the code");
  const std::vector<u8> odd = {0, 0, 0x81, 0xBF, 0};
  CHECK(g::decode(odd).error().offset == 5);
  CHECK(g::decode(bytes({0xD400'0000})).error().reason == "instruction runs past the end of the code");
  // VOP3 names VOPC, VOP2 and VOP1 opcodes at their bases.
  CHECK(g::name(g::Encoding::Vop3, 0x100 + 0x1d) == g::name(g::Encoding::Vop2, 0x1d));
  CHECK(g::name(g::Encoding::Vop3, 0x180 + 1) == g::name(g::Encoding::Vop1, 1));
  CHECK(g::name(g::Encoding::Exp, 0) == std::optional<std::string_view>("exp"));
  CHECK(!g::name(g::Encoding::Sopp, 0x7f));
}

#include "larp/shader/gfx10_fields.h"

TEST(gfx10_fields_known_forms) {
  namespace gf = g::fields;
  // SOP2 s_add_u32 s4, s4, 0x14 (literal).
  g::Instruction add{0, g::Encoding::Sop2, 0, {kAdd, 20}};
  const auto sop = std::get<gf::Sop>(g::decode_fields(add, false));
  CHECK(sop.dst == g::Operand::scalar(4, 1));
  CHECK(sop.src == (std::vector<g::Operand>{g::Operand::scalar(4, 1), g::Operand::lit(20)}));
  // VOP2 v_cndmask_b32 v1, v2, v3 takes VCC: one dword in wave32, two in wave64.
  const auto cnd = g::name(g::Encoding::Vop2, 1);
  REQUIRE(cnd == std::optional<std::string_view>("v_cndmask_b32"));
  g::Instruction vop2{0, g::Encoding::Vop2, 1, {(1u << 25) | (1u << 17) | (3u << 9) | (256 + 2)}};
  auto v = std::get<g::Valu>(g::decode_fields(vop2, true));
  CHECK(v.dst == g::Operand::vector(1, 1));
  CHECK(v.src.size() == 3 && v.src[2] == g::Operand::scalar(106, 2));
  v = std::get<g::Valu>(g::decode_fields(vop2, false));
  CHECK(v.src[2] == g::Operand::scalar(106, 1));
  CHECK(g::ds_pair("ds_read2st64_b32") && g::ds_pair("ds_wrxchg2_rtn_b64") && !g::ds_pair("ds_read_b32"));
}

#include "larp/shader/gfx10_sp3.h"

TEST(gfx10_sp3_text) {
  CHECK(g::text(g::Instruction{0, g::Encoding::Sop2, 0, {kAdd, 20}}, false) == "s_add_u32 s4, s4, lit(0x00000014)");
  CHECK(g::text(g::Instruction{0x10, g::Encoding::Sopp, 2, {0xBF82'FFFE}}, false) == "s_branch label_000C");
  CHECK(g::text(g::Instruction{0, g::Encoding::Sopp, 0xC, {0xBF8C'3F70}}, false) == "s_waitcnt vmcnt(0)");
  CHECK(g::text(g::Instruction{0, g::Encoding::Sopp, 1, {kEnd}}, false) == "s_endpgm");
  CHECK(g::operand_text(g::Operand::scalar(106, 2)) == "vcc" && g::operand_text(g::Operand::scalar(4, 4)) == "s[4:7]");
  CHECK(g::operand_text(g::Operand::vector(2, 3)) == "v[2:4]" && g::operand_text(g::Operand::constant(240)) == "0.5");
  CHECK(g::operand_text(g::Operand::constant(193)) == "-1" && g::operand_text(g::Operand::attr(3, 1, false)) == "attr3.y");
}

// gfx10/mod.rs scan_features_detects_bvh_perm_movrel_and_backward_branch_fail_closed (Neo patch upstream/0108).
TEST(gfx10_scan_features) {
  using F = g::CodeFeatures;
  CHECK(g::scan_features(bytes({0xBF85'0002, 0x0600'0200, 0xBF81'0000, 0x0E00'0200, 0xBF81'0000})) == F{});
  CHECK(g::scan_features(bytes({0x0600'0200, 0xBF82'FFFE, 0xBF81'0000})) == (F{false, false, true}));
  CHECK(g::scan_features(bytes({0xD400'0000u | (0x344u << 16), 0x0402'0000, 0xBF81'0000})) == (F{false, true, false}));
  CHECK(g::scan_features(bytes({0x7E00'0000u | (0x43u << 9) | 256, 0xBF81'0000})) == (F{false, true, false}));
  CHECK(g::scan_features(bytes({0xF000'0000u | (0x67u << 18) | 1, 0, 0xBF81'0000})) == (F{true, false, false}));
  // s_setpc_b64 reached before the s_getpc_b64 and add that make it a far jump back.
  const auto far_back = bytes({0xBF84'0001, 0xBF82'0003, 0xBE80'0000u | (2u << 16) | (0x1Fu << 8),
                               0x8000'0000u | (2u << 16) | (0xFFu << 8) | 2, static_cast<u32>(-8), 0xBE80'0000u | (0x20u << 8) | 2});
  CHECK(g::decode(far_back).has_value());
  CHECK(g::scan_features(far_back) == (F{false, false, true}));
  // Fail-closed.
  CHECK(g::scan_features({}) == F::all());
  const u8 three[3] = {0, 1, 2};
  CHECK(g::scan_features(three) == F::all());
  CHECK(g::scan_features(bytes({0xF000'0000u | (0x67u << 18) | 1})) == F::all());
  const auto overlap = bytes({0xBF84'0001, 0x8000'0000u | (2u << 16) | (0xFFu << 8) | 2, 0xBF81'0000, 0xBF81'0000});
  CHECK(!g::decode(overlap).has_value());
  CHECK(g::scan_features(overlap) == F::all());
}
