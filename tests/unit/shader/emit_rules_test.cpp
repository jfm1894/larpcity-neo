// emit/by_hash.h, emit/emit.h and the table of emit/sites.h on small cases:
// the tables' own keys, the digest of the rules that apply to a program, the
// switches' values, and a site's synthetic instructions. The modules as a
// whole are checked against the Rust by `refdiff emit by-hash`.
#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "check.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/emit/validator.h"

using namespace larp;
namespace bh = larp::shader::emit::by_hash;
namespace em = larp::shader::emit;
namespace si = larp::shader::emit::sites;
namespace ir = larp::shader::ir;

TEST(emit_table_cbv_fixed_and_computed) {
  // Load a descriptor from table slot 3, entry 1, then load s8 at
  // byte 20 and s9 at the offset in s8. Keep the result live in LDS.
  const u32 words[] = {0xBE81'0380, 0xF408'0400, 0xFA00'0020,
                       0xF420'0208, 0xFA00'0014, 0xF420'0248, 0x1000'0000,
                       0x7E02'0209, 0xD834'0000, 0x0000'0100, 0xBF81'0000};
  shader::NativeProgram n;
  n.stage = shader::HwStage::Cs;
  n.io = shader::ComputeIo{0x8002, {32, 1, 1}};
  n.vgprs = 2;
  n.layout.push_back({shader::RootType::Table, 0, 1, 0, 0, 3});
  n.used.push_back({shader::ResourceType::Cbv, shader::RootType::Table, 8, 0, 0, 4, 0, 3});
  n.code.resize(sizeof(words));
  std::memcpy(n.code.data(), words, sizeof(words));
  const auto p = ir::build(n.code, false, 32);
  REQUIRE(p.has_value());
  const auto st = shader::structure::structure(*p);
  const auto io = shader::io::raise(*p, n);
  REQUIRE(st && io);
  auto res = shader::resource::track(*p, n.layout, n.stage, &*st);
  REQUIRE(res.has_value());
  const auto run = [&] { return em::emit(shader::Container{}, n, *p, *st, *io, *res); };
  const auto raw = em::with_table_cbv_limit(0, run);
  const auto cbv = em::with_table_cbv_limit(shader::resource::kTableCbvLimit, run);
  REQUIRE(raw && cbv);
  CHECK(raw->table_cbvs.empty() && std::ranges::find(raw->root_srvs, 252) != raw->root_srvs.end());
  CHECK(raw->constant_reads == cbv->constant_reads);
  CHECK(cbv->dxil != raw->dxil && cbv->root_srvs.empty());
  REQUIRE(cbv->table_cbvs.size() == 1);
  CHECK((cbv->table_cbvs[0] == shader::resource::TableCbv{3, 8, 24, 1}));
  CHECK(std::ranges::any_of(cbv->user_data, [](const auto& u) {
    return static_cast<u32>(u.root) == shader::resource::kUserTableBias && u.slot == 3 && u.dword == 8;
  }));
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = cbv->dxil;
    auto result = validator->validate(bytes);
    if (!result) std::printf("table CBV validation failed %s\n", result.error().c_str());
    REQUIRE(result.has_value());
  }
#endif
  const auto container = shader::Container::parse(cbv->dxil);
  REQUIRE(container.has_value());
  const auto* psv = container->part(shader::fourcc::kPsv0);
  REQUIRE(psv && psv->data.size() >= 108);
  // Two PSV bindings: b0 (user data) then b0 in space 3, CBV shape 13.
  const u32 binding[] = {2, 3, 0, 0, 13, 0};
  CHECK(psv->data[52] == 2 && std::memcmp(psv->data.data() + 84, binding, sizeof(binding)) == 0);
  CHECK(em::with_table_cbv_limit(0, run) == raw);
  const em::lower::Parts parts{n, *p, *st, *io, *res, {}, {}, {}, 0, {.fixed_cbv = true}};
  const auto mixed = em::with_table_cbv_limit(4, [&] { return em::lower::lower(parts); });
  REQUIRE(mixed && mixed->table_cbvs.size() == 1);
  CHECK((mixed->table_cbvs[0] == shader::resource::TableCbv{3, 8, 24, 0}));
  CHECK(std::ranges::find(mixed->root_srvs, 252) != mixed->root_srvs.end());
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = mixed->dxil;
    REQUIRE(validator->validate(bytes).has_value());
  }
#endif
  res->waterfall.loads.emplace_back(0, 1);
  const auto per_lane = em::with_table_cbv_limit(4, run);
  REQUIRE(per_lane.has_value());
  CHECK(per_lane->table_cbvs.empty() && std::ranges::find(per_lane->root_srvs, 252) != per_lane->root_srvs.end());
}

TEST(emit_by_hash_tables) {
  REQUIRE(!bh::codes().empty() && !bh::table().empty() && !bh::whole().empty());
  // Every rule replaces whole words inside its program's code, with no more words than the stretch holds.
  for (const bh::Code& c : bh::codes()) {
    CHECK(c.from % 4 == 0 && c.to % 4 == 0 && c.from < c.to && c.to <= c.len);
    CHECK(c.words.size() * 4 <= c.to - c.from);
  }
  for (const bh::Row& r : bh::table()) {
    CHECK(bh::rules_of(r.key) == r.rules);
    CHECK(r.rules != bh::Rules{});
  }
  for (const bh::Whole& w : bh::whole()) CHECK(bh::rule_of(w.hash) == w.rule);
  for (const bh::OwnBarriers& o : bh::own_barriers()) CHECK(bh::lowering_of(o.hash).own_barriers == o.dwords);
  CHECK(bh::rules_of(std::nullopt) == bh::Rules{} && bh::rules_of(1) == bh::Rules{});
  CHECK(!bh::rule_of(1) && bh::lowering_of(1) == bh::Lowering{} && !bh::idle_lds_reads_of(1) && !bh::stripped_gone_of(1));
  // FNV-1a.
  CHECK(bh::code_key({}) == 0xcbf2'9ce4'8422'2325ull);
  const u8 a[1] = {'a'};
  CHECK(bh::code_key(a) == 0xaf63'dc4c'8601'ec8cull);
}

TEST(emit_by_hash_entered) {
  CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 0 && bh::current_lowering() == bh::Lowering{});
  {
    const bh::Row& row = bh::table().front();
    const bh::Entered a(row.rules);
    const bh::EnteredHash b(42);
    CHECK(bh::current() == row.rules && bh::current_hash() == 42);
    {
      const bh::Entered c(bh::Rules{});
      const bh::EnteredHash d(7);
      CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 7);
    }
    CHECK(bh::current() == row.rules && bh::current_hash() == 42);
  }
  CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 0);
}

namespace {
std::vector<u8> words_of(std::initializer_list<u32> words) {
  std::vector<u8> b;
  for (const u32 w : words)
    for (usize k = 0; k < 4; ++k) b.push_back(static_cast<u8>(w >> (8 * k)));
  return b;
}
// by_hash.rs tests' cs_program: a compute program that is s_endpgm alone.
shader::NativeProgram cs_program(bool wave64, std::array<u32, 3> threads) {
  shader::NativeProgram p;
  p.stage = shader::HwStage::Cs;
  p.wave64 = wave64;
  p.io = shader::ComputeIo{0, threads};
  p.code = words_of({0xBF81'0000});
  return p;
}
// by_hash.rs ALIKE[0].
u64 first_alike() {
  for (const bh::NamedList& l : bh::lists())
    if (l.name == "alike" && !l.hashes.empty()) return l.hashes.front();
  return 0;
}
bool has(const std::vector<u64>& tags, u64 t) { return std::ranges::find(tags, t) != tags.end(); }
std::array<u8, 32> digest(u64 h, const shader::NativeProgram* p, bool wave32, std::vector<u64>* tags = nullptr) {
  return bh::detail::rules_digest(p, std::nullopt, h, wave32, bh::scoped_digests(), tags);
}
}  // namespace

TEST(emit_rules_for) {
  // Not a container, and a program no table names: no rules.
  const u8 junk[4] = {1, 2, 3, 4};
  CHECK(em::by_hash::rules_for(junk) == bh::kNoRules);
  const shader::NativeProgram plain = cs_program(false, {64, 1, 1});
  CHECK(bh::detail::rules_for_keyed(&plain, std::nullopt, 1) == bh::kNoRules);
  // (no program: the code's subsystems are taken to apply, Neo patch upstream/0108)
  CHECK(bh::detail::rules_for_keyed(nullptr, std::nullopt, 1) != bh::kNoRules);
  // Each table's entry gives a digest of its own.
  std::vector<std::array<u8, 32>> seen;
  const auto fresh = [&](const std::array<u8, 32>& d) {
    const bool is = d != bh::kNoRules && std::ranges::find(seen, d) == seen.end();
    seen.push_back(d);
    return is;
  };
  for (const bh::Row& r : bh::table()) CHECK(fresh(bh::detail::rules_for_keyed(nullptr, r.key, 1)));
  // (the digest is of the rule, not of the hash: programs with one rule share it)
  for (const bh::Whole& w : bh::whole()) CHECK(bh::detail::rules_for_keyed(nullptr, std::nullopt, w.hash) != bh::kNoRules);
  for (usize k = 0; k < si::programs(); ++k)
    CHECK(fresh(bh::detail::rules_for_keyed(nullptr, std::nullopt, *si::program_hash(k))));
}

TEST(emit_switch_values) {
  CHECK(em::parse_shader_opt(std::nullopt) == em::kOptAll);
  CHECK(em::parse_shader_opt("0") == 0 && em::parse_shader_opt(" 0x5 ") == 5 && em::parse_shader_opt("0x7f") == 0x7f);
  CHECK(em::parse_shader_opt("zz") == em::kOptAll);
  CHECK(em::parse_loop_limit(std::nullopt) == em::kDefaultLoopLimit);
  CHECK(em::parse_loop_limit("4096") == 4096 && em::parse_loop_limit("x") == em::kDefaultLoopLimit);
  em::set_host_max_wave(64);
  CHECK(!em::host_uses_wave32());
  em::set_host_max_wave(32);
  CHECK(em::host_uses_wave32());
  CHECK(!em::with_lane_pairs([] { return em::host_uses_wave32(); }));
  CHECK(em::host_uses_wave32());
  em::set_host_max_wave(0);
  // The library's sources, in path order, without the tables of the rules by hash.
  const auto sources = larp::shader::sources();
  REQUIRE(sources.size() > 20);
  for (usize i = 0; i < sources.size(); ++i) {
    CHECK(!sources[i].text.empty());
    CHECK(i == 0 || sources[i - 1].path < sources[i].path);
    CHECK(sources[i].path.find("_table") == std::string_view::npos);
  }
}

TEST(emit_sites_table) {
  REQUIRE(si::programs() == si::table().size() && si::sites_listed() > 0);
  usize n = 0;
  for (usize k = 0; k < si::programs(); ++k) {
    const si::Entry& e = si::table()[k];
    CHECK(si::listed(e.hash) && si::program(e.hash) == k && si::program_hash(k) == e.hash);
    for (const si::Site& s : e.sites) {
      REQUIRE(si::site(static_cast<u32>(n)) != nullptr);
      CHECK(si::site(static_cast<u32>(n))->entry == s.entry);
      CHECK(si::has_body(n) == s.body.has_value());
      ++n;
    }
  }
  CHECK(n == si::sites_listed() && si::site(static_cast<u32>(n)) == nullptr && !si::listed(1));
  // A synthetic instruction is told from its words, and reads its site's ray.
  const si::Synthetic s{si::Kind::Query, 0, 64, 70};
  const ir::Inst inst = s.inst(0x40, false);
  const auto back = si::Synthetic::of(inst.machine);
  REQUIRE(back.has_value());
  CHECK(back->kind == si::Kind::Query && back->site == 0 && back->spare == 64 && back->fields == 70);
  const auto [reads, writes] = s.effects(1);
  for (const u8 r : si::table()[0].sites[0].ray) CHECK(std::ranges::find(reads, ir::Reg::v(r)) != reads.end());
  CHECK(!writes.empty());
}

// by_hash.rs tag13_gate_respects_wave64_cs_threads_and_host, tag13_includes_local_waves, tag12_iff_alike,
// tag11_iff_sites (Neo patches upstream/0107, 0108).
TEST(emit_rules_for_scoped_tags) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0001ull;
  REQUIRE(!bh::rule_of(kUnlisted));
  std::vector<u64> tags;
  for (const std::array<u32, 3> threads : {std::array<u32, 3>{64, 1, 1}, {8, 8, 1}, {128, 1, 1}}) {
    const auto p = cs_program(true, threads);
    tags.clear();
    CHECK(digest(kUnlisted, &p, true, &tags) != bh::kNoRules && has(tags, 13));
    tags.clear();
    CHECK(digest(kUnlisted, &p, false, &tags) == bh::kNoRules && !has(tags, 13));
  }
  const auto small = cs_program(true, {32, 1, 1});
  tags.clear();
  CHECK(digest(kUnlisted, &small, true, &tags) == bh::kNoRules && !has(tags, 13));
  const auto w32 = cs_program(false, {64, 1, 1});
  tags.clear();
  (void)digest(kUnlisted, &w32, true, &tags);
  CHECK(!has(tags, 13));
  for (const shader::HwStage stage : {shader::HwStage::Ps, shader::HwStage::Vs}) {
    auto gfx = cs_program(true, {64, 1, 1});
    gfx.stage = stage;
    gfx.io = std::monostate{};
    tags.clear();
    (void)digest(kUnlisted, &gfx, true, &tags);
    CHECK(!has(tags, 13));
  }
  // LocalWaves falls back to own_bits: tag 13 stays.
  constexpr u64 kLocal = 0x1aa2'47ed'3653'b616ull;
  CHECK(bh::rule_of(kLocal) == bh::Rule::LocalWaves);
  const auto big = cs_program(true, {128, 1, 1});
  tags.clear();
  (void)digest(kLocal, &big, true, &tags);
  CHECK(has(tags, 3) && has(tags, 13));
  // Tag 12 iff ALIKE.
  const u64 alike = first_alike();
  REQUIRE(alike != 0);
  const auto off = cs_program(true, {32, 1, 1});
  tags.clear();
  (void)digest(alike, &off, false, &tags);
  CHECK(has(tags, 4) && has(tags, 12));
  tags.clear();
  (void)digest(0xDEAD'BEEF'CAFE'0002ull, &off, false, &tags);
  CHECK(!has(tags, 12));
  // Tags 7, 11 and 17 iff a site.
  const u64 site = *si::program_hash(0);
  tags.clear();
  (void)digest(site, &w32, false, &tags);
  CHECK(has(tags, 7) && has(tags, 11) && has(tags, 17));
  tags.clear();
  (void)digest(0xDEAD'BEEF'CAFE'0003ull, &w32, false, &tags);
  CHECK(!has(tags, 7) && !has(tags, 11) && !has(tags, 17));
}

// by_hash.rs tags_14_to_17_gate_by_rule_and_code_features (Neo patch upstream/0108).
TEST(emit_rules_for_code_tags) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0004ull;
  u64 pairs = 0;
  for (const bh::Whole& w : bh::whole())
    if (w.rule == bh::Rule::LanePairs) {
      pairs = w.hash;
      break;
    }
  REQUIRE(pairs != 0);
  const auto cs64 = cs_program(true, {64, 1, 1});
  std::vector<u64> tags;
  (void)digest(pairs, &cs64, true, &tags);
  CHECK(has(tags, 14));
  tags.clear();
  (void)digest(pairs, &cs64, false, &tags);
  CHECK(!has(tags, 14));
  const auto with_code = [](std::initializer_list<u32> words) {
    auto p = cs_program(false, {64, 1, 1});
    p.code = words_of(words);
    return p;
  };
  const auto bvh = with_code({0xF000'0000u | (0x67u << 18) | 1, 0, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &bvh, false, &tags);
  CHECK(has(tags, 15) && !has(tags, 16) && !has(tags, 17));
  const auto perm = with_code({0xD400'0000u | (0x344u << 16), 0x0402'0000, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &perm, false, &tags);
  CHECK(has(tags, 16) && !has(tags, 15) && !has(tags, 17));
  const auto loop = with_code({0x0600'0200, 0xBF82'FFFE, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &loop, false, &tags);
  CHECK(has(tags, 17) && !has(tags, 15) && !has(tags, 16));
  tags.clear();
  (void)digest(kUnlisted, nullptr, false, &tags);
  CHECK(has(tags, 15) && has(tags, 16) && has(tags, 17));
}

// by_hash.rs flipping_each_scoped_digest_changes_only_matching_programs: a change to one scoped source changes
// the key of the programs it applies to and of no other.
TEST(emit_rules_for_scoped_flips) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0011ull;
  const u64 site = *si::program_hash(0);
  const u64 alike = first_alike();
  u64 pairs = 0;
  for (const bh::Whole& w : bh::whole())
    if (w.rule == bh::Rule::LanePairs) {
      pairs = w.hash;
      break;
    }
  REQUIRE(alike != 0 && pairs != 0);
  const auto with_code = [](bool wave64, std::array<u32, 3> threads, std::initializer_list<u32> words) {
    auto p = cs_program(wave64, threads);
    p.code = words_of(words);
    return p;
  };
  const auto plain = cs_program(false, {64, 1, 1});
  const auto own_off = cs_program(true, {32, 1, 1});
  const auto own_on = cs_program(true, {64, 1, 1});
  const auto p_pairs = cs_program(true, {32, 1, 1});
  const auto p_bvh = with_code(false, {64, 1, 1}, {0xF000'0000u | (0x67u << 18) | 1, 0, 0xBF81'0000});
  const auto p_perm = with_code(false, {64, 1, 1}, {0xD400'0000u | (0x344u << 16), 0x0402'0000, 0xBF81'0000});
  const auto p_loop = with_code(false, {64, 1, 1}, {0x0600'0200, 0xBF82'FFFE, 0xBF81'0000});
  const std::array<std::pair<u64, const shader::NativeProgram*>, 8> programs = {{{site, &plain},
                                                                                 {alike, &own_off},
                                                                                 {kUnlisted, &own_on},
                                                                                 {pairs, &p_pairs},
                                                                                 {kUnlisted, &p_bvh},
                                                                                 {kUnlisted, &p_perm},
                                                                                 {kUnlisted, &p_loop},
                                                                                 {kUnlisted, &plain}}};
  bh::ScopedDigests base{};
  for (usize i = 0; i < base.size(); ++i) base[i].fill(static_cast<u8>(0x10 + i));
  const auto eval = [&](const bh::ScopedDigests& d) {
    std::vector<std::array<u8, 32>> out;
    for (const auto& [h, p] : programs) out.push_back(bh::detail::rules_digest(p, std::nullopt, h, true, d));
    return out;
  };
  const auto ref = eval(base);
  // rayquery -> 0, sites/plan -> 0, alike -> 1, own_bits -> 2, pairs -> 3, intersect -> 4, perm -> 5,
  // counted -> 0 and 6.
  const std::array<std::vector<usize>, 8> expected = {{{0}, {0}, {1}, {2}, {3}, {4}, {5}, {0, 6}}};
  for (usize slot = 0; slot < 8; ++slot) {
    auto mutated = base;
    mutated[slot][0] ^= 1;
    const auto got = eval(mutated);
    for (usize i = 0; i < got.size(); ++i)
      CHECK((got[i] != ref[i]) == (std::ranges::find(expected[slot], i) != expected[slot].end()));
  }
}
