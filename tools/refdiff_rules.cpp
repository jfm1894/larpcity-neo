// refdiff's modes for the rules by hash and the ray-query sites (emit/by_hash.h,
// emit/emit.h, emit/sites.h); tools/refdiff_emit.cpp dispatches here.
#include <array>
#include <bit>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/hash.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"

using namespace larp;

namespace {

// `refdiff emit by-hash <file> [n]`: emit/by_hash.h, emit/emit.h and the
// table of emit/sites.h on the cases of the Rust harness's `refdiff
// by-hash-gen` (rules_cases.rs, whose notes say what a line is), line for
// line what its `refdiff emit by-hash` prints: every table (`T`, `S`), then
// per case the parsed switch values, or what the rules by hash say of the
// container: its digest, its rules_for, the lookups by its own hash and key
// and by the given ones (BLAKE3 has no preimages to reach the tables with:
// the Rust harness's `hash` and `key` return the given values; here they go
// to the `_of` functions and detail::rules_for_keyed), the entered rules, the
// program translate takes and its code after replace_code and patched_code.
namespace ir = larp::shader::ir;
namespace bh = larp::shader::emit::by_hash;
namespace em = larp::shader::emit;
namespace si = larp::shader::emit::sites;

std::string fmt(const char* f, ...) {
  char text[512];
  va_list args;
  va_start(args, f);
  std::vsnprintf(text, sizeof text, f, args);
  va_end(args);
  return text;
}

std::string x16(u64 v) { return fmt("%016llx", static_cast<unsigned long long>(v)); }
std::string xs(u64 v) { return fmt("%llx", static_cast<unsigned long long>(v)); }

std::string reg(ir::Reg r) {
  if (r.is_s()) return "S" + std::to_string(r.n());
  if (r.is_scc()) return "Scc";
  return "V" + std::to_string(r.n());
}

template <class L, class F>
std::string joined(const L& list, const char* sep, F&& each) {
  std::string out;
  bool first = true;
  for (const auto& x : list) {
    if (!first) out += sep;
    first = false;
    out += each(x);
  }
  return out;
}

std::string regs(const std::vector<ir::Reg>& list) { return joined(list, ".", reg); }

std::string bytes_hex(std::span<const u8> b) {
  std::string out;
  for (const u8 x : b) out += fmt("%02x", x);
  return out;
}

std::string rules_text(const bh::Rules& r) {
  return std::string(r.swizzle_exec ? "1" : "0") + "[" + joined(r.unread, ",", [](const bh::Unread& u) {
           return xs(u.join) + "<" + xs(u.from) + ":" + joined(u.regs, ".", reg);
         }) + "]";
}

const char* rule_text(std::optional<bh::Rule> r) {
  if (!r) return "-";
  switch (*r) {
    case bh::Rule::WaveWide: return "WaveWide";
    case bh::Rule::LanePairs: return "LanePairs";
    case bh::Rule::ConsoleBranches: return "ConsoleBranches";
    case bh::Rule::WaveWideMade: return "WaveWideMade";
    case bh::Rule::LocalWaves: return "LocalWaves";
  }
  return "";
}

std::string lowering_text(const bh::Lowering& l) {
  return fmt("%d%d%d%d%d%d%d/", l.alike, l.halves, l.batch, l.counted, l.chosen_samplers, l.ordered_views,
             l.exchanged_adds) +
         (l.own_barriers ? std::to_string(*l.own_barriers) : std::string("-")) +
         (l.uint_buffer ? fmt("/%u.%u", static_cast<unsigned>(l.uint_buffer->first), l.uint_buffer->second)
                        : std::string("/-"));
}

std::string by_hash_text(u64 hash, const bh::Rules& rules, std::optional<bh::Rule> rule, const bh::Lowering& l, bool idle,
                         bool gone) {
  return "hash=" + x16(hash) + " rules=" + rules_text(rules) + " rule=" + rule_text(rule) +
         " lowering=" + lowering_text(l) + fmt(" idle=%d gone=%d", idle, gone);
}

void tables() {
  usize i = 0;
  for (const bh::Code& c : bh::codes()) {
    std::vector<u8> words;
    for (const u32 w : c.words)
      for (u32 k = 0; k < 4; ++k) words.push_back(static_cast<u8>(w >> (8 * k)));
    std::printf("T code %zu len=%zu fnv=%s %s..%s every=%d words=%zu:%s\n", i++, c.len, x16(c.fnv).c_str(),
                xs(c.from).c_str(), xs(c.to).c_str(), c.every_host, c.words.size(), x16(bh::code_key(words)).c_str());
  }
  for (const bh::Row& r : bh::table())
    std::printf("T rules %s %.*s %s\n", x16(r.key).c_str(), static_cast<int>(r.name.size()), r.name.data(),
                rules_text(r.rules).c_str());
  for (const bh::Whole& w : bh::whole()) std::printf("T whole %s %s\n", x16(w.hash).c_str(), rule_text(w.rule));
  for (const bh::NamedList& l : bh::lists())
    for (const u64 h : l.hashes)
      std::printf("T %.*s %s\n", static_cast<int>(l.name.size()), l.name.data(), x16(h).c_str());
  for (const bh::OwnBarriers& o : bh::own_barriers()) std::printf("T own_barriers %s %u\n", x16(o.hash).c_str(), o.dwords);
}

std::string name_of(si::Meaning m) { return std::string(si::name(m)); }
std::string name_of(si::Field f) { return std::string(si::name(f)); }

std::string site_text(const si::Site& s) {
  const auto at = [](std::optional<usize> o) { return o ? xs(*o) : std::string("-"); };
  const auto outputs = [](std::span<const si::Output> l) {
    return joined(l, ",", [](const si::Output& o) { return std::to_string(o.reg) + ":" + name_of(o.meaning); });
  };
  const auto loads = [](std::span<const si::Load> l) {
    return joined(l, ",", [](const si::Load& o) { return xs(o.at) + ":" + name_of(o.field); });
  };
  const std::string tmin = s.tmin.in_register ? "r" + std::to_string(s.tmin.reg) + "@" + xs(s.tmin.test)
                                              : fmt("c%08x", std::bit_cast<u32>(s.tmin.value));
  std::string body = "-";
  if (s.body) {
    const si::Body& b = *s.body;
    body = xs(b.c) + "," + xs(b.j) + ",d" + std::to_string(b.decision) + "," +
           (b.commit.kind == si::Commit::Eq ? "Eq" : "Ne") + xs(b.commit.value) + ",[" + outputs(b.candidates.span()) +
           "],[" + loads(b.loads.span()) + "]";
  }
  return "E=" + xs(s.entry) + " X=" + xs(s.exit) + " T=" + xs(s.test) + " B=" + at(s.bottom) + " ray=" +
         joined(s.ray, ".", [](u8 r) { return std::to_string(r); }) + " view=" + xs(s.view) + " roots=" +
         joined(s.roots, ",", [](usize r) { return xs(r); }) + " flags=" + xs(s.flags) + " mask=" + xs(s.mask) +
         " tmin=" + tmin + " out=" + outputs(s.outputs.span()) + " loads=" + loads(s.loads.span()) + " body=" + body +
         " pair=" + (s.pair ? std::to_string(*s.pair) : std::string("-")) + " needs_t=" + (s.needs_t() ? "1" : "0");
}

std::string inst_text(const ir::Inst& i) {
  std::vector<ir::Reg> r, w;
  for (const auto& x : i.reads) r.push_back(x.first);
  for (const auto& x : i.writes) w.push_back(x.first);
  return std::string(i.name()) + " " + xs(i.machine.offset) + " [" +
         joined(i.machine.words, " ", [](u32 x) { return xs(x); }) + "] R[" + regs(r) + "] W[" + regs(w) + "]";
}

constexpr si::Kind kKinds[7] = {si::Kind::Query,     si::Kind::Init,   si::Kind::Trace,    si::Kind::Proceed,
                                si::Kind::Candidate, si::Kind::Commit, si::Kind::Committed};

void sites_table() {
  std::printf(
      "S programs %zu sites %zu views %u slots %u %u counts %u spares %u samples %u %u %u %u %u %u user %x fields %u %u %u %u counted %d\n",
      si::programs(), si::sites_listed(), si::kRtasViews, si::kSlotRtas, si::kSlotRtCounts, si::kRtCounts, si::kSpares,
      si::kSamplesAt, si::kSampleSites, si::kSampleDwords, si::kSamplesKept, si::kSiteSamples, si::kSamples,
      si::kUserRtas, si::kFieldRegs, si::kProceed, si::kCandidateFields, si::kCommittedFields, si::counted());
  std::string rtas;
  for (u32 s = 0; s < 256; ++s)
    if (si::is_rtas_slot(static_cast<u8>(s))) rtas += (rtas.empty() ? "" : ",") + std::to_string(s);
  std::printf("S rtas %s\n", rtas.c_str());
  for (usize k = 0; k < si::programs() + 2; ++k) {
    const auto h = si::program_hash(k);
    const u64 hash = h.value_or(k);
    u32 first = 0;
    for (const si::Entry& e : si::table()) {
      if (e.hash == hash) break;
      first += static_cast<u32>(e.sites.size());
    }
    const auto at = si::program(hash);
    std::printf("S program %zu %s listed=%d bodies=%d at=%s first=%u\n", k, h ? x16(*h).c_str() : "-", si::listed(hash),
                si::has_bodies(hash), at ? std::to_string(*at).c_str() : "-", first);
  }
  for (usize n = 0; n < si::sites_listed() + 2; ++n) {
    const auto c = si::counter_site(n);
    const std::string counter =
        c ? x16(c->hash) + "/" + std::to_string(c->place) + "/" + std::to_string(c->sites) + "/" + xs(c->entry) : "-";
    const auto view = si::view_slot(static_cast<u32>(n));
    const si::Site* s = si::site(static_cast<u32>(n));
    std::printf("S site %zu counter=%s body=%d view=%s %s\n", n, counter.c_str(), si::has_body(n),
                view ? std::to_string(*view).c_str() : "-", s ? site_text(*s).c_str() : "-");
  }
  for (u32 n = 0; n < static_cast<u32>(si::sites_listed()) + 1; ++n) {
    for (u32 k = 0; k < 7; ++k) {
      for (const auto& [spare, fields] : {std::pair<u8, u8>{u8{64}, u8{70}}, std::pair<u8, u8>{u8{250}, u8{253}}}) {
        const si::Synthetic s{kKinds[k], n, spare, fields};
        for (u8 lanes = 1; lanes <= 2; ++lanes) {
          const auto [r, w] = s.effects(lanes);
          std::printf("S synth %u %u %u %u %u R[%s] W[%s] O[%s] P=%s C[%s] F[%s]\n", n, k, spare, fields, lanes,
                      regs(r).c_str(), regs(w).c_str(), regs(s.operand_reads(lanes)).c_str(), reg(s.proceed()).c_str(),
                      regs(s.candidate_fields()).c_str(), regs(s.committed_fields()).c_str());
        }
        const ir::Inst inst = s.inst(0x40 + 4 * usize{n}, spare == 250);
        std::string back = "-";
        if (const auto b = si::Synthetic::of(inst.machine)) {
          u32 kind = 0;
          while (kKinds[kind] != b->kind) ++kind;
          back = fmt("%u/%u/%u/%u", kind, b->site, b->spare, b->fields);
        }
        std::printf("S inst %u %u %u %s of=%s\n", n, k, spare, inst_text(inst).c_str(), back.c_str());
        // Not ours: another mark, a kind past the last, a word more.
        auto other = inst.machine;
        switch ((n + k) % 3) {
          case 0: other.words[1] ^= 1; break;
          case 1: other.words[2] = 7; break;
          default: other.words.push_back(0); break;
        }
        if (si::Synthetic::of(other)) std::printf("S inst taken for ours\n");
      }
    }
  }
}

std::vector<u8> unhex(std::string_view s) {
  const auto digit = [](char c) { return static_cast<u8>(c <= '9' ? c - '0' : c - 'a' + 10); };
  std::vector<u8> out(s.size() / 2);
  for (usize i = 0; i < out.size(); ++i) out[i] = static_cast<u8>(digit(s[2 * i]) << 4 | digit(s[2 * i + 1]));
  return out;
}

const char* stage_text(larp::shader::HwStage s) {
  constexpr const char* kNames[8] = {"Ls", "Hs", "Es", "Gs", "Vs", "Ps", "Ms", "Cs"};
  return kNames[static_cast<usize>(s) & 7];
}

std::string container_case(std::string_view key, std::string_view hash, std::span<const u8> data) {
  using larp::shader::Container;
  std::string out = "code_key=" + x16(em::code_key(data)) + " digest=" + bytes_hex(em::container_digest(data)) +
                    fmt(" differs=%d", em::differs_by_diagnostics(data));
  const auto c = Container::parse(data);
  if (!c) return out + " rules_for=" + bytes_hex(em::rules_for(data)) + " err " + c.error().message();
  out += " own=" + by_hash_text(bh::hash(*c), bh::rules(*c), bh::rule(*c), bh::lowering(*c), bh::idle_lds_reads(*c),
                                bh::stripped_gone(*c));
  const auto number = [](std::string_view s) { return std::strtoull(std::string(s).c_str(), nullptr, 16); };
  const std::optional<u64> k = key == "-" ? bh::key(*c) : key == "none" ? std::nullopt : std::optional<u64>(number(key));
  const u64 h = hash == "-" ? bh::hash(*c) : number(hash);
  const auto program = em::translated_program(*c);
  const auto digest = key == "-" && hash == "-" ? em::rules_for(data)
                                                 : bh::detail::rules_for_keyed(program ? &*program : nullptr, k, h);
  out += " rules_for=" + bytes_hex(digest) + " " +
         by_hash_text(h, bh::rules_of(k), bh::rule_of(h), bh::lowering_of(h), bh::idle_lds_reads_of(h),
                      bh::stripped_gone_of(h));
  const auto show = [] {
    return rules_text(bh::current()) + "/" + xs(bh::current_hash()) + "/" + lowering_text(bh::current_lowering());
  };
  out += " entered=" + show();
  {
    const bh::Entered a(bh::rules_of(k));
    const bh::EnteredHash b(h);
    const bh::EnteredLowering l(bh::lowering_of(h));
    out += " " + show();
    {
      const bh::Entered a2(bh::Rules{});
      const bh::EnteredHash b2(7);
      const bh::EnteredLowering l2(bh::Lowering{});
      out += " " + show();
    }
    out += " " + show();
  }
  out += " " + show();
  const u64 site_hash = hash == "-" ? 0 : number(hash);
  const auto at = si::program(site_hash);
  out += fmt(" sites=%d%d", si::listed(site_hash), si::has_bodies(site_hash)) + (at ? std::to_string(*at) : "-");
  if (!program) return out + " prog err " + program.error().message();
  std::vector<u8> replaced = program->code;
  (void)bh::replace_code(replaced);
  const auto patched = program->patched_code();
  out += std::string(" prog ") + stage_text(program->stage) + " " + std::to_string(program->code.size()) + ":" +
         x16(em::code_key(program->code)) + " replaced=" + x16(em::code_key(replaced)) +
         " patched=" + (patched ? x16(em::code_key(*patched)) : std::string("panic"));
  return out;
}

// The file's lines, each split at its spaces.
template <class F>
int each_line(const char* path, u64 limit, F&& f) {
  std::FILE* in = std::fopen(path, "rb");
  if (!in) return 2;
  std::string text;
  static char chunk[1 << 16];
  for (usize got; (got = std::fread(chunk, 1, sizeof chunk, in)) != 0;) text.append(chunk, got);
  std::fclose(in);
  usize at = 0;
  for (u64 c = 0; c < limit && at < text.size(); ++c) {
    usize end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string_view line(text.data() + at, end - at);
    at = end + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    std::vector<std::string_view> fields;
    for (usize i = 0; i <= line.size();) {
      usize j = line.find(' ', i);
      if (j == std::string_view::npos) j = line.size();
      fields.push_back(line.substr(i, j - i));
      i = j + 1;
    }
    f(c, fields);
  }
  return 0;
}

int run(const char* path, u64 limit) {
  tables();
  sites_table();
  return each_line(path, limit, [](u64 c, const std::vector<std::string_view>& f) {
    const unsigned long long n = c;
    if (f[0] == "P") {
      const std::vector<u8> bytes = f[1] == "-" ? std::vector<u8>{} : unhex(f[1]);
      const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
      const std::optional<std::string_view> value = f[1] == "-" ? std::nullopt : std::optional<std::string_view>(text);
      std::printf("%llu opt=%x limit=%x\n", n, em::parse_shader_opt(value), em::parse_loop_limit(value));
      return;
    }
    em::set_host_max_wave(static_cast<u32>(std::strtoul(std::string(f[3]).c_str(), nullptr, 10)));
    const std::vector<u8> data = unhex(f[5]);
    const std::string text = f[4] == "1" ? em::with_lane_pairs([&] { return container_case(f[1], f[2], data); })
                                         : container_case(f[1], f[2], data);
    std::printf("%llu %s\n", n, text.c_str());
  });
}

// `refdiff emit sites <file> [n]`: plan and apply of emit/sites.h on the cases
// of the Rust harness's `refdiff sites-gen` (sites_cases.rs, whose notes say
// what a line is), line for line what its `refdiff emit sites` prints: the
// first check that fails, or the plan, the substituted program and whether
// its per-lane resource loops are kept.
std::string pairs(const ir::Access& list) {
  return joined(list, ",", [](const auto& x) {
    return (x.first.is_scc() ? std::string("scc") : (x.first.is_s() ? "S" : "V") + std::to_string(x.first.n())) + "=" +
           std::to_string(x.second.id);
  });
}

// As ir_cases::dump of tools/refdiff.cpp.
std::string dump(const ir::Program& p) {
  std::string s = fmt("w%d g%u in[", p.wave64 ? 1 : 0, static_cast<unsigned>(p.vgprs)) + pairs(p.inputs) + "]";
  for (usize i = 0; i < p.blocks.size(); ++i) {
    const auto& b = p.blocks[i];
    s += " B" + std::to_string(i) + "@" + xs(b.offset) + " p[" +
         joined(b.preds, ",", [](usize x) { return std::to_string(x); }) + "] phi[" +
         joined(b.phis, ",", [](const ir::Phi& f) {
           return pairs({{f.reg, f.value}}) + "<-" + joined(f.args, ".", [](ir::Value a) { return std::to_string(a.id); });
         }) +
         "]";
    for (const auto& inst : b.insts)
      s += " " + xs(inst.machine.offset) + ":" + std::string(inst.name()) + ":" +
           joined(inst.machine.words, ".", [](u32 w) { return xs(w); }) + " r[" + pairs(inst.reads) + "] w[" +
           pairs(inst.writes) + "]";
    switch (b.exit.kind) {
      case ir::Exit::Jump: s += " J" + std::to_string(b.exit.taken); break;
      case ir::Exit::Branch: s += " B" + std::to_string(b.exit.taken) + "/" + std::to_string(b.exit.not_taken); break;
      case ir::Exit::End: s += " E"; break;
      case ir::Exit::Indirect: s += " I"; break;
    }
  }
  return s;
}

u64 fnv(std::string_view text) {
  return em::code_key({reinterpret_cast<const u8*>(text.data()), text.size()});
}

std::vector<std::string_view> split(std::string_view text, char sep) {
  std::vector<std::string_view> out;
  for (usize i = 0; i <= text.size();) {
    usize j = text.find(sep, i);
    if (j == std::string_view::npos) j = text.size();
    out.push_back(text.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

u64 hex(std::string_view t) { return std::strtoull(std::string(t).c_str(), nullptr, 16); }
u64 dec(std::string_view t) { return std::strtoull(std::string(t).c_str(), nullptr, 10); }

constexpr si::Meaning kMeanings[8] = {si::Meaning::Hit,  si::Meaning::Instance, si::Meaning::Zero,
                                      si::Meaning::CommittedTOrEntry, si::Meaning::T, si::Meaning::HitKind,
                                      si::Meaning::BaryI, si::Meaning::BaryJ};
constexpr si::Field kFields[6] = {si::Field::InstanceId,    si::Field::Contribution, si::Field::Base,
                                  si::Field::InstanceIndex, si::Field::Geometry,     si::Field::Primitive};

template <class L>
void outputs_of(std::string_view text, L& list) {
  if (text == "-") return;
  for (const std::string_view t : split(text, '.')) {
    const auto f = split(t, ':');
    (void)list.push(si::Output{static_cast<u8>(dec(f[0])), kMeanings[dec(f[1])]});
  }
}

template <class L>
void loads_of(std::string_view text, L& list) {
  if (text == "-") return;
  for (const std::string_view t : split(text, '.')) {
    const auto f = split(t, ':');
    (void)list.push(si::Load{static_cast<usize>(hex(f[0])), kFields[dec(f[1])]});
  }
}

// A site from its 14 fields.
si::Site parse_site(std::span<const std::string_view> f) {
  si::Site s;
  s.entry = static_cast<usize>(hex(f[0]));
  s.exit = static_cast<usize>(hex(f[1]));
  s.test = static_cast<usize>(hex(f[2]));
  if (f[3] != "-") s.bottom = static_cast<usize>(hex(f[3]));
  const auto ray = split(f[4], '.');
  for (usize i = 0; i < 7; ++i) s.ray[i] = static_cast<u8>(dec(ray[i]));
  s.view = static_cast<usize>(hex(f[5]));
  if (f[6] != "-")
    for (const std::string_view r : split(f[6], '.')) (void)s.roots.push(static_cast<usize>(hex(r)));
  s.flags = static_cast<u32>(hex(f[7]));
  s.mask = static_cast<u32>(hex(f[8]));
  if (const usize at = f[9].find('@'); at != std::string_view::npos) {
    s.tmin = si::Tmin::in_reg(static_cast<u8>(dec(f[9].substr(1, at - 1))), static_cast<usize>(hex(f[9].substr(at + 1))));
  } else {
    s.tmin = si::Tmin::constant(std::bit_cast<f32>(static_cast<u32>(hex(f[9].substr(1)))));
  }
  outputs_of(f[10], s.outputs);
  loads_of(f[11], s.loads);
  if (f[12] != "-") {
    const auto b = split(f[12], ';');
    si::Body body;
    body.c = static_cast<usize>(hex(b[0]));
    body.j = static_cast<usize>(hex(b[1]));
    body.decision = static_cast<u8>(dec(b[2]));
    const u32 value = static_cast<u32>(hex(b[4]));
    body.commit = b[3] == "E" ? si::Commit::eq(value) : si::Commit::ne(value);
    outputs_of(b[5], body.candidates);
    loads_of(b[6], body.loads);
    s.body = body;
  }
  if (f[13] != "-") s.pair = static_cast<usize>(dec(f[13]));
  return s;
}

std::vector<u8> code_of(std::span<const std::string_view> words) {
  std::vector<u8> code;
  for (const std::string_view w : words) {
    const u32 v = static_cast<u32>(hex(w));
    for (u32 k = 0; k < 4; ++k) code.push_back(static_cast<u8>(v >> (8 * k)));
  }
  return code;
}

std::string site_case(const std::vector<std::string_view>& f) {
  const u64 hash = hex(f[0]);
  const bool wave64 = f[1] == "1";
  const u16 vgprs = static_cast<u16>(dec(f[2]));
  const usize n = static_cast<usize>(dec(f[3]));
  const std::span<const std::string_view> all(f);
  larp::shader::NativeProgram native;
  native.stage = larp::shader::HwStage::Cs;
  native.wave64 = wave64;
  native.vgprs = vgprs;
  native.layout = {{larp::shader::RootType::Descriptor, 0, 2, 0, 2, 0}};
  native.code = code_of(all.subspan(4 + 14 * n));
  const auto p = ir::build(native.code, wave64, vgprs);
  if (!p) return "build err " + p.error().message();
  std::vector<si::Site> sites;
  for (usize k = 0; k < n; ++k) sites.push_back(parse_site(all.subspan(4 + 14 * k, 14)));
  const auto plan = si::plan_sites(hash, sites, native, *p);
  if (!plan) return plan.error() == si::kPanicked ? "panic" : "err " + plan.error();
  std::string out = "ok " + std::to_string(plan->len()) + " " + std::string(plan->mode());
  for (const si::Planned& s : plan->sites) {
    out += fmt(" [%u %u %u %zu %zu ", s.ordinal, s.spare, s.fields, s.e, s.x) + (s.vcc ? std::to_string(*s.vcc) : "-");
    if (s.body) {
      out += fmt(" %zu.%zu %zu.%zu ", s.body->c.first, s.body->c.second, s.body->j.first, s.body->j.second);
      for (const bool b : s.body->blocks) out += b ? '1' : '0';
    }
    out += "]";
  }
  const auto q = si::apply(*plan, *p);
  if (!q) {
    const std::string why = q.error().message();
    if (why.find(ir::kUnreachableJoin) != std::string::npos) return "panic";
    return out + " apply err " + why;
  }
  out += " apply " + std::to_string(q->blocks.size()) + ":" + xs(fnv(dump(*q))) +
         fmt(" kept=%d", si::detail::loops_kept(native, *p, *q));
  std::string reads;
  for (const auto& b : q->blocks)
    for (const auto& i : b.insts) reads += regs(si::detail::reads_of(*q, i)) + ";";
  return out + " reads=" + xs(fnv(reads));
}

int sites_run(const char* path, u64 limit) {
  return each_line(path, limit, [](u64 c, const std::vector<std::string_view>& f) {
    std::printf("%llu %s\n", static_cast<unsigned long long>(c), site_case(f).c_str());
  });
}

// `refdiff emit reads <file> [n]`: what the checks of emit/sites.h read of each
// instruction of the programs of `ir-gen`'s kind (`wave64 vgprs words...`):
// ir::operand_reads, the old values the lowering reads, whether it reads
// other lanes' registers or makes a lane's value from other lanes', and its
// data sources; every 16th program in full, the others by FNV-1a.
int reads_run(const char* path, u64 limit) {
  return each_line(path, limit, [](u64 c, const std::vector<std::string_view>& all) {
    std::vector<std::string_view> f;
    for (const std::string_view w : all)
      if (!w.empty()) f.push_back(w);
    const auto p = ir::build(code_of(std::span<const std::string_view>(f).subspan(2)), f[0] == "1",
                             static_cast<u16>(dec(f[1])));
    std::string text = "-";
    if (p) {
      text.clear();
      for (const auto& b : p->blocks) {
        for (const auto& i : b.insts) {
          const auto data = si::detail::data_sources(i);
          text += regs(ir::operand_reads(*p, i)) + "/" + regs(si::detail::old_reads(i)) + "/" +
                  fmt("%d%d", si::detail::other_lanes(i), si::detail::across_lanes(i)) + (data ? regs(*data) : "-") + ";";
        }
      }
      if (c % 16 != 0) text = xs(fnv(text));
    }
    std::printf("%llu %s\n", static_cast<unsigned long long>(c), text.c_str());
  });
}

std::vector<u8> file_bytes(const std::string& path, bool* ok) {
  std::vector<u8> out;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    *ok = false;
    return out;
  }
  u8 buf[1 << 16];
  for (usize n; (n = std::fread(buf, 1, sizeof buf, f)) != 0;) out.insert(out.end(), buf, buf + n);
  std::fclose(f);
  return out;
}

std::string hex_of(std::span<const u8> b) {
  std::string out;
  for (const u8 x : b) out += fmt("%02x", x);
  return out;
}

// `refdiff emit key <spec>`: the names of a container's two entries in the
// Rust's shader cache (larp-gpu shader_cache.rs: `build`, `cached`), from the
// Rust's own sources, to hold against the files a released build wrote. The
// spec's lines: the container's file, the view heap's null slot, the end of
// the title's slots, the host's widest wave, the package version (not hashed
// since Neo patch upstream/0106: the line stays, so specs keep their form),
// then the files of `larp_shader::sources()` in its order and shader_cache.rs
// last. The switches, the loop limit, LARP_SHADER_OPT and the host-NVIDIA
// byte (upstream/0105; LARP_REFDIFF_HOST_NVIDIA=1) are this process's.
int key_run(const char* spec) {
  bool ok = true;
  const std::vector<u8> text = file_bytes(spec, &ok);
  if (!ok) return 2;
  std::vector<std::string> lines;
  std::string line;
  for (const u8 c : text) {
    if (c == '\n') {
      if (!line.empty()) lines.push_back(line);
      line.clear();
    } else if (c != '\r') {
      line += static_cast<char>(c);
    }
  }
  if (!line.empty()) lines.push_back(line);
  if (lines.size() < 6) return 2;
  const std::vector<u8> container = file_bytes(lines[0], &ok);
  const u32 heap = static_cast<u32>(std::strtoul(lines[1].c_str(), nullptr, 10));
  const u32 title = static_cast<u32>(std::strtoul(lines[2].c_str(), nullptr, 10));
  em::set_host_max_wave(static_cast<u32>(std::strtoul(lines[3].c_str(), nullptr, 10)));
  Blake3 build;
  for (usize i = 5; i < lines.size(); ++i) {
    const std::vector<u8> source = file_bytes(lines[i], &ok);
    build.pod(static_cast<u64>(source.size()));
    build.update(source);
  }
  if (!ok) return 2;
  build.pod(em::loop_limit());
  build.pod(heap);
  build.pod(title);
  build.pod(static_cast<u8>(em::host_uses_wave32()));
  build.pod(static_cast<u8>(em::host_nvidia()));
  for (const std::string_view name : larp::shader::kSwitches) {
    build.update(name.data(), name.size());
    build.update("=", 1);
    if (const char* value = std::getenv(std::string(name).c_str())) build.update(value, std::strlen(value));
    build.pod(u8{0});
  }
  build.pod(em::shader_opt());
  const std::array<u8, 32> id = build.finish256();
  const std::array<u8, 32> rules = bh::rules_for(container);
  const bool diagnostics = em::differs_by_diagnostics(container);
  std::printf("build %s\nrules %s\nwave32 %d diagnostics %d\n", hex_of(id).c_str(), hex_of(rules).c_str(),
              em::host_uses_wave32(), diagnostics);
  for (const std::string_view name : {std::string_view("shader.dxil"), std::string_view("shader-quad-mask.dxil")}) {
    // larp-pipeline CacheKey: id, 0, version (2), input.
    Blake3 key;
    key.update(name.data(), name.size());
    key.pod(u8{0});
    key.pod(u32{2});
    key.update(id);
    key.pod(static_cast<u8>(em::host_uses_wave32()));
    key.pod(static_cast<u8>(diagnostics));
    key.update(rules);
    key.update(container);
    const std::string h = hex_of(key.finish256());
    std::printf("%s %s/%s\n", std::string(name).c_str(), h.substr(0, 2).c_str(), h.substr(2).c_str());
  }
  return 0;
}
}  // namespace

int rules_run(const char* what, const char* path, u64 limit) {
  if (std::strcmp(what, "key") == 0) return key_run(path);
  if (std::strcmp(what, "sites") == 0) return sites_run(path, limit);
  if (std::strcmp(what, "reads") == 0) return reads_run(path, limit);
  return run(path, limit);
}
