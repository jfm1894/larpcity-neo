// `refdiff gpu-cardzones-sums <n>` (the Rust side: rd/mk_c2.py's, cardzones.rs's sums verbatim on stand-ins, with the
// same driver; the module's HashMaps as BTreeMaps there, their order being unspecified, and its OnceLocks read again
// per generation): LARP_CARD_TIMES and the names file set per case (values on and off, a file of lines of several
// shapes, \n or \r\n, now and then not UTF-8, or not there), frames, the title's phase, waits put on a queue,
// submissions sent and their Sending taken, lists landed on either queue (1-5 marks of twelve names, timestamps up or
// back, a measured read-back, two out of order), marks not taken, reports, programs' and pipelines' names (made once
// and kept), between() alone. The stand-ins say every ask (the environment, the file, the queue's clock: none one time
// in six, else about now at one of five rates, 0 among them). Never two draws in one expression.
#include "larp/gpu/cardzones.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/pipeline.h"

using namespace larp;

namespace {

namespace cz = larp::gpu::cardzones;
namespace pl = larp::gpu::pipeline;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix{0};
std::string g_out;
std::array<u64, 2> g_now{};
std::optional<std::string> g_times;
std::optional<std::string> g_names;
std::string g_file;

u32 r(u32 n) { return g_mix.below(n); }
void said(const std::string& s) { g_out += s; }
u64 sat_sub(u64 a, u64 b) { return a > b ? a - b : 0; }

constexpr std::array<const char*, 8> kTimesV{nullptr, "", "0", "1", "00", "yes", " 0", "0 "};
constexpr std::array<const char*, 4> kNamesP{nullptr, "names", "names", "missing"};
constexpr std::array<const char*, 6> kHashes{"aa11", "bb22", "cc33", "dd44", "ee55", ""};
constexpr std::array<const char*, 5> kFnames{"blur", "tone map", "x\xC3\xA9\xE5\x90\x8D", "", "a + b"};
const std::array<std::string, 4> kBad{std::string("\xC0\x80"), std::string("\xED\xA0\x80"), std::string("\xE2\x82"),
                                      std::string("\xF4\x90\x80\x80")};
constexpr std::array<const char*, 3> kStages{"vs", "ps", "cs"};
constexpr std::array<const char*, 4> kScopes{nullptr, "shadows", "lights", "post"};
constexpr std::array<const char*, 12> kMnames{
    "draws: vs aa11 + ps bb22",
    "draws: ps cc33",
    "draws",
    "dispatches",
    "cs dd44",
    "list start, before a draw or dispatch",
    "a + b",
    "draws: one + two + three",
    "draws:  + ",
    "zz",
    "draws: blur [ps aa11 vs + x]",
    "between lists",
};
constexpr std::array<u64, 5> kHz{0, 1000, 50'000, 1'000'000, 3};

std::optional<std::string> env(const char* name) {
  const std::optional<std::string> v = std::string_view(name) == "LARP_CARD_TIMES" ? g_times : g_names;
  said(std::format(" e{}", name[5]));
  return v;
}
std::optional<std::string> read_file(const std::string& path) {
  said(std::format(" rf{}", path));
  if (path != "names") return std::nullopt;
  return g_file;
}
std::optional<std::pair<u64, u64>> queue_clock(usize queue) {
  if (r(6) == 0) {
    said(std::format(" k{}-", queue));
    return std::nullopt;
  }
  const u64 up = r(40);
  const u64 clock = sat_sub(g_now[queue] + up, 20);
  const u64 hz = kHz[r(5)];
  said(std::format(" k{}:{},{}", queue, clock, hz));
  return std::pair<u64, u64>{clock, hz};
}
void info(std::string_view text) { said(std::format(" info<{}>", text)); }
void framewaits_report(f64 frames) { said(std::format(" fw{}", static_cast<u64>(frames))); }
void tablefill_report(f64 frames) { said(std::format(" tf{}", static_cast<u64>(frames))); }
void ways_report(f64 frames) { said(std::format(" wr{}", static_cast<u64>(frames))); }

std::string st(const cz::Sum& s) { return std::format("{}/{}/{}", s.stretches, s.ticks, s.longest); }

std::string names_file() {
  std::string f;
  const u32 n = r(7);
  for (u32 k = 0; k < n; ++k) {
    const u32 kind = r(8);
    const usize h = r(6);
    const usize i = r(5);
    const std::string_view hash = kHashes[h];
    const std::string_view name = kFnames[i];
    std::string line;
    switch (kind) {
      case 0: line = std::format("{}\t{}", hash, name); break;
      case 1: line = std::format("{}\t{}\textra", hash, name); break;
      case 2: line = std::string(hash); break;
      case 3: line = std::format("{}\t", hash); break;
      case 4: line = std::format("\t{}", name); break;
      case 5: line = std::format("{}\t{}\r", hash, name); break;
      case 6: break;
      default: line = std::format("{}\t{}\r\r", hash, name); break;
    }
    f += line;
    const bool crlf = r(3) == 0;
    bool ended = k + 1 < n;
    if (!ended) ended = r(2) == 0;
    if (ended) f += crlf ? "\r\n" : "\n";
  }
  if (r(8) == 0) {
    const usize b = r(4);
    f += kBad[b];
  }
  return f;
}

cz::Sending some_sent(usize q, cz::Sending last) {
  const u32 how = r(3);
  if (how == 0) return last;
  if (how == 1) return cz::Sending{};
  const u64 submission = r(4);
  const bool zero = r(3) == 0;
  u64 clock = 0;
  if (!zero) {
    const u64 up = r(160);
    clock = sat_sub(g_now[q] + up, 80);
  }
  const u8 behind = static_cast<u8>(r(16));
  return cz::Sending{submission, clock, behind};
}

void land(usize q, u64 start, cz::Sending last) {
  const usize n = 1 + r(5);
  std::vector<cz::Mark> marks;
  std::string which;
  for (usize k = 0; k < n; ++k) {
    const usize i = r(12);
    which += std::format("{}", i);
    marks.push_back(cz::Mark{nullptr, kMnames[i]});
  }
  std::vector<u64> t{start};
  for (usize k = 0; k < n; ++k) {
    const u32 kind = r(3);
    const u64 at = t[k];
    u64 v = 0;
    if (kind == 0) {
      v = at + r(4);
    } else if (kind == 1) {
      v = at + r(60);
    } else {
      v = sat_sub(at, r(5));
    }
    t.push_back(v);
  }
  const bool probed = r(3) == 0;
  if (probed) {
    const u64 d = r(20);
    const u64 at = t[n];
    t.push_back(d < 5 ? sat_sub(at, d) : at + d);
  }
  const cz::Sending sent = some_sent(q, last);
  std::string ts;
  for (usize k = 0; k < t.size(); ++k) ts += std::format("{}{}", k > 0 ? "," : "", t[k]);
  said(std::format(" L{}:{}{} m{} s{}.{}.{}", q, ts, probed ? "p" : "", which, sent.submission, sent.clock,
                   sent.behind));
  cz::landed_sums(q, marks, t, n + 1, probed, sent);
}

}  // namespace

int gpu_cardzones_sums_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-cardzones-sums") return -1;
  const u32 n = argc > 2 ? static_cast<u32>(std::strtoul(argv[2], nullptr, 10)) : 30000;
  cz::CardzonesCalls c;
  c.env = env;
  c.read_file = read_file;
  c.queue_clock = queue_clock;
  c.info = info;
  c.framewaits_report = framewaits_report;
  c.tablefill_report = tablefill_report;
  c.ways_report = ways_report;
  cz::set_cardzones_calls(c);
  cz::detail::forget_env();
  cz::Sending last{};
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0xca7d'2045ull ^ (u64{kase} << 20)};
    said(std::format("c{}:", kase));
    std::vector<std::unique_ptr<pl::HostPipeline>> pool;
    const u32 ops = 1 + r(16);
    for (u32 k = 0; k < ops; ++k) {
      const u32 op = r(20);
      if (op == 0) {
        const usize t = r(8);
        const usize p = r(4);
        const std::string file = names_file();
        said(std::format(" E{}.{}.{}", t, p, file.size()));
        g_times = kTimesV[t] != nullptr ? std::optional<std::string>(kTimesV[t]) : std::nullopt;
        g_names = kNamesP[p] != nullptr ? std::optional<std::string>(kNamesP[p]) : std::nullopt;
        g_file = file;
        cz::detail::forget_env();
      } else if (op == 1) {
        said(" F");
        cz::frame();
      } else if (op == 2) {
        const usize i = r(4);
        said(std::format(" T{}", i));
        const char* was = cz::title_records(kScopes[i]);
        said(std::format(">{}", was != nullptr ? was : "-"));
      } else if (op == 3) {
        const usize q = r(2);
        const usize b = r(3);
        const u8 what = std::array<u8, 3>{cz::kWaitCopy, cz::kWaitOther, cz::kWaitFetch}[b];
        said(std::format(" B{}.{}", q, what));
        cz::behind(q, what);
      } else if (op == 4 || op == 5) {
        const usize q = r(2);
        said(std::format(" S{}", q));
        cz::sending(q);
      } else if (op == 6) {
        last = cz::sent_at();
        said(std::format(" A{}.{}.{}", last.submission, last.clock, last.behind));
      } else if (op >= 7 && op <= 9) {
        const usize q = r(2);
        const u64 up = r(30);
        const u64 start = g_now[q] + 1 + up;
        g_now[q] = start;
        if (cz::times()) land(q, start, last);
      } else if (op == 10) {
        const usize q = r(2);
        const u64 up = r(30);
        const u64 a = g_now[q] + 1 + up;
        const u64 up2 = r(30);
        const u64 b = a + 1 + up2;
        g_now[q] = b;
        if (cz::times()) {
          land(q, b, last);
          land(q, a, last);
        }
      } else if (op == 11) {
        said(" X");
        cz::full();
      } else if (op == 12 || op == 13) {
        said(" R");
        cz::report();
      } else if (op == 14) {
        const usize s = r(3);
        const usize h = r(6);
        const std::string name = cz::program(kStages[s], kHashes[h]);
        said(std::format(" P<{}>", name));
      } else if (op == 15) {
        const bool reuse = r(3) == 0;
        if (reuse && !pool.empty()) {
          const usize i = r(static_cast<u32>(pool.size()));
          const char* name = cz::pipeline(*pool[i]);
          said(std::format(" Q{}<{}>", i, name));
        } else {
          auto p = std::make_unique<pl::HostPipeline>();
          p->compute = r(2) == 1;
          const u32 count = r(3);
          for (u32 j = 0; j < count; ++j) {
            const usize s = r(3);
            const usize h = r(6);
            pl::Stage stage;
            stage.shader = std::make_shared<pl::Shader>(kStages[s], std::string(kHashes[h]), std::vector<u8>{});
            p->stages.push_back(std::move(stage));
          }
          pool.push_back(std::move(p));
          const char* name = cz::pipeline(*pool.back());
          said(std::format(" Qn<{}>", name));
        }
      } else if (op == 16) {
        const int t = cz::times() ? 1 : 0;
        const int o = cz::on() ? 1 : 0;
        const int d = cz::draws_by_pipeline() ? 1 : 0;
        const usize l = cz::limit();
        said(std::format(" ?{}{}{}.{}", t, o, d, l));
      } else if (op == 17) {
        const u8 b = static_cast<u8>(r(9));
        said(std::format(" N{}<{}>", b, cz::behind_name(b)));
      } else if (op == 18) {
        const usize q = r(2);
        said(std::format(" W{}", q));
        const cz::Sending s = cz::sending_now(q);
        said(std::format(">{}.{}.{}", s.submission, s.clock, s.behind));
      } else {
        const usize q = r(2);
        const u64 late = r(30);
        said(std::format(" G{}.{}", q, late));
        const cz::Gaps g = cz::between(q, late);
        said(std::format(" {} {} {} {} {}", st(g.all), st(g.inside), st(g.unsent), st(g.sent), st(g.unknown)));
        for (usize b = 0; b < 8; ++b) {
          said(std::format(" [{} {} {}]", st(g.sent_behind[b]), st(g.sent_late[b]), st(g.sent_lead[b])));
        }
        for (const auto& [name, s] : g.after) said(std::format(" a<{}>{}", name, st(s)));
      }
    }
    // A carriage return of a name is said as <CR> (the output is read as text).
    std::string text;
    for (const char ch : g_out) {
      if (ch == '\r') {
        text += "<CR>";
      } else {
        text += ch;
      }
    }
    std::fputs(text.c_str(), stdout);
    std::fputs("\n", stdout);
    g_out.clear();
  }
  return 0;
}
