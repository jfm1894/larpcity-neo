// refdiff gpu-neo-card <n>: Neo patches common/0002 and common/0003
// (gpu/neo_card.h, gpu/neo_advisor.h) with neo.rs's switch readers
// (gpu/neo.h) against the Rust's lines (gpu-mods-a's harness,
// src/gpu_neo_card.rs: neo.rs's asked_on, left_on, mib, opt_in, opt_out,
// neo/card.rs but the adapter's making, neo/advisor.rs, verbatim from the
// patched release). Both sides run the same stand-ins: the environment
// (LARP_NEO_CARD_RESERVE, LARP_NEO_CARD_TRIM, LARP_NEO_BUDGET_ADVISOR, set
// per case and said " e<tag>"), the switches forgotten at each case, the log
// (" [LEVEL message fields]"), and the adapter (none, or queries " q0/0+" /
// " q0/0-" answered in turn and the reservation " sr0/0/<bytes>+" or "-").
// A case: 1-14 operations of the readers and parse_reserve on a word,
// reserve_bytes, sets_again, kept_limit_over, says, the card's looked (two
// in nine), kept_limit, and the advisor's looked on a budget that falls,
// stays or rises (and is 0 one time in ten).
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "larp/gpu/neo.h"
#include "larp/gpu/neo_advisor.h"
#include "larp/gpu/neo_card.h"

using namespace larp;
namespace neo = larp::gpu::neo;
namespace card = larp::gpu::neo::card;
namespace advisor = larp::gpu::neo::advisor;

namespace {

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
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
std::map<std::string, std::string, std::less<>> g_env;

struct Adapter {
  std::deque<std::optional<card::VideoMemoryInfo>> queries;
  bool set_ok = false;
};
std::optional<Adapter> g_adapter;

constexpr std::string_view kWords[] = {
    "",     "0",    "1",     " 1 ",  "on",          "ON",          "On\r\n", "off",    "OFF ",
    "2",    "yes",  "true",  "auto", "512",         " 3000 ",      "+64",    "-1",     "0x10",
    "007",  "1.5",  "99999999999",   "18446744073709551615",       "18446744073709551616",
    "\xC2\xA0" "7\xE3\x80\x80",      "\t2048\n",    "1048577",     "4096",   "+",      " 0 ",
    "o n",
};
constexpr u32 kWordCount = sizeof kWords / sizeof kWords[0];
constexpr std::string_view kVars[] = {"LARP_NEO_CARD_RESERVE", "LARP_NEO_CARD_TRIM", "LARP_NEO_BUDGET_ADVISOR"};

std::optional<std::string> fake_var(std::string_view name) {
  const auto it = g_env.find(name);
  if (it == g_env.end()) return std::nullopt;
  return it->second;
}

void fake_say(Level level, std::string_view, std::string_view text) {
  g_said += std::format(" [{} {}]", level == Level::Warn ? "WARN" : "INFO", text);
}

bool fake_query(card::VideoMemoryInfo* out) {
  if (!g_adapter) return false;
  std::optional<card::VideoMemoryInfo> got;
  if (!g_adapter->queries.empty()) {
    got = g_adapter->queries.front();
    g_adapter->queries.pop_front();
  }
  g_said += " q0/0";
  if (!got) {
    g_said += "-";
    return false;
  }
  *out = *got;
  g_said += "+";
  return true;
}

bool fake_set(u64 bytes) {
  const bool ok = g_adapter && g_adapter->set_ok;
  g_said += std::format(" sr0/0/{}{}", bytes, ok ? "+" : "-");
  return ok;
}

std::optional<std::string_view> word() {
  if (r(8) == 0) return std::nullopt;
  return kWords[r(kWordCount)];
}

u64 bytes() {
  switch (r(6)) {
    case 0: return 0;
    case 1: return u64{r(16384)} << 20;
    case 2: return u64{r(1u << 30)};
    case 3:
    case 4: return u64{r(12000) + 2000} << 20;
    default: return ~u64{0} - u64{r(1u << 20)};
  }
}

u64 sat_add(u64 a, u64 b) { return a + b < a ? ~u64{0} : a + b; }
u64 sat_sub(u64 a, u64 b) { return a > b ? a - b : 0; }

u64 near(u64 x) {
  const u64 mb = u64{r(1200)} << 20;
  const u64 d = mb | u64{r(4)} * 12345;
  switch (r(5)) {
    case 0: return x;
    case 1: return sat_add(x, d);
    case 2:
    case 3: return sat_sub(x, d);
    default: return bytes();
  }
}

std::optional<card::VideoMemoryInfo> info() {
  if (r(5) == 0) return std::nullopt;
  card::VideoMemoryInfo i;
  i.budget = bytes();
  i.current_usage = bytes();
  i.available_for_reservation = bytes();
  i.current_reservation = r(2) == 0 ? 0 : bytes();
  return i;
}

card::Reserve asked() {
  switch (r(3)) {
    case 0: return {card::ReserveKind::Off, 0};
    case 1: return {card::ReserveKind::Target, 0};
    default: return {card::ReserveKind::Bytes, bytes()};
  }
}

std::string debug_opt(std::optional<u64> v) { return v ? std::format("Some({})", *v) : std::string("None"); }

void one_case() {
  card::detail::reset();
  advisor::detail::reset();
  g_env.clear();
  g_adapter.reset();
  for (const std::string_view v : kVars) {
    std::string tag;
    std::optional<std::string> value;
    switch (r(5)) {
      case 0: tag = "-"; break;
      case 1:
        tag = "1";
        value = "1";
        break;
      case 2: {
        const u32 mb = r(9000);
        tag = std::format("n{}", mb);
        value = std::format(" {} ", mb);
        break;
      }
      default:
        if (r(8) == 0) {
          tag = "-";
        } else {
          const u32 i = r(kWordCount);
          tag = std::format("w{}", i);
          value = std::string(kWords[i]);
        }
    }
    g_said += std::format(" e{}", tag);
    if (value) g_env.emplace(std::string(v), *value);
  }
  u64 budget = u64{r(10000) + 2000} << 20;
  const u32 ops = 1 + r(14);
  for (u32 k = 0; k < ops; ++k) {
    switch (r(9)) {
      case 0: {
        const std::optional<std::string_view> w = word();
        g_said += std::format(" w{}{}:{}:{}", neo::asked_on(w) ? 1 : 0, neo::left_on(w) ? 1 : 0,
                              debug_opt(neo::mib(w)), card::detail::reserve_name(card::parse_reserve(w)));
        break;
      }
      case 1: {
        const card::Reserve a = asked();
        const u64 t = bytes();
        const u64 v = bytes();
        g_said += std::format(" rb{}", card::reserve_bytes(a, t, v));
        break;
      }
      case 2: {
        const u64 a = r(3) == 0 ? 0 : bytes();
        const u64 b = near(a);
        g_said += std::format(" sa{}", card::sets_again(a, b) ? 1 : 0);
        break;
      }
      case 3: {
        const u64 l = bytes();
        const u64 t = bytes();
        const u64 u = near(t);
        g_said += std::format(" ko{}", card::detail::kept_limit_over(l, u, t));
        break;
      }
      case 4: {
        const u64 start = bytes();
        const u64 said_at = r(3) == 0 ? 0 : near(start);
        const u64 b = near(said_at);
        g_said += std::format(" sy{}", advisor::says(start, said_at, b) ? 1 : 0);
        break;
      }
      case 5:
      case 6: {
        const u64 system = r(4) == 0 ? near(budget) : budget;
        const u64 target = near(system);
        g_adapter.reset();
        if (r(6) != 0) {
          Adapter a;
          a.queries.push_back(info());
          a.queries.push_back(info());
          a.set_ok = r(4) != 0;
          g_adapter = std::move(a);
        }
        g_said += std::format(" lk{}/{}", system, target);
        card::looked(system, target);
        if (r(3) == 0) budget = near(budget);
        break;
      }
      case 7: {
        const u64 limit = r(4) == 0 ? 0 : bytes();
        const bool explicit_limit = r(4) == 0;
        const u64 target = bytes();
        const u64 used = near(target);
        const u64 got = card::kept_limit(limit, explicit_limit, used, target);
        g_said += std::format(" kl{}", got);
        break;
      }
      default: {
        const u64 fall = u64{r(400)} << 20;
        switch (r(4)) {
          case 0: budget = budget + (u64{r(200)} << 20); break;
          case 1: break;
          default: budget = sat_sub(budget, fall);
        }
        const u64 system = r(10) == 0 ? 0 : budget;
        const u64 used = near(budget);
        g_said += std::format(" al{}/{}", system, used);
        advisor::looked(system, used);
      }
    }
  }
}

}  // namespace

int gpu_neo_card_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-neo-card") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const neo::NeoCalls saved = neo::neo_calls();
  const card::CardCalls saved_card = card::card_calls();
  neo::set_neo_calls(neo::NeoCalls{&fake_var, &fake_say});
  card::CardCalls c;
  c.query = &fake_query;
  c.set_reservation = &fake_set;
  card::set_card_calls(c);
  g_mix = Mix{0x0c4d'0203};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  neo::set_neo_calls(saved);
  card::set_card_calls(saved_card);
  card::detail::reset();
  advisor::detail::reset();
  return 0;
}
