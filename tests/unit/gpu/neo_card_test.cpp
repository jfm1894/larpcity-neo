// Neo patches common/0002 and common/0003 (gpu/neo_card.h, gpu/neo_advisor.h)
// with neo.rs's switch readers (gpu/neo.h): the Rust's own tests of neo.rs,
// neo/card.rs and neo/advisor.rs, a switch read and said once, the
// reservation set once and again when the budget moved, the trim's lines at
// powers of two, and the advisor's lines. On stand-ins; the tables are put
// back. The refdiff mode gpu-neo-card runs these against the Rust's lines.
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_advisor.h"
#include "larp/gpu/neo_card.h"

using namespace larp;
namespace neo = larp::gpu::neo;
namespace card = larp::gpu::neo::card;
namespace advisor = larp::gpu::neo::advisor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr u64 mb(u64 n) { return n << 20; }

std::map<std::string, std::string, std::less<>> g_env;
std::vector<std::string> g_lines;
std::optional<card::VideoMemoryInfo> g_info;
std::vector<u64> g_set;

// Stand-ins for the environment, the log and the adapter, for one test.
struct Fakes {
  neo::NeoCalls saved = neo::neo_calls();
  card::CardCalls saved_card = card::card_calls();
  Fakes() {
    g_env.clear();
    g_lines.clear();
    g_info.reset();
    g_set.clear();
    neo::set_neo_calls(neo::NeoCalls{
        [](std::string_view name) -> std::optional<std::string> {
          const auto it = g_env.find(name);
          return it == g_env.end() ? std::nullopt : std::optional<std::string>(it->second);
        },
        [](Level, std::string_view, std::string_view text) { g_lines.emplace_back(text); }});
    card::CardCalls c;
    c.query = [](card::VideoMemoryInfo* out) {
      if (!g_info) return false;
      *out = *g_info;
      return true;
    };
    c.set_reservation = [](u64 bytes) {
      g_set.push_back(bytes);
      return true;
    };
    card::set_card_calls(c);
    card::detail::reset();
    advisor::detail::reset();
  }
  ~Fakes() {
    neo::set_neo_calls(saved);
    card::set_card_calls(saved_card);
    card::detail::reset();
    advisor::detail::reset();
  }
};

}  // namespace

TEST(gpu_neo_an_opt_in_switch_is_on_only_for_one_or_on) {
  for (const char* v : {"1", " 1 ", "on", "ON", "On\r\n"}) CK(neo::asked_on(std::string_view(v)));
  CK(!neo::asked_on(std::nullopt));
  for (const char* v : {"", "0", "off", "yes", "true", "2", "auto"}) CK(!neo::asked_on(std::string_view(v)));
}

TEST(gpu_neo_an_opt_out_switch_is_off_only_for_zero_or_off) {
  CK(neo::left_on(std::nullopt));
  for (const char* v : {"1", "on", "", "yes"}) CK(neo::left_on(std::string_view(v)));
  for (const char* v : {"0", " 0", "off", "OFF "}) CK(!neo::left_on(std::string_view(v)));
}

TEST(gpu_neo_megabytes_are_a_plain_number) {
  CK(neo::mib(std::nullopt) == std::nullopt);
  CK(neo::mib(std::string_view("")) == std::nullopt);
  CK(neo::mib(std::string_view("-1")) == std::nullopt);
  CK(neo::mib(std::string_view(" 512 ")) == std::optional<u64>(512));
  CK(neo::mib(std::string_view("0")) == std::optional<u64>(0));
  CK(neo::mib(std::string_view("99999999999")) == std::optional<u64>(u64{1} << 20));
  CK(neo::mib(std::string_view("+64")) == std::optional<u64>(64));
  CK(neo::mib(std::string_view("+")) == std::nullopt);
  CK(neo::mib(std::string_view("18446744073709551616")) == std::nullopt);
}

TEST(gpu_neo_a_switch_is_read_and_said_once) {
  const Fakes f;
  neo::Switch cell{0};
  g_env["LARP_NEO_X"] = "on ";
  CK(neo::opt_in(cell, "LARP_NEO_X", "x"));
  g_env["LARP_NEO_X"] = "0";
  CK(neo::opt_in(cell, "LARP_NEO_X", "x"));
  REQUIRE(g_lines.size() == 1);
  CK(g_lines[0] == "neo: x (LARP_NEO_X, off unless 1) on=true");
  neo::Switch out{0};
  CK(neo::opt_out(out, "LARP_NEO_Y", "y"));
  CK(g_lines.back() == "neo: y (LARP_NEO_Y, on unless 0) on=true");
}

TEST(gpu_neo_card_the_reservation_is_off_unless_asked) {
  using card::ReserveKind;
  CK(card::parse_reserve(std::nullopt) == card::Reserve{});
  CK(card::parse_reserve(std::string_view("")) == card::Reserve{});
  CK(card::parse_reserve(std::string_view("0")) == card::Reserve{});
  CK(card::parse_reserve(std::string_view("off")) == card::Reserve{});
  CK(card::parse_reserve(std::string_view(" 1 ")) == card::Reserve{ReserveKind::Target, 0});
  CK(card::parse_reserve(std::string_view("on")) == card::Reserve{ReserveKind::Target, 0});
  CK(card::parse_reserve(std::string_view("3000")) == card::Reserve{ReserveKind::Bytes, mb(3000)});
  CK(card::detail::reserve_name(card::parse_reserve(std::string_view("3000"))) == "Bytes(3145728000)");
}

TEST(gpu_neo_card_no_more_is_reserved_than_the_system_lets) {
  using card::ReserveKind;
  CK(card::reserve_bytes({}, mb(6796), mb(3600)) == 0);
  CK(card::reserve_bytes({ReserveKind::Target, 0}, mb(6796), mb(3600)) == mb(3600));
  CK(card::reserve_bytes({ReserveKind::Target, 0}, mb(2000), mb(3600)) == mb(2000));
  CK(card::reserve_bytes({ReserveKind::Bytes, mb(9000)}, mb(6796), mb(3600)) == mb(3600));
  CK(card::reserve_bytes({ReserveKind::Bytes, mb(1000)}, mb(6796), mb(3600)) == mb(1000));
}

TEST(gpu_neo_card_set_once_and_again_when_the_budget_moved) {
  CK(card::sets_again(0, mb(7249)));
  CK(!card::sets_again(mb(7249), mb(7249)));
  CK(!card::sets_again(mb(7249), mb(7100)));
  CK(card::sets_again(mb(7249), mb(6900)));
  CK(card::sets_again(mb(6900), mb(7249)));
}

TEST(gpu_neo_card_nothing_is_kept_only_while_the_use_is_over_the_target) {
  const Fakes f;
  CK(card::detail::kept_limit_over(mb(320), mb(6000), mb(6796)) == mb(320));
  CK(card::detail::kept_limit_over(mb(320), mb(6796), mb(6796)) == mb(320));
  CK(card::detail::kept_limit_over(mb(320), mb(6797), mb(6796)) == 0);
  // An explicit limit and a use under the target never reach the switch.
  CK(card::kept_limit(mb(512), true, mb(7000), mb(6796)) == mb(512));
  CK(card::kept_limit(mb(320), false, mb(6000), mb(6796)) == mb(320));
  CK(card::kept_limit(0, false, mb(7000), mb(6796)) == 0);
  CK(g_lines.empty());
  // Off: the limit stands, said once.
  CK(card::kept_limit(mb(320), false, mb(7000), mb(6796)) == mb(320));
  CK(g_lines.size() == 1);
}

TEST(gpu_neo_card_trim_said_at_powers_of_two) {
  const Fakes f;
  g_env["LARP_NEO_CARD_TRIM"] = "1";
  for (int i = 0; i < 5; ++i) CK(card::kept_limit(mb(320), false, mb(7000), mb(6796)) == 0);
  // The switch's line, then the 1st, 2nd and 4th.
  REQUIRE(g_lines.size() == 4);
  CK(g_lines[1].ends_with("used_mb=7000 target_mb=6796 nth=1"));
  CK(g_lines[3].ends_with("nth=4"));
}

TEST(gpu_neo_card_reservation_set_once_and_again) {
  const Fakes f;
  g_env["LARP_NEO_CARD_RESERVE"] = "1";
  g_info = card::VideoMemoryInfo{mb(7249), mb(5000), mb(3600), 0};
  card::looked(mb(7249), mb(6796));
  REQUIRE(g_set.size() == 1);
  CK(g_set[0] == mb(3600));
  card::looked(mb(7100), mb(6650));
  CK(g_set.size() == 1);
  card::looked(mb(6900), mb(6400));
  CK(g_set.size() == 2);
  REQUIRE(g_lines.size() == 3);
  CK(g_lines[1].starts_with("neo card memory: reservation set with the system (LARP_NEO_CARD_RESERVE) asked_mb=3600 "
                            "ok=true"));
  // No adapter: nothing set, and the budget is kept as set.
  g_info.reset();
  card::looked(mb(6000), mb(5600));
  CK(g_set.size() == 2);
}

TEST(gpu_neo_card_reservation_off_by_default) {
  const Fakes f;
  g_info = card::VideoMemoryInfo{mb(7249), mb(5000), mb(3600), 0};
  card::looked(mb(7249), mb(6796));
  CK(g_set.empty());
  REQUIRE(g_lines.size() == 1);
  CK(g_lines[0].ends_with("on=false"));
}

TEST(gpu_neo_advisor_a_fall_is_said_at_256_mb_and_then_at_each_128_more) {
  CK(!advisor::says(mb(7249), 0, mb(7249)));
  CK(!advisor::says(mb(7249), 0, mb(7000)));
  CK(advisor::says(mb(7249), 0, mb(6993)));
  CK(!advisor::says(mb(7249), mb(6993), mb(6900)));
  CK(advisor::says(mb(7249), mb(6993), mb(6865)));
  // A budget that rose again is not said, and neither is the same fall twice.
  CK(!advisor::says(mb(7249), mb(6541), mb(6900)));
  CK(!advisor::says(mb(7249), mb(6541), mb(6541)));
}

TEST(gpu_neo_advisor_lines) {
  const Fakes f;
  advisor::looked(0, mb(100));
  CK(g_lines.empty());
  advisor::looked(mb(7249), mb(6000));
  CK(g_lines.size() == 1);  // the switch's line
  advisor::looked(mb(6993), mb(6500));
  REQUIRE(g_lines.size() == 2);
  CK(g_lines[1].starts_with("card memory advisor: Windows lowered this game's share of the graphics card's memory "
                            "from 7249 MB at the start to 6993 MB; it uses 6500 MB now, 6500 MB at most so far."));
  advisor::looked(mb(6900), mb(7000));
  REQUIRE(g_lines.size() == 3);
  CK(g_lines[2].starts_with("card memory advisor: the game uses 7000 MB of the graphics card's memory, more than the "
                            "6900 MB Windows gives it (7249 MB at the start)."));
  advisor::looked(mb(6880), mb(7000));
  CK(g_lines.size() == 3);
  g_env["LARP_NEO_BUDGET_ADVISOR"] = "0";
  advisor::detail::reset();
  advisor::looked(mb(7249), mb(6000));
  advisor::looked(mb(6000), mb(7000));
  CK(g_lines.size() == 4);
  CK(g_lines[3].ends_with("on=false"));
}
