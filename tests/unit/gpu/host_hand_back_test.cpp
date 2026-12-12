// host.rs's landing of what flights did (host_late.cpp, gpu-host-14a): declared_writes keyed by copy with a range
// once; hand_back joining only ranges that overlap or touch, skipping carded copies but putting every copy's ranges
// back; relay_hand_back joining and leaving the ranges held; read_backs' rows at the 256-byte pitch; late_line silent
// in the timing run and zeroing what it said; the real table's entries all set. Every table changed is put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_late.h"

#include <array>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_settle.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
const sh::Shadow* g_carded = nullptr;

ho::LateCalls saying() {
  ho::LateCalls k;
  k.debug = [](std::string_view t) { g_said.emplace_back(t); };
  k.release_waited = [] { return std::array<u64, 5>{}; };
  k.merged_stats = [] { return std::array<u64, 3>{}; };
  k.carded = [](const sh::Shadow& s) { return &s == g_carded; };
  k.relay_compared = [](sh::Shadow&, usize a, usize n) { g_said.push_back(std::format("compared {:x}+{:x}", a, n)); };
  k.relay_merge = [](sh::Shadow&, usize, usize n, std::vector<u8>&, std::vector<u8>&) -> usize { return n; };
  k.copy_back_with = [](sh::Shadow&, usize a, usize n, std::vector<sh::Range>) -> usize {
    g_said.push_back(std::format("back {:x}+{:x}", a, n));
    return 1;
  };
  k.copy_back_done = [](sh::Shadow&, std::span<const sh::Range> r) {
    g_said.push_back(std::format("done {}", r.size()));
  };
  k.find_all = [](std::span<const sh::Scan> work) {
    return std::vector<std::vector<sh::Range>>(work.size(), std::vector<sh::Range>{{0, 4}});
  };
  return k;
}

}  // namespace

TEST(gpu_host_hand_back_declared) {
  auto a = std::make_shared<sh::Shadow>();
  auto b = std::make_shared<sh::Shadow>();
  ls::HostList one;
  ls::HostList two;
  ho::Step w;
  w.kind = ho::Step::Kind::GpuWrite;
  w.copy = a;
  w.src = 0x100;
  w.len = 0x10;
  one.deferred.copies.push_back(std::move(w));
  ho::Step r;
  r.kind = ho::Step::Kind::Run;
  one.deferred.copies.push_back(std::move(r));
  one.card_declared.emplace_back(b, 0x200, 0x20);
  two.card_declared.emplace_back(a, 0x100, 0x10);
  two.card_declared.emplace_back(a, 0x300, 0x10);
  const std::vector<const ls::HostList*> runs{&one, &two, &one};
  const std::vector<ho::Declared> back = ho::declared_writes(runs);
  CK(back.size() == 2);
  CK(back[0].first == a && back[1].first == b);
  CK(back[0].second == std::vector<sh::Range>{{0x100, 0x110}, {0x300, 0x310}});
  CK(back[1].second == std::vector<sh::Range>{{0x200, 0x220}});
}

TEST(gpu_host_hand_back_joins) {
  const ho::LateCalls saved = ho::late_calls();
  ho::set_late_calls(saying());
  auto a = std::make_shared<sh::Shadow>();
  auto carded = std::make_shared<sh::Shadow>();
  g_carded = carded.get();
  const u64 before = ho::report_counters().copy_back[1].load();
  std::vector<ho::Declared> back;
  back.emplace_back(a, std::vector<sh::Range>{{0x40, 0x50}, {0x10, 0x20}, {0x20, 0x30}, {0x60, 0x70}, {0x48, 0x58}});
  back.emplace_back(carded, std::vector<sh::Range>{{0, 8}});
  g_said.clear();
  ho::hand_back(back);
  CK(g_said == std::vector<std::string>{"back 10+20", "back 40+18", "back 60+10", "done 5", "done 1"});
  CK(ho::report_counters().copy_back[1].load() == before + 3);
  g_said.clear();
  ho::relay_hand_back(back);
  CK(g_said == std::vector<std::string>{"compared 10+20", "compared 40+18", "compared 60+10"});
  CK(ho::report_counters().copy_back[1].load() == before + 3 + 12);
  g_carded = nullptr;
  g_said.clear();
  ho::set_late_calls(saved);
}

TEST(gpu_host_hand_back_read_backs) {
  const ho::LateCalls saved = ho::late_calls();
  static std::vector<u8> src(3 * 256);
  for (usize i = 0; i < src.size(); ++i) src[i] = static_cast<u8>(i);
  ho::LateCalls k = saying();
  k.map = [](ID3D12Resource*) -> void* { return src.data(); };
  k.unmap = [](ID3D12Resource*) { g_said.emplace_back("unmap"); };
  ho::set_late_calls(k);
  std::vector<u8> dst(3 * 10, 0xee);
  ls::HostList list;
  list.deferred.backs.push_back(ho::Back{reinterpret_cast<ID3D12Resource*>(usize{8}),
                                         reinterpret_cast<usize>(dst.data()), {4, 3, 10}});
  g_said.clear();
  ho::read_backs(list);
  CK(g_said == std::vector<std::string>{"unmap"});
  CK(dst[0] == 0 && dst[3] == 3 && dst[4] == 0xee && dst[10] == 0 && dst[13] == 3 && dst[20] == 0 && dst[29] == 0xee);
  list.deferred.backs.clear();
  g_said.clear();
  ho::set_late_calls(saved);
}

TEST(gpu_host_hand_back_late_line) {
  const ho::LateCalls saved = ho::late_calls();
  const ho::FlightCalls saved_flights = ho::flight_calls();
  ho::set_late_calls(saying());
  ho::FlightCalls f;
  f.timing_on = [] { return true; };
  ho::set_flight_calls(f);
  const u64 sent = ho::late_stats()[0].exchange(0);
  const u64 settles = ho::late_stats()[1].exchange(6);
  g_said.clear();
  ho::late_line(2.0);
  CK(g_said.empty());
  f.timing_on = [] { return false; };
  ho::set_flight_calls(f);
  // The kernel-read and arena lines (h38) are said only with reads.
  for (auto& n : larp::gpu::safecopy::arena_counts()) n.store(0);
  for (auto& r : larp::gpu::safecopy::not_in_place_counts()) for (auto& n : r) n.store(0);
  ho::late_line(2.0);
  CK(g_said.size() == 6);
  CK(g_said[0].starts_with("submissions sent ahead per frame: 0.0 in 3.0 settles,"));
  CK(ho::late_stats()[1].load() == 0);
  ho::late_stats()[0].store(sent);
  ho::late_stats()[1].store(settles);
  g_said.clear();
  ho::set_flight_calls(saved_flights);
  ho::set_late_calls(saved);
}

TEST(gpu_host_hand_back_real_table) {
  const ho::LateCalls r = ho::real_late_calls();
  CK(r.debug && r.release_waited && r.merged_stats && r.carded && r.relay_compared && r.relay_merge &&
     r.copy_back_with && r.copy_back_done && r.find_all && r.copyback_ran && r.readbacks_land && r.map && r.unmap);
}
