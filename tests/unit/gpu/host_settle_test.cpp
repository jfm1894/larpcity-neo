// host.rs's checks of a submission against the line of flights (host_settle.cpp, gpu-host-12b1): the joins; a list's
// steps blocked by what flights write (a copy's read counted, a run over an earlier read, a planned copy skipped);
// flying and stale_under_flights over stand-in copies. Every table and the plan and line changed are put back.
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_settle.h"

#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kBase = 0x5000'0000;
std::shared_ptr<sh::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(kBase + id * 0x40));
}
usize id_of(const sh::Shadow& s) { return (reinterpret_cast<usize>(&s) - kBase) / 0x40; }

ho::Step step(ho::Step::Kind kind, usize dst, usize src, usize len, std::shared_ptr<sh::Shadow> copy = nullptr) {
  ho::Step s;
  s.kind = kind;
  s.dst = dst;
  s.src = src;
  s.len = len;
  s.copy = std::move(copy);
  if (kind == ho::Step::Kind::Run || kind == ho::Step::Kind::Host || kind == ho::Step::Kind::HostRead) s.work = [] {};
  return s;
}

std::vector<std::tuple<usize, usize, usize>> g_merged;

}  // namespace

TEST(gpu_host_settle_joins) {
  std::vector<std::pair<usize, usize>> r{{0x10, 0x20}, {0x70, 0x70}};
  const std::vector<std::pair<usize, usize>> more{{0x20, 0x30}, {0x50, 0x50}, {0x40, 0x60}, {0x58, 0x68}};
  ho::join_ranges(r, more);
  // An empty range already there stays (only those added are left out).
  CK(r == std::vector<std::pair<usize, usize>>{{0x10, 0x30}, {0x40, 0x68}, {0x70, 0x70}});
  std::vector<std::tuple<usize, usize, usize>> c{{1, 0x10, 0x20}};
  const std::vector<std::tuple<usize, usize, usize>> cmore{{2, 0x20, 0x30}, {1, 0x20, 0x30}, {0, 0x40, 0x40}};
  ho::join_copy_ranges(c, cmore);
  CK(c == std::vector<std::tuple<usize, usize, usize>>{{1, 0x10, 0x30}, {2, 0x20, 0x30}});
}

TEST(gpu_host_settle_blocked) {
  auto saved_plan = std::move(ho::late_plan().planned);
  ho::late_plan().planned.clear();
  const std::vector<std::pair<usize, usize>> written{{0x100, 0x200}};
  const auto c0 = stand(0);
  const std::vector<std::tuple<usize, usize, usize>> by_copy{{reinterpret_cast<usize>(c0.get()), 0x100, 0x200}};
  using K = ho::Step::Kind;
  std::vector<ho::Step> steps;
  steps.push_back(step(K::Copy, 0x10, 0x180, 0x10));
  steps.push_back(step(K::Fill, 0x10, 0x180, 0x10));
  auto r = ho::blocked_by_steps(written, by_copy, steps);
  CK(r && r->first == ho::WHY_READ && r->second == 15);
  // A refresh of the copy that writes there is not blocked; another copy's is.
  std::vector<ho::Step> refresh;
  refresh.push_back(step(K::Refresh, 0, 0x100, 0x20, c0));
  CK(!ho::blocked_by_steps(written, by_copy, refresh));
  refresh.push_back(step(K::Exact, 0, 0x100, 0x20, stand(1)));
  r = ho::blocked_by_steps(written, by_copy, refresh);
  CK(r && r->second == 17);
  // A run takes precedence over an earlier read.
  steps.push_back(step(K::Run, 0, 0, 0));
  r = ho::blocked_by_steps(written, by_copy, steps);
  CK(r && r->first == ho::WHY_RUN && !r->second);
  CK(!ho::blocked_by_steps({}, by_copy, steps));
  // A planned copy is the card's: the fill's read is the one counted.
  ho::Planned p;
  p.kind = ho::Planned::Kind::Wait;
  ho::late_plan().planned.insert_or_assign(reinterpret_cast<usize>(&steps[0]), std::move(p));
  steps.pop_back();
  r = ho::blocked_by_steps(written, by_copy, steps);
  CK(r && r->second == 16);
  ho::late_plan().planned.clear();

  // blocked_by over lists: counted only when asked.
  ls::HostList a;
  ls::HostList b;
  a.deferred.copies.push_back(step(K::HostRead, 0, 0x1f0, 0x10));
  b.deferred.copies.push_back(step(K::Copy, 0x180, 0x10, 0x10));
  const std::vector<const ls::HostList*> runs{&a, &b};
  auto& stats = ho::late_stats();
  const u64 s16 = stats[16].load();
  const u64 s15 = stats[15].load();
  CK(ho::blocked_by(written, by_copy, runs, false) == ho::WHY_READ);
  CK(stats[16].load() == s16);
  CK(ho::blocked_by(written, by_copy, runs, true) == ho::WHY_READ);
  CK(stats[16].load() == s16 + 1 && stats[15].load() == s15);
  b.deferred.copies.push_back(step(K::Run, 0, 0, 0));
  CK(ho::blocked_by(written, by_copy, runs, true) == ho::WHY_RUN);
  CK(stats[16].load() == s16 + 1);
  stats[16].store(s16);
  ho::late_plan().planned = std::move(saved_plan);
}

TEST(gpu_host_settle_stale_and_flying) {
  const ho::SettleCalls saved = ho::settle_calls();
  const ho::FlightCalls saved_flights = ho::flight_calls();
  g_merged.clear();
  ho::SettleCalls sc;
  sc.writes_pending = [](sh::Shadow& s) { return id_of(s) != 1; };
  sc.merge_under_writes = [](sh::Shadow& s, usize address, usize len, usize& runs_left) {
    g_merged.emplace_back(id_of(s), address, len);
    runs_left -= 1;
    return id_of(s) == 2;
  };
  ho::set_settle_calls(sc);
  using K = ho::Step::Kind;
  const auto c0 = stand(0);
  const auto c1 = stand(1);
  ls::HostList a;
  ls::HostList b;
  a.deferred.copies.push_back(step(K::Refresh, 0, 0x120, 0x10, c0));
  a.deferred.copies.push_back(step(K::Refresh, 0, 0x100, 0x20, c1));
  b.deferred.copies.push_back(step(K::Exact, 0, 0x130, 0x20, c0));
  b.deferred.copies.push_back(step(K::GpuWrite, 0, 0x100, 0x100, c0));
  std::vector<const ls::HostList*> runs{&a, &b};
  CK(!ho::stale_under_flights(runs));
  CK(g_merged == std::vector<std::tuple<usize, usize, usize>>{{0, 0x120, 0x30}});
  ls::HostList c;
  c.deferred.copies.push_back(step(K::Refresh, 0, 0x10, 0x10, stand(2)));
  runs.push_back(&c);
  g_merged.clear();
  CK(ho::stale_under_flights(runs));
  CK(g_merged.size() == 2);

  // flying: with late, a settle under way or a flight in the line.
  ho::FlightCalls fc;
  fc.timing_on = [] { return false; };
  ho::set_flight_calls(fc);
  bool settling = false;
  {
    std::lock_guard lock(ho::line_mutex());
    settling = std::exchange(ho::line_locked().settling, true);
  }
  CK(ho::flying());
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().settling = false;
  }
  CK(!ho::flying());
  fc.timing_on = [] { return true; };
  ho::set_flight_calls(fc);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().settling = true;
  }
  CK(!ho::flying());
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().settling = settling;
  }
  ho::set_flight_calls(saved_flights);
  ho::set_settle_calls(saved);
}
