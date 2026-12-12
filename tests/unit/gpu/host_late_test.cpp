// What the queues and fences ask of the line of flights (host_settle.cpp, gpu-host-12b2): host.rs's own test
// late_signal_retains_fence_until_settled_or_dropped on real fences; late_signal behind a settle under way; late_met
// met by a flight's bottom-of-pipe write (from the flight's fence or its mark), or unsure and settled; the wiring.
// Every table and the line changed are put back.
#include "larp/gpu/host_settle.h"

#include <array>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "check.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/object.h"
#include "larp/gpu/queue.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace gq = larp::gpu::queue;
namespace fe = larp::gpu::fence;
namespace ob = larp::gpu::object;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

ob::This make_fence(u64 initial) {
  ob::This out = nullptr;
  CK(fe::create(nullptr, initial, 0, &fe::kFenceIids[0], &out) == ob::kOk);
  return out;
}
// IUnknown::Release through the object's own table.
u32 release_com(ob::This obj) {
  const auto rel = reinterpret_cast<u32 (*)(ob::This)>(const_cast<void*>(obj->table()[2]));
  return rel(obj);
}
u32 refs(ob::This obj) {
  ob::add_ref(obj);
  return release_com(obj);
}

std::vector<usize> g_settled;
bool g_met = false;

// The line emptied, settling off; what it held put back at the end.
struct SavedLine {
  ho::Line held;
  SavedLine() {
    std::lock_guard lock(ho::line_mutex());
    std::swap(held, ho::line_locked());
  }
  ~SavedLine() {
    std::lock_guard lock(ho::line_mutex());
    std::swap(held, ho::line_locked());
  }
};

}  // namespace

// host.rs's late_signal_tests::late_signal_retains_fence_until_settled_or_dropped.
TEST(gpu_host_late_signal_retains_fence_until_settled_or_dropped) {
  const ho::FlightCalls saved = ho::flight_calls();
  ho::set_flight_calls(ho::real_flight_calls());
  {
    ho::Line line;
    const ob::This f1 = make_fence(0);
    const ob::This f2 = make_fence(0);
    const ob::This f3 = make_fence(0);

    // Idle line does not enqueue or retain.
    CK(!line.push_signal(f1, 7));
    CK(refs(f1) == 1);

    // While a flight is settling, late signals retain their fence.
    line.settling = true;
    CK(line.push_signal(f1, 7));
    CK(refs(f1) == 2);
    CK(line.push_signal(f2, 9));
    CK(refs(f2) == 2);

    // Title releases f1 before settle: the deferred LateSignal keeps it alive.
    CK(release_com(f1) == 1);
    CK(fe::value(f1) == 0);

    // Settle both signals: f1 is written safely then freed on drop; f2 reaches 9 and drops to 1.
    std::vector<ho::Late> items = std::move(line.line);
    line.line.clear();
    for (ho::Late& item : items) {
      auto* s = std::get_if<ho::LateSignal>(&item);
      CK(s != nullptr);
      if (s != nullptr) ho::settle_late_signal(std::move(s->fence), s->value);
    }
    items.clear();
    CK(fe::value(f2) == 9);
    CK(refs(f2) == 1);
    CK(release_com(f2) == 0);

    // Dropping an unsettled LateSignal also releases its fence reference.
    CK(line.push_signal(f3, 11));
    CK(refs(f3) == 2);
    line.line.clear();
    CK(refs(f3) == 1);
    CK(release_com(f3) == 0);
  }
  ho::set_flight_calls(saved);
}

TEST(gpu_host_late_signal_behind_settle) {
  const ho::FlightCalls saved = ho::flight_calls();
  const SavedLine saved_line;
  ho::FlightCalls fc;
  fc.timing_on = [] { return true; };
  ho::set_flight_calls(fc);
  const ob::This f = make_fence(0);
  ho::set_line_landing(true);
  // Without late nothing goes behind.
  CK(!ho::late_signal(f, 3));
  fc.timing_on = [] { return false; };
  ho::set_flight_calls(fc);
  auto& stats = ho::late_stats();
  const u64 s14 = stats[14].load();
  CK(ho::late_signal(f, 3));
  CK(stats[14].load() == s14 + 1);
  CK(refs(f) == 2);
  ho::set_line_landing(false);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    CK(line.line.size() == 1 && !line.settling);
    line.line.clear();
  }
  // An idle line takes nothing.
  CK(!ho::late_signal(f, 4));
  CK(refs(f) == 1);
  CK(release_com(f) == 0);
  stats[14].store(s14);
  ho::set_flight_calls(saved);
}

TEST(gpu_host_late_met) {
  const ho::FlightCalls saved_flights = ho::flight_calls();
  const ho::SettleCalls saved = ho::settle_calls();
  const SavedLine saved_line;
  ho::FlightCalls fc;
  fc.timing_on = [] { return false; };
  ho::set_flight_calls(fc);
  ho::SettleCalls sc;
  sc.holds_for = [](const gq::ValueWait& wait, u64 value) { return value >= wait.reference; };
  sc.wait_met = [](const gq::ValueWait&) { return g_met; };
  sc.settle = [](usize why) { g_settled.push_back(why); };
  ho::set_settle_calls(sc);
  g_settled.clear();
  auto& stats = ho::late_stats();
  const u64 s13 = stats[13].load();

  gq::ValueWait wait;
  wait.address = 0x1000;
  wait.reference = 5;
  // An empty line: nothing to wait for.
  CK(!ho::late_met(wait));
  auto value = [](u64 v) {
    gq::Written w;
    w.kind = gq::Written::Kind::Value;
    w.value = v;
    return w;
  };
  auto put = [&](u64 mark, u64 v) {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.line.clear();
    ho::Flight f;
    f.queue = 1;
    f.fence = 20;
    line.line.emplace_back(std::move(f));
    line.line.emplace_back(ho::LateWrite{0x1000, value(v), 8, mark});
    line.written.clear();
  };
  // Met by the flight's write: behind its fence, or its mark before that.
  put(0, 7);
  auto r = ho::late_met(wait);
  CK(r && (*r)[0] == 0 && (*r)[1] == 20);
  put(12, 7);
  r = ho::late_met(wait);
  CK(r && (*r)[1] == 12);
  CK(stats[13].load() == s13 + 2);
  CK(g_settled.empty());
  // A value that does not meet it, over bytes no flight writes otherwise: not met, no settle.
  put(0, 2);
  CK(!ho::late_met(wait));
  CK(g_settled.empty());
  // A write of another kind over it: settled, then memory asked.
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    gq::Written t;
    t.kind = gq::Written::Kind::GpuTimestamp;
    line.line.emplace_back(ho::LateWrite{0x1004, t, 8, 0});
  }
  g_met = true;
  r = ho::late_met(wait);
  CK(r && (*r)[0] == 0 && (*r)[1] == 0);
  CK(g_settled == std::vector<usize>{ho::WHY_VALUE});
  // A write being landed meets it with no fence to wait behind.
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.line.clear();
    line.in_hand.emplace_back(0x1000, value(9), 8);
  }
  r = ho::late_met(wait);
  CK(r && (*r)[0] == 0 && (*r)[1] == 0);
  // Shaders may write it (the line's written): unsure, settled; not met after.
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.in_hand.clear();
    line.line.emplace_back(ho::Flight{});
    line.written.emplace_back(0x1000, 0x1010);
  }
  g_met = false;
  g_settled.clear();
  CK(!ho::late_met(wait));
  CK(g_settled.size() == 1);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.line.clear();
    line.written.clear();
  }
  // settle_for_fence and settle_for_suspend: their reasons, with late only.
  g_settled.clear();
  ho::settle_for_fence();
  ho::settle_for_suspend();
  fc.timing_on = [] { return true; };
  ho::set_flight_calls(fc);
  ho::settle_now(ho::WHY_RUN);
  CK(g_settled == std::vector<usize>{ho::WHY_FENCE, ho::WHY_SYNC});
  stats[13].store(s13);
  ho::set_settle_calls(saved);
  ho::set_flight_calls(saved_flights);
}

TEST(gpu_host_settle_hooks_filled) {
  const gq::QueueHooks queue = gq::queue_hooks();
  const fe::FenceHooks fence = fe::fence_hooks();
  ho::fill_settle_hooks();
  const gq::QueueHooks& q = gq::queue_hooks();
  CK(q.host_late_signal != nullptr && q.host_late_met != nullptr && q.host_settle_for_suspend != nullptr);
  CK(fe::fence_hooks().host_settle_for_fence != nullptr);
  gq::set_queue_hooks(queue);
  fe::set_fence_hooks(fence);
}
