// host.rs's ordering of the host queues and its sends (gpu/host_order.h), on stand-in calls: order waits once and
// not again for a value already waited for or reached; graphics_send goes behind the compute queue's flight only when
// its touch is named; send_groups signals each group; copies_behind_tiles waits once; fill_order_hooks sets only its
// three entries. Every table is put back; fake queues and fences are let go before the Host is.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_order.h"

#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayland.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {

std::string g_log;
u64 g_completed = 0;

void note(const std::string& s) {
  g_log += s;
  g_log += '\n';
}
usize num(const void* p) { return reinterpret_cast<usize>(p); }

struct Saved {
  ho::OrderCalls order = ho::order_calls();
  ~Saved() {
    {
      const std::lock_guard lock(ho::line_mutex());
      ho::line_locked().line.clear();
    }
    ho::set_order_calls(order);
  }
};

void stand_tables() {
  ho::OrderCalls c;
  c.completed = [](void* fence) {
    note(std::format("completed {}", num(fence)));
    return g_completed;
  };
  c.wait = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    note(std::format("wait {} {} {}", num(queue), num(fence), value));
    return {};
  };
  c.signal = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    note(std::format("signal {} {} {}", num(queue), num(fence), value));
    return {};
  };
  c.execute = [](void* queue, std::span<ID3D12CommandList* const> lists) {
    note(std::format("execute {} {}", num(queue), lists.size()));
  };
  c.sending = [](usize) {};
  c.behind = [](usize queue, u8 what) { note(std::format("behind {} {}", queue, what)); };
  c.card_clock = [](ho::Host&) -> ho::CardClock* { return nullptr; };
  c.fail = [](std::string what) { note("fail " + what); };
  ho::set_order_calls(c);
}

void fake_host(ho::Host& host) {
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  host.fences = {reinterpret_cast<void*>(usize{4}), reinterpret_cast<void*>(usize{5})};
  host.copy_queue = reinterpret_cast<void*>(usize{7});
  host.tiles_fence = reinterpret_cast<void*>(usize{8});
}
void let_go(ho::Host& host) {  // numbers, not the Host's to let go
  host.queues = {};
  host.fences = {};
  host.copy_queue = nullptr;
  host.tiles_fence = nullptr;
}

}  // namespace

TEST(gpu_host_order_waits_once) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  fake_host(host);
  g_completed = 3;
  g_log.clear();
  CHECK(ho::order(host, 0, 7, 2));
  CHECK(g_log == "completed 5\nwait 2 5 7\nbehind 0 2\n");
  g_log.clear();
  CHECK(!ho::order(host, 0, 6, 2));  // waited for 7 already
  CHECK(!ho::order(host, 1, 3, 2));  // the graphics queue's fence reached 3
  CHECK(g_log == "completed 4\n");
  std::array<u64, 2> submitted{4, 0};
  std::vector<ID3D12CommandList*> lists(3, nullptr);
  const std::vector<usize> ends{1, 1};
  g_log.clear();
  const auto sent = ho::send_groups(host, submitted, 1, lists, ends);
  CHECK(sent && sent->first == std::vector<u64>({1, 2}) && sent->second == 3 && submitted[1] == 3);
  CHECK(host.signalled[1].load() == 3);
  CHECK(g_log == "execute 3 1\nsignal 3 5 1\nexecute 3 0\nsignal 3 5 2\nexecute 3 2\nsignal 3 5 3\n");
  let_go(host);
}

TEST(gpu_host_order_graphics_send_behind_named_flight) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  fake_host(host);
  host.signalled[1].store(9);
  g_completed = 2;
  {
    ho::Flight f;
    f.queue = 1;
    f.fence = 6;
    f.touch = ho::FlightTouch::ready(std::make_unique<ho::Touch>());
    const std::lock_guard lock(ho::line_mutex());
    ho::line_locked().line.emplace_back(std::move(f));
  }
  g_log.clear();
  ho::graphics_send(host, 1, [](const ho::Touch&) { return false; });  // not named: still ordered (untold)
  CHECK(host.sends_made.load());
  CHECK(g_log == "completed 5\ncompleted 5\nwait 2 5 6\nbehind 0 2\n");
  g_log.clear();
  ho::graphics_send(host, 1, [](const ho::Touch&) { return true; });  // waited for 6 already
  CHECK(g_log == "completed 5\n");
  host.tiles_sent.store(2);
  g_completed = 1;
  g_log.clear();
  ho::copies_behind_tiles(host);
  ho::copies_behind_tiles(host);
  CHECK(g_log == "completed 8\nwait 7 8 2\n" && host.tiles_waited.load() == 2);
  let_go(host);
}

TEST(gpu_host_order_fill_hooks) {
  const ho::RelayCalls relay = ho::relay_calls();
  const ho::RelayLandCalls land = ho::relay_land_calls();
  ho::fill_order_hooks();
  CHECK(ho::relay_calls().order != relay.order && ho::relay_calls().flights != relay.flights);
  CHECK(ho::relay_land_calls().signal != land.signal);
  CHECK(ho::relay_calls().own_pair == relay.own_pair && ho::relay_land_calls().phase == land.phase);
  ho::set_relay_calls(relay);
  ho::set_relay_land_calls(land);
}
