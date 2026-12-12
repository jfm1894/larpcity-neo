// host.rs's line of flights (host_flights.cpp, gpu-host-11b): release merges a copy's declared and closed ranges
// (a duplicate a race) and puts each copy's back once; a signal joins the line only behind something or a settle;
// IN_AIR answers flights_write(_only); fill_flight_hooks() fills draw's, fence's, list's and queue's late and the
// report's line_flights, which says no flight while another thread holds the line. Every table changed is put back.
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_flights.h"

#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kBase = 0x5000'0000;
std::shared_ptr<sh::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(kBase + id * 0x40));
}

std::vector<std::string> g_said;

struct Saved {
  ho::FlightCalls calls = ho::flight_calls();
  Saved() {
    g_said.clear();
    ho::FlightCalls c;
    c.copy_back_done = [](const sh::ShadowRef& copy, std::span<const sh::Range> ranges) {
      g_said.push_back(std::to_string((reinterpret_cast<usize>(copy.get()) - kBase) / 0x40) + ":" +
                       std::to_string(ranges.size()));
    };
    c.race = [](usize kind, const std::string&) { g_said.push_back("race " + std::to_string(kind)); };
    c.fence_retain = [](gpu::object::This) { return gpu::fence::FenceRef{}; };
    c.timing_on = [] { return false; };
    c.say = [](bool, std::string_view text) { g_said.emplace_back(text); };
    ho::set_flight_calls(c);
  }
  ~Saved() {
    ho::set_flight_calls(calls);
    ho::in_air_changed({}, {});
  }
};

}  // namespace

TEST(gpu_host_flights_release_signal_in_air) {
  const Saved saved;
  const auto c0 = stand(0);
  const auto c1 = stand(1);
  ho::Flight f;
  f.number = 7;
  f.back.emplace_back(c0, std::vector<sh::Range>{{0x10, 0x20}});
  f.closed.push_back(ho::Closed{c0, {{0x10, 0x20}, {0x40, 0x50}}, c1});
  f.closed.push_back(ho::Closed{c1, {{0x0, 0x10}}, c0});
  ho::release(f);
  CK(g_said == std::vector<std::string>{"race 1", "0:2", "1:1"});

  ho::Line line;
  CK(!line.push_signal(nullptr, 3));
  CK(line.line.empty());
  line.settling = true;
  CK(line.push_signal(nullptr, 3));
  CK(line.line.size() == 1);
  CK(ho::flights_of(line).empty());

  const std::vector<sh::Range> written{{0x100, 0x200}};
  const std::vector<std::tuple<usize, usize, usize>> by_copy{
      {reinterpret_cast<usize>(c0.get()), 0x100, 0x180}, {0, 0x180, 0x200}};
  ho::in_air_changed(written, by_copy);
  CK(ho::flights_write(0x1f0, 0x210));
  CK(!ho::flights_write(0x200, 0x210));
  CK(ho::flights_write_only(c0.get(), 0x100, 0x180));
  CK(!ho::flights_write_only(c0.get(), 0x100, 0x190));
  CK(ho::flights_write_only(c1.get(), 0x300, 0x310));
  CK(ho::late() && ho::fill_late());
}

TEST(gpu_host_flights_hooks_filled) {
  const Saved saved;
  const gpu::draw::DrawHooks draw = gpu::draw::draw_hooks();
  const gpu::fence::FenceHooks fence = gpu::fence::fence_hooks();
  const gpu::list::ListHooks list = gpu::list::list_hooks();
  const gpu::queue::QueueHooks queue = gpu::queue::queue_hooks();
  const auto line_flights = ho::report_hooks().line_flights;

  ho::fill_flight_hooks();
  const gpu::draw::DrawHooks& d = gpu::draw::draw_hooks();
  CK(d.host_late != nullptr && d.host_late());
  CK(d.host_flights_write != nullptr && d.host_flights_write_only != nullptr);
  CK(gpu::fence::fence_hooks().host_late != nullptr);
  CK(gpu::list::list_hooks().host_late != nullptr);
  CK(gpu::queue::queue_hooks().host_late != nullptr);
  const auto said = ho::report_hooks().line_flights;
  CK(said != nullptr);
  bool held_answer = true;
  {
    const std::lock_guard lock(ho::line_mutex());
    std::thread([&] { held_answer = said(); }).join();
  }
  CK(!held_answer);
  CK(said());
  CK(g_said.empty());

  gpu::draw::set_draw_hooks(draw);
  gpu::fence::set_fence_hooks(fence);
  gpu::list::set_list_hooks(list);
  gpu::queue::set_queue_hooks(queue);
  ho::report_hooks().line_flights = line_flights;
}
