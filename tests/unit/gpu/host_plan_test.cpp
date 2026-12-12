// host.rs's plan of a submission's card work (host_plan.cpp, gpu-host-12a): a fill whose bytes one copy's flight
// writes is planned on the card from that copy into the list's chunk on the card, else it waits; recheck_plan turns a
// stale fill into a wait and drops a stale copy; a card plan lets its D3D12 objects go once, after a move;
// fill_plan_hooks() fills draw's counters. Every table changed is put back.
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_plan.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"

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

std::shared_ptr<sh::Shadow> g_copy;
bool g_stale = false;
int g_released = 0;

// Copy 0 holds [0x100, 0x200), not the fed heap's.
struct Saved {
  ho::PlanCalls plan = ho::plan_calls();
  ho::FlightCalls flights = ho::flight_calls();
  Saved() {
    g_copy = stand(0);
    g_stale = false;
    g_released = 0;
    ho::PlanCalls p;
    p.find = [](u64 address, u64 len) -> std::shared_ptr<sh::Shadow> {
      return address >= 0x100 && address + len <= 0x200 ? g_copy : nullptr;
    };
    p.span = [](const sh::Shadow&) { return std::pair<u64, u64>{0x100, 0x100}; };
    p.offset_in = [](const sh::Shadow&, u64 a) -> std::optional<u64> {
      if (a < 0x100 || a >= 0x200) return std::nullopt;
      return a - 0x100;
    };
    p.left = [](const sh::Shadow&, u64 a) -> u64 { return a < 0x200 ? 0x200 - a : 0; };
    p.writes_stay = [](const sh::Shadow&) { return false; };
    p.stale_why = [](sh::Shadow& s, usize, usize) -> std::optional<usize> {
      if (!g_stale || id_of(s) != 0) return std::nullopt;
      return 2;
    };
    p.card_work = [] { return true; };
    p.release = [](void*) { ++g_released; };
    ho::set_plan_calls(p);
    ho::FlightCalls f;
    f.timing_on = [] { return false; };
    ho::set_flight_calls(f);
  }
  ~Saved() {
    {
      std::lock_guard lock(ho::line_mutex());
      ho::Line& line = ho::line_locked();
      line.line.clear();
      line.written.clear();
      line.by_copy.clear();
    }
    ho::late_plan().planned.clear();
    ho::set_plan_calls(plan);
    ho::set_flight_calls(flights);
    g_copy.reset();
  }
};

void put_line(usize owner) {
  std::lock_guard lock(ho::line_mutex());
  ho::Line& line = ho::line_locked();
  ho::Flight f;
  f.back.emplace_back(g_copy, std::vector<sh::Range>{});
  line.line.emplace_back(std::move(f));
  line.written = {{0x140, 0x160}};
  line.by_copy = {{owner, 0x140, 0x160}};
}

}  // namespace

TEST(gpu_host_plan_fill_on_card_then_rechecked) {
  const Saved saved;
  put_line(reinterpret_cast<usize>(g_copy.get()));
  ls::HostList list;
  list.scratch_.chunks.emplace_back(ho::Chunk(nullptr, 0x9000, 0, true), 0x100);
  ho::Step fill;
  fill.kind = ho::Step::Kind::Fill;
  fill.dst = 0x9010;
  fill.src = 0x140;
  fill.len = 0x20;
  list.deferred.copies.push_back(std::move(fill));
  ho::Step outside;
  outside.kind = ho::Step::Kind::Fill;
  outside.dst = 0x8000;
  outside.src = 0x150;
  outside.len = 0x10;
  list.deferred.copies.push_back(std::move(outside));
  const std::vector<const ls::HostList*> runs{&list};
  const u64 met = ho::batch_counters().fill_late[3].load();
  ho::plan_card_order(runs);
  CK(ho::batch_counters().fill_late[3].load() == met + 2);
  const auto& planned = ho::late_plan().planned;
  CK(planned.size() == 2);
  const ho::Step& first = list.deferred.copies[0];
  const ho::Step& second = list.deferred.copies[1];
  CK(ho::planned(first) && ho::planned(second));
  const ho::Planned& p = planned.at(reinterpret_cast<usize>(&first));
  CK(p.kind == ho::Planned::Kind::Fill && p.at == 0x10 && p.from == 0x40 && p.b == 0x140 && p.c == 0x160);
  // No chunk on the card holds the second's upload memory: it waits for its flight.
  CK(planned.at(reinterpret_cast<usize>(&second)).kind == ho::Planned::Kind::Wait);
  CK(!ho::recheck_plan());
  CK(planned.at(reinterpret_cast<usize>(&first)).kind == ho::Planned::Kind::Fill);
  g_stale = true;
  const u64 why = ho::plan_counters().recheck[8].load();
  CK(!ho::recheck_plan());
  CK(ho::plan_counters().recheck[8].load() == why + 1);
  CK(planned.size() == 2);
  CK(planned.at(reinterpret_cast<usize>(&first)).kind == ho::Planned::Kind::Wait);
  CK(ho::fill_chunk(list, 0x90f0, 0x20) == std::nullopt);
  CK(ho::fill_chunk(list, 0x90e0, 0x20) == std::optional(std::pair<ID3D12Resource*, u64>{nullptr, 0xe0}));
  // The stand-in chunk taken out, not given to the spare chunks.
  list.scratch_.chunks.clear();
}

TEST(gpu_host_plan_card_plan_lets_go_once) {
  const Saved saved;
  {
    ho::CardPlan plan;
    plan.check = ho::Held<ID3D12CommandList>(reinterpret_cast<ID3D12CommandList*>(0x10));
    plan.lists.emplace_back(true, ho::Prelude{ho::Held<ID3D12CommandAllocator>(
                                                  reinterpret_cast<ID3D12CommandAllocator*>(0x20)),
                                              ho::Held<ID3D12GraphicsCommandList>(
                                                  reinterpret_cast<ID3D12GraphicsCommandList*>(0x30))});
    plan.ranges.push_back(ho::CardRange{stand(1)});
    ho::Flight f;
    f.card = std::move(plan);
    CK(g_released == 0);
    ho::Flight moved = std::move(f);
    CK(g_released == 0);
    const ho::Touch* t = moved.touch_ref();
    CK(t == nullptr);
  }
  CK(g_released == 3);
}

TEST(gpu_host_plan_hooks_filled) {
  const gpu::draw::DrawHooks saved = gpu::draw::draw_hooks();
  ho::fill_plan_hooks();
  const u64 in_place = ho::plan_counters().constants_in_place.load();
  const u64 at3 = ho::plan_counters().card_constants[3].load();
  gpu::draw::draw_hooks().host_constants_in_place();
  gpu::draw::draw_hooks().host_card_constants(3);
  CK(ho::plan_counters().constants_in_place.load() == in_place + 1);
  CK(ho::plan_counters().card_constants[3].load() == at3 + 1);
  gpu::draw::set_draw_hooks(saved);
}
