// query.rs's recording half (query_record.cpp, gpu-host-g3) on stand-in calls: nested title queries counted in
// segments (one host query active at a time) and their steps at the end (from zero, then each segment's count);
// a query begun again while open; the open set full; an end without a begin; no host slot and no draw reaching the
// host (the old answer); a hand-over at a cut and the take-over on the next part; the close (the open ones the old
// answer, the slots resolved) and the reset; the layer's own work outside the queries; fill_query_hooks setting
// its entries and keeping the others. Every table is put back.
#include "larp/gpu/query_record.h"

#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/list.h"

using namespace larp;
namespace qr = larp::gpu::query;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
bool g_no_chunk = false;
std::shared_ptr<qr::Answers> g_answers;
std::vector<std::unique_ptr<u64[]>> g_data;
qr::OnList g_lists[2];
int g_heap_tag = 0;

const qr::HostList* list_at(int i) { return reinterpret_cast<const qr::HostList*>(&g_lists[i]); }
int which(const qr::HostList* l) { return reinterpret_cast<const qr::OnList*>(l) == &g_lists[0] ? 0 : 1; }

std::string at_of(const u8* dst) {
  return std::format("A{}", (reinterpret_cast<uptr>(dst) - g_answers->answer(0)) / 16);
}

qr::RecordCalls calls() {
  qr::RecordCalls c;
  c.on_list = [](const qr::HostList* l) -> const qr::OnList& { return *reinterpret_cast<const qr::OnList*>(l); };
  c.make_chunk = []() -> std::optional<qr::Chunk> {
    if (g_no_chunk) return std::nullopt;
    g_data.push_back(std::make_unique<u64[]>(qr::kChunk));
    return qr::Chunk{std::shared_ptr<void>(&g_heap_tag, [](void*) {}), std::shared_ptr<void>(&g_heap_tag, [](void*) {}),
                     g_data.back().get()};
  };
  c.begin_query = [](const qr::HostList* l, void*, u32 slot) { g_said.push_back(std::format("L{} begin {}", which(l), slot)); };
  c.end_query = [](const qr::HostList* l, void*, u32 slot) { g_said.push_back(std::format("L{} end {}", which(l), slot)); };
  c.resolve = [](const qr::HostList* l, void*, u32 n, void*) { g_said.push_back(std::format("L{} resolve {}", which(l), n)); };
  c.defer_write = [](const qr::HostList* l, u8* dst, gpu::queue::Written what, usize) {
    if (what.kind == gpu::queue::Written::Kind::Own) {
      g_said.push_back(std::format("L{} {} own {:x}", which(l), at_of(dst), what.value));
    } else {
      const uptr base = reinterpret_cast<uptr>(g_data.front().get());
      g_said.push_back(std::format("L{} {} add {}", which(l), at_of(dst), (static_cast<uptr>(what.value) - base) / 8));
    }
  };
  c.occlusion = [](qr::This heap, u32 index) -> std::shared_ptr<qr::Answers> {
    if (heap == nullptr || index >= g_answers->count()) return nullptr;
    return g_answers;
  };
  return c;
}

const qr::This kHeap = reinterpret_cast<qr::This>(usize{1});

struct Scope {
  qr::RecordCalls saved = qr::record_calls();
  Scope() {
    qr::set_record_calls(calls());
    g_said.clear();
    g_no_chunk = false;
    g_answers = std::make_shared<qr::Answers>(100);
    for (const qr::OnList& l : g_lists) {
      l.state = qr::Queries{};
      l.open_now = false;
      l.touched = false;
    }
  }
  ~Scope() {
    for (const qr::OnList& l : g_lists) l.state = qr::Queries{};
    g_data.clear();
    g_answers.reset();
    qr::set_record_calls(saved);
  }
};

std::string said() {
  std::string t;
  for (const std::string& s : g_said) t += s + ";";
  g_said.clear();
  return t;
}

}  // namespace

TEST(gpu_query_record_nested_segments) {
  Scope scope;
  const qr::HostList* l = list_at(0);
  qr::begin(l, kHeap, qr::kOcclusion, 5);
  CK(said() == "L0 begin 0;");
  CK(g_lists[0].open() && g_lists[0].has_work());
  qr::begin(l, kHeap, qr::kOcclusion, 6);
  CK(said() == "L0 end 0;L0 begin 1;");
  qr::drawn(l, true);
  qr::end(l, kHeap, qr::kOcclusion, 6);
  CK(said() == "L0 end 1;L0 A6 own 0;L0 A6 add 1;L0 begin 2;");
  qr::end(l, kHeap, qr::kOcclusion, 5);
  CK(said() == "L0 end 2;L0 A5 own 0;L0 A5 add 0;L0 A5 add 1;L0 A5 add 2;");
  CK(!g_lists[0].open() && g_lists[0].has_work());
  // Not occlusion, not a heap of ours, past its queries: nothing.
  qr::begin(l, kHeap, qr::kTimestamp, 1);
  qr::begin(l, nullptr, qr::kOcclusion, 1);
  qr::begin(l, kHeap, qr::kOcclusion, 100);
  CK(said().empty());
  // The answers are held once.
  CK(g_lists[0].state.held.size() == 1);
}

TEST(gpu_query_record_old_answers) {
  Scope scope;
  const qr::HostList* l = list_at(0);
  // Ended without a begin on the list.
  qr::end(l, kHeap, qr::kOcclusion, 3);
  CK(said() == "L0 A3 own 100000;");
  // Draws, none reaching the host.
  qr::begin(l, kHeap, qr::kOcclusion, 4);
  qr::drawn(l, false);
  g_said.clear();
  qr::end(l, kHeap, qr::kOcclusion, 4);
  CK(said() == "L0 end 0;L0 A4 own 0;L0 A4 add 0;L0 A4 own 100000;");
  // Begun again while open: the first is forgotten.
  qr::begin(l, kHeap, qr::kOcclusion, 7);
  qr::begin(l, kHeap, qr::kOcclusion, 7);
  CK(g_lists[0].state.open.size() == 1);
  qr::reset(l);
  CK(!g_lists[0].has_work() && g_lists[0].state.held.empty());
  // The open set full: the 65th the old answer, its segment begun for the others.
  g_said.clear();
  for (u32 i = 0; i < qr::kOpenMost + 1; ++i) qr::begin(l, kHeap, qr::kOcclusion, i);
  CK(g_lists[0].state.open.size() == qr::kOpenMost);
  CK(g_said.size() >= 3 && g_said[g_said.size() - 3] == "L0 end 63" && g_said[g_said.size() - 2] == "L0 A64 own 100000" &&
     g_said.back() == "L0 begin 64");
}

TEST(gpu_query_record_no_slot) {
  Scope scope;
  g_no_chunk = true;
  const qr::HostList* l = list_at(0);
  qr::begin(l, kHeap, qr::kOcclusion, 2);
  CK(said().empty());
  CK(g_lists[0].state.open.size() == 1 && g_lists[0].state.open[0].lost);
  qr::end(l, kHeap, qr::kOcclusion, 2);
  CK(said() == "L0 A2 own 0;L0 A2 own 100000;");
}

TEST(gpu_query_record_hand_over_and_close) {
  Scope scope;
  const qr::HostList* a = list_at(0);
  const qr::HostList* b = list_at(1);
  qr::begin(a, kHeap, qr::kOcclusion, 1);
  g_said.clear();
  std::vector<qr::Open> open = qr::hand_over(a);
  CK(said() == "L0 end 0;L0 A1 own 0;L0 A1 add 0;");
  REQUIRE(open.size() == 1);
  CK(open[0].cut && !open[0].fresh && open[0].slots.empty());
  CK(!g_lists[0].open());
  qr::take_over(b, std::move(open));
  CK(said() == "L1 begin 0;");
  CK(g_lists[1].open() && g_lists[1].state.held.size() == 1);
  // The layer's own work: outside the segment.
  qr::outside(b, [] { g_said.push_back("work"); });
  CK(said() == "L1 end 0;work;L1 begin 1;");
  // The close: the open one the old answer (its counts never recorded), the two slots resolved.
  qr::close(b);
  CK(said() == "L1 end 1;L1 A1 own 100000;L1 resolve 2;");
  CK(!g_lists[1].open() && g_lists[1].state.open.empty());
  // The first list: its one slot resolved; after its reset, nothing.
  qr::close(a);
  CK(said() == "L0 resolve 1;");
  qr::reset(a);
  qr::close(a);
  CK(said().empty());
}

TEST(gpu_query_record_fill_hooks) {
  const gpu::list::ListHooks lists = gpu::list::list_hooks();
  const gpu::draw::DrawHooks draw = gpu::draw::draw_hooks();
  const gpu::host::HostListCalls host = gpu::host::host_list_calls();
  qr::fill_query_hooks();
  CK(gpu::list::list_hooks().query_begin != nullptr && gpu::list::list_hooks().query_end != nullptr);
  CK(gpu::list::list_hooks().query_hand_over != nullptr && gpu::list::list_hooks().query_take_over != nullptr);
  CK(gpu::list::list_hooks().host_list_hold_answers != nullptr);
  CK(gpu::draw::draw_hooks().host_list_queries_open != nullptr && gpu::draw::draw_hooks().query_drawn != nullptr);
  CK(gpu::host::host_list_calls().queries_has_work != nullptr && gpu::host::host_list_calls().query_outside != nullptr);
  CK(gpu::host::host_list_calls().query_close != nullptr && gpu::host::host_list_calls().query_reset != nullptr);
  CK(gpu::list::list_hooks().host_list_commands == lists.host_list_commands);
  CK(gpu::draw::draw_hooks().view_address == draw.view_address);
  // A hand-over with nothing open boxes nothing; a null box is taken over as none.
  gpu::list::list_hooks().query_take_over(nullptr, nullptr);
  gpu::list::set_list_hooks(lists);
  gpu::draw::set_draw_hooks(draw);
  gpu::host::set_host_list_calls(host);
}
