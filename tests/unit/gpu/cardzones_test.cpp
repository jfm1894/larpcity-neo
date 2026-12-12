// cardzones.rs's sums (gpu-mods-c-2): LARP_CARD_TIMES's value, the names file's lines, UTF-8 as Rust takes it, the
// waits' names and the time between lists by how the next came to the queue; its list side (gpu-mods-c-3): a host
// list's marks, close and landing on stand-in D3D12 calls, an OwnerLanded's limit. The module's calls are refdiffed
// as gpu-cardzones-sums and gpu-cardzones-list.
#include "larp/gpu/cardzones.h"

#include <array>

#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/host_list.h"
#include "check.h"

using namespace larp;
namespace cz = larp::gpu::cardzones;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_cardzones_times_value_and_names_file_lines) {
  CK(!cz::parse_times(std::nullopt));
  CK(!cz::parse_times(std::string()));
  CK(!cz::parse_times(std::string("0")));
  CK(cz::parse_times(std::string("1")) && cz::parse_times(std::string("00")) && cz::parse_times(std::string(" 0")));
  const std::vector<std::string_view> l = cz::detail::lines("a\tb\r\nc\n\nd\r");
  CK(l.size() == 4 && l[0] == "a\tb" && l[1] == "c" && l[2].empty() && l[3] == "d\r");
  CK(cz::detail::lines("x\n").size() == 1 && cz::detail::lines("").empty());
  CK(cz::detail::utf8("x\xC3\xA9\xE5\x90\x8D\xF0\x9F\x98\x80"));
  CK(!cz::detail::utf8("\xC0\x80") && !cz::detail::utf8("\xED\xA0\x80") && !cz::detail::utf8("\xE2\x82"));
  CK(!cz::detail::utf8("\xF4\x90\x80\x80") && !cz::detail::utf8("\x80"));
  CK(std::string_view(cz::behind_name(0)) == "no wait put on the queue");
  CK(std::string_view(cz::behind_name(cz::kWaitFetch)) == "behind a wait for the relay's fetch");
  CK(std::string_view(cz::behind_name(cz::kWaitCopy | cz::kWaitOther)) == "behind waits of several kinds");
}

TEST(gpu_cardzones_between_lists_by_how_the_next_came) {
  // Queue 1, fresh: the first list sets the reach; then one of its submission (inside), one sent at 140 after the
  // reach of 120 (unsent 20, sent 10), one whose send was not read (unknown).
  const std::vector<cz::Mark> marks{cz::Mark{nullptr, "work"}};
  const auto land = [&](u64 a, u64 b, cz::Sending s) {
    const std::vector<u64> t{a, b};
    cz::landed_sums(1, marks, t, 2, false, s);
  };
  (void)cz::between(1, 0);
  land(100, 110, cz::Sending{7, 0, 0});
  land(115, 120, cz::Sending{7, 0, 0});
  land(150, 160, cz::Sending{8, 140, cz::kWaitCopy});
  land(170, 180, cz::Sending{9, 0, 0});
  const cz::Gaps g = cz::between(1, 100);
  CK(g.all.stretches == 3 && g.all.ticks == 5 + 30 + 10);
  CK(g.inside.ticks == 5 && g.unsent.ticks == 20 && g.sent.ticks == 10 && g.unknown.ticks == 10);
  CK(g.sent_behind[cz::kWaitCopy].ticks == 10 && g.sent_late[cz::kWaitCopy].ticks == 10);
  CK(g.after.size() == 1 && g.after.at("work").ticks == 15);
}

namespace {
// Stand-in D3D12 for the list side: one query heap and one read-back buffer of 16 words each, timestamps 100, 110...
std::array<u64, 16> g_heap{};
std::array<u64, 16> g_back{};
u64 g_clock = 100;
int g_released = 0;
int g_device = 0;
}  // namespace

TEST(gpu_cardzones_list_marks_close_and_land) {
  cz::CardzonesCalls c;
  c.env = [](const char* name) -> std::optional<std::string> {
    if (std::string_view(name) == "LARP_CARD_TIMES") return std::string("1");
    return std::nullopt;
  };
  c.queue_clock = [](usize) -> std::optional<std::pair<u64, u64>> { return std::nullopt; };
  c.device = []() -> void* { return &g_device; };
  c.host_present = []() { return true; };
  c.create_query_heap = [](void*, u32 count) -> void* { return count <= g_heap.size() ? g_heap.data() : nullptr; };
  c.create_readback = [](void*, u64 bytes) -> void* { return bytes <= 8 * g_back.size() ? g_back.data() : nullptr; };
  c.map = [](void* resource) -> void* { return resource; };
  c.committed = [](void*) {};
  c.release = [](void*) { ++g_released; };
  c.end_query = [](ID3D12GraphicsCommandList*, void* heap, u32 index) {
    static_cast<u64*>(heap)[index] = g_clock;
    g_clock += 10;
  };
  c.resolve = [](ID3D12GraphicsCommandList*, void* heap, u32 start, u32 count, void* back, u64 offset) {
    for (u32 i = 0; i < count; ++i) static_cast<u64*>(back)[offset / 8 + i] = static_cast<u64*>(heap)[start + i];
  };
  cz::set_cardzones_calls(c);
  cz::detail::forget_env();
  CK(cz::times() && cz::on());
  {
    // An OwnerLanded: 2 marks and the close's and a measured read-back's timestamps (a heap of 4).
    cz::OwnerLanded owner;
    auto* fg = reinterpret_cast<ID3D12GraphicsCommandList*>(0x100);
    owner.begin(fg, "fg");
    owner.mark(fg, "fg: blend");
    owner.mark(fg, "fg: more");
    {
      const std::scoped_lock lock(owner.zones().mu);
      CK(owner.zones().m.marks.size() == 2 && owner.zones().m.stamps.has_value());
      CK(owner.zones().m.stamps->count == 4);
    }
    owner.not_sent();
  }
  CK(g_released == 2);
  g_released = 0;
  g_clock = 100;
  {
    larp::gpu::list::HostList hl;
    hl.list = reinterpret_cast<ID3D12GraphicsCommandList*>(0x200);
    // A host list's heap is limit() + 2 = 4097 timestamps: too many for the stand-in, so no timestamps are taken.
    cz::own(hl, cz::kStart);
    {
      const std::scoped_lock lock(hl.zones.mu);
      CK(hl.zones.m.marks.empty() && !hl.zones.m.on && !hl.zones.m.stamps.has_value());
    }
    // Given stamps of its own, it takes them: two marks (the same kind twice is one), the close's.
    {
      const std::scoped_lock lock(hl.zones.mu);
      cz::Stamps s;
      s.heap = g_heap.data();
      s.back = g_back.data();
      s.at = g_back.data();
      s.count = 6;
      hl.zones.m.stamps = std::move(s);
    }
    // (The mark that took none left its key: a reset forgets it.)
    cz::discard(hl);
    cz::own(hl, cz::kStart);
    cz::own(hl, cz::kStart);
    cz::mark(hl, 2, [](const void*) { return std::string("work"); }, nullptr);
    cz::close(hl);
    {
      const std::scoped_lock lock(hl.zones.mu);
      const cz::Marks& m = hl.zones.m;
      CK(m.marks.size() == 2 && m.marks[0].name == cz::kStart && m.marks[1].name == "work" && m.closed == 3);
      CK(g_back[0] == 100 && g_back[1] == 110 && g_back[2] == 120);
    }
    cz::landed(0, hl, cz::Sending{});
    cz::discard(hl);
    const std::scoped_lock lock(hl.zones.mu);
    CK(hl.zones.m.marks.empty() && hl.zones.m.closed == 0 && hl.zones.key.load() == 0);
  }
  CK(g_released == 2);
  cz::set_cardzones_calls(cz::CardzonesCalls{});
  cz::detail::forget_env();
}

TEST(gpu_cardzones_full_accounts_for_small_passes_and_separate_queues) {
  static std::string report;
  report.clear();
  cz::CardzonesCalls c;
  c.env = [](const char*) -> std::optional<std::string> { return "full"; };
  c.queue_clock = [](usize q) -> std::optional<std::pair<u64, u64>> {
    return std::pair<u64, u64>{0, q == 0 ? 1000000 : 2000000};
  };
  c.info = [](std::string_view message) {
    if (message.starts_with("GPU totals")) report.append(message).append("\n");
  };
  cz::set_cardzones_calls(c);
  cz::detail::forget_env();
  cz::report();  // drain any earlier test's sums
  report.clear();
  cz::frame();
  cz::frame();
  std::vector<cz::Mark> marks;
  std::vector<u64> stamps{1000};
  for (int i = 0; i < 50; ++i) {
    marks.push_back({nullptr, "draws: mesh " + std::to_string(i) + " + pixel p"});
    stamps.push_back(stamps.back() + 10);
  }
  marks.push_back({nullptr, "draws: v [vertex 01] + p [pixel 02]"});
  stamps.push_back(stamps.back() + 400);
  cz::landed_sums(0, marks, stamps, stamps.size(), false, {});
  const std::array<cz::Mark, 1> compute{{{nullptr, "compute x"}}};
  const std::array<u64, 2> ticks{1000, 3000};
  cz::landed_sums(1, compute, ticks, 2, false, {});
  cz::report();
  cz::set_cardzones_calls({});
  cz::detail::forget_env();
  CK(report.find("graphics queue over 2 frames") != std::string::npos);
  CK(report.find("mesh+pixel 0.2500 25.00 50 0.2500") != std::string::npos);
  CK(report.find("vertex+pixel 0.2000 0.50 1 0.0000") != std::string::npos);
  CK(report.find("compute queue over 2 frames") != std::string::npos);
  CK(report.find("dispatch 0.5000 0.50 1 0.0000") != std::string::npos);
}
