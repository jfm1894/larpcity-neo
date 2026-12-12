// pieces.rs (gpu/pieces.h, pieces-1): the free units of a large buffer, a piece made, read in its system copy,
// written by the GPU, released and its units given back after the submissions started at its release have run.
#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/pieces.h"

using namespace larp;
namespace gp = larp::gpu::pieces;

#define CK(...) CHECK((__VA_ARGS__))

TEST(pieces_units_taken_and_given_back_joined) {
  std::map<u32, u32> free{{0u, 100u}};
  CK(gp::detail::take_units(free, 10) == 0u);
  CK(gp::detail::take_units(free, 20) == 10u);
  CK(gp::detail::take_units(free, 80) == std::nullopt);
  gp::detail::give(free, 0, 10);
  CK(free.size() == 2 && free.at(0) == 10 && free.at(30) == 70);
  gp::detail::give(free, 10, 20);
  CK(free.size() == 1 && free.at(0) == 100);
}

// The free units' take and give (nodes re-keyed in place) give what the erase-and-insert forms gave, over a long
// run of random takes and gives of what was taken.
namespace {
std::optional<u32> take_ref(std::map<u32, u32>& free, u32 n) {
  auto it = free.begin();
  while (it != free.end() && it->second < n) ++it;
  if (it == free.end()) return std::nullopt;
  const u32 first = it->first, len = it->second;
  free.erase(it);
  if (len > n) free.insert_or_assign(first + n, len - n);
  return first;
}
void give_ref(std::map<u32, u32>& free, u32 first, u32 n) {
  auto it = free.lower_bound(first);
  if (it != free.begin()) {
    const auto before = std::prev(it);
    if (before->first + before->second == first) {
      first = before->first;
      n += before->second;
      free.erase(before);
    }
  }
  if (const auto after = free.find(first + n); after != free.end()) {
    n += after->second;
    free.erase(after);
  }
  free.insert_or_assign(first, n);
}
}  // namespace

TEST(pieces_units_take_and_give_match_the_erase_and_insert_forms) {
  std::map<u32, u32> a{{0u, 4096u}}, b{{0u, 4096u}};
  std::vector<std::pair<u32, u32>> held;
  u32 seed = 12345;
  const auto next = [&seed] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  for (int step = 0; step < 20000; ++step) {
    if (held.empty() || next() % 2 == 0) {
      const u32 n = 1 + next() % 64;
      const auto x = gp::detail::take_units(a, n);
      const auto y = take_ref(b, n);
      CK(x == y);
      if (x) held.emplace_back(*x, n);
    } else {
      const usize i = next() % held.size();
      const auto [first, n] = held[i];
      held[i] = held.back();
      held.pop_back();
      gp::detail::give(a, first, n);
      give_ref(b, first, n);
    }
    CK(a == b);
  }
  for (const auto& [first, n] : held) {
    gp::detail::give(a, first, n);
    give_ref(b, first, n);
  }
  CK(a == b && a.size() == 1 && a.at(0) == 4096u);
}

namespace {
std::pair<u64, u64> g_sub{0, 0};
std::vector<std::pair<u64, u64>> g_left;
u32 g_reaped = 0;
}  // namespace

TEST(pieces_made_read_written_released) {
  const gp::PiecesCalls before = gp::pieces_calls();
  gp::PiecesCalls c;
  c.submissions = [] { return g_sub; };
  c.host_present = [] { return true; };
  c.uav_buffer = [](u64) -> gp::HostRef { return std::make_shared<int>(1); };
  c.upload_buffer = [](u64 size) -> std::optional<std::pair<gp::HostRef, u8*>> {
    static std::vector<u8> mem;
    mem.assign(static_cast<usize>(size), 0);
    return std::pair{gp::HostRef(std::make_shared<int>(2)), mem.data()};
  };
  c.in_arena = [](usize at, usize) { return at >= 0x1000'0000; };
  c.stage_left = [](u64 a, u64 b) { g_left.emplace_back(a, b); };
  c.reap_now = [](std::vector<gp::SettledDrop>&& d) { g_reaped += static_cast<u32>(d.size()); };
  c.log = [](bool, const std::string&) {};
  gp::set_pieces_calls(c);
  gp::detail::reset_for_tests();
  constexpr u64 kBase = 0x40'0000'0000ull;
  gp::open(static_cast<usize>(kBase), static_cast<usize>(2 * gp::kLarge));
  CK(gp::holds(kBase, 1) && gp::holds(kBase + 2 * gp::kLarge - 1, 1) && !gp::holds(kBase + 2 * gp::kLarge, 1));
  CK(!gp::make(1, 0, 0x100, 64, 0));  // outside the arena
  const auto a = gp::make(1, 0, 0x1000'0000, 1000, 0);
  const auto b = gp::make(2, 0, 0x1000'1000, 300, 0);
  CK(a == kBase && b == kBase + 1024);
  CK(gp::readable(*b + 4, 4, gp::Reader::Fill) == 0x1000'1004);
  CK(gp::system(*a + 10) == 0x1000'000Au);
  CK(gp::alias_source(2, 16) == b);
  const auto copies = gp::take();
  CK(copies.size() == 2 && copies[0].len == 1000 && copies[1].at == 1024);
  gp::gpu_written(*a + 8, 4);
  CK(gp::readable_unwritten(*a, 4, gp::Reader::Constants) == std::nullopt);
  CK(gp::readable_unwritten(*b, 4, gp::Reader::Constants) == 0x1000'1000u);
  g_sub = {1, 0};
  gp::ended(1, 0x1000'0000);
  CK(g_left.size() == 1 && g_left[0] == std::pair{kBase, kBase + 1024});
  // Its units rest until submission 1 has run: a new piece goes after b.
  const auto c2 = gp::make(3, 0, 0x1000'2000, 256, 0);
  CK(c2 == kBase + 1024 + 512);
  g_sub = {1, 1};
  CK(gp::take().size() == 1);
  const auto d = gp::make(4, 0, 0x1000'3000, 512, 0);
  CK(d == kBase);
  CK(gp::answer(*d) == nullptr);  // no Shadow::pieces here
  gp::detail::reset_for_tests();
  gp::set_pieces_calls(before);
}

// The runs' index (detail::Fit) takes the units the scan over the runs took and leaves the runs it left, over a
// long run of random takes and gives, the list full at times; the index is built again from the runs half way.
TEST(pieces_units_fit_takes_what_the_scan_took) {
  std::map<u32, u32> a{{0u, gp::kUnits}}, b{{0u, gp::kUnits}};
  gp::detail::Fit fit;
  std::vector<std::pair<u32, u32>> held;
  u32 seed = 2463534242u;
  const auto next = [&seed] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  for (int step = 0; step < 30000; ++step) {
    if (step == 15000) fit.most.clear();
    if (held.empty() || next() % 2 == 0) {
      const u32 kind = next() % 10;
      const u32 n = kind < 5 ? 1 + next() % 64 : kind < 9 ? 1 + next() % 5000 : 1 + next() % 200000;
      const auto x = gp::detail::take_units(a, fit, n);
      const auto y = take_ref(b, n);
      CK(x == y);
      if (x) held.emplace_back(*x, n);
    } else {
      const usize i = next() % held.size();
      const auto [first, n] = held[i];
      held[i] = held.back();
      held.pop_back();
      gp::detail::give(a, fit, first, n);
      give_ref(b, first, n);
    }
    CK(a == b);
  }
  // The index's numbers: none under a run that starts in its units, each over two the larger of the two.
  bool bounds = fit.most.size() == usize{gp::detail::kFitLeaves} * 2;
  for (const auto& [first, len] : a) {
    const usize leaf =
        gp::detail::kFitLeaves + std::min<u32>(first >> gp::detail::kFitShift, gp::detail::kFitLeaves - 1);
    bounds = bounds && fit.most[leaf] >= len;
  }
  for (usize i = 1; bounds && i < gp::detail::kFitLeaves; ++i) {
    bounds = fit.most[i] == std::max(fit.most[2 * i], fit.most[2 * i + 1]);
  }
  CK(bounds);
  for (const auto& [first, n] : held) {
    gp::detail::give(a, fit, first, n);
    give_ref(b, first, n);
  }
  CK(a == b && a.size() == 1 && a.at(0) == gp::kUnits);
  CK(gp::detail::take_units(a, fit, gp::kUnits + 1) == std::nullopt);
  CK(gp::detail::take_units(a, fit, 0) == 0u && a == b);
  CK(gp::detail::take_units(a, fit, gp::kUnits) == 0u && a.empty());
  CK(gp::detail::take_units(a, fit, 1) == std::nullopt);
}

// Runs that start past the units the index's last entry begins at are all that entry's.
TEST(pieces_units_fit_past_its_last_entry) {
  std::map<u32, u32> a{{0u, 4u}, {2000000u, 10u}, {3000000u, 50u}};
  std::map<u32, u32> b = a;
  gp::detail::Fit fit;
  for (const u32 n : {20u, 5u, 40u, 30u, 4u, 5u, 1u}) {
    const auto x = gp::detail::take_units(a, fit, n);
    const auto y = take_ref(b, n);
    CK(x == y);
    CK(a == b);
  }
  gp::detail::give(a, fit, 3000000u, 20u);
  give_ref(b, 3000000u, 20u);
  CK(a == b);
  const auto x = gp::detail::take_units(a, fit, 15);
  const auto y = take_ref(b, 15);
  CK(x == y && x == 3000000u);
  CK(a == b);
}

// Pieces made, ended, made again and released with their memory get the addresses the scan over every large
// buffer's runs gave: the first buffer in slot order with a run of the units and its lowest such run, the units
// given back once the submissions started at their release have run.
TEST(pieces_room_is_the_first_fit_the_scan_gave) {
  const gp::PiecesCalls before = gp::pieces_calls();
  gp::PiecesCalls c;
  c.submissions = [] { return g_sub; };
  c.host_present = [] { return true; };
  c.uav_buffer = [](u64) -> gp::HostRef { return std::make_shared<int>(1); };
  c.upload_buffer = [](u64 size) -> std::optional<std::pair<gp::HostRef, u8*>> {
    static std::vector<u8> mem;
    if (mem.size() < size) mem.assign(static_cast<usize>(size), 0);
    return std::pair{gp::HostRef(std::make_shared<int>(2)), mem.data()};
  };
  c.in_arena = [](usize at, usize) { return at >= 0x1000'0000; };
  c.log = [](bool, const std::string&) {};
  gp::set_pieces_calls(c);
  gp::detail::reset_for_tests();
  g_sub = {0, 0};
  constexpr u64 kBase = 0x40'0000'0000ull;
  gp::open(static_cast<usize>(kBase), static_cast<usize>(64 * gp::kLarge));
  struct Held {
    usize object;
    u32 slot;
    u32 first;
    u32 n;
    usize system;
    u64 bytes;
  };
  struct Resting {
    u64 started;
    u32 slot;
    u32 first;
    u32 n;
  };
  // The large buffers' free units by slot, what rests, and the live pieces, as the scan's forms keep them.
  std::vector<std::map<u32, u32>> model;
  std::vector<Resting> resting;
  std::vector<Held> held;
  const auto settle = [&model, &resting] {
    usize done = 0;
    for (; done < resting.size() && resting[done].started <= g_sub.second; ++done) {
      give_ref(model[resting[done].slot], resting[done].first, resting[done].n);
    }
    resting.erase(resting.begin(), resting.begin() + static_cast<std::ptrdiff_t>(done));
  };
  const auto room = [&model](u32 n) -> std::pair<u32, u32> {
    for (u32 slot = 0; slot < model.size(); ++slot) {
      if (const auto first = take_ref(model[slot], n)) return {slot, *first};
    }
    model.push_back(std::map<u32, u32>{{0u, gp::kUnits}});
    const auto first = take_ref(model.back(), n);
    return {static_cast<u32>(model.size() - 1), first.value_or(0)};
  };
  u32 seed = 987654321u;
  const auto next = [&seed] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  constexpr u64 kMostLive = u64{600} << 20;
  usize objects = 0;
  u64 live = 0;
  for (int step = 0; step < 8000; ++step) {
    const u32 what = next() % 16;
    if (what == 0) g_sub.first += 1;
    if (what == 1) g_sub.second = g_sub.first;
    if (next() % 64 == 0) {
      // The allocator takes memory back: the pieces whose system copies meet it rest from now.
      const usize at = 0x1000'0000 + usize{next() % 0x1'0000} * 0x1000;
      const usize span = 1 + next() % 0x2'0000;
      gp::released(at, span);
      for (usize i = 0; i < held.size();) {
        if (held[i].system < at + span && at < held[i].system + held[i].bytes) {
          resting.push_back(Resting{g_sub.first, held[i].slot, held[i].first, held[i].n});
          live -= held[i].bytes;
          held[i] = held.back();
          held.pop_back();
        } else {
          ++i;
        }
      }
    }
    if (held.empty() || (live < kMostLive && next() % 3 != 0)) {
      const u32 kind = next() % 10;
      const usize len = kind < 5 ? 1 + next() % 0x4000 : kind < 8 ? 1 + next() % 0x10'0000 : 1 + next() % 0x60'0000;
      const u32 n = static_cast<u32>((len + gp::kUnit - 1) / gp::kUnit);
      const usize system = 0x1000'0000 + usize{next() % 0x1'0000} * 0x1000;
      usize object = 0;
      // A making settles first; an object made again with no end between rests its old piece after that.
      settle();
      if (!held.empty() && next() % 8 == 0) {
        const usize i = next() % held.size();
        object = held[i].object;
        resting.push_back(Resting{g_sub.first, held[i].slot, held[i].first, held[i].n});
        live -= held[i].bytes;
        held[i] = held.back();
        held.pop_back();
      } else {
        objects += 1;
        object = objects * 0x40;
      }
      const std::pair<u32, u32> where = room(n);
      const u64 want = kBase + where.first * gp::kLarge + u64{where.second} * gp::kUnit;
      const auto address = gp::make(object, 0, system, len, 0);
      CK(address == want);
      held.push_back(Held{object, where.first, where.second, n, system, len});
      live += len;
    } else {
      const usize i = next() % held.size();
      gp::ended(held[i].object, held[i].system);
      resting.push_back(Resting{g_sub.first, held[i].slot, held[i].first, held[i].n});
      live -= held[i].bytes;
      held[i] = held.back();
      held.pop_back();
    }
    // A submission takes the copies (and settles).
    (void)gp::take();
    settle();
  }
  // More than one large buffer was in use, within the range.
  CK(model.size() >= 2 && model.size() <= 64);
  g_sub = {0, 0};
  gp::detail::reset_for_tests();
  gp::set_pieces_calls(before);
}
