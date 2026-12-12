// host.rs's touch algebra (host_touch.cpp, gpu-host-11a): a list's named textures, Deferred ranges and card ranges
// make a Touch with ranges joined; meet orders on a written texture or meeting ranges and only counts held copies;
// untold, bracketed and across find the bracketed textures; a pending flight touch is built once. The table is put
// back.
#include "larp/gpu/host_touch.h"

#include <memory>
#include <vector>

#include "check.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kBase = 0x5000'0000;
usize key_of(usize id) { return kBase + id * 0x40; }
std::shared_ptr<sh::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(key_of(id)));
}

int g_unordered = 0;

struct Saved {
  ho::TouchCalls calls = ho::touch_calls();
  Saved() {
    g_unordered = 0;
    ho::TouchCalls c;
    c.unordered = [](usize, std::array<u64, 3> pairs) { g_unordered += static_cast<int>(pairs[0] + pairs[1] + pairs[2]); };
    ho::set_touch_calls(c);
  }
  ~Saved() { ho::set_touch_calls(calls); }
};

}  // namespace

TEST(gpu_host_touch_of_and_meet) {
  const Saved saved;
  const auto c0 = stand(0);
  const auto c1 = stand(1);
  ls::HostList l;
  ls::Named nm;
  nm.write = true;
  l.named.insert_or_assign(usize{3}, nm);
  ho::Step a;
  a.kind = ho::Step::Kind::Refresh;
  a.copy = c0;
  a.src = 0x10;
  a.len = 0x10;
  l.deferred.copies.push_back(std::move(a));
  ho::Step b;
  b.kind = ho::Step::Kind::Exact;
  b.copy = c0;
  b.src = 0x18;
  b.len = 0x20;
  l.deferred.copies.push_back(std::move(b));
  l.deferred.copies_held.insert_or_assign(key_of(1), c1);
  l.card_declared.emplace_back(c1, 0x100, 0x10);
  const ls::HostList* runs[] = {&l};
  ls::PreludeNotes noted;
  noted.moves.push_back(5);
  const ho::Touch t = ho::Touch::of(runs, {}, noted, 4);
  CK(t.from == 4);
  CK(t.reads.at(key_of(0)) == std::vector<std::pair<usize, usize>>{{0x10, 0x38}});
  CK(t.writes.at(key_of(1)).size() == 1);
  CK(t.textures.at(3).write && !t.textures.at(3).bracket);
  CK(t.textures.at(5).bracket && !t.textures.at(5).write);
  CK(t.names(key_of(0)) && t.names(key_of(1)) && !t.names(key_of(2)));

  // Another submission writing c0 where t reads it: ordered, by ranges; both hold nothing in common.
  ls::HostList m;
  ho::Step w;
  w.kind = ho::Step::Kind::GpuWrite;
  w.copy = c0;
  w.src = 0x30;
  w.len = 0x10;
  m.deferred.copies.push_back(std::move(w));
  const ls::HostList* other[] = {&m};
  const ho::Touch u = ho::Touch::of(other, {}, ls::PreludeNotes{}, 1);
  const ho::Shared s = ho::meet(t, u);
  CK(s.order && s.ranges && !s.textures);
  CK(s.held == false);
  const ho::Shared s2 = ho::meet(u, t);
  CK(s2.order && s2.ranges);
  // Texture 5 is bracketed by t and named by neither u nor written: untold counts it.
  CK(ho::untold(t, u) == 1);
  CK(ho::bracketed(u, t, 0) == 1);
  const ho::FlightAt flights[] = {{1, nullptr}, {2, &u}};
  const auto [shared, found] = ho::across(0, t, flights, 0, 0);
  CK(shared == 2);
  CK(found.has_value() && found->latest == 2 && found->found[0] == 1);
  CK(g_unordered == 1);
}

TEST(gpu_host_touch_flight_built_once) {
  const Saved saved;
  ls::PreludeNotes noted;
  noted.moves.push_back(2);
  const ho::FlightTouch f = ho::FlightTouch::pending(std::move(noted), 7);
  int built = 0;
  for (int k = 0; k < 3; ++k) {
    const ho::Touch& t = f.get_or_build([&](const ls::PreludeNotes& n, u64 from) {
      ++built;
      return ho::Touch::of({}, {}, n, from);
    });
    CK(t.from == 7 && t.textures.at(2).bracket);
  }
  CK(built == 1);
  const ho::FlightTouch r = ho::FlightTouch::ready(std::make_unique<ho::Touch>());
  CK(r.get_or_build([](const ls::PreludeNotes&, u64) { return ho::Touch{}; }).from == 0);
  CK(ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x1f, 0x30));
  CK(!ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x20, 0x30));
  CK(!ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x18, 0x18));
}
