// wcheap.rs (gpu/wcheap.h, gpu-mods-d-4): a taken buffer's life, a buffer of the heap made final by an unlock, a
// buffer object's lock, on stand-in calls (the table is put back); install()'s wiring (shadow's hooks saved and put
// back). The refdiff mode gpu-wcheap runs these against the Rust's lines.
#include "larp/gpu/wcheap.h"

#include <map>
#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace wc = larp::gpu::wcheap;
namespace bo = larp::gpu::bufobj;
namespace fi = larp::gpu::finals;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kWc = 0x1000'0000;
constexpr usize kSpan = 0x10'0000;

std::vector<std::string> g_seen;
std::map<usize, usize> g_taken;
bo::ObjectRef g_object;

bool in_wc(usize at, usize len) { return at >= kWc && at < kWc + kSpan && len <= kWc + kSpan - at; }
bool meets_wc(usize at, usize len) { return at < kWc + kSpan && at + len > kWc; }
bool no(usize, usize) { return false; }
bool take(usize start, usize len) {
  g_seen.push_back("take");
  return g_taken.try_emplace(start, start + len).second;
}
bool untake(usize start) {
  g_seen.push_back("untake");
  return g_taken.erase(start) != 0;
}
bool touches(usize at, usize len) {
  for (const auto& [s, e] : g_taken)
    if (s < at + len && e > at) return true;
  return false;
}
bool inside(usize at, usize len) {
  for (const auto& [s, e] : g_taken)
    if (s <= at && at + len <= e) return true;
  return false;
}
std::vector<usize> meeting(usize at, usize len) {
  std::vector<usize> out;
  for (const auto& [s, e] : g_taken)
    if (s < at + len && e > at) out.push_back(s);
  return out;
}
std::expected<bo::Heap, bo::Out> decide(u16, u16, usize, usize) { return bo::Heap::WcHeap; }
bo::ObjectRef none_at(usize) { return nullptr; }
bo::ObjectRef object_at(usize) { return g_object; }
std::vector<bo::ObjectRef> nothing(usize, usize) { return {}; }
std::vector<bo::ObjectRef> nothing_of(const bo::ObjectRef&) { return {}; }
bool let_go_taken(u64) {
  g_seen.push_back("let_go_taken");
  return true;
}
std::optional<bool> taken_written(u64) {
  g_seen.push_back("taken_written");
  return true;
}
bo::Closed object_written(const bo::ObjectRef&) {
  g_seen.push_back("object_written");
  return bo::Closed::Sent;
}
void closed(const bo::Object&, bo::Closed) { g_seen.push_back("closed"); }
bool lock_closing(const bo::Object&) { return false; }
void register_object(const bo::ObjectRef&) { g_seen.push_back("register_object"); }
void left_out(bo::Out) { g_seen.push_back("left_out"); }
gpu::wcheap::ReadbackRef no_rb(usize) { return nullptr; }
bool rb_released(usize) { return false; }
void end(usize, usize, fi::Ended why) { g_seen.push_back("end" + std::to_string(static_cast<int>(why))); }
void end_origin(fi::Class, usize, fi::Ended) { g_seen.push_back("end_origin"); }
u64 make(fi::Class, usize, usize, usize, const char* how) {
  g_seen.push_back(std::string("make ") + how);
  return 1;
}
void warn(std::string_view text) { g_seen.push_back("W:" + std::string(text)); }

wc::WcheapCalls stand_ins() {
  wc::WcheapCalls c;
  c.in_wc_heap = &in_wc;
  c.in_coherent = &no;
  c.meets_wc_heap = &meets_wc;
  c.take = &take;
  c.untake = &untake;
  c.touches_taken = &touches;
  c.in_taken = &inside;
  c.taken_meeting = &meeting;
  c.decide = &decide;
  c.make_object = [](usize start, usize len, u16 bind, u16 mem_flags, bo::Heap heap, bool api, bool lent) {
    return std::make_shared<bo::Object>(start, len, bind, mem_flags, heap, api, lent);
  };
  c.created = &nothing_of;
  c.allocated_over = &nothing;
  c.left_out = &left_out;
  c.at = &object_at;
  c.holding = &none_at;
  c.released = &none_at;
  c.released_borrowed = &none_at;
  c.lock_opened = [](const bo::Object&) { g_seen.push_back("lock_opened"); };
  c.lock_closing = &lock_closing;
  c.closed = &closed;
  c.register_object = &register_object;
  c.let_go_object = [](const bo::ObjectRef&) { g_seen.push_back("let_go_object"); };
  c.let_go_taken = &let_go_taken;
  c.meets_registered = &no;
  c.meets = &no;
  c.taken_written = &taken_written;
  c.object_written = &object_written;
  c.rb_at = &no_rb;
  c.rb_released = &rb_released;
  c.end = &end;
  c.end_origin = &end_origin;
  c.make = &make;
  c.warn = &warn;
  return c;
}

}  // namespace

TEST(gpu_wcheap) {
  const wc::WcheapCalls saved = wc::wcheap_calls();
  wc::set_wcheap_calls(stand_ins());
  wc::detail::reset_for_tests();
  g_seen.clear();
  g_taken.clear();
  g_object = nullptr;

  // A UAV buffer with initial data allocated in the heap: taken where the layer registers it.
  const usize at = kWc + 0x1000;
  wc::creating(0x80, 4, true, true);
  const auto reg = wc::registering(at, 0x1000);
  CK(reg.kind == gpu::shadow::Registered::Kind::Taken && reg.data);
  CK(wc::registering(at, 0x1000).kind == gpu::shadow::Registered::Kind::Mirrored);
  const wc::Resource taken{4, 0x80, at, 0x1000};
  wc::created(taken, true);
  CK(g_taken.contains(at) && g_seen.back() == "end7" && wc::stale_takes() == 0);
  // The creation's return: a taken buffer is out of bufobj's class for its GPU-write bind.
  wc::create_ended(true);
  CK(g_taken.contains(at) && g_seen.back() == "left_out");
  // A write lock opened and closed on it: the whole buffer goes up.
  const wc::Lock write{at, 0x1000, 2, taken};
  wc::locked(write);
  CK(wc::detail::open_locks().size() == 1);
  wc::unlocking(write);
  CK(wc::detail::open_locks().empty() && g_seen.back() == "taken_written");
  // A read lock on it: said once, counted.
  wc::locked(wc::Lock{at, 0x1000, 1, taken});
  wc::locked(wc::Lock{at, 0x1000, 1, taken});
  CK(wc::read_locks_taken() == 2 && g_seen.back().starts_with("W:a read lock on a buffer the GPU owns"));
  // Its release gives the range back.
  wc::released(at, 0);
  CK(!g_taken.contains(at) && g_seen.back() == "end_origin");

  // A plain buffer of the heap: an unlock seen open makes the locked part final.
  const usize plain = kWc + 0x4000;
  const wc::Resource buf{4, 0x1, plain, 0x100};
  wc::locked(wc::Lock{plain, 0x100, 2, buf});
  wc::unlocking(wc::Lock{plain, 0x100, 2, buf});
  CK(g_seen.back() == "make an unlock");
  // Without the lock seen open: nothing final.
  g_seen.clear();
  wc::unlocking(wc::Lock{plain, 0x100, 2, buf});
  CK(g_seen.empty());

  // A buffer object at the lock's resource: its write lock is its own.
  g_object = std::make_shared<bo::Object>(plain, 0x100, 1, 4, bo::Heap::WcHeap, true, false);
  wc::locked(wc::Lock{plain, 0x100, 2, buf});
  wc::unlocking(wc::Lock{plain, 0x100, 2, buf});
  CK(g_seen.size() == 3 && g_seen[0] == "lock_opened" && g_seen[1] == "object_written" && g_seen[2] == "closed");
  g_object = nullptr;

  // A failed creation gives its take back.
  wc::creating(0x104, 4, true, false);
  CK(wc::registering(at, 0x1000).kind == gpu::shadow::Registered::Kind::Taken);
  wc::create_ended(false);
  CK(!g_taken.contains(at));

  wc::detail::reset_for_tests();
  wc::set_wcheap_calls(saved);
}

TEST(gpu_wcheap_install) {
  const gpu::shadow::ShadowHooks saved = gpu::shadow::shadow_hooks();
  wc::install();
  const gpu::shadow::ShadowHooks h = gpu::shadow::shadow_hooks();
  CK(h.registering == &wc::registering && h.stale_entry != nullptr);
  CK(h.retire == saved.retire && h.owned_upload == saved.owned_upload && h.windows_over == saved.windows_over);
  gpu::shadow::set_shadow_hooks(saved);
  // Outside a creation every registration is mirrored.
  CK(wc::registering(0x1000, 0x100).kind == gpu::shadow::Registered::Kind::Mirrored);
}
