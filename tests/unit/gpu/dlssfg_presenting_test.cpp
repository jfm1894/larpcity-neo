// dlssfg.rs part 3c, the presenting side on stand-ins: a picture of the window's size copied whole and presented;
// lists of ours reused once their run has finished, things retired until the fence passes them; a catch-up and a
// bounded wait. The calls table saved and restored.
#include <array>
#include <chrono>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
u64 g_completed = 0;
u32 g_next = 100;
u64 g_clock = 0;

template <class T = void>
T* ptr(usize i) {
  return reinterpret_cast<T*>(i);
}
std::string n(const void* p) { return std::to_string(reinterpret_cast<usize>(p)); }

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    g_said.clear();
    g_completed = 0;
    g_next = 100;
    g_clock = 0;
    fg::DlssfgCalls c;
    c.log = [](int, const std::string& text) { g_said.push_back(text); };
    c.create_texture = [](const D3D12_RESOURCE_DESC*, i32) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
      return ptr<ID3D12Resource>(g_next++);
    };
    c.release = [](ID3D12Resource* t) { g_said.push_back("rel " + n(t)); };
    c.release_object = [](void* o) { g_said.push_back("obj " + n(o)); };
    c.create_fence = []() -> void* { return ptr(7); };
    c.fence_completed = [](void*) { return g_completed; };
    c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> {
      return ptr<ID3D12CommandAllocator>(g_next++);
    };
    c.create_list = [](ID3D12CommandAllocator*) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
      return ptr<ID3D12GraphicsCommandList>(g_next++);
    };
    c.close_list = [](ID3D12GraphicsCommandList*) -> std::expected<void, std::string> { return {}; };
    c.reset_allocator = [](ID3D12CommandAllocator*) -> std::expected<void, std::string> { return {}; };
    c.reset_list = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, std::string> {
      return {};
    };
    c.run_own = [](ID3D12GraphicsCommandList* l, void*, u64 value) -> std::expected<void, std::string> {
      g_said.push_back("run " + n(l) + " " + std::to_string(value));
      return {};
    };
    c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> { return ptr<ID3D12Resource>(9); };
    c.barrier = [](ID3D12GraphicsCommandList*, ID3D12Resource* r, i32 before, i32 after) {
      g_said.push_back("barrier " + n(r) + " " + std::to_string(before) + ">" + std::to_string(after));
    };
    c.copy_whole = [](ID3D12GraphicsCommandList*, ID3D12Resource* to, ID3D12Resource* from) {
      g_said.push_back("copy " + n(to) + "<" + n(from));
    };
    c.present = [](void* sc, u32) -> i32 {
      g_said.push_back("present " + n(sc));
      return 0;
    };
    c.card_times = [] { return false; };
    c.zones_begin = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.zones_close = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*) {};
    c.zones_not_sent = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_landed = [](gpu::cardzones::OwnerLanded&) {};
    c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
    c.sleep = [](std::chrono::nanoseconds d) { g_clock += static_cast<u64>(d.count()); };
    fg::set_dlssfg_calls(c);
    fg::detail::reset_presenting_for_tests();
  }
  ~Calls() {
    fg::detail::reset_presenting_for_tests();
    fg::set_dlssfg_calls(before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

}  // namespace

TEST(dlssfg_presenting_a_picture_of_the_windows_size_is_copied_whole_and_presented) {
  Calls calls;
  {
    std::optional<fg::Presenting> p = fg::Presenting::make(ptr(5), {1920, 1080}, 28);
    CK(p.has_value() && p->fence == ptr(7));
    std::shared_ptr<fg::Pictures> pictures = p->pictures_for({1920, 1080}, 28, 1, {});
    CK(pictures != nullptr && pictures->kept == ptr(100) && pictures->generated.size() == 1);
    // Asked again alike: the same pictures.
    CK(p->pictures_for({1920, 1080}, 28, 1, {}) == pictures);
    g_said.clear();
    p->show(fg::Shown{true, 0});
    // A list of ours made (102, 103), the back buffer to COPY_DEST, the copy, back to PRESENT, run, presented,
    // then the back buffer let go.
    CK(g_said.size() == 6);
    CK(g_said[0] == "barrier 9 0>1024" && g_said[1] == "copy 9<100" && g_said[2] == "barrier 9 1024>0");
    CK(g_said[3] == "run 103 1" && g_said[4] == "present 5" && g_said[5] == "rel 9");
    CK(p->sent == 1 && p->lists.size() == 1 && p->lists[0].sent == 1);
    CK(fg::detail::presenting_state().presented.load() == 1);
    g_said.clear();
  }
  // Let go in the Rust's field order: the swap chain, the fence, the list (allocator, list), the pictures.
  CK(g_said.size() == 6 && g_said[0] == "obj 5" && g_said[1] == "obj 7" && g_said[2] == "obj 102" &&
     g_said[3] == "obj 103" && g_said[4] == "rel 100" && g_said[5] == "rel 101");
}

TEST(dlssfg_presenting_lists_are_reused_once_run_and_things_retired_until_the_fence_passes) {
  Calls calls;
  std::optional<fg::Presenting> p = fg::Presenting::make(ptr(5), {64, 64}, 28);
  CK(p.has_value());
  const auto nothing = [](ID3D12GraphicsCommandList*, gpu::cardzones::OwnerLanded&) {};
  CK(p->run("a", nothing));
  p->retire(std::shared_ptr<void>(ptr(42), [](void*) { g_said.emplace_back("thing"); }));
  // The fence has not passed 1: a second list.
  CK(p->run("b", nothing));
  CK(p->lists.size() == 2 && p->sent == 2);
  g_said.clear();
  g_completed = 1;
  CK(p->run("c", nothing));
  // The thing retired at 1 let go; the first list run again.
  CK(g_said.size() == 2 && g_said[0] == "thing" && g_said[1] == "run 101 3");
  CK(p->lists.size() == 2 && p->lists[0].sent == 3 && p->lists[1].sent == 2);
}

TEST(dlssfg_presenting_catch_up_and_a_bounded_wait) {
  Calls calls;
  std::optional<fg::Presenting> p = fg::Presenting::make(ptr(5), {64, 64}, 28);
  CK(p.has_value());
  p->waiting.emplace_back(fg::Instant{}, fg::Shown{false, 0});
  p->waiting.emplace_back(fg::Instant{}, fg::Shown{true, 0});
  p->anchor = std::pair<u64, fg::Instant>{1, fg::Instant{}};
  p->catch_up();
  const fg::detail::PresentingState& s = fg::detail::presenting_state();
  CK(p->waiting.empty() && !p->anchor.has_value() && s.dropped.load() == 1 && s.late.load() == 1);
  CK(s.presented.load() == 0);  // no pictures yet: nothing shown
  CK(p->run("a", [](ID3D12GraphicsCommandList*, gpu::cardzones::OwnerLanded&) {}));
  // The fence never passes 1: the wait ends after 2 s of the clock.
  p->wait();
  CK(g_clock >= 2'000'000'000 && g_clock < 2'000'300'000);
}
