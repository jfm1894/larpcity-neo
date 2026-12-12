// dlssfg.rs part 3d1 on stand-ins: a switch on makes the presenting side and starts the pacer once, a switch to what
// is in use changes nothing, a switch off lets it and the inputs go; no fence gives the generator up; the pacer moves
// the pictures that wait once the card made the first and shows what is due; a resize drops what waits. The calls
// table saved and restored.
#include <array>
#include <chrono>
#include <expected>
#include <memory>
#include <mutex>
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
u32 g_pacers = 0;
bool g_fence = true;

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
    g_pacers = 0;
    g_fence = true;
    fg::DlssfgCalls c;
    c.log = [](int level, const std::string& text) { g_said.push_back(std::to_string(level) + " " + text); };
    c.create_texture = [](const D3D12_RESOURCE_DESC*, i32) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
      return ptr<ID3D12Resource>(g_next++);
    };
    c.release = [](ID3D12Resource* t) { g_said.push_back("rel " + n(t)); };
    c.release_object = [](void* o) { g_said.push_back("obj " + n(o)); };
    c.create_fence = []() -> void* { return g_fence ? ptr(7) : nullptr; };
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
    c.run_own = [](ID3D12GraphicsCommandList*, void*, u64) -> std::expected<void, std::string> { return {}; };
    c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> { return ptr<ID3D12Resource>(9); };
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
    c.start_pacer = [] { ++g_pacers; };
    c.has_host = [] { return true; };
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
    fg::detail::reset_presenting_for_tests();
  }
  ~Calls() {
    fg::detail::reset_presenting_for_tests();
    fg::detail::reset_for_tests();
    fg::set_dlssfg_calls(before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

}  // namespace

TEST(dlssfg_switch_on_again_and_off) {
  Calls calls;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::lock_guard held(s.lock);
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Fsr, 2) == 2);
  CK(s.presenting.has_value() && fg::generated_each() == 2 && fg::running() == fg::Generator::Fsr);
  CK(g_pacers == 1);
  CK(g_said.size() == 1 && g_said[0].starts_with("1 ") &&
     g_said[0].ends_with(" frame generation: on, 2 generated to each frame of the title (3x) generated_each=2"));
  // What is in use: nothing changes.
  s.presenting->anew = false;
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Fsr, 2) == 2);
  CK(!s.presenting->anew);
  // Another count: the same presenting side, starting anew; the pacer is not started again.
  s.presenting->failures = 3;
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Fsr, 1) == 1);
  CK(s.presenting->anew && s.presenting->failures == 0 && g_pacers == 1 && fg::generated_each() == 1);
  // Inputs gathered, then off: the presenting side and the inputs let go.
  {
    auto copies = std::make_shared<fg::InputCopies>();
    copies->depth = ptr<ID3D12Resource>(60);
    copies->vectors = ptr<ID3D12Resource>(61);
    fg::detail::InputState& in = fg::detail::inputs_state();
    fg::Inputs i;
    i.copies = copies;
    in.pending.emplace_back(usize{3}, std::move(i));
    in.pending_any.store(true);
    in.copies = std::move(copies);
  }
  g_said.clear();
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Fsr, 0) == 0);
  CK(!s.presenting.has_value() && fg::generated_each() == 0 && !fg::running().has_value());
  const fg::detail::InputState& in = fg::detail::inputs_state();
  CK(in.pending.empty() && !in.pending_any.load() && !in.copies && !in.submitted.has_value());
  // The swap chain and the fence let go, then the inputs' copies (depth first), then the line.
  CK(g_said.size() == 5 && g_said[0] == "obj 5" && g_said[1] == "obj 7" && g_said[2] == "rel 60" &&
     g_said[3] == "rel 61" && g_said[4] == "1 frame generation: off; the title's frames are presented as they are");
}

TEST(dlssfg_switch_with_no_fence_gives_the_generator_up) {
  Calls calls;
  g_fence = false;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::lock_guard held(s.lock);
  CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Mvfg, 1) == 0);
  CK(!s.presenting.has_value() && fg::generated_each() == 0 && g_pacers == 0);
  CK(fg::detail::state().gave_up[fg::index(fg::Generator::Mvfg)].get() != nullptr);
  CK(g_said.size() == 1 && g_said[0].starts_with("3 ") && g_said[0].find("no fence") != std::string::npos);
}

TEST(dlssfg_pacer_moves_what_waits_once_made_and_shows_what_is_due) {
  Calls calls;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  {
    std::lock_guard held(s.lock);
    CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Fsr, 1) == 1);
    fg::Presenting& p = *s.presenting;
    CK(p.pictures_for({64, 64}, 28, 1, {}) != nullptr);
    p.waiting.emplace_back(fg::Instant(fg::Nanos(10'000'000)), fg::Shown{false, 0});
    p.waiting.emplace_back(fg::Instant(fg::Nanos(20'000'000)), fg::Shown{true, 0});
    // The first generated picture is made (the fence passed 0) after 2 ms: what waits moves by 2 ms.
    p.anchor = std::pair<u64, fg::Instant>{0, fg::Instant{}};
  }
  g_clock = 2'000'000;
  g_said.clear();
  std::vector<std::optional<fg::Nanos>> waits;
  fg::pacer([&](std::unique_lock<std::mutex>& held, std::optional<fg::Nanos> at_most) {
    CK(held.owns_lock());
    waits.push_back(at_most);
    if (waits.size() > 3 || !at_most) return false;
    g_clock += static_cast<u64>(at_most->count());
    return true;
  });
  // Waited until the generated picture (12 ms), showed it; waited until the title's (22 ms), showed it; then
  // nothing waits: a wait without a time ends the pacer.
  CK(waits.size() == 3 && waits[0] == fg::Nanos(10'000'000) && waits[1] == fg::Nanos(10'000'000) && !waits[2]);
  CK(s.presented.load() == 2 && s.dropped.load() == 0);
  std::lock_guard held(s.lock);
  CK(s.presenting->waiting.empty() && !s.presenting->anchor.has_value());
}

TEST(dlssfg_before_resize_drops_what_waits) {
  Calls calls;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  fg::before_resize();  // none: nothing
  {
    std::lock_guard held(s.lock);
    CK(fg::switch_to(s.presenting, ptr(5), {64, 64}, 28, fg::Generator::Dlss, 1) == 1);
    s.presenting->waiting.emplace_back(fg::Instant{}, fg::Shown{false, 0});
    s.presenting->waiting.emplace_back(fg::Instant{}, fg::Shown{true, 0});
    s.presenting->anchor = std::pair<u64, fg::Instant>{1, fg::Instant{}};
    s.presenting->anew = false;
  }
  fg::before_resize();
  std::lock_guard held(s.lock);
  CK(s.dropped.load() == 2 && s.presenting->waiting.empty() && !s.presenting->anchor && s.presenting->anew);
}
