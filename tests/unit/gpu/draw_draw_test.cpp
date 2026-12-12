// draw.rs's State::draw and State::draw_indexed (gpu/draw_draw.h,
// gpu-draw-9a): rectangles expanded into six vertices each and drawn from 0;
// an indexed draw of rectangles not recorded; with the interface laid out
// anew its viewport and scissors set for the draw alone; the front end's 4K
// projection drawn on a 3840x2160 viewport. Through the templates with a
// stand-in of what they ask. The refdiff mode gpu-draw-draw runs them against
// the Rust's lines.
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_draw.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace ds = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Shader {
  std::string hash;
};
struct Stage {
  std::shared_ptr<Shader> shader;
};
struct Pipe {
  bool compute = false;
  bool mesh = false;
  bool rects = false;
  std::vector<Stage> stages;
  std::string name = "vs ps";
};

struct St {
  usize pipeline = 0x40;
  std::vector<usize> targets{0x900};
  usize depth = 0;
  u32 topology = 4;
  std::optional<u32> input_vertex = 7;
  std::vector<dr::Viewport> viewports{dr::Viewport{0, 0, 3840, 2160, 0, 1}};
  std::vector<dr::Rect> scissors{dr::Rect{100, 200, 300, 400}};
  std::vector<dr::Rect> hud_scissors;
  u8 hud_radar_group = 0;
  std::vector<dr::Root> graphics{dr::RootTable{0x1000}};
  bool masked_out() const { return false; }
  bool prepare(const dr::HostList*, bool) const { return true; }
  const std::vector<dr::Root>& roots_ref(bool) const { return graphics; }
};

struct Fake {
  Pipe pipe;
  bool hud = false;
  std::optional<std::pair<u32, u32>> output;
  std::array<u64, 3> desc{3840, 2160, 28};
  std::optional<ds::View> view_at;
  std::vector<u8> memory;
  int drawn_ = 0, dropped_ = 0, onces = 0;
  std::vector<std::tuple<u32, u32, u32, u32>> draws;
  std::vector<std::tuple<u32, u32, u32, i32, u32>> indexed;
  std::vector<std::vector<dr::Viewport>> viewport_sets;
  std::vector<std::vector<dr::Rect>> scissor_sets;
  std::vector<bool> counted;

  const Pipe* host_pipeline(usize) const { return &pipe; }
  bool hudless_wanted() const { return false; }
  void before_target_draw(const dr::HostList*, usize, const Pipe&, bool) {}
  bool rectangles(const St&, const dr::HostList*, u32, u32) const { return true; }
  template <class F>
  void note_program(const dr::HostList*, F&&) {}
  bool hud_layout_active() const { return hud; }
  std::optional<int> host_copy_made(usize) const { return 1; }
  std::array<u64, 3> texture_desc(int) const { return desc; }
  std::optional<ds::View> view(u64) const { return view_at; }
  bool read_into(u64 from, std::span<u8> into) const {
    if (from + into.size() > memory.size()) return false;
    std::memcpy(into.data(), memory.data() + from, into.size());
    return true;
  }
  std::optional<dr::Viewport> hud_layout_viewport(const dr::Viewport& v, bool) const {
    dr::Viewport out = v;
    out.x = 320;
    out.width = 1920;
    out.height = 1080;
    return out;
  }
  std::optional<std::pair<u32, u32>> native_output() const { return output; }
  void once_frontend() { ++onces; }
  void once_indexed_rects() { ++onces; }
  void viewports(const dr::HostList*, std::span<const dr::Viewport> v) { viewport_sets.emplace_back(v.begin(), v.end()); }
  void scissors(const dr::HostList*, std::span<const dr::Rect> v) { scissor_sets.emplace_back(v.begin(), v.end()); }
  void draw_instanced(const dr::HostList*, u32 n, u32 i, u32 from, u32 fi) { draws.emplace_back(n, i, from, fi); }
  void draw_indexed_instanced(const dr::HostList*, u32 n, u32 i, u32 first, i32 base, u32 fi) {
    indexed.emplace_back(n, i, first, base, fi);
  }
  void drawn() { ++drawn_; }
  void dropped() { ++dropped_; }
  void queried(const St&, const dr::HostList*, bool ran) { counted.push_back(ran); }
};

}  // namespace

TEST(draw_rectangles_expanded_and_indexed_ones_dropped) {
  Fake a;
  St st;
  st.topology = dr::kRectangles;
  dr::draw_by(a, st, nullptr, 9, 1, 30, 2);
  REQUIRE(a.draws.size() == 1);
  CK((a.draws[0] == std::tuple<u32, u32, u32, u32>{18, 1, 0, 2}));
  CK(!st.input_vertex.has_value());
  // The rectangle geometry stage completes them: drawn as given.
  a.pipe.rects = true;
  st.input_vertex = 7;
  dr::draw_by(a, st, nullptr, 9, 1, 30, 2);
  CK((a.draws[1] == std::tuple<u32, u32, u32, u32>{9, 1, 30, 2}));
  CK(st.input_vertex.has_value());
  a.pipe.rects = false;
  dr::draw_indexed_by(a, st, nullptr, 6, 1, 0, 0, 0);
  CK(a.indexed.empty() && a.dropped_ == 1 && a.onces == 1);
  CK((a.counted == std::vector<bool>{true, true, false}));
  CK(a.drawn_ == 2);
}

TEST(draw_hud_viewport_and_scissors_for_the_draw_alone) {
  Fake a;
  St st;
  a.hud = true;
  dr::draw_indexed_by(a, st, nullptr, 6, 1, 0, -2, 0);
  REQUIRE(a.indexed.size() == 1);
  // Set (scissors, viewport), drawn, then the title's set back.
  REQUIRE(a.scissor_sets.size() == 2 && a.viewport_sets.size() == 2);
  CK((a.scissor_sets[0][0].left == 320 + 50 && a.scissor_sets[0][0].top == 100));
  CK((a.scissor_sets[1][0].left == 100 && a.scissor_sets[1][0].bottom == 400));
  CK((a.viewport_sets[0][0].width == 1920.0f && a.viewport_sets[1][0].width == 3840.0f));
  // Not the 4K target: the title's state is left alone.
  a.desc = {2560, 1440, 28};
  dr::draw_by(a, st, nullptr, 6, 1, 0, 0);
  CK(a.scissor_sets.size() == 2 && a.viewport_sets.size() == 2);
}

TEST(draw_frontend_projection_on_a_native_output) {
  Fake a;
  St st;
  a.output = std::pair<u32, u32>{2560, 1440};
  st.viewports = {dr::Viewport{0, 0, 2560, 1440, 0, 1}};
  a.pipe.stages = {Stage{std::make_shared<Shader>(Shader{"0602c2384acbb3b2"})},
                   Stage{std::make_shared<Shader>(Shader{"a78d088fa55aa495"})}};
  a.view_at = ds::View{ds::Constant{0x100, 480}};
  a.memory.assign(0x200, 0);
  constexpr std::array<f32, 16> p = {2.0f / 3840.0f, 0, 0, 0, 0, -2.0f / 2160.0f, 0, 0, 0, 0, -1, 0, -1, 1, 0, 1};
  std::memcpy(a.memory.data() + 0x140, p.data(), sizeof p);
  dr::draw_by(a, st, nullptr, 3, 1, 0, 0);
  REQUIRE(a.viewport_sets.size() == 2);
  CK((a.viewport_sets[0][0].width == 3840.0f && a.viewport_sets[0][0].height == 2160.0f));
  CK((a.viewport_sets[1][0].width == 2560.0f));
  CK(a.onces == 1 && a.scissor_sets.empty());
  // Not one triangle: no change.
  dr::draw_by(a, st, nullptr, 6, 1, 0, 0);
  CK(a.viewport_sets.size() == 2);
}
