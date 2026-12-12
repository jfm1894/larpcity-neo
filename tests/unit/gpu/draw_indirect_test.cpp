// draw.rs's State::execute_indirect (gpu/draw_indirect.h, gpu-draw-9c): one
// dispatch record of a program that takes its first group's number goes out
// clamped in parts; a draw with a count runs from the host copies as the
// title made it; refusals, the quad mask, and indirect rectangles. Through
// the template with a stand-in of what it asks. The refdiff mode
// gpu-draw-indirect runs it against the Rust's lines.
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_indirect.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Input {
  bool per_instance = false;
};
struct Shader {
  std::string hash = "cafe";
};
struct Stage {
  std::shared_ptr<Shader> shader = std::make_shared<Shader>();
};
struct Pipe {
  bool compute = true;
  bool mesh = false;
  bool rects = false;
  std::vector<Input> inputs;
  std::vector<Stage> stages{Stage{}};
  std::string name = "cs";
};

struct Copy {
  u64 start = 0;
  int buffer = 0;
  u64 offset(u64 address) const { return address - start; }
};

struct Memo {
  // Copies by address: 0x1000.. in buffer 1, 0x9000.. in buffer 2.
  std::shared_ptr<Copy> find(u64 address, u64, dr::Asker) const {
    if (address >= 0x9000) return std::make_shared<Copy>(Copy{0x9000, 2});
    if (address >= 0x1000) return std::make_shared<Copy>(Copy{0x1000, 1});
    return nullptr;
  }
};

struct Sent {
  std::vector<std::pair<bool, u32>> forgot;
  void forget(bool compute, u32 param) { forgot.emplace_back(compute, param); }
};

struct St {
  usize pipeline = 0x40;
  u32 topology = 4;
  usize host_pipeline = 7;
  std::array<usize, 2> host_roots{5, 6};
  Memo memo;
  Sent sent;
  bool masked = false;
  bool masked_out() const { return masked; }
  bool prepare(const dr::HostList*, bool) const { return true; }
  bool prepare_for(const dr::HostList*, bool, bool) const { return true; }
};

using Exec = std::tuple<int, u32, int, u64, int, u64>;

struct Fake {
  Pipe pipe;
  std::optional<std::pair<u32, u32>> base;
  bool exempt = false;
  int drawn_ = 0, dispatched_ = 0, rects_said = 0;
  std::vector<std::tuple<u32, u32, u32>> constants;
  std::vector<Exec> execs;
  std::vector<std::pair<int, u64>> refreshed;
  std::vector<std::string> notes;

  bool is_skipped(usize) const { return false; }
  bool is_builder(usize) const { return false; }
  const Pipe* host_pipeline(usize) const { return &pipe; }
  void once_made_rects() { ++rects_said; }
  // Signatures numbered by kind * 100 + stride.
  std::optional<int> host_signature(u32 kind, u32 stride) const { return static_cast<int>(kind * 100 + stride); }
  std::optional<std::pair<u32, u32>> group_base(const Pipe&) const { return base; }
  bool bounded(const std::string&) const { return exempt; }
  void refresh(const std::shared_ptr<Copy>& c, const dr::HostList*, u64 address, u64) {
    refreshed.emplace_back(c->buffer, address);
  }
  std::optional<std::pair<int, u64>> bound_split(const dr::HostList*, int, u64) const {
    return std::pair<int, u64>{9, 0x300};
  }
  bool bind(St&, const dr::HostList*, const Pipe&, bool) const { return true; }
  template <class F>
  void note_program(const dr::HostList*, F&& what) {
    notes.push_back(what());
  }
  void compute_root_constant(const dr::HostList*, u32 param, u32 value, u32 dword) {
    constants.emplace_back(param, value, dword);
  }
  void execute_indirect(const dr::HostList*, int sig, u32 max, int buffer, u64 at, const int* count, u64 count_at) {
    execs.emplace_back(sig, max, buffer, at, count != nullptr ? *count : -1, count_at);
  }
  void drawn() { ++drawn_; }
  void dispatched() { ++dispatched_; }
};

}  // namespace

TEST(draw_indirect_dispatch_clamped_in_parts) {
  Fake a;
  St st;
  a.base = std::pair<u32, u32>{3, 1};
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  REQUIRE(a.execs.size() == 4);
  REQUIRE(a.constants.size() == 5);
  for (u32 part = 0; part < 4; ++part) {
    CK((a.execs[part] == Exec{212, 1, 9, 0x300 + 12 * u64{part}, -1, 0}));
    CK((a.constants[part] == std::tuple<u32, u32, u32>{3, 65'535 * part, 1}));
  }
  CK((a.constants[4] == std::tuple<u32, u32, u32>{3, 0, 1}));
  CK((st.sent.forgot == std::vector<std::pair<bool, u32>>{{true, 3}}));
  CK(st.host_pipeline == 0 && st.host_roots[0] == 5 && st.host_roots[1] == 0);
  CK(a.dispatched_ == 1 && a.drawn_ == 0);
  CK((a.notes == std::vector<std::string>{"indirect cs"}));
  // Exempt by bounded: as the title made it, the state kept.
  a.exempt = true;
  st.host_pipeline = 7;
  st.host_roots[1] = 6;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1010, std::nullopt));
  REQUIRE(a.execs.size() == 5);
  CK((a.execs[4] == Exec{212, 1, 1, 0x10, -1, 0}));
  CK(st.host_pipeline == 7 && st.host_roots[1] == 6);
}

TEST(draw_indirect_draw_with_count) {
  Fake a;
  St st;
  a.pipe.compute = false;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectIndexed, 20, 8, 0x1100, std::optional<u64>{0x9008}));
  REQUIRE(a.execs.size() == 1);
  CK((a.execs[0] == Exec{120, 8, 1, 0x100, 2, 8}));
  CK((a.refreshed == std::vector<std::pair<int, u64>>{{1, 0x1100}, {2, 0x9008}}));
  CK(a.drawn_ == 1 && a.dispatched_ == 0);
  // The count outside title buffers: refused.
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 2, 0x1100, std::optional<u64>{0x10}));
  CK(a.execs.size() == 1);
}

TEST(draw_indirect_refusals_mask_and_rectangles) {
  Fake a;
  St st;
  a.pipe.compute = false;
  // A dispatch with a graphics pipeline, an unknown kind: refused.
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDispatch, 12, 1, 0x1000, std::nullopt));
  CK(!dr::execute_indirect_by(a, st, nullptr, 5, 12, 1, 0x1000, std::nullopt));
  // Masked out: done, nothing recorded.
  st.masked = true;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1000, std::nullopt));
  CK(a.execs.empty() && a.drawn_ == 0);
  st.masked = false;
  // Rectangles with no per-vertex inputs: drawn (as their first triangle).
  st.topology = dr::kRectangles;
  a.pipe.inputs = {Input{true}};
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1000, std::nullopt));
  CK(a.rects_said == 1 && a.execs.size() == 1);
  // With a per-vertex input: refused; an indexed one too.
  a.pipe.inputs = {Input{false}};
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectDraw, 16, 1, 0x1000, std::nullopt));
  CK(!dr::execute_indirect_by(a, st, nullptr, dr::kIndirectIndexed, 16, 1, 0x1000, std::nullopt));
  // A pipeline that completes rectangles: drawn.
  a.pipe.rects = true;
  CK(dr::execute_indirect_by(a, st, nullptr, dr::kIndirectIndexed, 16, 1, 0x1000, std::nullopt));
  CK(a.execs.size() == 2 && a.drawn_ == 2 && a.rects_said == 1);
}
