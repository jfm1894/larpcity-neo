// draw.rs's State::rectangles (gpu/draw_rects.h, gpu-draw-9b): rectangles
// expanded into six vertices each at the list's submission and bound at
// their slot; refused where the sizes overflow or the vertices lie outside
// their buffer; a piece's system copy gone read as zeros. Through the
// template with a stand-in of what it asks. The refdiff mode gpu-draw-rects
// runs it against the Rust's lines.
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_rects.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct In {
  u32 slot = 0;
  u32 offset = 0;
  u32 format = 0;
  bool per_instance = false;
};
struct Pipe {
  std::vector<In> inputs;
};
struct St {
  usize pipeline = 0x40;
  std::array<dr::VertexView, 32> vertex{};
};

// What the asks saw; the stand-in is copied into the deferred read, so it
// holds this by pointer.
struct Log {
  const Pipe* pipe = nullptr;
  std::vector<u8> scratch;
  std::vector<std::move_only_function<void()>> deferred;
  std::vector<std::pair<u32, dr::VertexView>> bound;
  std::vector<dr::RectsOnce> onces;
  u64 system_copy = 0;  // pieces_readable's answer where not 0
  bool copy_ok = true;
  bool holds = false;
  int gone = 0, reads = 0, read_ends = 0;
};

struct Guard {
  Log* log;
  ~Guard() { ++log->read_ends; }
};

struct Fake {
  Log* log;
  const Pipe* host_pipeline(usize) const { return log->pipe; }
  void once_rects(dr::RectsOnce k, u32) const { log->onces.push_back(k); }
  bool shadow_find(u64, u64) const { return true; }
  bool touches_owned(usize, usize) const { return false; }
  void refused_rects(usize, usize) const {}
  std::optional<std::pair<u64, u8*>> scratch(const dr::HostList*, u64 len) const {
    log->scratch.assign(static_cast<usize>(len), u8{0xcd});
    return std::pair<u64, u8*>{0x5000, log->scratch.data()};
  }
  u64 pieces_readable(u64 at, u64) const { return log->system_copy != 0 ? log->system_copy : at; }
  bool pieces_holds(u64, u64) const { return log->holds; }
  void defer_host_read(const dr::HostList*, const u8*, usize, std::move_only_function<void()> read) const {
    log->deferred.push_back(std::move(read));
  }
  void vertex_buffer_at(const dr::HostList*, u32 slot, const dr::VertexView& v) const { log->bound.emplace_back(slot, v); }
  Guard title_memory_reading(usize, usize) const {
    ++log->reads;
    return Guard{log};
  }
  bool copy_known(const u8* src, u8* dst, usize len) const {
    if (!log->copy_ok) return false;
    std::memcpy(dst, src, len);
    return true;
  }
  void rects_gone() const { ++log->gone; }
};

f32 f32_at(const std::vector<u8>& b, usize at) {
  f32 f = 0;
  std::memcpy(&f, b.data() + at, 4);
  return f;
}

}  // namespace

TEST(draw_rects_refused_without_pipeline_overflow_or_room) {
  Log log;
  const Fake a{&log};
  St st;
  CK(!dr::rectangles_by(a, st, nullptr, 6, 0));  // no pipeline
  const Pipe pipe{{In{0, 0, 16, false}, In{1, 0, 16, true}}};
  log.pipe = &pipe;
  CK(!dr::rectangles_by(a, st, nullptr, 6, 0));  // slot 0 has no view (slot 1 is read per instance)
  CK(log.onces.size() == 1 && log.onces.back() == dr::RectsOnce::Outside);
  st.vertex[0] = dr::VertexView{0x1000, 16, 8};
  CK(!dr::rectangles_by(a, st, nullptr, 6, 0));  // 48 bytes of vertices in a buffer of 16
  CK(log.onces.back() == dr::RectsOnce::Outside);
  st.vertex[0] = dr::VertexView{0x1000, 0xFFFF'FFFFu, 0xFFFF'FFFFu};
  CK(!dr::rectangles_by(a, st, nullptr, 0xF000'0000u, 0));
  CK(log.onces.back() == dr::RectsOnce::Overflow);
  st.vertex[0] = dr::VertexView{0x1000, 0xFFFF'FFFFu, 64};
  CK(!dr::rectangles_by(a, st, nullptr, 0x0400'0000u, 0));  // 22,369,621 rects x 6 x 64 bytes
  CK(log.onces.back() == dr::RectsOnce::OverU32);
  CK(log.deferred.empty() && log.bound.empty());
}

TEST(draw_rects_expanded_at_the_read_and_bound) {
  // Two rectangles of (x, y) f32 vertices, stride 8: the fourth corner is
  // v0 + v2 - v1.
  const std::array<f32, 12> v = {0, 0, 0, 10, 10, 10, 20, 20, 20, 30, 40, 30};
  std::vector<u8> title(sizeof v);
  std::memcpy(title.data(), v.data(), sizeof v);
  const Pipe pipe{{In{0, 0, 16, false}}};
  Log log;
  log.pipe = &pipe;
  const Fake a{&log};
  St st;
  st.vertex[0] = dr::VertexView{reinterpret_cast<u64>(title.data()), static_cast<u32>(title.size()), 8};
  CK(dr::rectangles_by(a, st, nullptr, 6, 0));
  CK(log.bound.size() == 1 && log.bound[0].first == 0);
  CK(log.bound[0].second.address == 0x5000 && log.bound[0].second.size == 96 && log.bound[0].second.stride == 8);
  CK(log.deferred.size() == 1 && log.scratch[0] == 0xcd);
  log.deferred[0]();
  CK(log.reads == 1 && log.read_ends == 1);
  // First rectangle: (0,0) (0,10) (10,10) (0,0) (10,10) (10,0).
  CK(f32_at(log.scratch, 5 * 8) == 10 && f32_at(log.scratch, 5 * 8 + 4) == 0);
  CK(f32_at(log.scratch, 4 * 8) == 10 && f32_at(log.scratch, 3 * 8) == 0);
  // Second: (20,20) (20,30) (40,30): fourth (40,20).
  CK(f32_at(log.scratch, 11 * 8) == 40 && f32_at(log.scratch, 11 * 8 + 4) == 20);
}

TEST(draw_rects_system_copy_gone_and_piece_held) {
  std::vector<u8> title(48, 1);
  std::vector<u8> copy(48, 2);
  const Pipe pipe{{In{0, 0, 41, false}}};
  Log log;
  log.pipe = &pipe;
  log.system_copy = reinterpret_cast<u64>(copy.data());
  log.copy_ok = false;
  const Fake a{&log};
  St st;
  st.vertex[0] = dr::VertexView{reinterpret_cast<u64>(title.data()), 48, 4};
  CK(dr::rectangles_by(a, st, nullptr, 12, 0));
  log.deferred[0]();
  CK(log.gone == 1 && log.read_ends == 1);
  CK(std::ranges::all_of(log.scratch, [](u8 x) { return x == 0; }));
  log.copy_ok = true;
  CK(dr::rectangles_by(a, st, nullptr, 3, 0));
  log.deferred[1]();
  CK(log.gone == 1 && log.scratch.size() == 24 && log.scratch[0] == 2);
  log.holds = true;
  CK(!dr::rectangles_by(a, st, nullptr, 3, 0));
  CK(log.onces.back() == dr::RectsOnce::NoPiece);
}
