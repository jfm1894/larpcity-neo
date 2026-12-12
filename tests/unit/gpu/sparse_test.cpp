// sparse.rs's tests (round_up_to_chunk, span_chunks) and a reserved buffer's life over stand-in calls: chunks taken,
// mapped at a send, unmapped after kIdleUs with no user and their pieces retired; a taken chunk given back at once;
// an ended buffer's mapped chunks mapped to NULL and the buffer retired before its pieces.
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/sparse.h"

using namespace larp;
namespace sp = larp::gpu::sparse;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct World {
  u64 now = 0;
  i32 tier = 2;
  int pieces_out = 0;
  int maps = 0, unmaps = 0, geometry = 0, retired_buffers = 0;
  std::string order;
};
World* g_world = nullptr;

struct Saved {
  sp::SparseCalls before = sp::sparse_calls();
  World w;
  Saved() {
    g_world = &w;
    sp::SparseCalls c;
    c.host_present = [] { return true; };
    c.tiled_resources_tier = []() -> std::optional<i32> { return g_world->tier; };
    c.create_reserved = [](u64, u32) { return sp::Created{0, std::make_shared<int>(7)}; };
    c.tiles = [](gpu::hostmem::Pool, u64) -> std::optional<sp::Piece> {
      g_world->pieces_out += 1;
      sp::Piece p;
      p.held = sp::HostRef(new int(1), [](void* q) {
        g_world->pieces_out -= 1;
        g_world->order += "p";
        delete static_cast<int*>(q);
      });
      p.heap = reinterpret_cast<void*>(usize{0x1000});
      p.at = 3 * sp::kTile;
      return p;
    };
    c.now_us = [] { return g_world->now; };
    c.retire_buffer = [](sp::HostRef&& r) {
      g_world->retired_buffers += 1;
      r.reset();
    };
    c.retire = [](std::vector<sp::HostRef>&& ended, std::vector<sp::Piece>&& back) {
      for (sp::HostRef& e : ended) {
        e.reset();
        g_world->order += "b";
        g_world->retired_buffers += 1;
      }
      for (sp::Piece& p : back) p.held.reset();
    };
    c.tiles_send = [](bool, const std::function<void(void*)>& run) { run(nullptr); };
    c.geometry_tiles_sent = [] { g_world->geometry += 1; };
    c.update_tile_mappings = [](void*, void*, std::span<const u32> xs, std::span<const u32>, void* heap,
                                std::span<const u32> flags, std::span<const u32>, std::span<const u32>) {
      for (usize i = 0; i < xs.size(); ++i) {
        if (heap != nullptr && flags[i] == sp::kRangeNone) {
          g_world->maps += 1;
        } else if (heap == nullptr && flags[i] == sp::kRangeNull) {
          g_world->unmaps += 1;
        }
      }
    };
    c.log = [](bool, const std::string&) {};
    sp::set_sparse_calls(c);
    sp::detail::reset_tier();
  }
  ~Saved() {
    sp::detail::reset_tier();
    sp::set_sparse_calls(before);
    g_world = nullptr;
  }
};

}  // namespace

TEST(sparse_rounds_nonempty_width_without_overflow) {
  CK(sp::round_up_to_chunk(0, 4) == std::optional<u64>(4));
  CK(sp::round_up_to_chunk(4, 4) == std::optional<u64>(4));
  CK(sp::round_up_to_chunk(5, 4) == std::optional<u64>(8));
  CK(!sp::round_up_to_chunk(~u64{0}, 4));
  CK(!sp::round_up_to_chunk(1, 0));
}

TEST(sparse_span_uses_one_byte_for_zero_length_and_clamps_to_width) {
  using P = std::optional<std::pair<u32, u32>>;
  CK(sp::span_chunks(16, 4, 3, 0) == P({0, 0}));
  CK(sp::span_chunks(16, 4, 3, 2) == P({0, 1}));
  CK(sp::span_chunks(16, 4, 12, 100) == P({3, 3}));
  CK(!sp::span_chunks(16, 4, 16, 1));
}

TEST(sparse_overflowing_span_end_saturates_at_buffer_end) {
  using P = std::optional<std::pair<u32, u32>>;
  CK(sp::span_chunks(16, 4, 15, ~u64{0}) == P({3, 3}));
  CK(sp::span_chunks(16, 4, 8, ~u64{0}) == P({2, 3}));
}

TEST(sparse_a_buffers_life) {
  Saved s;
  World& w = s.w;
  constexpr u64 kC = sp::kTile;
  std::shared_ptr<sp::Sparse> b = sp::Sparse::make(5 * kC + 1, kC, 0, sp::Class::Geometry);
  CK(b != nullptr);
  CK(b->width() == 6 * kC);
  CK(!sp::Sparse::make(kC, kC + 1, 0, sp::Class::Geometry));
  {
    std::optional<sp::Span> span = b->span(0, 2 * kC);
    CK(span.has_value());
    CK(std::get<1>(span->chunks()) == 0 && std::get<2>(span->chunks()) == 1);
    CK(w.pieces_out == 2 && sp::detail::pending());
    sp::send();
    CK(w.maps == 2 && w.geometry == 1 && w.unmaps == 0);
  }
  // Mapped and idle: unmapped only kIdleUs later.
  sp::send();
  CK(w.unmaps == 0 && w.pieces_out == 2);
  w.now += sp::kIdleUs;
  sp::send();
  CK(w.unmaps == 2 && w.pieces_out == 0);
  // A taken chunk whose user goes before a send gives its piece back at once.
  {
    std::optional<sp::Span> span = b->span(3 * kC, 0);
    CK(span.has_value() && w.pieces_out == 1);
  }
  CK(w.pieces_out == 0);
  // A buffer ended with a chunk mapped: the chunk to NULL at the next send, the buffer retired before its piece.
  std::optional<sp::Span> held = b->span(4 * kC, 1);
  sp::send();
  CK(w.maps == 3);
  b.reset();
  CK(w.retired_buffers == 0);
  held.reset();
  CK(w.pieces_out == 1 && w.retired_buffers == 0);
  w.order.clear();
  sp::send();
  CK(w.unmaps == 3 && w.pieces_out == 0 && w.retired_buffers == 1 && w.order == "bp");
  // A buffer with no chunk mapped is retired when it ends.
  std::shared_ptr<sp::Sparse> c = sp::Sparse::make(kC, kC, 0, sp::Class::Structures);
  CK(c != nullptr);
  c.reset();
  CK(w.retired_buffers == 2);
  // Below the tier its class needs: none.
  sp::detail::reset_tier();
  w.tier = 1;
  CK(!sp::Sparse::make(kC, kC, 0, sp::Class::Geometry));
  CK(sp::Sparse::make(kC, kC, 0, sp::Class::Positions) != nullptr);
  w.order.clear();
  sp::send();
}
