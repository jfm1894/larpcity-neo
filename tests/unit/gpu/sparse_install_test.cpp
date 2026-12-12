// sparse::install()'s wiring (Windows): SparseCalls' real entries set (Host::tiles_send / geometry_tiles_sent kept
// as they were), pieces.rs's sparse_* entries filled and its other entries kept; the switch and the environment read
// as the Rust reads them. Both tables are saved and restored.
#include <cstdlib>
#include <optional>
#include <string>

#include "check.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/sparse_install.h"

using namespace larp;
namespace sp = larp::gpu::sparse;
namespace pc = larp::gpu::pieces;

#define CK(...) CHECK((__VA_ARGS__))

TEST(sparse_install_fills_the_tables) {
  const sp::SparseCalls sparse_before = sp::sparse_calls();
  const pc::PiecesCalls pieces_before = pc::pieces_calls();
  sp::SparseCalls mine = sparse_before;
  mine.tiles_send = nullptr;
  mine.geometry_tiles_sent = [] {};
  sp::set_sparse_calls(mine);
  pc::PiecesCalls p = pieces_before;
  p.in_arena = [](usize, usize) { return true; };
  pc::set_pieces_calls(p);

  sp::install();
  const sp::SparseCalls& c = sp::sparse_calls();
  CK(c.host_present && c.tiled_resources_tier && c.env && c.on_wine && c.switch_on && c.create_reserved && c.tiles &&
     c.now_us && c.retire_buffer && c.retire && c.update_tile_mappings);
  CK(c.tiles_send == nullptr && c.geometry_tiles_sent != nullptr);
  const pc::PiecesCalls& q = pc::pieces_calls();
  CK(q.sparse_new && q.sparse_whole && q.sparse_span && q.sparse_resource);
  CK(q.in_arena && q.in_arena(0, 0));

  _putenv_s("LARP_SPARSE_TEST_SWITCH", "");
  CK(!c.switch_on("LARP_SPARSE_TEST_SWITCH"));
  CK(!c.env("LARP_SPARSE_TEST_SWITCH"));
  _putenv_s("LARP_SPARSE_TEST_SWITCH", " Yes ");
  CK(c.switch_on("LARP_SPARSE_TEST_SWITCH"));
  CK(c.env("LARP_SPARSE_TEST_SWITCH") == std::optional<std::string>(" Yes "));
  _putenv_s("LARP_SPARSE_TEST_SWITCH", "off");
  CK(!c.switch_on("LARP_SPARSE_TEST_SWITCH"));
  _putenv_s("LARP_SPARSE_TEST_SWITCH", "");

  pc::set_pieces_calls(pieces_before);
  sp::set_sparse_calls(sparse_before);
}
