// copyback/buffers.rs (copyback.h): the refusals and the calls table put back. The buffers' making, copies and
// release are refdiffed (gpu-copyback-buffers).
#include "larp/gpu/copyback.h"

#include <optional>
#include <string_view>
#include <vector>

#include "check.h"

using namespace larp;
namespace cb = larp::gpu::copyback;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_copyback_buffers_refusals_and_table_put_back) {
  const cb::CopybackCalls saved = cb::copyback_calls();
  cb::CopybackCalls c;
  c.is_resource = [](usize r) { return r != 1; };
  c.texture = [](usize r) -> std::optional<cb::TextureFacts> {
    if (r == 2) return std::nullopt;
    return cb::TextureFacts{r == 3 ? 0x2u : 0x1u, r == 4 ? 4u : 1u, std::nullopt};
  };
  c.host_copy_made = [](usize) { return std::shared_ptr<gpu::resource::HostTexture>(); };
  c.host_copy = [](usize) { return std::shared_ptr<gpu::resource::HostTexture>(); };
  c.title_fills = [](usize) { return false; };
  c.host_wrote = [](usize) { return false; };
  c.host_present = [] { return true; };
  cb::set_copyback_calls(c);
  cb::detail::reset_buffers();
  const u64 refused = cb::ever(20);
  CK(cb::texture_buffer(1, cb::Case::ReadMap).error() == "the texture's resource object is not one of the layer's");
  CK(cb::texture_buffer(2, cb::Case::RegionMap).error() == "the resource object is no texture, or one at a handle");
  CK(cb::texture_buffer(3, cb::Case::QueryTarget).error() == "a depth or multisampled texture");
  CK(cb::texture_buffer(4, cb::Case::WaterTarget).error() == "a depth or multisampled texture");
  CK(cb::texture_buffer(5, cb::Case::ReadMap).error() == "no host copy of the texture");
  CK(cb::ever(20) == refused + 5);
  CK(!cb::card_written(1) && !cb::card_written(3) && !cb::card_written(5));
  CK(cb::item_block(5, 0, 0, 256, 16).error() == "no host copy of the texture");
  CK(!cb::item_copy(0, 0x1234) && !cb::item_free(0x1234));
  const std::vector<std::vector<std::pair<usize, std::shared_ptr<gpu::resource::HostTexture>>>> none(2);
  CK(cb::written_from(none).empty());
  cb::forget(5);
  cb::set_copyback_calls(saved);
  CK(cb::copyback_calls().is_resource == saved.is_resource && cb::copyback_calls().texture == saved.texture);
}
