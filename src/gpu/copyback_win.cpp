// copyback.rs's calls outside itself (copyback.h CopiesCalls): the real ones. defer_texture_backs is host's to set
// (gpu-host-9b2: the Deferred's texture_backs).
#include "larp/gpu/shadow_copy.h"

#include <windows.h>
#include <d3d12.h>

#include <functional>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::copyback {

CopiesCalls real_copies_calls() noexcept {
  CopiesCalls c;
  c.read_title = [](usize start, std::span<u8> into) {
    return host::read_title(reinterpret_cast<const u8*>(start), into);
  };
  c.title_fills = [](resource::This r) { return resource::title_fills(r); };
  c.host_wrote = [](resource::This r) { return resource::host_wrote(r); };
  c.texture_buffer = [](usize resource, Case k) { return copyback::texture_buffer(resource, k); };
  c.written = [](std::span<const list::HostList* const> runs) { return copyback::written(runs); };
  c.record = [](ID3D12GraphicsCommandList* list, std::span<const Work> work) { copyback::record(list, work); };
  c.not_recorded = [](std::span<const Work> work) { copyback::not_recorded(work); };
  c.sent = [](std::span<const Work> work, u64 frame) { copyback::sent(work, frame); };
  c.ran = [](Kept& k, u64 frame) { copyback::ran(k, frame); };
  c.copies = [](std::span<const list::HostList* const> runs, u64 number) { return readbacks::copies(runs, number); };
  c.readbacks_record = [](ID3D12GraphicsCommandList* list, std::span<const readbacks::Copy> copies) {
    readbacks::record(list, copies);
  };
  c.readbacks_not_recorded = [](std::span<const readbacks::Copy> copies) { readbacks::not_recorded(copies); };
  c.readbacks_recorded = [](const list::HostList* last, std::vector<readbacks::Copy> copies, u64 frame) {
    readbacks::recorded(last, std::move(copies), frame);
  };
  c.frame_current = [] { return frame::current(); };
  c.bracket = [](const resource::HostTexture& texture, u32 access) { return barriers::bracket(texture, access); };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) {
    barriers::record_textures(list, textures);
  };
  c.record_behind = [](const list::HostList& last, const std::function<void(ID3D12GraphicsCommandList*)>& record) {
    return last.record_behind(record);
  };
  c.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::copyback", text); };
  return c;
}

}  // namespace larp::gpu::copyback
