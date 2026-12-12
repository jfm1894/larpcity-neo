// pieces.rs in the running program (pieces-2): pieces::install() sets PiecesCalls' real entries (host.rs's
// submissions, host, buffers, names and reaper, shadow.rs's Shadow::pieces, descriptor::stage, pager, read_title;
// sparse.rs is not ported yet, so no buffer of pieces is a reserved one) and fills the entries of pieces.rs in the
// tables of the modules that ask it: draw's, host_memory's, list's, resource's, shadow's lookup and copy, streamed's,
// pager's and descriptor::stage's. Each table is read first: the entries others filled are kept.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/streamed.h"

#include <d3d12.h>

namespace larp::gpu::pieces {

namespace {

// The caller's reference to a host object as a HostRef (null: none).
HostRef held(void* object) {
  if (object == nullptr) return nullptr;
  return HostRef(object, [](void* p) { host::device_calls().release(p); });
}

ID3D12Resource* resource_of(const HostRef& buffer) { return static_cast<ID3D12Resource*>(buffer.get()); }

// What a read of a piece's system copy asks (safecopy::read_arena_by): in place only where the layer's reads in
// place are installed (MemoryCalls::safecopy_read set) and the range lies whole in the streaming allocator's arena;
// the read as it is without that is host::read_title.
struct SystemRead {
  bool on() { return host::memory_calls().safecopy_read != nullptr; }
  bool in_arena(usize at, usize len) { return pager::in_arena(at, len); }
  bool copy_known(const u8* src, u8* dst, usize len) { return safecopy::copy_known(src, dst, len); }
  bool read_title(const u8* src, u8* dst, usize len) { return host::read_title(src, std::span<u8>(dst, len)); }
};

PiecesCalls real_calls() {
  PiecesCalls c;
  c.submissions = [] { return host::submissions(); };
  c.host_present = [] { return host::host() != nullptr; };
  c.note_buffer = [](const char* what, const HostRef& resource, u64 size) {
    host::note_buffer(what, resource_of(resource), size);
  };
  c.uav_buffer = [](u64 size) -> HostRef {
    host::Host* h = host::host();
    if (h == nullptr) return nullptr;
    return held(h->uav_buffer(hostmem::Pool::Geometry, size));
  };
  c.upload_buffer = [](u64 size) -> std::optional<std::pair<HostRef, u8*>> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    const auto made = h->upload_buffer(hostmem::Pool::Upload, size);
    if (!made) return std::nullopt;
    return std::pair{held(made->buffer), made->data};
  };
  c.name = [](const HostRef& resource, const std::string& text) {
    host::name(resource.get(), [&text] { return text; });
  };
  c.make_shadow = [](const HostRef& resource, u64 start, u64 size) -> ShadowRef {
    const u64 gpu = resource_of(resource)->GetGPUVirtualAddress();
    return shadow::Shadow::make_pieces(resource, gpu, start, size);
  };
  c.stage_changed = [](u64 start, u64 end) { descriptor::stage::changed(start, end); };
  c.stage_left = [](u64 start, u64 end) { descriptor::stage::left(start, end); };
  c.reap_now = [](std::vector<SettledDrop>&& dropped) { host::reap_now(0, std::move(dropped)); };
  c.in_arena = [](usize at, usize len) { return pager::in_arena(at, len); };
  c.read_title = [](const u8* src, std::span<u8> dst) {
    SystemRead a;
    return safecopy::read_arena_by(a, src, dst.data(), dst.size());
  };
  return c;
}

bool holds_any(u64 at, u64 len) { return holds(at, len); }

}  // namespace

void install() {
  set_pieces_calls(real_calls());

  draw::DrawHooks d = draw::draw_hooks();
  d.pieces_readable_unwritten = [](u64 address, u64 len) { return readable_unwritten(address, len, Reader::Constants); };
  d.pieces_holds = holds_any;
  d.pieces_readable_rects = [](u64 address, u64 len) { return readable(address, len, Reader::Rects); };
  d.pieces_rects_gone = [] { rects_gone(); };
  draw::set_draw_hooks(d);

  host::MemoryCalls m = host::memory_calls();
  m.pieces_holds = holds_any;
  m.pieces_refused_title_copy = [](u64 at, u64 len) { refused(Refused::TitleCopy, at, len); };
  host::set_memory_calls(m);

  list::ListHooks l = list::list_hooks();
  l.pieces_holds = holds_any;
  l.pieces_refused_list_write = [](u64 at, u64 len) { refused(Refused::ListWrite, at, len); };
  list::set_list_hooks(l);

  resource::ResourceHooks r = resource::resource_hooks();
  r.pieces_holds = holds_any;
  r.pieces_readable_map = [](u64 at, u64 len) { return readable(at, len, Reader::Map); };
  resource::set_resource_hooks(r);

  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.pieces_holds = holds_any;
  lookup.pieces_answer = [](u64 address) { return answer(address); };
  shadow::set_lookup_hooks(lookup);

  shadow::CopyHooks copy = shadow::copy_hooks();
  copy.pieces_gpu_written = [](u64 address, u64 len) { gpu_written(address, len); };
  shadow::set_copy_hooks(copy);

  streamed::StreamedHooks s = streamed::streamed_hooks();
  s.pieces_filled = [](usize memory, usize len) { filled(memory, len); };
  streamed::set_streamed_hooks(s);

  pager::PagerHooks p = pager::pager_hooks();
  p.pieces_released = [](usize address, usize len) { released(address, len); };
  pager::set_pager_hooks(p);

  descriptor::stage::StageHooks st = descriptor::stage::stage_hooks();
  st.pieces_holds = holds_any;
  descriptor::stage::set_stage_hooks(st);
}

}  // namespace larp::gpu::pieces
