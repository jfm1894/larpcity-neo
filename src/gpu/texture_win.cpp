// texture.rs with the layer's modules (gpu-mods-a-3): host_written, placed_in_host_written, host_wrote, forget,
// committed and readable over resource.rs, the kernel and host::read_into; install(). alias is texture_alias.cpp's.
// See gpu/texture.h.
#include "larp/gpu/texture.h"

#include <cstring>
#include <format>
#include <span>

#include "larp/core/log.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/list.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

namespace larp::gpu::texture {

namespace {

constexpr const char* kModule = "larp_gpu::texture";

// What host_written and placed_in_host_written ask, of resource.rs and the log.
struct Real {
  bool note_host_written(This resource) { return resource::note_host_written(resource); }
  std::optional<std::pair<const u8*, Words>> texture_memory(This resource) {
    const auto memory = resource::texture_memory(resource);
    if (!memory) return std::nullopt;
    // 56 bytes in the description's layout.
    static_assert(sizeof(Words) == sizeof(resource::ResourceDesc));
    Words words;
    std::memcpy(words.data(), &memory->second, sizeof words);
    return std::pair(memory->first, words);
  }
  std::optional<u64> placed_bytes(const Words& words) { return resource::placed_bytes(words); }
  void say(u64 address, const Words& desc, u64 at, const WrittenAt& d) {
    if (log_cap() < Level::Debug) return;
    log_text(Level::Debug, kModule,
             std::format("placed textures: a view lies in the memory of a texture the host copied into: its own host "
                         "copy holds none of what the copy wrote (the first 200) view_address={:#x} view_offset={} "
                         "view_width={} view_height={} view_layers_levels={:#x} view_format={} copied_address={:#x} "
                         "copied_bytes={} copied_width={} copied_height={} copied_layers_levels={:#x} copied_format={}",
                         address, address - at, desc[4], desc[6], desc[7], desc[8], at, d.bytes, d.width, d.height,
                         d.layers_levels, d.format));
  }
};

// What readable asks of the kernel: QueryWorkingSetEx (the state of each page asked about, no walk; not
// VirtualQuery, which walks the page tables to the end of the run: milliseconds a question in the title's block), and
// a one-byte read for a page not in the working set (never touched, or trimmed; it may still be there).
struct Pages {
  bool query(const usize* addresses, u64* flags, usize n) {
    PSAPI_WORKING_SET_EX_INFORMATION info[kReadableBatch] = {};
    for (usize i = 0; i < n; ++i) info[i].VirtualAddress = reinterpret_cast<PVOID>(addresses[i]);
    const bool asked = K32QueryWorkingSetEx(GetCurrentProcess(), info,
                                            static_cast<DWORD>(n * sizeof(PSAPI_WORKING_SET_EX_INFORMATION))) != 0;
    for (usize i = 0; i < n; ++i) flags[i] = static_cast<u64>(info[i].VirtualAttributes.Flags);
    return asked;
  }
  bool read_byte(usize address) {
    u8 byte = 0;
    return host::read_into(reinterpret_cast<const u8*>(address), std::span<u8>(&byte, 1));
  }
};

}  // namespace

void host_written(This resource) {
  Real a;
  host_written_by(a, held(), resource);
}

void placed_in_host_written(u64 address, const Words& desc) {
  Real a;
  placed_in_host_written_by(a, held(), address, desc);
}

bool host_wrote(usize resource) { return resource::host_wrote(reinterpret_cast<This>(resource)); }

void forget(usize resource) { forget_by(held(), resource); }

bool committed(const u8* at, usize len) {
  Pages a;
  return committed_by(a, at, len);
}

void install() noexcept {
  list::ListHooks l = list::list_hooks();
  l.texture_host_written = &host_written;
  l.texture_committed = &committed;
  list::set_list_hooks(l);
  host::MemoryCalls m = host::memory_calls();
  m.texture_committed = &committed;
  host::set_memory_calls(m);
  resource::ResourceHooks r = resource::resource_hooks();
  r.texture_forget = &forget;
  r.texture_placed_in_host_written = &placed_in_host_written;
  resource::set_resource_hooks(r);
  draw::DrawHooks d = draw::draw_hooks();
  d.texture_alias = &alias;
  draw::set_draw_hooks(d);
}

}  // namespace larp::gpu::texture
