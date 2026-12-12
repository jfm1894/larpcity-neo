// `refdiff gpu-host-hooks <n>` (the Rust side: shadow.rs's expressions over host.rs's lines verbatim, with the same
// driver on stand-ins): host_hooks.cpp's LookupHooks (shared_buffer, uav_buffer, uav_buffer_in_heap,
// owned_title_buffer, card_mapped_buffer, name, gpu_address) and CopyHooks (shape, buffer_from), as fill_buffer_hooks
// sets them. Per case whether there is a host, its device, LARP_NOTE_BUFFERS, the name switches and the card-mapped
// way's answers; then 1-4 hook calls, each with its script; every buffer got is named, its address asked and (half
// of them) its shape, then let go. The stand-ins say each call and each release. Never two draws of the Mix in one
// expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

#include <d3d12.h>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr std::array<u32, 6> CODES = {0x8000'4005, 0x887A'0004, 0x8007'000E, 0x887A'0005, 0x887A'0022, 0x8007'0057};
const std::array<std::optional<std::string>, 4> ENVS = {std::nullopt, std::string("1"), std::string("1"),
                                                        std::string("0")};

std::string g_log;
void say(std::string_view text) {
  g_log += text;
  g_log += '\n';
}

i32 code(Mix& m) {
  const u32 pick = m.below(7);
  if (pick < 6) return static_cast<i32>(CODES[pick]);
  const u32 r = static_cast<u32>(m.next());
  return static_cast<i32>(r | 0x8000'0000u);
}
// An HRESULT that is 0 (answered) `ok` times in `of`.
i32 answer(Mix& m, u32 ok, u32 of) {
  const u32 pick = m.below(of);
  return pick < ok ? 0 : code(m);
}
u64 big(Mix& m) {
  const u32 shift = m.below(64);
  const u64 v = m.next();
  return v >> shift;
}
// A size about 1 MiB, the notes' floor.
u64 size_of(Mix& m) {
  switch (m.below(6)) {
    case 0: return 0;
    case 1: return (u64{1} << 20) - 1;
    case 2: return u64{1} << 20;
    case 3: return m.below(1u << 20);
    case 4: {
      const u64 more = m.below(1u << 24);
      return (u64{1} << 20) + more;
    }
    default: return big(m);
  }
}
// A heap offset: 0, multiples of 64 KiB, any, near u64::MAX (lead + size saturates).
u64 lead_of(Mix& m) {
  switch (m.below(5)) {
    case 0: return 0;
    case 1: {
      const u64 k = m.below(64);
      return k << 16;
    }
    case 2: return big(m);
    case 3: {
      const u64 k = m.below(1u << 20);
      return std::numeric_limits<u64>::max() - k;
    }
    default: {
      const u64 k = m.below(1u << 16);
      return k << 16;
    }
  }
}
uptr pointer(Mix& m) { return static_cast<uptr>(m.next()) & ~uptr{0xf}; }
// cpu_visible_vidmem's answer about 256 MiB.
std::optional<u64> cvv_total(Mix& m) {
  switch (m.below(5)) {
    case 0: return std::nullopt;
    case 1: return u64{256} << 20;
    case 2: return (u64{256} << 20) + 1;
    case 3: return u64{m.below(1u << 28)};
    default: return big(m);
  }
}

// The case's script.
struct Case {
  std::optional<std::string> notes;
  bool dred = false, name_objects = false;
  // OPTIONS16's HRESULT and GPUUploadHeapSupported; is_discrete_nvidia; cpu_visible_vidmem.
  i32 options_hr = 0, supported = 0;
  bool discrete = false;
  std::optional<u64> cvv;
  // The buffer made: HRESULT, whether it puts one out, address, Map's HRESULT, pointer.
  i32 create_hr = 0;
  bool makes = false;
  u64 create_addr = 0;
  i32 create_map = 0;
  uptr create_data = 0;
  // heaps::buffer: (address, Map's HRESULT, pointer).
  std::optional<std::tuple<u64, i32, uptr>> heaps;
  // CreateHeap: HRESULT, whether it puts one out; NVAPI's heap; SetPrivateDataInterface.
  i32 heap_hr = 0;
  bool heap_makes = false;
  i32 cvv_heap_hr = 0, private_hr = 0;
  // The casts to ID3D12Device10 and to ID3D12Object.
  bool device10 = false, object = false;
};
Case g_case;
u32 g_next = 0;
u32 next_id() { return ++g_next; }

// A stand-in object: 'r' a resource, 'h' a heap, 'd' the device, 'D' its cast to ID3D12Device10, 'o' a resource's
// cast to ID3D12Object.
struct Thing {
  char kind = 'r';
  u32 id = 0;
  u64 addr = 0;
  i32 map_hr = 0;
  uptr data = 0;
  u64 width = 0;
  i32 flags = 0;
  bool object = false;
};
Thing& of(const void* p) { return *static_cast<Thing*>(const_cast<void*>(p)); }

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("dim={} align={} w={} h={} d={} mips={} fmt={} sc={},{} layout={} flags={}",
                     static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
                     static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
                     static_cast<i32>(d.Flags));
}
std::string desc1_text(const D3D12_RESOURCE_DESC1& d) {
  return std::format("dim={} align={} w={} h={} d={} mips={} fmt={} sc={},{} layout={} flags={} sfmr={},{},{}",
                     static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
                     static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
                     static_cast<i32>(d.Flags), d.SamplerFeedbackMipRegion.Width, d.SamplerFeedbackMipRegion.Height,
                     d.SamplerFeedbackMipRegion.Depth);
}
std::string heap_text(const D3D12_HEAP_PROPERTIES& heap) {
  return std::format("heap={} cpu={} pool={} cn={} vn={}", static_cast<i32>(heap.Type),
                     static_cast<i32>(heap.CPUPageProperty), static_cast<i32>(heap.MemoryPoolPreference),
                     heap.CreationNodeMask, heap.VisibleNodeMask);
}

void release_thing(void* object) {
  Thing* t = static_cast<Thing*>(object);
  if (t->kind == 'd') return;
  say(std::format("drop {} {}",
                  t->kind == 'r'   ? "res"
                  : t->kind == 'h' ? "heap"
                  : t->kind == 'o' ? "obj"
                                   : "dev10",
                  t->id));
  delete t;
}

const char* priority_text(gpu::residency::Priority priority) {
  return priority == gpu::residency::Priority::Low        ? "Low"
         : priority == gpu::residency::Priority::Critical ? "Critical"
                                                          : "Elevated";
}

// A buffer from the case's script, its bytes and flags as the Rust stand-in keeps them.
i32 made_buffer(u64 width, i32 flags, ID3D12Resource** out) {
  if (g_case.makes) {
    auto* t = new Thing;
    t->id = next_id();
    t->addr = g_case.create_addr;
    t->map_hr = g_case.create_map;
    t->data = g_case.create_data;
    t->width = width;
    t->flags = flags;
    t->object = g_case.object;
    *out = reinterpret_cast<ID3D12Resource*>(t);
  }
  return g_case.create_hr;
}

Thing* new_heap() {
  auto* t = new Thing;
  t->kind = 'h';
  t->id = next_id();
  return t;
}

void install() {
  ho::DeviceCalls d;
  d.release = release_thing;
  d.log = [](Level level, std::string_view text) {
    const char* name = level == Level::Error  ? "ERROR"
                       : level == Level::Warn ? "WARN"
                       : level == Level::Info ? "INFO"
                       : level == Level::Debug ? "DEBUG"
                                               : "TRACE";
    say(std::format("{} {}", name, text));
  };
  d.device10 = [](ID3D12Device* device, ID3D12Device10** out) -> i32 {
    say(std::format("cast dev {} device10 {}", of(device).id, g_case.device10));
    if (!g_case.device10) return static_cast<i32>(0x8000'4002u);
    auto* t = new Thing;
    t->kind = 'D';
    t->id = of(device).id;
    *out = reinterpret_cast<ID3D12Device10*>(t);
    return 0;
  };
  ho::set_device_calls(d);
  ho::CreateCalls cc;
  cc.dred_on = [] {
    say("DRED_ON");
    return g_case.dred;
  };
  ho::set_create_calls(cc);
  ho::gone_hooks().attach = [](ID3D12Resource* object, const char* what, std::string shape) {
    say(std::format("GONE res {} {} {}", of(object).id, what, shape));
  };
  ho::BufferCalls c;
  c.note_env = []() -> std::optional<std::string> {
    say("ENV LARP_NOTE_BUFFERS");
    return g_case.notes;
  };
  c.name_objects = [] {
    say("SWITCH LARP_NAME_OBJECTS");
    return g_case.name_objects;
  };
  c.gpu_address = [](ID3D12Resource* buffer) -> u64 {
    say(std::format("addr res {}", of(buffer).id));
    return of(buffer).addr;
  };
  c.texture_desc = [](ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) {
    say(std::format("GetDesc res {}", of(texture).id));
    *out = D3D12_RESOURCE_DESC{};
    out->Width = of(texture).width;
    out->Flags = static_cast<D3D12_RESOURCE_FLAGS>(of(texture).flags);
  };
  c.as_object = [](void* object) -> void* {
    const Thing& r = of(object);
    say(std::format("cast res {} object {}", r.id, r.object));
    if (!r.object) return nullptr;
    auto* o = new Thing;
    o->kind = 'o';
    o->id = r.id;
    return o;
  };
  c.set_name = [](void* object, std::u16string_view name) {
    std::string units;
    for (const char16_t u : name) {
      if (!units.empty()) units += ' ';
      units += std::format("{:x}", static_cast<u32>(u));
    }
    say(std::format("SetName obj {} [{}]", of(object).id, units));
  };
  c.heaps_buffer = [](ID3D12Device* device, gpu::heaps::Kind kind, gpu::hostmem::Pool pool, u64 size, u32 state,
                      u32 flags, const std::source_location&) -> ID3D12Resource* {
    say(std::format("heaps::buffer dev {} kind={} pool={} size={} state={:#x} flags={}", of(device).id,
                    static_cast<usize>(kind), static_cast<usize>(pool), size, state, flags));
    if (!g_case.heaps) return nullptr;
    auto* t = new Thing;
    t->id = next_id();
    t->addr = std::get<0>(*g_case.heaps);
    t->map_hr = std::get<1>(*g_case.heaps);
    t->data = std::get<2>(*g_case.heaps);
    t->width = size;
    t->object = g_case.object;
    return reinterpret_cast<ID3D12Resource*>(t);
  };
  c.map = [](ID3D12Resource* resource, void** data) -> i32 {
    const Thing& r = of(resource);
    say(std::format("Map res {} sub=0 range=false", r.id));
    if (r.map_hr >= 0) *data = reinterpret_cast<void*>(r.data);
    return r.map_hr;
  };
  c.create_committed = [](ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                          const D3D12_RESOURCE_DESC& desc, u32 state, ID3D12Resource** out) -> i32 {
    say(std::format("create dev {} {} hflags={} {} state={:#x} clear=false", of(device).id, heap_text(heap),
                    heap_flags, desc_text(desc), state));
    return made_buffer(desc.Width, static_cast<i32>(desc.Flags), out);
  };
  c.committed = [](gpu::hostmem::Pool pool, const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
    say(std::format("hostmem::committed pool={} heap={} res {}", static_cast<usize>(pool),
                    static_cast<i32>(heap.Type), of(resource).id));
  };
  c.set_resource = [](ID3D12Device* device, ID3D12Resource* resource, gpu::residency::Priority priority) {
    say(std::format("residency::set_resource dev {} res {} {}", of(device).id, of(resource).id,
                    priority_text(priority)));
  };
  c.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    say(std::format("made::at {} {}", what, bytes));
  };
  c.check_feature = [](ID3D12Device* device, i32 feature, void* data, u32 size) -> i32 {
    say(std::format("CheckFeatureSupport dev {} feature={} size={}", of(device).id, feature, size));
    // GPUUploadHeapSupported, the second BOOL.
    static_cast<i32*>(data)[1] = g_case.supported;
    return g_case.options_hr;
  };
  c.discrete_nvidia = [](void*) {
    say("is_discrete_nvidia");
    return g_case.discrete;
  };
  c.note_status = [](std::string text) { say(std::format("nvapi::note_status {}", text)); };
  c.cpu_visible_vidmem = [](ID3D12Device* device) -> std::optional<u64> {
    say(std::format("nvapi::cpu_visible_vidmem dev {}", of(device).id));
    return g_case.cvv;
  };
  c.has_expanded_bar = [](u64 total) {
    say(std::format("nvapi::has_expanded_bar {}", total));
    return total > (u64{256} << 20);
  };
  c.create_cpu_visible_heap = [](ID3D12Device* device, u64 size, ID3D12Heap** heap) -> i32 {
    say(std::format("nvapi::create_cpu_visible_heap dev {} size={}", of(device).id, size));
    if (g_case.cvv_heap_hr < 0) return g_case.cvv_heap_hr;
    *heap = reinterpret_cast<ID3D12Heap*>(new_heap());
    return 0;
  };
  c.create_placed = [](ID3D12Device* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC& desc, u32 state,
                       ID3D12Resource** out) -> i32 {
    say(std::format("placed dev {} heap {} offset={} {} state={:#x} clear=false", of(device).id, of(heap).id, offset,
                    desc_text(desc), state));
    return made_buffer(desc.Width, static_cast<i32>(desc.Flags), out);
  };
  c.set_private_interface = [](ID3D12Resource* resource, const GUID& key, ID3D12Heap* heap) -> i32 {
    std::string k = std::format("{:08x}{:04x}{:04x}", key.Data1, key.Data2, key.Data3);
    for (const unsigned char b : key.Data4) k += std::format("{:02x}", b);
    say(std::format("SetPrivateDataInterface res {} key={} heap {}", of(resource).id, k, of(heap).id));
    return g_case.private_hr;
  };
  c.set_heap = [](ID3D12Device* device, ID3D12Heap* heap, gpu::residency::Priority priority) {
    say(std::format("residency::set_heap dev {} heap {} {}", of(device).id, of(heap).id, priority_text(priority)));
  };
  c.create_heap = [](ID3D12Device* device, const D3D12_HEAP_DESC& desc, ID3D12Heap** out) -> i32 {
    say(std::format("CreateHeap dev {} size={} {} align={} hflags={}", of(device).id, desc.SizeInBytes,
                    heap_text(desc.Properties), desc.Alignment, static_cast<i32>(desc.Flags)));
    if (g_case.heap_makes) *out = reinterpret_cast<ID3D12Heap*>(new_heap());
    return g_case.heap_hr;
  };
  c.heap_counted = [](gpu::hostmem::Pool pool, ID3D12Heap* heap) {
    say(std::format("hostmem::heap pool={} heap {}", static_cast<usize>(pool), of(heap).id));
  };
  c.create_placed2 = [](ID3D12Device10* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC1& desc,
                        i32 layout, ID3D12Resource** out) -> i32 {
    say(std::format("placed2 dev10 {} heap {} offset={} {} layout={} clear=false castable=false", of(device).id,
                    of(heap).id, offset, desc1_text(desc), layout));
    return made_buffer(desc.Width, static_cast<i32>(desc.Flags), out);
  };
  c.create_committed3 = [](ID3D12Device10* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                           const D3D12_RESOURCE_DESC1& desc, i32 layout, ID3D12Resource** out) -> i32 {
    say(std::format("create3 dev10 {} {} hflags={} {} layout={} clear=false session=false castable=false",
                    of(device).id, heap_text(heap), heap_flags, desc1_text(desc), layout));
    return made_buffer(desc.Width, static_cast<i32>(desc.Flags), out);
  };
  ho::set_buffer_calls(c);
  ho::fill_buffer_hooks();
}

std::string counters() {
  const ho::ReportCounters& k = ho::report_counters();
  std::string s = "made";
  for (const auto& v : k.made) s += std::format(" {}", v.load());
  return s;
}

// One call's script.
void creating(Mix& m) {
  const u32 pick = m.below(6);
  const i32 bad = code(m);
  const u64 addr = big(m);
  const uptr data = pointer(m);
  g_case.create_hr = pick <= 1 ? bad : 0;
  g_case.makes = pick != 0 && pick != 2;
  g_case.create_addr = addr;
  g_case.create_map = pick == 3 ? static_cast<i32>(CODES[1]) : 0;
  g_case.create_data = data;
  if (m.below(3) != 0) {
    const u64 a = big(m);
    const i32 hr = answer(m, 3, 4);
    const uptr p = pointer(m);
    g_case.heaps = std::tuple<u64, i32, uptr>{a, hr, p};
  } else {
    g_case.heaps = std::nullopt;
  }
  const u32 hpick = m.below(6);
  const i32 hbad = code(m);
  g_case.heap_hr = hpick <= 1 ? hbad : 0;
  g_case.heap_makes = hpick != 0 && hpick != 2;
  g_case.cvv_heap_hr = answer(m, 3, 4);
  g_case.private_hr = answer(m, 4, 5);
  const bool device10 = m.below(4) != 0;
  g_case.device10 = device10;
  const bool object = m.below(3) != 0;
  g_case.object = object;
}

// What the shadow does with a buffer it got: names it, asks its address, and (`shape`) its bytes and flags.
void follow(const sh::HostRef& b, const std::string& text, bool shape) {
  sh::lookup_hooks().name(b, text);
  const u64 gpu = sh::lookup_hooks().gpu_address(b);
  say(std::format("gpu {:#x}", gpu));
  if (shape) {
    const auto [width, flags] = sh::copy_hooks().shape(b);
    say(std::format("shape {} {}", width, flags));
  }
}
void got(sh::HostRef b, const std::string& text, bool shape) {
  if (b) {
    say(std::format("got res {}", of(b.get()).id));
    follow(b, text, shape);
    b.reset();
  } else {
    say("got none");
  }
}
void got_mapped(sh::Made made, const std::string& text, bool shape) {
  if (made.buffer) {
    say(std::format("got res {} data {:#x}", of(made.buffer.get()).id, reinterpret_cast<uptr>(made.data)));
    follow(made.buffer, text, shape);
    made.buffer.reset();
  } else {
    say("got none");
  }
}

void op(Mix& m) {
  const sh::LookupHooks& look = sh::lookup_hooks();
  const u32 which = m.below(7);
  const u64 size = size_of(m);
  creating(m);
  const bool placed = m.below(3) != 0;
  const u64 offset = lead_of(m);
  const u64 element = u64{m.below(5)} * 4;
  const u32 pick = m.below(5);
  const u64 start = big(m);
  const u64 len = big(m);
  const bool shape = m.below(2) == 0;
  std::string text;
  switch (pick) {
    case 0: text = std::format("title buffer {:#x}+{:#x}", start, len); break;
    case 1: text = "zeros for views at a null address"; break;
    case 2: text = std::format("t\xC3\xADtulo {}", start) + " \xE2\x9C\x93 \xF0\x9D\x84\x9E"; break;
    case 3: break;
    default: text = std::format("buffer object {:#x}+{:#x}, uploaded", start, len); break;
  }
  switch (which) {
    case 0:
      say(std::format("shared_buffer size {}", size));
      got_mapped(look.shared_buffer(size), text, shape);
      break;
    case 1:
      say(std::format("uav_buffer size {}", size));
      got(look.uav_buffer(size), text, shape);
      break;
    case 2: {
      say(std::format("uav_buffer_in_heap size {} lead {}", size, offset));
      sh::HostRef heap;
      sh::HostRef b = look.uav_buffer_in_heap(size, offset, &heap);
      if (b) {
        say(std::format("got res {} heap {}", of(b.get()).id, of(heap.get()).id));
        follow(b, text, shape);
        b.reset();
        heap.reset();
      } else {
        say("got none");
      }
      break;
    }
    case 3:
      if (placed) {
        Thing* heap = new_heap();
        say(std::format("owned_title_buffer size {} heap {} offset {}", size, heap->id, offset));
        got(look.owned_title_buffer(size, heap, offset), text, shape);
        release_thing(heap);
      } else {
        say(std::format("owned_title_buffer size {} committed", size));
        got(look.owned_title_buffer(size, nullptr, 0), text, shape);
      }
      break;
    case 4:
      say(std::format("card_mapped_buffer size {}", size));
      got_mapped(look.card_mapped_buffer(size), text, shape);
      break;
    case 5: {
      sh::HostRef heap(new_heap(), release_thing);
      say(std::format("buffer_from heap {} from {} bytes {} element {}", of(heap.get()).id, offset, size, element));
      got(sh::copy_hooks().buffer_from(heap, offset, size, element), text, shape);
      heap.reset();
      break;
    }
    default: {
      auto* t = new Thing;
      t->id = next_id();
      t->addr = start;
      t->width = len;
      t->flags = static_cast<i32>(pick) * 4;
      t->object = g_case.object;
      sh::HostRef b(t, release_thing);
      say(std::format("res {}", t->id));
      follow(b, text, true);
      b.reset();
      break;
    }
  }
  say(counters());
}

std::string debug_env(const std::optional<std::string>& v) {
  return v ? std::format("Some(\"{}\")", *v) : std::string("None");
}

}  // namespace

int gpu_host_hooks_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-hooks") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  for (auto& v : ho::report_counters().made) v.store(0);
  Mix m{0x4057'400c};
  std::string all;
  Thing device;
  device.kind = 'd';
  for (u64 i = 0; i < n; ++i) {
    ho::detail::reset_buffer_switches();
    g_next = 0;
    const bool present = m.below(8) != 0;
    const std::optional<std::string>& notes_env = ENVS[m.below(4)];
    const bool dred = m.below(4) == 0;
    const bool name_objects = m.below(2) == 0;
    const i32 opt_hr = answer(m, 3, 4);
    const i32 supported = static_cast<i32>(m.below(3));
    const bool discrete = m.below(2) == 0;
    const std::optional<u64> cvv = cvv_total(m);
    const u32 dev = m.below(1000);
    g_case = Case{};
    g_case.notes = notes_env;
    g_case.dred = dred;
    g_case.name_objects = name_objects;
    g_case.options_hr = opt_hr;
    g_case.supported = supported;
    g_case.discrete = discrete;
    g_case.cvv = cvv;
    device.id = dev;
    (void)ho::detail::reset_host_cell();
    ho::HostCell& cell = ho::host_cell();
    if (present) {
      auto made = std::make_unique<ho::Host>();
      made->device = reinterpret_cast<ID3D12Device*>(&device);
      cell.host = std::move(made);
    }
    cell.done.store(true, std::memory_order_release);
    const u32 ops = 1 + m.below(4);
    for (u32 k = 0; k < ops; ++k) op(m);
    all += std::format("c{} host {} n{} dred {} names {} dev{}\n", i, present, debug_env(notes_env), dred,
                       name_objects, dev);
    all += g_log;
    g_log.clear();
    (void)ho::detail::reset_host_cell();
    g_log.clear();
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
