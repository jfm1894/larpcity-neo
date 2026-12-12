// `refdiff gpu-host-card <n>` (the Rust side: host.rs's lines verbatim with the same driver on stand-ins): per case
// LARP_NOTE_BUFFERS's answer and the device, then 1-4 calls of Host::uav_buffer, owned_title_buffer (placed in a heap
// or committed), uav_buffer_in_heap and uav_buffer_from, each with its script (the buffer made or not and its
// HRESULT, the heap made or not and its HRESULT, the cast to ID3D12Device10). The stand-ins say each call and each
// release. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

// The case's script.
struct Case {
  std::optional<std::string> notes;
  // The buffer: HRESULT, whether it puts one out, its address.
  i32 create_hr = 0;
  bool makes = false;
  u64 create_addr = 0;
  // CreateHeap: HRESULT, whether it puts one out. The cast to ID3D12Device10.
  i32 heap_hr = 0;
  bool heap_makes = false;
  bool device10 = false;
};
Case g_case;
u32 g_next = 0;
u32 next_id() { return ++g_next; }

// A stand-in object: 'r' a resource, 'h' a heap, 'd' the device, 'D' its cast to ID3D12Device10.
struct Thing {
  char kind = 'r';
  u32 id = 0;
  u64 addr = 0;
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
  say(std::format("drop {} {}", t->kind == 'r' ? "res" : t->kind == 'h' ? "heap" : "dev10", t->id));
  delete t;
}

const char* priority_text(gpu::residency::Priority priority) {
  return priority == gpu::residency::Priority::Low        ? "Low"
         : priority == gpu::residency::Priority::Critical ? "Critical"
                                                          : "Elevated";
}

// A buffer from the case's script.
i32 made_buffer(ID3D12Resource** out) {
  if (g_case.makes) {
    auto* t = new Thing;
    t->id = next_id();
    t->addr = g_case.create_addr;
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
  ho::gone_hooks().attach = [](ID3D12Resource* object, const char* what, std::string shape) {
    say(std::format("GONE res {} {} {}", of(object).id, what, shape));
  };
  ho::BufferCalls c;
  c.note_env = []() -> std::optional<std::string> {
    say("ENV LARP_NOTE_BUFFERS");
    return g_case.notes;
  };
  c.gpu_address = [](ID3D12Resource* buffer) -> u64 {
    say(std::format("addr res {}", of(buffer).id));
    return of(buffer).addr;
  };
  c.create_committed = [](ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                          const D3D12_RESOURCE_DESC& desc, u32 state, ID3D12Resource** out) -> i32 {
    say(std::format("create dev {} {} hflags={} {} state={:#x} clear=false", of(device).id, heap_text(heap),
                    heap_flags, desc_text(desc), state));
    return made_buffer(out);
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
  c.create_placed = [](ID3D12Device* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC& desc, u32 state,
                       ID3D12Resource** out) -> i32 {
    say(std::format("placed dev {} heap {} offset={} {} state={:#x} clear=false", of(device).id, of(heap).id, offset,
                    desc_text(desc), state));
    return made_buffer(out);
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
    return made_buffer(out);
  };
  c.create_committed3 = [](ID3D12Device10* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                           const D3D12_RESOURCE_DESC1& desc, i32 layout, ID3D12Resource** out) -> i32 {
    say(std::format("create3 dev10 {} {} hflags={} {} layout={} clear=false session=false castable=false",
                    of(device).id, heap_text(heap), heap_flags, desc1_text(desc), layout));
    return made_buffer(out);
  };
  ho::set_buffer_calls(c);
}

std::string counters() {
  const ho::ReportCounters& k = ho::report_counters();
  std::string s = "made";
  for (const auto& v : k.made) s += std::format(" {}", v.load());
  return s;
}

// The script of one call.
void creating(Mix& m) {
  const u32 pick = m.below(5);
  const i32 bad = code(m);
  const u64 addr = big(m);
  g_case.create_hr = pick <= 1 ? bad : 0;
  g_case.makes = pick != 0 && pick != 2;
  g_case.create_addr = addr;
  const u32 hpick = m.below(6);
  const i32 hbad = code(m);
  g_case.heap_hr = hpick <= 1 ? hbad : 0;
  g_case.heap_makes = hpick != 0 && hpick != 2;
  const bool device10 = m.below(4) != 0;
  g_case.device10 = device10;
}

void got(ID3D12Resource* buffer) {
  if (buffer != nullptr) {
    say(std::format("got res {}", of(buffer).id));
    release_thing(buffer);
  } else {
    say("got none");
  }
}

void op(Mix& m, ho::Host& host) {
  const u32 which = m.below(4);
  const u32 pool_n = m.below(13);
  const auto pool = static_cast<gpu::hostmem::Pool>(pool_n);
  const u64 size = size_of(m);
  creating(m);
  switch (which) {
    case 0:
      say(std::format("uav_buffer pool {} size {}", pool_n, size));
      got(host.uav_buffer(pool, size));
      break;
    case 1: {
      const bool placed = m.below(2) == 0;
      const u64 offset = lead_of(m);
      if (placed) {
        say(std::format("owned_title_buffer size {} placed offset {}", size, offset));
        Thing* heap = new_heap();
        got(host.owned_title_buffer(size, reinterpret_cast<ID3D12Heap*>(heap), offset));
        release_thing(heap);
      } else {
        say(std::format("owned_title_buffer size {} committed", size));
        got(host.owned_title_buffer(size, nullptr, 0));
      }
      break;
    }
    case 2: {
      const u64 lead = lead_of(m);
      say(std::format("uav_buffer_in_heap pool {} size {} lead {}", pool_n, size, lead));
      if (const std::optional<ho::HeapBuffer> made = host.uav_buffer_in_heap(pool, size, lead)) {
        say(std::format("got res {} heap {}", of(made->buffer).id, of(made->heap).id));
        release_thing(made->buffer);
        release_thing(made->heap);
      } else {
        say("got none");
      }
      break;
    }
    default: {
      const u64 from = lead_of(m);
      say(std::format("uav_buffer_from size {} from {}", size, from));
      Thing* heap = new_heap();
      got(host.uav_buffer_from(reinterpret_cast<ID3D12Heap*>(heap), from, size));
      release_thing(heap);
      break;
    }
  }
  say(counters());
}

std::string debug_env(const std::optional<std::string>& v) {
  return v ? std::format("Some(\"{}\")", *v) : std::string("None");
}

}  // namespace

int gpu_host_card_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-card") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  for (auto& v : ho::report_counters().made) v.store(0);
  Mix m{0x4057'ca7d};
  std::string all;
  Thing device;
  device.kind = 'd';
  for (u64 i = 0; i < n; ++i) {
    ho::detail::reset_buffer_switches();
    g_next = 0;
    const std::optional<std::string>& notes_env = ENVS[m.below(4)];
    const u32 dev = m.below(1000);
    g_case = Case{};
    g_case.notes = notes_env;
    device.id = dev;
    {
      ho::Host made;
      made.device = reinterpret_cast<ID3D12Device*>(&device);
      const u32 ops = 1 + m.below(4);
      for (u32 k = 0; k < ops; ++k) op(m, made);
      all += std::format("c{} n{} dev{}\n", i, debug_env(notes_env), dev);
      all += g_log;
      g_log.clear();
    }
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
