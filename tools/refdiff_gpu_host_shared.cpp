// `refdiff gpu-host-shared <n>` (the Rust side: host.rs's lines verbatim with the same driver on stand-ins): per case
// the answers of LARP_NOTE_BUFFERS and of card_mapped_buffer_as's one question (OPTIONS16's HRESULT and
// GPUUploadHeapSupported, is_discrete_nvidia, cpu_visible_vidmem about 256 MiB), then 1-4 calls of Host::
// shared_scratch, shared_buffer, card_mapped_buffer, card_mapped_buffer_as, each with its script (heaps' piece and its
// Map; the committed or placed buffer made or not, its Map; the CVV heap; the private data). The stand-ins say each
// call and each release. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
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
  // OPTIONS16's HRESULT and GPUUploadHeapSupported; is_discrete_nvidia; cpu_visible_vidmem.
  i32 options_hr = 0, supported = 0;
  bool discrete = false;
  std::optional<u64> cvv;
  // heaps::buffer: (address, Map's HRESULT, pointer).
  std::optional<std::tuple<u64, i32, uptr>> heaps;
  // The committed or placed buffer: HRESULT, whether it puts a buffer out, address, Map's HRESULT, pointer.
  i32 create_hr = 0;
  bool makes = false;
  u64 create_addr = 0;
  i32 create_map = 0;
  uptr create_data = 0;
  // create_cpu_visible_heap's HRESULT; SetPrivateDataInterface's.
  i32 heap_hr = 0, private_hr = 0;
};
Case g_case;
u32 g_next = 0;
u32 next_id() { return ++g_next; }

// A stand-in object: 'r' a resource, 'h' a heap, 'd' a device.
struct Thing {
  char kind = 'r';
  u32 id = 0;
  u64 addr = 0;
  i32 map_hr = 0;
  uptr data = 0;
};
Thing& of(const void* p) { return *static_cast<Thing*>(const_cast<void*>(p)); }
ID3D12Resource* as_res(Thing* t) { return reinterpret_cast<ID3D12Resource*>(t); }
ID3D12Device* g_device = nullptr;

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("dim={} align={} w={} h={} d={} mips={} fmt={} sc={},{} layout={} flags={}",
                     static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
                     static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
                     static_cast<i32>(d.Flags));
}

void release_thing(void* object) {
  Thing* t = static_cast<Thing*>(object);
  if (t->kind == 'd') return;
  say(std::format("drop {} {}", t->kind == 'r' ? "res" : "heap", t->id));
  delete t;
}

const char* priority_text(gpu::residency::Priority priority) {
  return priority == gpu::residency::Priority::Low        ? "Low"
         : priority == gpu::residency::Priority::Critical ? "Critical"
                                                          : "Elevated";
}

// A buffer from the case's script (the committed or the placed one).
void made_buffer(const D3D12_RESOURCE_DESC&, ID3D12Resource** out) {
  if (!g_case.makes) return;
  auto* t = new Thing;
  t->id = next_id();
  t->addr = g_case.create_addr;
  t->map_hr = g_case.create_map;
  t->data = g_case.create_data;
  *out = as_res(t);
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
    return as_res(t);
  };
  c.map = [](ID3D12Resource* resource, void** data) -> i32 {
    const Thing& r = of(resource);
    say(std::format("Map res {} sub=0 range=false", r.id));
    if (r.map_hr >= 0) *data = reinterpret_cast<void*>(r.data);
    return r.map_hr;
  };
  c.create_committed = [](ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                          const D3D12_RESOURCE_DESC& desc, u32 state, ID3D12Resource** out) -> i32 {
    say(std::format("create dev {} heap={} cpu={} pool={} cn={} vn={} hflags={} {} state={:#x} clear=false",
                    of(device).id, static_cast<i32>(heap.Type), static_cast<i32>(heap.CPUPageProperty),
                    static_cast<i32>(heap.MemoryPoolPreference), heap.CreationNodeMask, heap.VisibleNodeMask,
                    heap_flags, desc_text(desc), state));
    made_buffer(desc, out);
    return g_case.create_hr;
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
    if (g_case.heap_hr < 0) return g_case.heap_hr;
    auto* t = new Thing;
    t->kind = 'h';
    t->id = next_id();
    *heap = reinterpret_cast<ID3D12Heap*>(t);
    return 0;
  };
  c.create_placed = [](ID3D12Device* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC& desc, u32 state,
                       ID3D12Resource** out) -> i32 {
    say(std::format("placed dev {} heap {} offset={} {} state={:#x} clear=false", of(device).id, of(heap).id, offset,
                    desc_text(desc), state));
    made_buffer(desc, out);
    return g_case.create_hr;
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
  ho::set_buffer_calls(c);
}

std::string counters() {
  const ho::ReportCounters& k = ho::report_counters();
  return std::format("made {} {} {} {}", k.made[0].load(), k.made[1].load(), k.made[2].load(), k.made[3].load());
}

// The script of one call.
void creating(Mix& m) {
  const i32 hr = answer(m, 2, 3);
  const u32 pick = m.below(5);
  const u64 addr = big(m);
  const i32 map_hr = pick == 2 ? (hr == 0 ? static_cast<i32>(CODES[1]) : hr) : 0;
  const uptr data = pointer(m);
  g_case.create_hr = pick == 0 ? (hr == 0 ? static_cast<i32>(CODES[0]) : hr) : 0;
  g_case.makes = pick >= 2;
  g_case.create_addr = addr;
  g_case.create_map = map_hr;
  g_case.create_data = data;
  g_case.heaps.reset();
  if (m.below(3) != 0) {
    const u64 a = big(m);
    const i32 h = answer(m, 3, 4);
    const uptr p = pointer(m);
    g_case.heaps = std::tuple<u64, i32, uptr>(a, h, p);
  }
  const i32 heap_hr = answer(m, 3, 4);
  const i32 private_hr = answer(m, 4, 5);
  g_case.heap_hr = heap_hr;
  g_case.private_hr = private_hr;
}

void op(Mix& m, ho::Host& host) {
  const u32 which = m.below(5);
  const u32 pool_n = m.below(13);
  const auto pool = static_cast<gpu::hostmem::Pool>(pool_n);
  const u64 size = size_of(m);
  creating(m);
  std::optional<ho::MappedBuffer> got;
  switch (which) {
    case 0:
      say(std::format("shared_scratch pool {} size {}", pool_n, size));
      got = host.shared_scratch(pool, size);
      break;
    case 1:
      say(std::format("shared_buffer pool {} size {}", pool_n, size));
      got = host.shared_buffer(pool, size);
      break;
    case 2:
      say(std::format("card_mapped_buffer pool {} size {}", pool_n, size));
      got = host.card_mapped_buffer(pool, size);
      break;
    default: {
      const bool uav = m.below(2) == 0;
      say(std::format("card_mapped_buffer_as pool {} size {} uav {}", pool_n, size, uav));
      got = host.card_mapped_buffer_as(pool, size, uav);
      break;
    }
  }
  if (got) {
    say(std::format("got res {} data {:#x}", of(got->buffer).id, reinterpret_cast<uptr>(got->data)));
    release_thing(got->buffer);
  } else {
    say("got none");
  }
  say(counters());
}

std::string debug_env(const std::optional<std::string>& v) {
  return v ? std::format("Some(\"{}\")", *v) : std::string("None");
}
std::string debug_u64(const std::optional<u64>& v) { return v ? std::format("Some({})", *v) : std::string("None"); }

}  // namespace

int gpu_host_shared_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-shared") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'5a4e};
  std::string all;
  Thing device;
  device.kind = 'd';
  for (u64 i = 0; i < n; ++i) {
    ho::detail::reset_buffer_switches();
    g_next = 0;
    const std::optional<std::string>& notes_env = ENVS[m.below(4)];
    const i32 opt_hr = answer(m, 3, 4);
    const i32 supported = static_cast<i32>(m.below(3));
    const bool discrete = m.below(2) == 0;
    const std::optional<u64> cvv = cvv_total(m);
    const u32 dev = m.below(1000);
    g_case = Case{};
    g_case.notes = notes_env;
    g_case.options_hr = opt_hr;
    g_case.supported = supported;
    g_case.discrete = discrete;
    g_case.cvv = cvv;
    device.id = dev;
    g_device = reinterpret_cast<ID3D12Device*>(&device);
    {
      ho::Host made;
      made.device = g_device;
      const u32 ops = 1 + m.below(4);
      for (u32 k = 0; k < ops; ++k) op(m, made);
      all += std::format("c{} n{} o{} s{} d{} v{}\n", i, debug_env(notes_env), opt_hr, supported, discrete,
                         debug_u64(cvv));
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
