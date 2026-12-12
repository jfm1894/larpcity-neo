// refdiff gpu-draw-rects <n>: draw.rs's State::rectangles (gpu/draw_rects.h,
// gpu-draw-9b) against the Rust's lines (refdiff-rs src/gpu_draw_rects.rs:
// rectangles and rects_scratch_len verbatim, primitive.rs's expand_rects
// with its helpers verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing
// its answer from the case's stream at the ask: pipeline::host_pipeline
// " hp", the once lines " once<…|slot>" (said at every ask on both sides),
// shadow::find " sf", regions::touches_owned " to" and refused " rf",
// HostList::scratch " sc" (real memory of the size asked),
// pieces::readable " pr" (the address, or one in four the same place in the
// piece's system copy), pieces::holds " ph", HostList::defer_host_read " dh"
// (the read run at once, then the hash of the scratch it filled " h…"),
// watch::title_memory_reading " wr" and its guard's end " wd",
// safecopy::copy_known " ck" (one in five fails), pieces::rects_gone " rg",
// IASetVertexBuffers " VB". Addresses in the title's buffer are said as
// "t<offset>", in the copy's as "c<offset>".
// A case: 1-3 pipelines of 0-5 inputs (slots 0-2, 31 and 40 that no slot
// reads; offsets 0-47; the formats expand_rects knows and two it does not; per
// instance one in five), the bound pipeline, vertex views at slots 0, 1, 2
// and 31 (no address one in twelve; strides 0-64, 7, or near 4 GiB one in
// thirty; the buffer's room or a small size), then 1-6 calls of 0, 2, 3 or up
// to 3,000 vertices (or 2-3.75 billion one in 25) from 0 or up to 99, the
// pipeline changed before some. Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/draw_rects.h"

using namespace larp;
namespace dr = larp::gpu::draw;

namespace {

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}
unsigned b(bool v) { return v ? 1u : 0u; }

// The title's memory and a piece's system copy, filled once (bytes below
// 0x7c: no float of them is infinite or NaN).
constexpr usize kLen = usize{1} << 20;
u8* g_title = nullptr;
u8* g_copy = nullptr;
void mem() {
  if (g_title != nullptr) return;
  g_title = new u8[kLen];
  g_copy = new u8[kLen];
  for (usize i = 0; i < kLen; ++i) {
    const u64 k = i;
    g_title[i] = static_cast<u8>(((k * 2'654'435'761ull) >> 7) % 0x7c);
    g_copy[i] = static_cast<u8>(((k * 40'503ull + 17) >> 3) % 0x7c);
  }
}
u64 title() { return reinterpret_cast<u64>(g_title); }
u64 copy() { return reinterpret_cast<u64>(g_copy); }
std::string ad(u64 x) {
  if (x >= title() && x < title() + kLen) return std::format("t{:x}", x - title());
  if (x >= copy() && x < copy() + kLen) return std::format("c{:x}", x - copy());
  return std::format("{:x}", x);
}
u64 fnv(std::span<const u8> bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 x : bytes) {
    h ^= x;
    h *= 0x0100'0000'01b3ull;
  }
  return h;
}

// The scratch the case handed out (freed at its end) and the last one's place.
std::vector<std::vector<u8>> g_scratch;
std::pair<u8*, usize> g_last{nullptr, 0};

struct InputSI {
  u32 slot = 0;
  u32 offset = 0;
  u32 format = 0;
  bool per_instance = false;
};
struct PipeSI {
  std::vector<InputSI> inputs;
};
std::vector<PipeSI> g_pipes;

struct StSI {
  usize pipeline = 0;
  std::array<dr::VertexView, 32> vertex{};
};

struct GuardSI {
  GuardSI() = default;
  GuardSI(const GuardSI&) = delete;
  GuardSI& operator=(const GuardSI&) = delete;
  ~GuardSI() { say(" wd"); }
};

struct AskSI {
  static const PipeSI* host_pipeline(usize p) {
    say(" hp{:x}", p);
    if (r(6) == 0) return nullptr;
    const u32 k = r(static_cast<u32>(g_pipes.size()));
    return &g_pipes[k];
  }
  static void once_rects(dr::RectsOnce k, u32 slot) { say(" once<{}|{}>", dr::rects_once_text(k), slot); }
  static bool shadow_find(u64 at, u64 len) {
    say(" sf{}.{}", ad(at), len);
    return r(7) != 0;
  }
  static bool touches_owned(usize at, usize len) {
    say(" to{}.{}", ad(at), len);
    return r(10) == 0;
  }
  static void refused_rects(usize at, usize len) { say(" rf0.{}.{}", ad(at), len); }
  static std::optional<std::pair<u64, u8*>> scratch(const dr::HostList*, u64 len) {
    say(" sc{}", len);
    if (r(8) == 0) return std::nullopt;
    const u32 g = r(0x1000);
    g_scratch.emplace_back(static_cast<usize>(len), u8{0xcd});
    u8* const p = g_scratch.back().data();
    g_last = {p, static_cast<usize>(len)};
    return std::pair<u64, u8*>{0x8'0000'0000ull + u64{g} * 0x100, p};
  }
  static u64 pieces_readable(u64 at, u64 len) {
    say(" pr{}.{}.2", ad(at), len);
    if (r(4) != 0) return at;
    if (at >= title() && at < title() + kLen) return at - title() + copy();
    return at;
  }
  static bool pieces_holds(u64 at, u64 len) {
    say(" ph{}.{}", ad(at), len);
    return r(8) == 0;
  }
  static void defer_host_read(const dr::HostList*, const u8* src, usize len, std::move_only_function<void()> read) {
    say(" dh{}.{}", ad(reinterpret_cast<u64>(src)), len);
    read();
    say(" h{:016x}", fnv(std::span<const u8>(g_last.first, g_last.second)));
  }
  static void vertex_buffer_at(const dr::HostList*, u32 slot, const dr::VertexView& v) {
    say(" VB{}.{:x}.{}.{}", slot, v.address, v.size, v.stride);
  }
  static GuardSI title_memory_reading(usize at, usize len) {
    say(" wr{}.{}", ad(at), len);
    return GuardSI{};
  }
  static bool copy_known(const u8* src, u8* dst, usize len) {
    say(" ck{}.{}", ad(reinterpret_cast<u64>(src)), len);
    if (r(5) == 0) return false;
    if (len != 0) std::memcpy(dst, src, len);
    return true;
  }
  static void rects_gone() { say(" rg"); }
};

constexpr std::array<u32, 15> kFormats = {2, 6, 16, 41, 10, 34, 54, 11, 35, 28, 29, 87, 91, 0, 99};
constexpr std::array<u32, 12> kStrides = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 64, 7};
constexpr std::array<u32, 4> kSlots = {0, 1, 2, 31};

void one_case() {
  mem();
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const u32 ni = r(6);
    PipeSI p;
    for (u32 k = 0; k < ni; ++k) {
      const u32 sk = r(10);
      const u32 slot = sk <= 5 ? sk % 3 : sk <= 7 ? 0 : sk == 8 ? 31 : 40;
      const u32 offset = r(48);
      const u32 f = r(15);
      const u32 format = kFormats[f];
      const bool per_instance = r(5) == 0;
      text += std::format("{}.{}.{}.{};", slot, offset, format, b(per_instance));
      p.inputs.push_back(InputSI{slot, offset, format, per_instance});
    }
    text += ",";
    g_pipes.push_back(std::move(p));
  }
  const u32 pc = r(16);
  StSI st;
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  say(" P[{}] S{:x}", text, st.pipeline);
  for (const u32 slot : kSlots) {
    const u32 ak = r(12);
    const u32 off = ak == 0 ? 0 : r(4096) * 4;
    const u64 address = ak == 0 ? 0 : title() + off;
    u32 stride = 0;
    if (r(30) == 0) {
      const u32 s = r(0x1000);
      stride = 0xFFFF'F000u + s;
    } else {
      const u32 s = r(12);
      stride = kStrides[s];
    }
    const u32 room = static_cast<u32>(kLen) - off;
    const u32 size = r(5) == 0 ? r(4096) : room;
    st.vertex[slot] = dr::VertexView{address, size, stride};
    say(" V{}:{}.{}.{}", slot, ad(address), size, stride);
  }
  const dr::HostList* const list = nullptr;
  const AskSI a;
  const u32 calls = 1 + r(6);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pc2 = r(16);
      st.pipeline = 0x1000 + usize{pc2} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    u32 count = 0;
    if (r(25) == 0) {
      const u32 cc = r(0x7000'0000);
      count = 0x8000'0000u + cc;
    } else {
      const u32 m = r(8);
      count = m == 0 ? 0 : m == 1 ? 3 : m == 2 ? 2 : r(3000);
    }
    const u32 first = r(4) == 0 ? 0 : r(100);
    say(" |R{}.{}", count, first);
    const bool drawn = dr::rectangles_by(a, st, list, count, first);
    say(" ={}", b(drawn));
  }
  g_scratch.clear();
  g_last = {nullptr, 0};
}

}  // namespace

int gpu_draw_rects_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-rects") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x9b62'd4e8};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
