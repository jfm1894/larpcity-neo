// refdiff gpu-capture <n>: capture.rs (gpu/capture.h, gpu-mods-d-5) against the Rust's lines (gpu-mods-d's harness,
// src/gpu_capture.rs: capture.rs 1-440 verbatim over stand-ins). The stand-ins are the same on both sides and say
// every call with its arguments and answer: the case's environment (LARP_CAPTURE, LARP_CAPTURE_FRAMES,
// LARP_CAPTURE_WORLD_EVERY: text, or text and a lone surrogate), the switch, a presented count, remove_file and
// write answering from the case's stream, the picture's thread run in place (or refused), hostmem's count and the
// D3D12 calls of read_back_of/save_read_back (a texture's desc, footprints made up from it, a buffer made or
// refused, Map refused or the case's bytes). A PNG written is said chunk by chunk: IHDR and IEND whole with their
// CRC, IDAT inflated (formats/deflate.h; its length and the CRC of its bytes) and whether its CRC holds: the
// Rust compresses with zlib-rs at level 3, the C++ with its real compressor (stored blocks), so IDAT's own bytes
// are not compared. A case starts afresh and runs 1 to 16 of: key, listed, wanted, on_demand, world_on,
// frame_drew, save, a read back and its save, crc32, chunk, presents, folder, listed of the last frame again.
// Never two draws in one expression.
// shader_replace.h first: its `interface` names are a macro once windows.h is in (capture.h).
#include "larp/gpu/shader_replace.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/formats/deflate.h"
#include "larp/gpu/capture.h"

using namespace larp;
namespace cp = larp::gpu::capture;
namespace wpath = larp::gpu::shader_replace::wpath;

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
u8 b(bool v) { return v ? 1 : 0; }

std::array<u64, 16> g_count{};
void count(usize i) { ++g_count[i]; }

constexpr u64 kMax = ~u64{0};

// ---- The stand-ins (head.rs's sb).

struct Var {
  const char* text = nullptr;
  bool bad = false;
};
std::array<Var, 3> g_env;
bool g_switch = false;
u64 g_presented = 0;
D3D12_RESOURCE_DESC g_tex{};
u64 g_next = 100;
std::vector<u8> g_mapped;

std::optional<std::string> env(std::string_view name) {
  usize i = 0;
  char c = 'C';
  if (name == "LARP_CAPTURE_FRAMES") {
    i = 1;
    c = 'F';
  } else if (name == "LARP_CAPTURE_WORLD_EVERY") {
    i = 2;
    c = 'E';
  } else if (name != "LARP_CAPTURE") {
    std::abort();
  }
  say(" e{}", c);
  if (g_env[i].text == nullptr) return std::nullopt;
  std::string v = g_env[i].text;
  if (g_env[i].bad) v += "\xED\xA0\x80";  // U+D800 alone, as WTF-8
  return v;
}

bool switch_on(std::string_view name) {
  if (name != "LARP_CAPTURE_WORLD") std::abort();
  say(" sw{}", b(g_switch));
  return g_switch;
}

u64 presented() {
  say(" p{}", g_presented);
  return g_presented;
}

bool remove_file(std::string_view path) {
  const bool ok = r(3) == 0;
  say(" rm{}={}", wpath::display(path), b(ok));
  return ok;
}

u32 be32(const u8* p) {
  return (static_cast<u32>(p[0]) << 24) | (static_cast<u32>(p[1]) << 16) | (static_cast<u32>(p[2]) << 8) | p[3];
}

std::optional<std::string> write_file(std::string_view path, std::span<const u8> png) {
  say(" w{}:", wpath::display(path));
  static constexpr u8 kSig[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  const bool sig = png.size() >= 8 && std::equal(kSig, kSig + 8, png.begin());
  say("{}", sig ? "sig" : "SIG?");
  usize at = 8;
  usize expect = 0;
  while (at + 8 <= png.size()) {
    const usize len = be32(&png[at]);
    const std::string kind(reinterpret_cast<const char*>(&png[at + 4]), 4);
    if (at + 12 + len > png.size()) {
      say(" {}cut", kind);
      break;
    }
    const std::span<const u8> data = png.subspan(at + 8, len);
    const u32 crc = be32(&png[at + 8 + len]);
    const bool holds = cp::detail::crc32(png.subspan(at + 4, 4 + len)) == crc;
    if (kind == "IDAT") {
      std::vector<u8> out(expect + 1);
      if (const std::optional<usize> got = deflate::zlib_inflate(data, out)) {
        say(" IDAT:{}/{:08x}/{}", *got, cp::detail::crc32(std::span<const u8>(out.data(), *got)), b(holds));
      } else {
        say(" IDAT:bad/{}", b(holds));
      }
    } else {
      say(" {}{}:", kind, len);
      for (const u8 x : data) say("{:02x}", x);
      say("/{:08x}/{}", crc, b(holds));
      if (kind == "IHDR" && len == 13) {
        const usize w = be32(&data[0]);
        const usize h = be32(&data[4]);
        expect = (w * 3 + 1) * h;
      }
    }
    at += 12 + len;
  }
  if (at != png.size()) say(" +{}", png.size() - at);
  const bool ok = r(5) != 0;
  say("={}", b(ok));
  if (ok) return std::nullopt;
  return std::string("disk full (stand-in)");
}

std::optional<std::string> spawn(std::string_view name, std::function<void()> work) {
  const bool ok = r(6) != 0;
  say(" th{}={}", name, b(ok));
  if (!ok) return std::string("no thread (stand-in)");
  work();
  return std::nullopt;
}

void log_line(Level level, std::string_view text) {
  const char c = level == Level::Warn ? 'W' : level == Level::Debug ? 'D' : level == Level::Trace ? 'T' : '?';
  say(" [{}:{}]", c, text);
}

u64 id_of(const void* p) { return reinterpret_cast<u64>(p); }
template <class T>
T* fake(u64 id) {
  return reinterpret_cast<T*>(static_cast<uptr>(id));
}

void say_fp(const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f) {
  const D3D12_SUBRESOURCE_FOOTPRINT& p = f.Footprint;
  say("{}:{}/{}x{}x{}/{}", f.Offset, static_cast<i32>(p.Format), p.Width, p.Height, p.Depth, p.RowPitch);
}

D3D12_RESOURCE_DESC get_desc(ID3D12Resource* resource) {
  say(" gd{}", id_of(resource));
  return g_tex;
}

void copyable_footprints(ID3D12Device* device, const D3D12_RESOURCE_DESC& d, u32 sub,
                         D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, u64& total) {
  say(" gf{}/{}/{}/{}/{}{}{}{}", id_of(device), sub, 1, 0, 1, 0, 0, 1);
  const u32 width = static_cast<u32>(d.Width);
  const u32 pitch = (width * 4 + 255) & ~u32{255};
  footprint.Offset = u64{sub} * 0x200;
  footprint.Footprint.Format = d.Format;
  footprint.Footprint.Width = width;
  footprint.Footprint.Height = d.Height;
  footprint.Footprint.Depth = 1;
  footprint.Footprint.RowPitch = pitch;
  total = u64{pitch} * u64{d.Height > 0 ? d.Height - 1 : 0} + u64{width} * 4;
}

HRESULT create_committed(ID3D12Device* device, const D3D12_HEAP_PROPERTIES& h, D3D12_HEAP_FLAGS flags,
                         const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state, ID3D12Resource** out) {
  say(" cc{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}/{}=", id_of(device), static_cast<i32>(h.Type),
      static_cast<i32>(h.CPUPageProperty), static_cast<i32>(h.MemoryPoolPreference), h.CreationNodeMask,
      h.VisibleNodeMask, static_cast<i32>(flags), static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height,
      d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality,
      static_cast<i32>(d.Layout), static_cast<i32>(d.Flags));
  say("{}/{}", static_cast<i32>(state), 0);
  *out = nullptr;
  switch (r(8)) {
    case 0:
      say("=E");
      return static_cast<HRESULT>(-2147024882);
    case 1:
      say("=N");
      return S_OK;
    default: {
      const u64 id = g_next++;
      say("={}", id);
      *out = fake<ID3D12Resource>(id);
      return S_OK;
    }
  }
}

void committed(const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
  say(" hm{}/{}", static_cast<i32>(heap.Type), id_of(resource));
}

void copy_texture_region(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                         const D3D12_TEXTURE_COPY_LOCATION& from) {
  say(" ct{}/{}/{}/{}/{}/{}:", id_of(list), id_of(to.pResource), static_cast<i32>(to.Type), 0, 0, 0);
  if (to.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) say_fp(to.PlacedFootprint);
  say("<{}/{}:", id_of(from.pResource), static_cast<i32>(from.Type));
  if (from.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) say("{}", from.SubresourceIndex);
  say("/{}", 0);
}

HRESULT map(ID3D12Resource* resource, void** data) {
  const bool ok = r(6) != 0;
  say(" mp{}/{}/{}/{}", id_of(resource), 0, 0, b(ok));
  if (!ok) return static_cast<HRESULT>(-2147024882);
  *data = g_mapped.data();
  return S_OK;
}

void unmap(ID3D12Resource* resource) { say(" um{}/{}/{}", id_of(resource), 0, 0); }

cp::CaptureCalls stand_ins() {
  cp::CaptureCalls c;
  c.env = &env;
  c.switch_on = &switch_on;
  c.presented = &presented;
  c.remove_file = &remove_file;
  c.write_file = &write_file;
  c.compress = &cp::zlib_stored;
  c.spawn = &spawn;
  c.log = &log_line;
  c.get_desc = &get_desc;
  c.copyable_footprints = &copyable_footprints;
  c.create_committed = &create_committed;
  c.committed = &committed;
  c.copy_texture_region = &copy_texture_region;
  c.map = &map;
  c.unmap = &unmap;
  return c;
}

// ---- The driver (driver.rs's).

constexpr std::array<const char*, 9> kFolders{"C:\\cap", "cap", "", "C:", "C:\\", "\\\\?\\C:\\cap\\", "a/b/",
                                              "\\\\server\\share", "D:\\x y\\z"};
constexpr std::array<const char*, 16> kFrames{"",
                                              "1",
                                              "3",
                                              "0",
                                              " 2",
                                              "2,5, 9",
                                              "+4",
                                              "-1",
                                              "x",
                                              "18446744073709551615",
                                              "18446744073709551616",
                                              "4,,8",
                                              "1,2,3,4,5,6,7,8",
                                              "\xE3\x80\x80"
                                              "7",
                                              "16 , 32",
                                              "+"};
constexpr std::array<const char*, 11> kEvery{"", "0", "1", "3", " 5 ", "+2", "x", "\t4\n", "99999999999999999999",
                                             "16", "2"};
constexpr std::array<u64, 6> kPresent{0, 1, 5, 100, kMax - 2, kMax};
constexpr std::array<u64, 12> kAfter{0, 1, 2, 3, 6, 8, 16, 24, 30, 80, 81, 7};
constexpr std::array<u64, 6> kDrawn{0, 1, 499, 500, 501, 5000};
constexpr std::array<i32, 8> kFmts{28, 29, 87, 91, 10, 2, 24, 0};
constexpr std::array<u64, 4> kSteps{1, 2, 3, 16};

std::vector<u8> fill(usize len, u32 seed) {
  std::vector<u8> out(len);
  for (usize i = 0; i < len; ++i) {
    const u32 x = seed + static_cast<u32>(i) * 2'654'435'761u;
    out[i] = static_cast<u8>(static_cast<u8>(x >> 13) ^ static_cast<u8>(i));
  }
  return out;
}

u64 frame() {
  switch (r(7)) {
    case 0:
      return r(20);
    case 1:
      return u64{1} << r(64);
    case 2: {
      const u64 a = kAfter[r(12)];
      return cp::detail::world() + a;
    }
    case 3: {
      const u64 a = r(4);
      return cp::detail::now() + a;
    }
    case 4:
      return kMax - r(3);
    case 5: {
      const u64 a = r(8);
      return g_presented + a;
    }
    default: {
      const u64 k = r(64);
      const u64 o = r(2);
      return k * 16 + o;
    }
  }
}

void setup() {
  cp::detail::forget_for_tests();
  g_next = 100;
  g_env = {};
  if (r(5) != 0) {
    const u32 i = r(9);
    const bool bad = r(8) == 0;
    g_env[0] = Var{kFolders[i], bad};
    say("C{}/{}", i, b(bad));
  } else {
    say("C-");
  }
  if (r(3) != 0) {
    const u32 i = r(16);
    const bool bad = r(10) == 0;
    g_env[1] = Var{kFrames[i], bad};
    say(" F{}/{}", i, b(bad));
  } else {
    say(" F-");
  }
  if (r(3) != 0) {
    const u32 i = r(11);
    const bool bad = r(10) == 0;
    g_env[2] = Var{kEvery[i], bad};
    say(" E{}/{}", i, b(bad));
  } else {
    say(" E-");
  }
  g_switch = r(2) == 1;
  g_presented = kPresent[r(6)];
  say(" s{} p{} |", b(g_switch), g_presented);
}

void one_case() {
  setup();
  u64 drawn = 0;
  u64 last_n = 0;
  const u32 ops = 1 + r(16);
  for (u32 op = 0; op < ops; ++op) {
    switch (r(13)) {
      case 0:
        say(" K");
        cp::key();
        break;
      case 1: {
        const u64 n = frame();
        last_n = n;
        say(" L{}", n);
        const bool v = cp::listed(n);
        say("={}", b(v));
        break;
      }
      case 2: {
        const u64 n = frame();
        last_n = n;
        say(" W{}", n);
        const bool v = cp::wanted(n);
        say("={}", b(v));
        break;
      }
      case 3: {
        const u64 n = frame();
        say(" O{}", n);
        const bool v = cp::detail::on_demand(n);
        say("={}", b(v));
        break;
      }
      case 4: {
        say(" Wo");
        const bool v = cp::detail::world_on();
        say("={}", b(v));
        break;
      }
      case 5: {
        const u64 f = frame();
        const u64 d = kDrawn[r(6)];
        if (r(4) == 0) {
          drawn = d;
        } else {
          drawn += d;
        }
        say(" D{}/{}", f, drawn);
        cp::frame_drew(f, drawn);
        break;
      }
      case 6: {
        const u64 n = frame();
        const bool big = r(5) == 0;
        const u32 w = big ? 1 + r(70) : 1 + r(12);
        const u32 h = big ? 1 + r(70) : 1 + r(12);
        const u32 pad = r(3);
        const usize pitch = usize{w} * 4 + usize{pad} * 4;
        const bool full = r(2) == 0;
        const bool bgra = r(2) == 1;
        const usize len = full ? pitch * h : pitch * (usize{h} - 1) + usize{w} * 4;
        const u32 seed = r(1u << 30);
        const std::vector<u8> rows = fill(len, seed);
        say(" S{}/{}x{}/{}/{}/{}", n, w, h, pitch, b(bgra), len);
        cp::save(n, w, h, pitch, bgra, rows);
        break;
      }
      case 7: {
        const u32 tex = 1 + r(9);
        const bool big = r(4) == 0;
        const u32 width = big ? 1 + r(300) : 1 + r(40);
        const u32 height = 1 + r(40);
        const i32 fmt = kFmts[r(8)];
        g_tex = D3D12_RESOURCE_DESC{};
        g_tex.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(3);
        g_tex.Width = width;
        g_tex.Height = height;
        g_tex.DepthOrArraySize = 1;
        g_tex.MipLevels = 1;
        g_tex.Format = static_cast<DXGI_FORMAT>(fmt);
        g_tex.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
        g_tex.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(0);
        g_tex.Flags = static_cast<D3D12_RESOURCE_FLAGS>(1);
        const u32 sub = r(4) == 0 ? 1 : 0;
        say(" R{}/{}x{}/{}/{}", tex, width, height, fmt, sub);
        ID3D12Device* device = fake<ID3D12Device>(7);
        ID3D12GraphicsCommandList* list = fake<ID3D12GraphicsCommandList>(9);
        ID3D12Resource* texture = fake<ID3D12Resource>(tex);
        const std::optional<cp::ReadBack> got = sub == 0 ? cp::read_back(device, list, texture)
                                                         : cp::detail::read_back_of(device, list, texture, sub);
        if (!got) {
          say(" =-");
          break;
        }
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = got->footprint;
        say(" ={}:", id_of(got->buffer));
        say_fp(fp);
        if (r(5) != 0) {
          const u64 f = frame();
          if (r(6) == 0) {
            const i32 k = kFmts[r(8)];
            fp.Footprint.Format = static_cast<DXGI_FORMAT>(k);
          }
          const usize len = usize{fp.Footprint.RowPitch} * usize{fp.Footprint.Height};
          const u32 seed = r(1u << 30);
          g_mapped = fill(len, seed);
          say(" SR{}/{}", f, static_cast<i32>(fp.Footprint.Format));
          cp::save_read_back(f, got->buffer, fp);
        }
        break;
      }
      case 8: {
        const usize len = r(40);
        const u32 seed = r(1u << 30);
        const std::vector<u8> bytes = fill(len, seed);
        say(" X{}={:08x}", len, cp::detail::crc32(bytes));
        break;
      }
      case 9: {
        const u32 k = r(4);
        const usize len = r(20);
        const u32 seed = r(1u << 30);
        const std::vector<u8> data = fill(len, seed);
        const usize pre = r(3);
        std::vector<u8> png(pre, 0xAB);
        switch (k) {
          case 0: cp::detail::chunk(png, "IHDR", data); break;
          case 1: cp::detail::chunk(png, "IDAT", data); break;
          case 2: cp::detail::chunk(png, "tEXt", data); break;
          default: cp::detail::chunk(png, "IEND", data); break;
        }
        say(" H");
        for (const u8 x : png) say("{:02x}", x);
        break;
      }
      case 10: {
        const u64 k = kSteps[r(4)];
        g_presented += k;
        say(" P{}", g_presented);
        break;
      }
      case 11: {
        say(" F");
        if (const std::optional<std::string>& f = cp::folder()) {
          say("={}", wpath::display(*f));
        } else {
          say("=-");
        }
        break;
      }
      default: {
        const u64 n = last_n;
        say(" L'{}", n);
        const bool v = cp::listed(n);
        say("={}", b(v));
        break;
      }
    }
  }
  say(" |now{}/world{}", cp::detail::now(), cp::detail::world());
}

}  // namespace

int gpu_capture_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-capture") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const cp::CaptureCalls saved = cp::capture_calls();
  cp::set_capture_calls(stand_ins());
  g_mix = Mix{20261210};
  constexpr std::array<std::string_view, 16> kWords{" [W:", " [D:", " [T:", " IDAT:", "IDAT:bad", " rm", "=1 ", " th",
                                                    "=0",   " mp",  " cc",  "=E",     " SR",      " w",  "sig", " gf"};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    for (usize k = 0; k < kWords.size(); ++k)
      if (g_said.find(kWords[k]) != std::string::npos) count(k);
    std::printf("c%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  cp::detail::forget_for_tests();
  cp::set_capture_calls(saved);
  std::fprintf(stderr,
               "case mix (cases with: W, D, T lines, IDAT, IDAT bad, rm, '=1 ', th, '=0', mp, cc, =E, SR, w, sig, "
               "gf):");
  for (usize i = 0; i < 16; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(g_count[i]));
  std::fprintf(stderr, "\n");
  return 0;
}
