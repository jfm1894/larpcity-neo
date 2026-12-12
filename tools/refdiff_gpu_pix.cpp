// refdiff gpu-pix (gpu-mods-b-sw2d): pix/wire.rs and pix/format.rs (pix_module.cpp's decode_marker and
// decode_gpu_marker) and texevents.rs's placed_in (detail::placed_sums) against the Rust (seed 0x4057_017d). Per case
// one payload: random bytes, plain text (ANSI or UTF-16LE, some spoilt, some over-long), or a PIX3 blob with a
// generated format (flags, widths, precisions, lengths, positions) and its arguments, some cut or with a wrong size;
// decoded as a list's marker of one metadata and as one InsertGpuMarker. In one of eight a set of placed textures.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/pix_module.h"
#include "larp/gpu/texevents.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;
namespace px = larp::gpu::pix;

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

using Bytes = std::vector<u8>;

constexpr std::array<std::string_view, 10> kLiterals{
    "Pass ", "\xC3\xA9\xE6\x97\xA5", "\xF0\x9F\x98\x80", "100%%", "%", "%5y", "%\xC3\xA9x", "%-", "/",
    "a long literal of sixty-some characters, as a frame's name may be / "};
constexpr std::array<std::string_view, 16> kLengths{"",    "",    "",  "",  "h", "hh", "l", "ll",
                                                    "I64", "I32", "w", "z", "L", "I",  "q", "ll"};
constexpr std::string_view kConvs = "sSdiuoxXpfFeEgGcCnssdxfg";
constexpr std::array<std::string_view, 8> kTexts{
    "Sky", "", "\xC3\xA9t\xC3\xA9", "\xE6\x97\xA5\xE6\x9C\xAC\xF0\x9F\x98\x80", "abcdefg", "abcdefgh",
    "a longer argument text", "x"};
constexpr f64 kInf = std::numeric_limits<f64>::infinity();
constexpr std::array<f64, 16> kSpecials{0.0,      -0.0,      kInf, -kInf,  0.5,  1.5, 2.5,  0.25,
                                        999999.5, 9.9999995, 1e-5, 5e-324, 1e18, 9.5, 1e15, 0.00012345};
constexpr std::array<f64, 12> kScales{1e-300, 1e-10, 1e-5, 1e-4, 0.1, 1.0, 10.0, 1e5, 1e6, 1e15, 1e17, 1e300};

u64 float_bits(Mix& m) {
  switch (m.below(4)) {
    case 0: return std::bit_cast<u64>(kSpecials[m.below(16)]);
    case 1: return m.next();
    case 2: return 0x7ff8'0000'0000'0000ull | u64{m.below(2)} << 63;
    default: {
      const f64 a = static_cast<f64>(m.below(4000)) - 2000.0;
      const f64 s = kScales[m.below(12)];
      return std::bit_cast<u64>(a / 16.0 * s);
    }
  }
}
u64 int_bits(Mix& m) {
  switch (m.below(4)) {
    case 0: return 0;
    case 1: return m.next();
    case 2: return u64{0} - m.below(300);
    default: return m.below(70000);
  }
}
void put64(Bytes& out, u64 v) {
  for (int k = 0; k < 8; ++k) out.push_back(static_cast<u8>(v >> (8 * k)));
}
// `s` (valid UTF-8) and a NUL, as UTF-8 or UTF-16LE.
Bytes text_bytes(std::string_view s, bool ansi) {
  Bytes out;
  if (ansi) {
    out.assign(s.begin(), s.end());
    out.push_back(0);
    return out;
  }
  const auto unit = [&](u32 u) {
    out.push_back(static_cast<u8>(u));
    out.push_back(static_cast<u8>(u >> 8));
  };
  for (usize i = 0; i < s.size();) {
    const auto b = static_cast<u8>(s[i]);
    const usize n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    u32 c = n == 1 ? b : b & (0xFFu >> (n + 1));
    for (usize k = 1; k < n; ++k) c = c << 6 | (static_cast<u8>(s[i + k]) & 0x3F);
    i += n;
    if (c >= 0x10000) {
      unit(0xD800 + ((c - 0x10000) >> 10));
      unit(0xDC00 + ((c - 0x10000) & 0x3FF));
    } else {
      unit(c);
    }
  }
  unit(0);
  return out;
}
void pad(Bytes& b, usize to, u8 with) {
  while (b.size() % to != 0) b.push_back(with);
}
void append(Bytes& out, const Bytes& more) { out.insert(out.end(), more.begin(), more.end()); }

void string_arg(Mix& m, Bytes& out) {
  if (m.below(12) == 0) {
    put64(out, int_bits(m));
    return;
  }
  constexpr std::array<u64, 6> kChunks{8, 8, 8, 16, 0, 3};
  const u64 chunk = kChunks[m.below(6)];
  const u64 align = m.below(4) == 0 ? m.below(16) : 0;
  const bool ansi = m.below(2) == 0;
  const bool shortcut = m.below(12) == 0;
  u64 info = align << 60 | chunk << 55;
  if (ansi) info |= u64{1} << 54;
  if (shortcut) info |= u64{1} << 53;
  const std::string_view t = kTexts[m.below(8)];
  put64(out, info);
  Bytes b(static_cast<usize>(align), u8{0xEE});
  append(b, text_bytes(t, ansi));
  pad(b, std::max<usize>(static_cast<usize>(chunk), 8), 0xEE);
  pad(b, 8, 0xEE);
  append(out, b);
}
void spec(Mix& m, bool positional, std::string& fmt, Bytes& args) {
  fmt += '%';
  if (positional && m.below(3) > 0) {
    const u32 n = m.below(12) == 0 ? m.below(80) : 1 + m.below(6);
    fmt += std::format("{}$", n);
  }
  const u32 flags = m.below(3);
  for (u32 k = 0; k < flags; ++k) fmt += "-+ #0"[m.below(5)];
  for (int part = 0; part < 2; ++part) {
    const u32 how = m.below(6);
    if (how < 3 && part == 1) fmt += '.';
    if (how == 0) {
      fmt += '*';
      if (positional && m.below(2) == 0) fmt += std::format("{}$", m.below(7));
      const u64 v = m.below(4) == 0 ? u64{0} - m.below(20) : u64{m.below(30)};
      put64(args, v);
    } else if (how == 1) {
      const u32 n = m.below(20) == 0 ? 100 + m.below(400) : m.below(24);
      fmt += std::format("{}", n);
    }
  }
  fmt += kLengths[m.below(16)];
  const char conv = kConvs[m.below(24)];
  fmt += conv;
  if (conv == 'n') {
    if (m.below(2) == 0) put64(args, int_bits(m));
  } else if (conv == 's' || conv == 'S') {
    string_arg(m, args);
  } else if (std::string_view("fFeEgG").find(conv) != std::string_view::npos) {
    put64(args, float_bits(m));
  } else {
    put64(args, int_bits(m));
  }
}
Bytes blob(Mix& m) {
  const bool ansi = m.below(2) == 0;
  u64 meta = 0;
  switch (m.below(3)) {
    case 0: meta = 0xF0; break;
    case 1: meta = u64{m.below(8)} << 4; break;
    default: break;
  }
  if (ansi) meta |= 2;
  meta |= m.below(2);
  if (m.below(20) == 0) meta ^= m.below(256);
  const u64 ts = m.below(2) == 0 ? 0 : m.next() & 0xFFF'FFFF'FFFFull;
  const u64 kind = m.below(8) == 0 ? u64{m.below(4)} : 1 + u64{m.below(2)};
  const bool positional = m.below(4) == 0;
  std::string fmt;
  Bytes args;
  const u32 n = m.below(40) == 0 ? 60 + m.below(20) : 1 + m.below(6);
  for (u32 k = 0; k < n; ++k) {
    if (n < 60 && m.below(3) == 0) {
      fmt += kLiterals[m.below(10)];
    } else {
      spec(m, positional, fmt, args);
    }
  }
  Bytes body;
  if ((meta & 0xF0) == 0xF0) put64(body, m.next());
  append(body, text_bytes(fmt, ansi));
  pad(body, 8, 0xEE);
  append(body, args);
  switch (m.below(10)) {
    case 0: body.resize(m.below(static_cast<u32>(body.size()) + 1)); break;
    case 1: {
      const u32 more = m.below(20);
      for (u32 k = 0; k < more; ++k) body.push_back(static_cast<u8>(m.below(256)));
      break;
    }
    default: break;
  }
  u64 size = body.size() / 8 + 1;
  if (m.below(12) == 0) size = m.below(128);
  Bytes out;
  put64(out, ts << 20 | (meta & 0xFF) << 12 | kind << 7 | (size & 0x7F));
  append(out, body);
  return out;
}
Bytes payload(Mix& m) {
  Bytes out;
  switch (m.below(10)) {
    case 0: {
      const u32 n = m.below(80);
      for (u32 k = 0; k < n; ++k) out.push_back(static_cast<u8>(m.below(256)));
      break;
    }
    case 1: {
      const bool ansi = m.below(2) == 0;
      const u32 n = m.below(10) == 0 ? 1000 + m.below(600) : m.below(12);
      std::string s;
      for (u32 k = 0; k < n; ++k) s += m.below(4) == 0 ? kTexts[m.below(8)] : std::string_view("ab");
      out = text_bytes(s, ansi);
      switch (m.below(4)) {
        case 0: out.pop_back(); break;
        case 1: {
          if (out.empty()) break;
          // A byte spoilt: UTF-8 that is none, a lone surrogate, a NUL.
          const usize at = m.below(static_cast<u32>(out.size()));
          out[at] = static_cast<u8>(m.below(256));
          break;
        }
        default: break;
      }
      break;
    }
    default: out = blob(m); break;
  }
  return out;
}
std::string show(const std::optional<px::DecodedMarker>& d) {
  if (!d) return "-";
  const int kind = d->kind == px::EventKind::EndEvent ? 0 : d->kind == px::EventKind::BeginEvent ? 1 : 2;
  std::string color = "n";
  if (d->color.kind == px::MarkerColor::Kind::Indexed) color = std::format("i{}", d->color.value);
  if (d->color.kind == px::MarkerColor::Kind::Argb) color = std::format("a{:x}", d->color.value);
  u32 h = 0x811c'9dc5;
  std::string text;
  for (usize i = 0; i < d->name.size(); ++i) {
    const auto b = static_cast<u8>(d->name[i]);
    h ^= b;
    h *= 0x0100'0193;
    if (i >= 120) continue;
    if (b >= 0x20 && b < 0x7f && b != '\\') {
      text += static_cast<char>(b);
    } else {
      text += std::format("\\x{:02x}", b);
    }
  }
  return std::format("k{} {} t{:x} {} {:08x} [{}]", kind, color, d->timestamp, d->name.size(), h, text);
}
std::string run_case(Mix& m, u64 c) {
  const Bytes data = payload(m);
  std::string out = std::format("c{}: {}\n", c, data.size());
  constexpr std::array<u32, 5> kMetas{0, 1, 2, 6'345'127, 7};
  const u32 meta = kMetas[m.below(5)];
  const std::array<px::EventKind, 3> kinds{px::EventKind::EndEvent, px::EventKind::BeginEvent, px::EventKind::SetMarker};
  const px::EventKind kind = kinds[m.below(3)];
  out += std::format("m{} {}\n", meta, show(px::own::decode_marker(kind, meta, data)));
  const auto op = static_cast<u8>(m.below(4));
  out += std::format("g{} {}\n", op, show(px::own::decode_gpu_marker(op, data)));
  if (m.below(8) == 0) {
    const u64 base = 0x1000'0000ull + u64{m.below(4)} * 0x100;
    constexpr std::array<u64, 5> kLens{0, 0x10000, ~u64{0}, 0x8000, 0x10000};
    const u64 len = kLens[m.below(5)];
    const u32 n = m.below(12);
    std::map<u64, u64> entries;
    for (u32 k = 0; k < n; ++k) {
      u64 at = base - 0x2000 + m.below(0x14000);
      if (m.below(2) == 0) at &= ~u64{0xFFF};
      u64 size = m.below(0x6000);
      if (m.below(2) == 0) size &= ~u64{0xFFF};
      entries.insert_or_assign(at, size);
    }
    const u64 end = base + len < base ? ~u64{0} : base + len;
    std::vector<std::pair<u64, u64>> placed;
    for (const auto& [at, size] : entries)
      if (at >= base && at < end) placed.emplace_back(at, size);
    const auto sums = gpu::texevents::detail::placed_sums(placed);
    out += std::format("placed {} {} {}\n", sums.textures, sums.bytes, sums.pages);
  }
  return out;
}

}  // namespace

int gpu_pix_run(int argc, char** argv);
int gpu_pix_run(int argc, char** argv) {
  if (argc < 2 || std::strcmp(argv[1], "gpu-pix") != 0) return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x4057'017d};
  for (u64 c = 0; c < n; ++c) {
    const std::string text = run_case(m, c);
    std::fwrite(text.data(), 1, text.size(), stdout);
  }
  return 0;
}
