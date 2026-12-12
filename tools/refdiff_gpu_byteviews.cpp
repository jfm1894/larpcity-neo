// refdiff gpu-byteviews: the C++ byteviews (gpu-host-g7) against byteviews.rs's view by bytes (42-53, 132-142) and
// its switch (73's condition), the same driver as the Rust's (seed 0x4057_0609): buffer views of every size and
// element, offsets and sizes that wrap, and LARP_BYTE_VIEWS values with white space Rust's trim takes off and some
// it does not.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "larp/gpu/byteviews.h"

using namespace larp;
namespace bv = larp::gpu::byteviews;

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

std::string g_out;
void say(const std::string& s) {
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

constexpr std::string_view kPieces[12] = {" ",          "\t",           "\n",           "\xc2\xa0",
                                          "\xe3\x80\x80", "\xe2\x80\x89", "\xc2\x85",     "\xe2\x80\x8b",
                                          "x",          "\xef\xbb\xbf", "\r\n",         "\xe2\x80\xa9"};
constexpr std::string_view kCores[10] = {"0", "off", "OFF", "1", "0 0", "", "of f", std::string_view("0\0", 2), "on",
                                         "Off"};

void one_case(Mix& m, u64 c) {
  say(std::format("{}:", c));
  const u32 views = 1 + m.below(4);
  for (u32 i = 0; i < views; ++i) {
    bv::BufferView v;
    v.format = m.below(200);
    v.mapping = m.below(3) == 0 ? static_cast<u32>(m.next()) : 0x1688;
    switch (m.below(4)) {
      case 0: v.first_element = 0; break;
      case 1: v.first_element = m.below(1000); break;
      case 2: v.first_element = m.next(); break;
      default: v.first_element = m.next() >> 20; break;
    }
    v.num_elements = m.below(2) == 0 ? static_cast<u32>(m.next()) : m.below(5000);
    v.stride = m.below(64);
    v.flags = m.below(2);
    u64 element = 0;
    switch (m.below(7)) {
      case 0: element = 0; break;
      case 1: element = 4; break;
      case 2: element = 8; break;
      case 3: element = 12; break;
      case 4: element = 16; break;
      case 5: element = m.below(256); break;
      default: element = m.next() >> 40; break;
    }
    const bv::ByteDesc d = bv::by_bytes(v, element);
    say(std::format("b {} {:x} {:x} {} {} {} {} -> {} {} {:x} {:x} {:x} {} {}", v.format, v.mapping, v.first_element,
                    v.num_elements, v.stride, v.flags, element, d.format, d.dimension, d.mapping, d.offset, d.size,
                    d.stride, d.flags));
  }
  const u32 values = 1 + m.below(3);
  for (u32 i = 0; i < values; ++i) {
    std::optional<std::string> value;
    if (m.below(8) != 0) {
      std::string s;
      const u32 before = m.below(3);
      for (u32 k = 0; k < before; ++k) s += kPieces[m.below(12)];
      s += kCores[m.below(10)];
      const u32 after = m.below(3);
      for (u32 k = 0; k < after; ++k) s += kPieces[m.below(12)];
      value = s;
    }
    std::string shown = "-";
    if (value) {
      shown.clear();
      for (const char ch : *value) shown += std::format("{:02x}", static_cast<unsigned char>(ch));
    }
    const bool off = bv::off_by(value ? std::optional<std::string_view>(*value) : std::nullopt);
    say(std::format("e {} -> {}", shown, off ? 1 : 0));
  }
}

}  // namespace

int gpu_byteviews_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-byteviews") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  Mix m{0x4057'0609};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  return 0;
}
