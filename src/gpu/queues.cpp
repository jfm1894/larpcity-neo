// queues.rs's LARP_ONE_QUEUE (gpu-mods-c-1).
#include "larp/gpu/queues.h"

#include <cstdlib>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::queues {
namespace {

// Rust's char::is_whitespace (Unicode White_Space) at the UTF-8 sequence starting at `s[i]`: its length, 0 if none.
usize white_at(std::string_view s, usize i) noexcept {
  const auto b = [&](usize k) { return k < s.size() ? static_cast<u8>(s[k]) : u8{0}; };
  const u8 c = b(i);
  if ((c >= 0x09 && c <= 0x0D) || c == 0x20) return 1;
  if (c == 0xC2 && (b(i + 1) == 0x85 || b(i + 1) == 0xA0)) return 2;
  if (c == 0xE1 && b(i + 1) == 0x9A && b(i + 2) == 0x80) return 3;  // U+1680
  if (c == 0xE2 && b(i + 1) == 0x80) {
    const u8 d = b(i + 2);  // U+2000-200A, 2028, 2029, 202F
    if ((d >= 0x80 && d <= 0x8A) || d == 0xA8 || d == 0xA9 || d == 0xAF) return 3;
  }
  if (c == 0xE2 && b(i + 1) == 0x81 && b(i + 2) == 0x9F) return 3;  // U+205F
  if (c == 0xE3 && b(i + 1) == 0x80 && b(i + 2) == 0x80) return 3;  // U+3000
  return 0;
}

// The start of the UTF-8 sequence that ends at `s[end - 1]`.
usize char_start(std::string_view s, usize end) noexcept {
  usize i = end - 1;
  while (i > 0 && (static_cast<u8>(s[i]) & 0xC0) == 0x80) --i;
  return i;
}

// str::trim.
std::string_view trim(std::string_view s) noexcept {
  usize a = 0;
  while (a < s.size()) {
    const usize n = white_at(s, a);
    if (n == 0) break;
    a += n;
  }
  usize e = s.size();
  while (e > a) {
    const usize i = char_start(s, e);
    if (white_at(s, i) != e - i) break;
    e = i;
  }
  return s.substr(a, e - a);
}

}  // namespace

bool parse_one_queue(std::optional<std::string_view> value) noexcept { return value.has_value() && trim(*value) == "1"; }

bool one() noexcept {
  static bool on = false;
  static std::once_flag once;
  std::call_once(once, [] {
    const char* raw = std::getenv("LARP_ONE_QUEUE");
    on = parse_one_queue(raw != nullptr ? std::optional<std::string_view>(raw) : std::nullopt);
    if (on)
      log_text(Level::Info, "larp_gpu::queues",
               "host queues: one (LARP_ONE_QUEUE=1); the title's compute queues' submissions run on the graphics host "
               "queue");
  });
  return on;
}

}  // namespace larp::gpu::queues
