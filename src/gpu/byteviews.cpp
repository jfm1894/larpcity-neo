// Buffer shader resource views by byte offset: the description and the switch (byteviews.rs 42-53, 73, 133-142;
// gpu-host-g7). See byteviews.h.
#include "larp/gpu/byteviews.h"

#include <utility>

namespace larp::gpu::byteviews {

namespace {

// Unicode's White_Space, which Rust's char::is_whitespace answers.
bool white(u32 c) {
  return (c >= 0x09 && c <= 0x0d) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
         c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

// The character at `s[at]` and its length in bytes (valid UTF-8).
std::pair<u32, usize> decode(std::string_view s, usize at) {
  const auto b = [&](usize i) { return static_cast<u32>(static_cast<unsigned char>(s[i])); };
  const u32 c0 = b(at);
  if (c0 < 0x80) return {c0, 1};
  if (c0 < 0xe0 && at + 1 < s.size()) return {((c0 & 0x1f) << 6) | (b(at + 1) & 0x3f), 2};
  if (c0 < 0xf0 && at + 2 < s.size()) return {((c0 & 0x0f) << 12) | ((b(at + 1) & 0x3f) << 6) | (b(at + 2) & 0x3f), 3};
  if (at + 3 < s.size()) {
    return {((c0 & 0x07) << 18) | ((b(at + 1) & 0x3f) << 12) | ((b(at + 2) & 0x3f) << 6) | (b(at + 3) & 0x3f), 4};
  }
  return {c0, 1};
}

}  // namespace

ByteDesc by_bytes(const BufferView& view, u64 element) noexcept {
  ByteDesc d;
  d.format = view.format;
  d.dimension = kByteOffset;
  d.mapping = view.mapping;
  d.offset = view.first_element * element;
  d.size = u64{view.num_elements} * element;
  d.stride = view.stride;
  d.flags = view.flags;
  return d;
}

bool off_by(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  const std::string_view v = detail::trim(*value);
  return v == "0" || v == "off";
}

namespace detail {

std::string_view trim(std::string_view s) noexcept {
  usize from = 0;
  while (from < s.size()) {
    const auto [c, n] = decode(s, from);
    if (!white(c)) break;
    from += n;
  }
  usize to = s.size();
  while (to > from) {
    // The start of the last character: back over continuation bytes.
    usize at = to - 1;
    while (at > from && (static_cast<unsigned char>(s[at]) & 0xc0) == 0x80) --at;
    const auto [c, n] = decode(s, at);
    if (!white(c)) break;
    to = at;
  }
  return s.substr(from, to - from);
}

}  // namespace detail

}  // namespace larp::gpu::byteviews
