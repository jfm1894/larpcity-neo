// pix/mod.rs, pix/wire.rs and pix/format.rs (gpu/pix_module.h); pix_module_win.cpp has load() and install().
// shadow_copy.h and shadow_lookup.h before the host headers: <windows.h> defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/pix_module.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/host_planes.h"

namespace larp::gpu::pix::own {

namespace {

constexpr const char* kModule = "larp_gpu::pix";

// PIXEncodeEventInfo: the size in qwords (bits 0..6), the type (7..11), the metadata (12..19), the time (20..63).
constexpr u64 kEventSizeMask = 0x7F, kEventTypeMask = 0x1F, kEventMetaMask = 0xFF;
constexpr u64 kEventTimestampMask = 0xFFF'FFFF'FFFF;
constexpr u32 kEventTypeShift = 7, kEventMetaShift = 12, kEventTimestampShift = 20;
// PIX_EVENT_METADATA_*.
constexpr u8 kMetaStringIsAnsi = 0x02, kMetaHasColor = 0xF0;
// PIXEncodeStringInfo: the alignment (60..63), the chunk size (55..59), ANSI (54), shortcut (53).
constexpr u32 kStringAlignmentShift = 60, kStringChunkSizeShift = 55;
constexpr u64 kStringAlignmentMask = 0x0F, kStringChunkSizeMask = 0x1F;
constexpr u64 kStringIsAnsi = u64{1} << 54, kStringIsShortcut = u64{1} << 53;

constexpr usize kMaxSpecifiers = 64;
constexpr usize kMaxWidthPrec = 256;
constexpr usize kMaxPositionalArgs = 64;

// ---- text ----

// The bytes of the UTF-8 character at `i` of valid UTF-8.
usize char_len(std::string_view s, usize i) noexcept {
  const auto b = static_cast<u8>(s[i]);
  const usize n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
  return std::min(n, s.size() - i);
}
usize char_count(std::string_view s) noexcept {
  return static_cast<usize>(std::ranges::count_if(s, [](char c) { return (static_cast<u8>(c) & 0xC0) != 0x80; }));
}
// The first `n` characters.
std::string_view take_chars(std::string_view s, usize n) noexcept {
  usize i = 0;
  for (; n > 0 && i < s.size(); --n) i += char_len(s, i);
  return s.substr(0, i);
}

std::optional<u64> read_le_u64(std::span<const u8> data, usize qword) noexcept {
  if (qword >= data.size() / 8) return std::nullopt;
  u64 v = 0;
  for (usize k = 0; k < 8; ++k) v |= u64{data[qword * 8 + k]} << (8 * k);
  return v;
}

std::string decode_plain_ansi(std::span<const u8> data) {
  const auto nul = std::ranges::find(data, u8{0});
  const usize end = std::min(static_cast<usize>(nul - data.begin()), kMaxOutputChars * 4);
  const std::string text = host::detail::utf8_lossy(std::string_view(reinterpret_cast<const char*>(data.data()), end));
  return std::string(take_chars(text, kMaxOutputChars));
}

std::string decode_plain_utf16le(std::span<const u8> data) {
  std::vector<u16> units;
  for (usize i = 0; i + 1 < data.size(); i += 2) {
    const auto unit = static_cast<u16>(data[i] | data[i + 1] << 8);
    if (unit == 0) break;
    units.push_back(unit);
    if (units.size() >= kMaxOutputChars) break;
  }
  return host::utf16_lossy(units);
}

std::string decode_plain_unicode_or_ascii(std::span<const u8> data) {
  if (data.size() >= 2 && data.size() % 2 == 0) {
    // ASCII as UTF-16LE has a zero in each odd byte, and any UTF-16LE text with a NUL at least one.
    bool zero_high = false;
    for (usize i = 1; i < data.size(); i += 2) zero_high = zero_high || data[i] == 0;
    const bool ascii =
        std::ranges::all_of(data, [](u8 b) { return b == 0 || (b >= 0x20 && b <= 0x7E) || b == '\t'; });
    if (zero_high || !ascii) return decode_plain_utf16le(data);
  }
  return decode_plain_ansi(data);
}

usize div_ceil(usize a, usize b) noexcept { return a / b + (a % b != 0 ? 1 : 0); }

// A NUL-terminated ANSI or UTF-16LE string of a blob; `cursor` (in qwords) goes past the chunks it takes.
std::string read_blob_string(std::span<const u8> data, usize& cursor, usize qword_limit, usize max_bytes, bool ansi,
                             usize alignment, usize chunk_size) {
  const usize start = cursor * 8;  // At most kMaxWireBytes.
  const usize end = std::min(max_bytes, data.size());
  if (start >= end) {
    cursor = std::min(cursor, qword_limit);
    return {};
  }
  const std::span<const u8> slice = data.subspan(start, end - start);
  if (alignment >= slice.size()) {
    cursor = qword_limit;
    return {};
  }
  const std::span<const u8> text = slice.subspan(alignment);
  std::string out;
  usize consumed = text.size();
  if (ansi) {
    const auto nul = std::ranges::find(text, u8{0});
    const auto len = static_cast<usize>(nul - text.begin());
    if (nul != text.end()) consumed = len + 1;
    out = decode_plain_ansi(text.first(len));
  } else {
    std::vector<u16> units;
    for (usize i = 0; i + 1 < text.size(); i += 2) {
      const auto unit = static_cast<u16>(text[i] | text[i + 1] << 8);
      if (unit == 0) {
        consumed = i + 2;
        break;
      }
      if (units.size() < kMaxOutputChars) units.push_back(unit);
    }
    out = host::utf16_lossy(units);
  }
  const usize chunk = std::max<usize>(chunk_size, 8);
  const usize aligned = div_ceil(alignment + consumed, chunk) * chunk;
  cursor = std::min(cursor + std::max<usize>(div_ceil(aligned, 8), 1), qword_limit);
  return out;
}

// ---- pix/format.rs: a printf-like format over the blob's arguments ----

enum class LengthMod : u8 { None, Hh, H, L, Ll };

// A width or a precision: a number, or an argument (by its 1-based position, or the next).
struct Count {
  bool number = true;
  usize value = 0;
  std::optional<usize> pos;
};

struct Spec {
  std::optional<usize> pos;  // %N$
  bool left_align = false, plus = false, space = false, alt = false, zero_pad = false;
  std::optional<Count> width, precision;
  LengthMod length = LengthMod::None;
  char spec = 0;
};

struct Item {
  enum class Kind : u8 { Literal, Percent, Spec } kind = Kind::Literal;
  std::string_view literal;
  Spec spec;
};

enum class ArgKind : u8 { Scalar, Str };
struct ArgVal {
  ArgKind kind = ArgKind::Scalar;
  u64 scalar = 0;
  std::optional<std::string> str;  // none: (null)
};

// The name being made, with its characters counted.
class BoundedOut {
 public:
  [[nodiscard]] bool full() const noexcept { return chars_ >= kMaxOutputChars; }
  [[nodiscard]] std::string take() { return std::move(buf_); }
  void push(std::string_view text) {
    for (usize i = 0; i < text.size();) {
      if (full()) return;
      const usize n = char_len(text, i);
      if (text[i] != '\0') {
        buf_.append(text.substr(i, n));
        chars_ += 1;
      }
      i += n;
    }
  }
  void repeat(char ch, usize count) {
    const usize n = std::min(count, chars_ < kMaxOutputChars ? kMaxOutputChars - chars_ : 0);
    buf_.append(n, ch);
    chars_ += n;
  }
  void padded(std::string_view prefix, std::string_view body, usize width, bool left, bool zero) {
    const usize total = char_count(prefix) + char_count(body);
    const usize pad = std::min(width > total ? width - total : 0, kMaxWidthPrec);
    if (left) {
      push(prefix);
      push(body);
      repeat(' ', pad);
    } else if (zero) {
      push(prefix);
      repeat('0', pad);
      push(body);
    } else {
      repeat(' ', pad);
      push(prefix);
      push(body);
    }
  }

 private:
  std::string buf_;
  usize chars_ = 0;
};

std::optional<usize> parse_uint(std::string_view s, usize& i) noexcept {
  constexpr usize kMax = std::numeric_limits<usize>::max();
  const usize start = i;
  usize v = 0;
  for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
    const auto digit = static_cast<usize>(s[i] - '0');
    v = v > kMax / 10 ? kMax : v * 10;  // saturating
    v = v > kMax - digit ? kMax : v + digit;
  }
  if (i == start) return std::nullopt;
  return v;
}

// `N$` at `i`: N, and `i` after it; else none, and `i` as it was.
std::optional<usize> parse_position(std::string_view s, usize& i) noexcept {
  const usize saved = i;
  if (const auto n = parse_uint(s, i); n && i < s.size() && s[i] == '$') {
    i += 1;
    return n;
  }
  i = saved;
  return std::nullopt;
}

struct Parsed {
  std::vector<Item> items;
  bool any_positional = false;
};

Parsed parse_format_items(std::string_view fmt) {
  Parsed out;
  const auto literal = [&](usize from, usize to) {
    out.items.push_back({Item::Kind::Literal, fmt.substr(from, to - from), {}});
  };
  // `*`, after it: an argument.
  const auto star = [&](usize& i) {
    Count c;
    c.number = false;
    if (const auto n = parse_position(fmt, i)) {
      out.any_positional = true;
      c.pos = n;
    }
    return c;
  };
  usize i = 0, lit_start = 0, specs = 0;
  while (i < fmt.size()) {
    if (fmt[i] != '%') {
      i += 1;
      continue;
    }
    if (i > lit_start) literal(lit_start, i);
    const usize pct = i;
    i += 1;
    if (i >= fmt.size()) {
      out.items.push_back({Item::Kind::Percent, {}, {}});
      lit_start = i;
      break;
    }
    if (fmt[i] == '%') {
      out.items.push_back({Item::Kind::Percent, {}, {}});
      i += 1;
      lit_start = i;
      continue;
    }
    if (specs >= kMaxSpecifiers) {
      literal(pct, fmt.size());
      lit_start = fmt.size();
      break;
    }
    Spec s;
    if (const auto n = parse_position(fmt, i); n && *n > 0) {
      s.pos = n;
      out.any_positional = true;
    }
    for (bool flag = true; flag && i < fmt.size();) {
      switch (fmt[i]) {
        case '-': s.left_align = true; break;
        case '+': s.plus = true; break;
        case ' ': s.space = true; break;
        case '#': s.alt = true; break;
        case '0': s.zero_pad = true; break;
        default: flag = false; break;
      }
      if (flag) i += 1;
    }
    if (i < fmt.size() && fmt[i] == '*') {
      i += 1;
      s.width = star(i);
    } else if (const auto w = parse_uint(fmt, i)) {
      s.width = Count{true, std::min(*w, kMaxWidthPrec), std::nullopt};
    }
    if (i < fmt.size() && fmt[i] == '.') {
      i += 1;
      if (i < fmt.size() && fmt[i] == '*') {
        i += 1;
        s.precision = star(i);
      } else {
        s.precision = Count{true, std::min(parse_uint(fmt, i).value_or(0), kMaxWidthPrec), std::nullopt};
      }
    }
    const std::string_view rest = fmt.substr(i);
    if (rest.starts_with("hh")) {
      i += 2;
      s.length = LengthMod::Hh;
    } else if (rest.starts_with("ll")) {
      i += 2;
      s.length = LengthMod::Ll;
    } else if (rest.starts_with("I64")) {
      i += 3;
      s.length = LengthMod::Ll;
    } else if (rest.starts_with("I32")) {
      i += 3;
    } else if (!rest.empty()) {
      switch (rest[0]) {
        case 'h':
          i += 1;
          s.length = LengthMod::H;
          break;
        case 'l':
        case 'w':
          i += 1;
          s.length = LengthMod::L;
          break;
        case 'I':
        case 'z':
        case 't':
        case 'j':
        case 'q':
          i += 1;
          s.length = LengthMod::Ll;
          break;
        case 'L': i += 1; break;
        default: break;
      }
    }
    if (i >= fmt.size()) {
      literal(pct, fmt.size());
      lit_start = fmt.size();
      break;
    }
    constexpr std::string_view kSpecifiers = "sSdiuoxXpfFeEgGcCn";
    if (kSpecifiers.find(fmt[i]) != std::string_view::npos) {
      s.spec = fmt[i];
      i += 1;
      specs += 1;
      out.items.push_back({Item::Kind::Spec, {}, s});
    } else {
      // An unknown one is put out as it is and takes no argument.
      const usize end = i + char_len(fmt, i);
      literal(pct, end);
      i = end;
    }
    lit_start = i;
  }
  if (lit_start < fmt.size()) literal(lit_start, fmt.size());
  return out;
}

struct Args {
  std::span<const u8> data;
  usize cursor = 0;
  usize qword_limit = 0;
  usize max_bytes = 0;

  std::optional<ArgVal> next(ArgKind kind) {
    if (cursor >= qword_limit) return std::nullopt;
    const auto word = read_le_u64(data, cursor);
    if (!word) return std::nullopt;
    cursor += 1;
    ArgVal v;
    v.kind = kind;
    if (kind == ArgKind::Scalar) {
      v.scalar = *word;
      return v;
    }
    if (*word == 0) return v;
    const auto alignment = static_cast<usize>((*word >> kStringAlignmentShift) & kStringAlignmentMask);
    const auto chunk_size = static_cast<usize>((*word >> kStringChunkSizeShift) & kStringChunkSizeMask);
    if ((*word & kStringIsShortcut) != 0) {
      v.str = "<shortcut>";
    } else if (chunk_size == 0) {
      // No PIXEncodeStringInfo (corrupt, or a scalar passed to %s).
      v.str = std::format("<0x{:x}>", *word);
    } else {
      v.str = read_blob_string(data, cursor, qword_limit, max_bytes, (*word & kStringIsAnsi) != 0, alignment,
                               chunk_size);
    }
    return v;
  }
};

// A width from an argument: a negative one is of its size, at the left.
std::pair<usize, bool> dynamic_width(u64 raw) noexcept {
  const auto v = static_cast<i32>(static_cast<u32>(raw));
  const u32 size = v < 0 ? 0u - static_cast<u32>(v) : static_cast<u32>(v);
  return {std::min<usize>(size, kMaxWidthPrec), v < 0};
}
std::optional<usize> dynamic_precision(u64 raw) noexcept {
  const auto v = static_cast<i32>(static_cast<u32>(raw));
  if (v < 0) return std::nullopt;
  return std::min(static_cast<usize>(v), kMaxWidthPrec);
}

std::string uint_digits(u64 v, u32 radix, bool upper, std::optional<usize> precision) {
  if (precision && *precision == 0 && v == 0) return {};
  std::string raw = radix == 8    ? std::format("{:o}", v)
                    : radix != 16 ? std::format("{}", v)
                    : upper       ? std::format("{:X}", v)
                                  : std::format("{:x}", v);
  if (precision && raw.size() < *precision) raw.insert(0, std::min(*precision - raw.size(), kMaxWidthPrec), '0');
  return raw;
}

// The exponent as e+04 (at least two digits), as std::format writes it too.
std::string sci(f64 mag, usize prec, bool upper, bool alt) {
  std::string s = upper ? std::format("{:.{}E}", mag, prec) : std::format("{:.{}e}", mag, prec);
  if (alt && prec == 0 && s.find('.') == std::string::npos) s.insert(s.find(upper ? 'E' : 'e'), ".");
  return s;
}

void trim_zeros(std::string& s) {
  while (s.ends_with('0')) s.pop_back();
  if (s.ends_with('.')) s.pop_back();
}
void trim_sci_zeros(std::string& s) {
  const usize pos = s.find_last_of("eE");
  if (pos == std::string::npos) return;
  const std::string tail = s.substr(pos);
  s.resize(pos);
  if (s.find('.') != std::string::npos) trim_zeros(s);
  s += tail;
}

struct FloatText {
  std::string_view prefix;
  std::string body;
};
FloatText float_text(f64 v, const Spec& spec, std::optional<usize> precision) {
  const bool upper = spec.spec == 'F' || spec.spec == 'E' || spec.spec == 'G';
  const std::string_view prefix = std::signbit(v) ? "-" : spec.plus ? "+" : spec.space ? " " : "";
  if (std::isnan(v)) return {prefix, upper ? "NAN" : "nan"};
  const f64 mag = std::fabs(v);
  if (std::isinf(mag)) return {prefix, upper ? "INF" : "inf"};
  const usize prec = std::min<usize>(precision.value_or(6), 32);
  std::string body;
  switch (spec.spec) {
    case 'f':
    case 'F':
      if (mag >= 1e18) {
        body = sci(mag, prec, upper, spec.alt);
      } else {
        body = std::format("{:.{}f}", mag, prec);
        if (spec.alt && prec == 0) body += '.';
      }
      break;
    case 'e':
    case 'E': body = sci(mag, prec, upper, spec.alt); break;
    default: {
      const usize sig = std::max<usize>(prec, 1);
      const i32 exp = mag == 0.0 ? 0 : static_cast<i32>(std::floor(std::log10(mag)));
      if (exp < -4 || exp >= static_cast<i32>(sig)) {
        body = sci(mag, sig - 1, upper, spec.alt);
        if (!spec.alt) trim_sci_zeros(body);
      } else {
        const i32 frac = std::max(static_cast<i32>(sig) - 1 - exp, 0);
        body = std::format("{:.{}f}", mag, frac);
        const bool point = body.find('.') != std::string::npos;
        if (!spec.alt && point) {
          trim_zeros(body);
        } else if (spec.alt && !point) {
          body += '.';
        }
      }
      break;
    }
  }
  if (body.size() > kMaxOutputChars) body.resize(kMaxOutputChars);
  return {prefix, std::move(body)};
}

// `width_opt`: with whether an argument's sign puts the text at the left.
void render(BoundedOut& out, const Spec& spec, std::optional<std::pair<usize, bool>> width_opt,
            std::optional<usize> precision, const ArgVal* val) {
  if (spec.spec == 'n') return;
  if (val == nullptr) {
    out.push("<missing>");
    return;
  }
  const usize width = width_opt ? width_opt->first : 0;
  const bool left = spec.left_align || (width_opt && width_opt->second);
  if (spec.spec == 's' || spec.spec == 'S') {
    if (val->kind == ArgKind::Scalar) {
      out.padded("", std::format("<0x{:x}>", val->scalar), width, left, false);
      return;
    }
    const std::string_view text = val->str ? std::string_view(*val->str) : "(null)";
    out.padded("", precision ? take_chars(text, *precision) : text, width, left, false);
    return;
  }
  if (val->kind != ArgKind::Scalar) return;
  const u64 word = val->scalar;
  const bool zero_int = spec.zero_pad && !precision;
  switch (spec.spec) {
    case 'c':
    case 'C': {
      const u16 code = spec.length == LengthMod::Hh ? static_cast<u8>(word) : static_cast<u16>(word);
      std::string ch;
      if (code != 0 && (code < 0xD800 || code > 0xDFFF)) ch = host::utf16_lossy(std::span(&code, 1));
      out.padded("", ch, width, left, false);
      break;
    }
    case 'd':
    case 'i': {
      i64 v = 0;
      switch (spec.length) {
        case LengthMod::Ll: v = static_cast<i64>(word); break;
        case LengthMod::H: v = static_cast<i16>(static_cast<u16>(word)); break;
        case LengthMod::Hh: v = static_cast<i8>(static_cast<u8>(word)); break;
        default: v = static_cast<i32>(static_cast<u32>(word)); break;
      }
      const std::string_view sign = v < 0 ? "-" : spec.plus ? "+" : spec.space ? " " : "";
      const u64 mag = v < 0 ? u64{0} - static_cast<u64>(v) : static_cast<u64>(v);
      out.padded(sign, uint_digits(mag, 10, false, precision), width, left, zero_int);
      break;
    }
    case 'u':
    case 'o':
    case 'x':
    case 'X': {
      u64 v = 0;
      switch (spec.length) {
        case LengthMod::Ll: v = word; break;
        case LengthMod::H: v = static_cast<u16>(word); break;
        case LengthMod::Hh: v = static_cast<u8>(word); break;
        default: v = static_cast<u32>(word); break;
      }
      const u32 radix = spec.spec == 'o' ? 8 : spec.spec == 'u' ? 10 : 16;
      std::string digits = uint_digits(v, radix, spec.spec == 'X', precision);
      std::string_view prefix;
      if (spec.alt && v != 0) {
        if (spec.spec == 'x') prefix = "0x";
        if (spec.spec == 'X') prefix = "0X";
        if (spec.spec == 'o' && !digits.starts_with('0')) digits.insert(0, "0");
      } else if (spec.alt && spec.spec == 'o' && precision && *precision == 0) {
        prefix = "0";
      }
      out.padded(prefix, digits, width, left, zero_int);
      break;
    }
    case 'p': out.padded("0x", std::format("{:016x}", word), width, left, spec.zero_pad); break;
    default: {
      const f64 f = std::bit_cast<f64>(word);
      const FloatText text = float_text(f, spec, precision);
      out.padded(text.prefix, text.body, width, left, spec.zero_pad && std::isfinite(f));
      break;
    }
  }
}

ArgKind arg_kind(const Spec& s) noexcept { return s.spec == 's' || s.spec == 'S' ? ArgKind::Str : ArgKind::Scalar; }

std::string format_pix_string(std::string_view fmt, Args args) {
  const Parsed parsed = parse_format_items(fmt);
  BoundedOut out;

  if (!parsed.any_positional) {
    const auto count = [&](const std::optional<Count>& c) -> std::optional<std::pair<usize, bool>> {
      if (!c) return std::nullopt;
      if (c->number) return std::pair{c->value, false};
      const auto v = args.next(ArgKind::Scalar);
      if (!v) return std::nullopt;
      return dynamic_width(v->scalar);
    };
    for (const Item& item : parsed.items) {
      if (out.full()) break;
      if (item.kind == Item::Kind::Literal) {
        out.push(item.literal);
      } else if (item.kind == Item::Kind::Percent) {
        out.push("%");
      } else {
        const auto width = count(item.spec.width);
        const auto prec = count(item.spec.precision);
        const auto val = args.next(arg_kind(item.spec));
        std::optional<usize> precision;
        if (prec && !prec->second) precision = prec->first;
        render(out, item.spec, width, precision, val ? &*val : nullptr);
      }
    }
    return out.take();
  }

  // With positions (%N$): the kinds of the slots from 1 on, the arguments in the order they lie, then the text.
  std::vector<ArgKind> kinds;
  usize next_seq = 1;
  const auto record = [&](std::optional<usize> idx, ArgKind kind) {
    const usize slot = idx ? *idx : next_seq++;
    if (slot > 0 && slot <= kMaxPositionalArgs) {
      if (slot > kinds.size()) kinds.resize(slot, ArgKind::Scalar);
      kinds[slot - 1] = kind;
    }
    return slot;
  };
  struct Slots {
    usize width = 0, precision = 0, value = 0;  // 0: none
  };
  std::vector<Slots> slots;
  for (const Item& item : parsed.items) {
    if (item.kind != Item::Kind::Spec) continue;
    const Spec& s = item.spec;
    Slots at;
    if (s.width && !s.width->number) at.width = record(s.width->pos, ArgKind::Scalar);
    if (s.precision && !s.precision->number) at.precision = record(s.precision->pos, ArgKind::Scalar);
    at.value = record(s.pos, arg_kind(s));
    slots.push_back(at);
  }
  std::vector<std::optional<ArgVal>> values;
  values.reserve(kinds.size());
  for (const ArgKind kind : kinds) values.push_back(args.next(kind));
  const auto scalar = [&](usize slot) -> std::optional<u64> {
    if (slot == 0 || slot > values.size()) return std::nullopt;
    const auto& v = values[slot - 1];
    if (!v || v->kind != ArgKind::Scalar) return std::nullopt;
    return v->scalar;
  };
  usize spec_idx = 0;
  for (const Item& item : parsed.items) {
    if (out.full()) break;
    if (item.kind == Item::Kind::Literal) {
      out.push(item.literal);
      continue;
    }
    if (item.kind == Item::Kind::Percent) {
      out.push("%");
      continue;
    }
    const Spec& s = item.spec;
    const Slots at = slots[spec_idx++];
    std::optional<std::pair<usize, bool>> width;
    if (s.width) {
      if (s.width->number) {
        width = std::pair{s.width->value, false};
      } else if (const auto v = scalar(at.width)) {
        width = dynamic_width(*v);
      }
    }
    std::optional<usize> precision;
    if (s.precision) {
      if (s.precision->number) {
        precision = s.precision->value;
      } else if (const auto v = scalar(at.precision)) {
        precision = dynamic_precision(*v);
      }
    }
    const ArgVal* val = nullptr;
    if (at.value > 0 && at.value <= values.size() && values[at.value - 1]) val = &*values[at.value - 1];
    render(out, s, width, precision, val);
  }
  return out.take();
}

// ---- pix/wire.rs ----

DecodedMarker plain(EventKind kind, std::string name = {}) {
  DecodedMarker m;
  m.kind = kind;
  m.name = std::move(name);
  return m;
}

std::optional<DecodedMarker> decode_pix3_blob(std::span<const u8> data) {
  const auto header = read_le_u64(data, 0);
  if (!header) return std::nullopt;
  const auto event_size = static_cast<usize>(*header & kEventSizeMask);
  const auto type = static_cast<u8>((*header >> kEventTypeShift) & kEventTypeMask);
  const auto meta = static_cast<u8>((*header >> kEventMetaShift) & kEventMetaMask);
  DecodedMarker m;
  switch (type) {
    case kEventEnd: m.kind = EventKind::EndEvent; break;
    case kEventBegin: m.kind = EventKind::BeginEvent; break;
    case kEventMarker: m.kind = EventKind::SetMarker; break;
    default: return std::nullopt;
  }
  if (event_size == 0) return std::nullopt;
  m.timestamp = (*header >> kEventTimestampShift) & kEventTimestampMask;
  if (m.kind == EventKind::EndEvent) return m;

  const usize max_bytes = std::min(event_size * 8, data.size());
  const usize qword_limit = max_bytes / 8;
  if (qword_limit == 0) return std::nullopt;
  usize cursor = 1;
  if ((meta & kMetaHasColor) == kMetaHasColor) {
    if (cursor >= qword_limit) return std::nullopt;
    const auto argb = read_le_u64(data, cursor);
    if (!argb) return std::nullopt;
    cursor += 1;
    m.color = {MarkerColor::Kind::Argb, *argb};
  } else if (const u8 index = (meta >> 4) & 0x07; index != 0) {
    m.color = {MarkerColor::Kind::Indexed, index};
  }
  // On the console PIX_EVENT_METADATA_ON_CONTEXT (1) is set with no context before the format.
  if (cursor * 8 >= max_bytes) return std::nullopt;
  const std::string fmt = read_blob_string(data, cursor, qword_limit, max_bytes, (meta & kMetaStringIsAnsi) != 0, 0, 8);
  m.name = format_pix_string(fmt, {data, cursor, qword_limit, max_bytes});
  return m;
}

// Whether a payload passed with D3D12_EVENT_METADATA (0) is a PIX3 blob, not plain UTF-16LE.
bool looks_like_pix3_gpu_blob(std::span<const u8> data) noexcept {
  if (data.size() < 8 || data.size() % 8 != 0) return false;
  const auto header = read_le_u64(data, 0);
  if (!header) return false;
  const u64 event_size = *header & kEventSizeMask;
  const u64 type = (*header >> kEventTypeShift) & kEventTypeMask;
  const u64 meta = (*header >> kEventMetaShift) & kEventMetaMask;
  const u64 timestamp = (*header >> kEventTimestampShift) & kEventTimestampMask;
  return event_size == data.size() / 8 && event_size >= 1 && type <= kEventMarker && (meta & 0x0C) == 0 &&
         ((meta & kMetaHasColor) == kMetaHasColor || (meta & 0x80) == 0) && timestamp == 0;
}

std::optional<DecodedMarker> decode_blob_as(EventKind kind, std::span<const u8> data) {
  auto m = decode_pix3_blob(data);
  if (m) m->kind = kind;
  return m;
}

// ---- pix/mod.rs's switches ----

constexpr u8 kFlagUninit = 1 << 7;
std::atomic<bool> g_capturing{false};
std::atomic<bool> g_attached{false};
std::atomic<u8> g_flags{kFlagUninit};
// LARP_PIX_MARKERS as read, or kModeUnread.
constexpr u8 kModeUnread = 0xFF;
std::atomic<u8> g_mode{kModeUnread};

EnvMode env_mode() {
  if (const u8 read = g_mode.load(std::memory_order_acquire); read != kModeUnread) return static_cast<EnvMode>(read);
  const char* const raw = std::getenv("LARP_PIX_MARKERS");
  const EnvMode mode = parse_env(raw != nullptr ? std::optional<std::string_view>(raw) : std::nullopt);
  u8 unread = kModeUnread;
  if (!g_mode.compare_exchange_strong(unread, static_cast<u8>(mode))) return static_cast<EnvMode>(unread);
  switch (mode) {
    case EnvMode::Default: break;
    case EnvMode::Disabled: log_text(Level::Info, kModule, "pix markers: disabled (LARP_PIX_MARKERS=0)"); break;
    case EnvMode::Forward: log_text(Level::Info, kModule, "pix markers: forwarding enabled (LARP_PIX_MARKERS=1)"); break;
    case EnvMode::LogOnly:
      log_text(Level::Info, kModule, "pix markers: tracing log enabled (LARP_PIX_MARKERS=log)");
      break;
    case EnvMode::ForwardAndLog:
      log_text(Level::Info, kModule, "pix markers: forwarding and tracing log enabled (LARP_PIX_MARKERS=all)");
      break;
  }
  return mode;
}

u8 refresh_flags() {
  const bool attached = g_capturing.load(std::memory_order_relaxed) || g_attached.load(std::memory_order_relaxed);
  const u8 flags = compute_flags(env_mode(), attached);
  g_flags.store(flags, std::memory_order_relaxed);
  return flags;
}
u8 flags() {
  const u8 f = g_flags.load(std::memory_order_relaxed);
  return (f & kFlagUninit) != 0 ? refresh_flags() : f;
}

}  // namespace

std::span<const u8> wire_bytes(const void* data, u32 size) noexcept {
  const usize len = std::min<usize>(size, kMaxWireBytes);
  if (data == nullptr || len == 0) return {};
  return {static_cast<const u8*>(data), len};
}

std::optional<DecodedMarker> decode_marker(EventKind default_kind, u32 metadata, std::span<const u8> data) {
  if (data.empty()) {
    if (default_kind == EventKind::SetMarker) return std::nullopt;
    return plain(default_kind);
  }
  switch (metadata) {
    case kMetadataPix3Blob:
    case kMetadataPix3BlobV2:
      if (auto m = decode_blob_as(default_kind, data)) return m;
      if (default_kind == EventKind::BeginEvent) return plain(EventKind::BeginEvent);
      return std::nullopt;
    case kMetadataAnsi: return plain(default_kind, decode_plain_ansi(data));
    default:
      // kMetadataUnicode (D3D12_EVENT_METADATA), and any other value.
      if (looks_like_pix3_gpu_blob(data)) {
        if (auto m = decode_blob_as(default_kind, data)) return m;
      }
      return plain(default_kind, decode_plain_unicode_or_ascii(data));
  }
}

std::optional<DecodedMarker> decode_gpu_marker(u8 opcode, std::span<const u8> data) {
  if (opcode == kEventEnd) {
    DecodedMarker m;
    if (const auto blob = decode_pix3_blob(data)) m.timestamp = blob->timestamp;
    return m;
  }
  if (opcode != kEventBegin && opcode != kEventMarker) return std::nullopt;
  const EventKind kind = opcode == kEventBegin ? EventKind::BeginEvent : EventKind::SetMarker;
  if (auto m = decode_blob_as(kind, data)) return m;
  if (!data.empty()) return plain(kind, decode_plain_unicode_or_ascii(data));
  if (kind == EventKind::BeginEvent) return plain(kind);
  return std::nullopt;
}

EnvMode parse_env(std::optional<std::string_view> value) {
  static constexpr std::array<std::string_view, 10> kWords{"0",  "off",  "false", "no",  "1",
                                                           "on", "true", "yes",   "log", "all"};
  const auto word = switches::word_in("LARP_PIX_MARKERS", value, kWords);
  if (!word) return EnvMode::Default;
  const auto at = std::ranges::find(kWords, *word) - kWords.begin();
  return at < 4 ? EnvMode::Disabled : at < 8 ? EnvMode::Forward : at == 8 ? EnvMode::LogOnly : EnvMode::ForwardAndLog;
}

u8 compute_flags(EnvMode mode, bool attached) noexcept {
  switch (mode) {
    case EnvMode::Disabled: return kFlagDisabled;
    case EnvMode::Default: return attached ? kFlagForward : u8{0};
    case EnvMode::Forward: return kFlagForward;
    case EnvMode::LogOnly: return kFlagLog;
    case EnvMode::ForwardAndLog: break;
  }
  return kFlagForward | kFlagLog;
}

bool capturing() noexcept { return g_capturing.load(std::memory_order_relaxed); }

void mark_attached() {
  g_attached.store(true, std::memory_order_relaxed);
  refresh_flags();
}

// kFlagDisabled is never with another flag (compute_flags).
bool enabled() { return (flags() & (kFlagForward | kFlagLog)) != 0; }
bool forward_enabled() { return (flags() & kFlagForward) != 0; }

void log_marker(std::string_view source, const DecodedMarker& marker) {
  if ((flags() & kFlagLog) == 0) return;
  switch (marker.kind) {
    case EventKind::BeginEvent:
      log_text(Level::Info, kModule, std::format("pix: begin event source=\"{}\" name={}", source, marker.name));
      break;
    case EventKind::SetMarker:
      log_text(Level::Info, kModule, std::format("pix: set marker source=\"{}\" name={}", source, marker.name));
      break;
    case EventKind::EndEvent:
      log_text(Level::Info, kModule, std::format("pix: end event source=\"{}\"", source));
      break;
  }
}

void log_timing_marker(std::string_view source, u8 opcode) {
  if ((flags() & kFlagLog) == 0) return;
  log_text(Level::Info, kModule, std::format("pix: timing marker source=\"{}\" opcode={}", source, opcode));
}

std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data, u32 size) {
  if (!enabled()) return std::nullopt;
  return decode_marker(default_kind, metadata, wire_bytes(data, size));
}
std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size) {
  if (!enabled()) return std::nullopt;
  return decode_gpu_marker(opcode, wire_bytes(data, size));
}

namespace detail {
void reset_for_tests(EnvMode mode) noexcept {
  g_capturing.store(false);
  g_attached.store(false);
  g_flags.store(kFlagUninit);
  g_mode.store(static_cast<u8>(mode));
}
void set_capturing() noexcept { g_capturing.store(true, std::memory_order_relaxed); }
}  // namespace detail

}  // namespace larp::gpu::pix::own
