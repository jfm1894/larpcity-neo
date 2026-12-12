#include "larp/shader/emit/container.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>

namespace larp::shader::emit::container {

namespace {
constexpr u32 kNoRow = std::numeric_limits<u32>::max();

void put32(std::vector<u8>& out, u32 v) {
  for (u32 k = 0; k < 4; ++k) out.push_back(static_cast<u8>(v >> (8 * k)));
}

// The Rust's u8 shifts in release mode: the count modulo 8.
constexpr u8 shl8(u8 v, u8 by) noexcept { return static_cast<u8>(u32{v} << (by & 7)); }

u32 system_value(const SigElement& e) noexcept {
  switch (e.kind) {
    case 1: return 6;  // vertex id
    case 2: return 8;  // instance id
    case 3: return 1;  // position
    case 4: return 4;  // render target array index
    case 5: return 5;  // viewport array index
    case 6: return 2;  // clip distance
    case 7: return 3;  // cull distance
    case 10: return 7;  // primitive id
    case 12: return 10;
    case 13: return 9;  // front face
    case 14: return 66;
    case 15: return 70;
    case 16: return 64;  // target
    case 17: return 65;  // depth
    case 18: return 68;
    case 19: return 67;
    case 20: return 69;
    case 28: return 23;  // barycentrics
    case 30: return 25;  // cull primitive
    default: return 0;
  }
}

u32 sig_comp(const SigElement& e) noexcept {
  switch (e.comp) {
    case 1:
    case 5: return 1;  // bool and u32
    case 4: return 2;
    case 9: return 3;
    default: return 0;
  }
}

u8 mask(const SigElement& e) noexcept { return shl8(static_cast<u8>(shl8(1, e.cols) - 1), e.col); }

// Rows used: the highest start row plus one.
u32 vectors(std::span<const SigElement> els) noexcept {
  u32 n = 0;
  for (const SigElement& e : els)
    if (e.row) n = std::max(n, *e.row + 1);
  return n;
}

// The first place `needle` stands in `hay`.
std::optional<usize> find(std::span<const u8> hay, std::span<const u8> needle) noexcept {
  const auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end());
  if (it == hay.end()) return std::nullopt;
  return static_cast<usize>(it - hay.begin());
}

constexpr std::array<u32, 64> kMd5 = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
};

void md5_block(std::array<u32, 4>& state, const u8* block) noexcept {
  static constexpr std::array<u32, 16> kS = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
  std::array<u32, 16> x{};
  for (usize i = 0; i < 16; ++i)
    x[i] = u32{block[4 * i]} | u32{block[4 * i + 1]} << 8 | u32{block[4 * i + 2]} << 16 | u32{block[4 * i + 3]} << 24;
  u32 a = state[0];
  u32 b = state[1];
  u32 c = state[2];
  u32 d = state[3];
  for (u32 i = 0; i < 64; ++i) {
    u32 f = 0;
    u32 g = 0;
    switch (i / 16) {
      case 0:
        f = (b & c) | (~b & d);
        g = i;
        break;
      case 1:
        f = (d & b) | (~d & c);
        g = (5 * i + 1) % 16;
        break;
      case 2:
        f = b ^ c ^ d;
        g = (3 * i + 5) % 16;
        break;
      default:
        f = c ^ (b | ~d);
        g = (7 * i) % 16;
        break;
    }
    const u32 rotated = std::rotl(a + f + kMd5[i] + x[g], static_cast<int>(kS[(i / 16) * 4 + i % 4]));
    a = d;
    d = c;
    c = b;
    b = b + rotated;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
}
}  // namespace

std::vector<u8> signature(std::span<const SigElement> elements, bool input, bool sdk) {
  std::vector<u8> out;
  put32(out, static_cast<u32>(elements.size()));
  put32(out, 8);
  // Validator 1.6 writes one name per element in element order, repeats
  // included, except that system values share theirs (it keys names by the
  // semantic's string, which is one static string per system value); the
  // rows sorted by register (unallocated last).
  std::vector<u32> offsets;
  u32 next = 8 + 32 * static_cast<u32>(elements.size());
  std::vector<const std::string*> names;
  for (usize i = 0; i < elements.size(); ++i) {
    const SigElement& e = elements[i];
    std::optional<usize> shared;
    if (e.kind != 0) {
      for (usize j = 0; j < i && !shared; ++j)
        if (elements[j].kind == e.kind) shared = j;
    }
    if (shared) {
      offsets.push_back(offsets[*shared]);
    } else {
      offsets.push_back(next);
      next += static_cast<u32>(e.name.size()) + 1;
      names.push_back(&e.name);
    }
  }
  std::vector<usize> order(elements.size());
  std::iota(order.begin(), order.end(), usize{0});
  std::ranges::stable_sort(order, [&](usize x, usize y) {
    const SigElement& a = elements[x];
    const SigElement& b = elements[y];
    // The SDK keeps declaration order for elements packed into the same row.
    if (sdk) return a.row.value_or(kNoRow) < b.row.value_or(kNoRow);
    return std::pair{a.row.value_or(kNoRow), a.col} < std::pair{b.row.value_or(kNoRow), b.col};
  });
  for (const usize i : order) {
    const SigElement& e = elements[i];
    const u8 used = shl8(e.usage, e.col);
    const u8 rw = input ? used : static_cast<u8>(~used & 0xf);
    for (const u32 v : {u32{0}, offsets[i], e.index, system_value(e), sig_comp(e), e.row.value_or(kNoRow)}) put32(out, v);
    out.insert(out.end(), {mask(e), rw, u8{0}, u8{0}});
    put32(out, 0);
  }
  for (const std::string* name : names) {
    out.insert(out.end(), name->begin(), name->end());
    out.push_back(0);
  }
  return out;
}

u64 mesh_output_bytes(std::span<const SigElement> vertex, std::span<const SigElement> primitive, u32 max_vertices,
                      u32 max_primitives) noexcept {
  const auto scalars = [](std::span<const SigElement> els) {
    u64 n = 0;
    for (const SigElement& e : els) n += e.cols;
    return n;
  };
  const auto align = [](u32 n) { return (u64{n} + 31) / 32 * 32; };
  return 4 * (scalars(vertex) * align(max_vertices) + scalars(primitive) * align(max_primitives));
}

std::vector<u8> psv(const Psv& p, bool sdk) {
  const u32 in_vectors = vectors(p.inputs);
  const u32 out_vectors = vectors(p.outputs);
  std::vector<u8> out;
  put32(out, 48);
  std::array<u8, 48> info{};
  const auto set32 = [&](usize at, u32 v) {
    for (u32 k = 0; k < 4; ++k) info[at + k] = static_cast<u8>(v >> (8 * k));
  };
  const auto set16 = [&](usize at, u16 v) {
    info[at] = static_cast<u8>(v);
    info[at + 1] = static_cast<u8>(v >> 8);
  };
  info[0] = static_cast<u8>(p.flag);
  if (p.stage == 0) {
    // PSInfo.SampleFrequency: an input interpolated per sample, or the
    // sample index.
    info[1] = static_cast<u8>(
        std::ranges::any_of(p.inputs, [](const SigElement& e) { return e.interp == 6 || e.interp == 7 || e.kind == 12; }));
  }
  set32(16, p.wave_size.value_or(0));
  set32(20, p.wave_size.value_or(std::numeric_limits<u32>::max()));
  info[24] = p.stage;
  for (usize k = 0; k < 3; ++k) set32(36 + 4 * k, p.threads[k]);
  info[28] = static_cast<u8>(p.inputs.size());
  info[29] = static_cast<u8>(p.outputs.size());
  info[31] = static_cast<u8>(in_vectors);
  info[32] = static_cast<u8>(out_vectors);
  if (p.mesh) {
    const Mesh& mesh = p.mesh->first;
    set32(0, p.mesh->second);
    set16(12, static_cast<u16>(mesh.max_vertices));
    set16(14, static_cast<u16>(mesh.max_primitives));
    info[26] = static_cast<u8>(vectors(p.prims));
    info[27] = mesh.topology;
    info[30] = static_cast<u8>(p.prims.size());
  }
  if (p.geometry) {
    // Input primitive (3: triangles), output topology (5: triangle strips),
    // stream mask, position written; the vertex maximum.
    set32(0, 3);
    set32(4, 5);
    set32(8, 1);
    info[12] = static_cast<u8>(p.flag);
    set16(26, static_cast<u16>(*p.geometry));
  }
  out.insert(out.end(), info.begin(), info.end());
  put32(out, static_cast<u32>(p.bindings.size()));
  if (!p.bindings.empty()) {
    put32(out, 24);
    for (const Binding& b : p.bindings)
      for (const u32 v : {b.kind, b.space, b.reg, b.reg, b.dxil_kind, u32{0}}) put32(out, v);
  }
  // Names of arbitrary semantics (system values use ""), then indices.
  struct Row {
    u32 name;
    u32 index;
    u8 start;
    u8 cols;
    const SigElement* e;
  };
  std::vector<u8> strings{0};
  std::vector<u32> indices;
  std::vector<Row> elements;
  for (const std::span<const SigElement> list : {p.inputs, p.outputs, p.prims}) {
    for (const SigElement& e : list) {
      usize name = 0;
      if (e.kind == 0) {
        std::vector<u8> needle(e.name.begin(), e.name.end());
        needle.push_back(0);
        // Validator 1.6 expects one string per arbitrary semantic,
        // even for repeated names with different semantic indices.
        if (const auto at = sdk ? std::nullopt : find(strings, needle)) {
          name = *at;
        } else {
          strings.insert(strings.end(), needle.begin(), needle.end());
          name = strings.size() - needle.size();
        }
      }
      usize index = 0;
      if (const auto it = std::ranges::find(indices, e.index); it != indices.end()) {
        index = static_cast<usize>(it - indices.begin());
      } else {
        indices.push_back(e.index);
        index = indices.size() - 1;
      }
      const u8 start = e.row ? static_cast<u8>(*e.row) : u8{0};
      const u8 alloc = e.row ? static_cast<u8>(0x40 | static_cast<u8>(u32{e.col} << 4)) : u8{0};
      elements.push_back({static_cast<u32>(name), static_cast<u32>(index), start, static_cast<u8>(e.cols | alloc), &e});
    }
  }
  strings.resize((strings.size() + 3) / 4 * 4, 0);
  put32(out, static_cast<u32>(strings.size()));
  out.insert(out.end(), strings.begin(), strings.end());
  put32(out, static_cast<u32>(indices.size()));
  for (const u32 i : indices) put32(out, i);
  if (!elements.empty()) {
    put32(out, 16);
    for (const Row& r : elements) {
      put32(out, r.name);
      put32(out, r.index);
      out.insert(out.end(), {u8{1}, r.start, r.cols, r.e->kind, static_cast<u8>(sig_comp(*r.e)), r.e->interp, u8{0}, u8{0}});
    }
  }
  // Input-to-output dependencies, as the view-id state declares them: every
  // output scalar on every input scalar.
  if (in_vectors > 0 && out_vectors > 0) {
    const auto scalars = [](std::span<const SigElement> els) {
      u32 n = 0;
      for (const SigElement& e : els)
        if (e.row) n = std::max(n, *e.row * 4 + u32{static_cast<u8>(e.col + e.cols)});
      return n;
    };
    const u32 ni = scalars(p.inputs);
    const u32 no = scalars(p.outputs);
    const u32 scalars_out = out_vectors * 4;
    const u32 per = scalars_out / 32 + (scalars_out % 32 != 0 ? 1 : 0);
    const u32 scalars_in = in_vectors * 4;
    for (u32 i = 0; i < scalars_in; ++i) {
      for (u32 k = 0; k < per; ++k) {
        const u32 skip = 32 * k;
        const u32 bits = i < ni ? std::min(no > skip ? no - skip : 0, u32{32}) : 0;
        put32(out, bits == 32 ? std::numeric_limits<u32>::max() : (u32{1} << bits) - 1);
      }
    }
  }
  return out;
}

std::vector<u8> build(std::span<const Part> parts) {
  const usize table = 0x20 + 4 * parts.size();
  usize total = table;
  for (const Part& p : parts) total += 8 + p.data.size();
  std::vector<u8> out;
  out.reserve(total);
  out.insert(out.end(), {u8{'D'}, u8{'X'}, u8{'B'}, u8{'C'}});
  out.insert(out.end(), 16, u8{0});
  out.insert(out.end(), {u8{1}, u8{0}, u8{0}, u8{0}});
  put32(out, static_cast<u32>(total));
  put32(out, static_cast<u32>(parts.size()));
  usize offset = table;
  for (const Part& p : parts) {
    put32(out, static_cast<u32>(offset));
    offset += 8 + p.data.size();
  }
  for (const Part& p : parts) {
    out.insert(out.end(), p.fourcc.begin(), p.fourcc.end());
    put32(out, static_cast<u32>(p.data.size()));
    out.insert(out.end(), p.data.begin(), p.data.end());
  }
  const std::array<u8, 16> digest = hash(std::span<const u8>(out).subspan(20));
  std::ranges::copy(digest, out.begin() + 4);
  return out;
}

std::array<u8, 16> hash(std::span<const u8> data) noexcept {
  const usize len = data.size();
  const usize left = len % 64;
  const u32 bits = static_cast<u32>(len) << 3;
  std::array<u8, 128> tail{};
  usize tail_len = 0;
  const auto put = [&](usize at, u32 v) {
    for (u32 k = 0; k < 4; ++k) tail[at + k] = static_cast<u8>(v >> (8 * k));
  };
  if (left < 56) {
    put(0, bits);
    std::ranges::copy(data.subspan(len - left), tail.begin() + 4);
    tail[4 + left] = 0x80;
    tail_len = 64;
  } else {
    std::ranges::copy(data.subspan(len - left), tail.begin());
    tail[left] = 0x80;
    put(64, bits);
    tail_len = 128;
  }
  put(tail_len - 4, (static_cast<u32>(len) << 1) | 1);
  std::array<u32, 4> state = {0x6745'2301u, 0xefcd'ab89u, 0x98ba'dcfeu, 0x1032'5476u};
  for (usize at = 0; at + 64 <= len - left; at += 64) md5_block(state, data.data() + at);
  for (usize at = 0; at < tail_len; at += 64) md5_block(state, tail.data() + at);
  std::array<u8, 16> out{};
  for (usize i = 0; i < 4; ++i)
    for (u32 k = 0; k < 4; ++k) out[4 * i + k] = static_cast<u8>(state[i] >> (8 * k));
  return out;
}

}  // namespace larp::shader::emit::container
