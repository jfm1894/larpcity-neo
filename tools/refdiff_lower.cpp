// refdiff's modes for the translation itself (emit/lower.h, emit/shader.h,
// bitcode's passes, the driver of emit/emit.h, io.h); the C++ half of the
// Rust harness's lower_cases.rs, line for line. tools/refdiff.cpp dispatches
// here (`lower_run`).
//
// - `refdiff translate <file> [n] [full]`: the cases of the Rust harness's
//   `refdiff translate-gen` (a line: the host's widest wave, a console shader
//   container as hex): `translate` of each, and `translate_quad_masked` of
//   every fourth. Printed: the HostShader's fields, the DXIL as its length
//   and FNV-1a (`full`: also as hex); `err` and the error's text; `panic`
//   where the Rust panics (the errors that stand for a panic here).
// - `refdiff emit lower <file> [n]`: the same cases through the stages inside
//   the driver apart: io::raise in full, then lower::lower of the per-lane
//   form with the signature rows the driver makes without a PSV0 part.
// - `refdiff emit io <file> [n]`: io::raise over program files (lines of
//   `wave64 vgprs words...`, or spill-gen's `... | words`), each as a compute,
//   a pixel and a vertex program whose stage data is made from the case's
//   number.
// - `refdiff emit analyses <file> [n]`: the analyses of emit/lower.h, made.h,
//   alike.h and own_bits.h over program files.
// - `refdiff translate-cache <file> <cache dir> <spec>`: every console shader
//   container found in `file` (any file: scanned for the container's magic),
//   under the names the Rust's shader cache keeps its translations by (see
//   tools/refdiff_rules.cpp `emit key`, whose spec this takes; its first line
//   is not read): where `cache dir` has the entry, the container is
//   translated here and the encoded translation held against the entry, byte
//   for byte. Reads only.
#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <expected>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#endif

#include "larp/core/hash.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/alike.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/made.h"
#include "larp/shader/emit/own_bits.h"
#include "larp/shader/emit/rect.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/spill.h"
#include "larp/shader/structure.h"

using namespace larp;

namespace {
namespace sh = larp::shader;
namespace ir = larp::shader::ir;
namespace em = larp::shader::emit;
namespace lw = larp::shader::emit::lower;
namespace sio = larp::shader::io;
using sh::ShaderError;

std::string fmt(const char* f, ...) {
  char text[256];
  va_list args;
  va_start(args, f);
  std::vsnprintf(text, sizeof text, f, args);
  va_end(args);
  return text;
}
std::string num(u64 v) { return std::to_string(v); }
std::string xs(u64 v) { return fmt("%llx", static_cast<unsigned long long>(v)); }

std::string hex(std::span<const u8> b) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out(2 * b.size(), '0');
  for (usize i = 0; i < b.size(); ++i) {
    out[2 * i] = kDigits[b[i] >> 4];
    out[2 * i + 1] = kDigits[b[i] & 15];
  }
  return out;
}
// (a digit that is none counts as the Rust's failed parse: the byte is 0)
std::vector<u8> unhex(std::string_view s) {
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::vector<u8> out(s.size() / 2);
  for (usize i = 0; i < out.size(); ++i) {
    const int a = digit(s[2 * i]), b = digit(s[2 * i + 1]);
    out[i] = a < 0 || b < 0 ? u8{0} : static_cast<u8>(a << 4 | b);
  }
  return out;
}
u64 fnv(std::span<const u8> b) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 x : b) h = (h ^ x) * 0x100'0000'01b3ull;
  return h;
}
u64 fnv(std::string_view s) { return fnv(std::span<const u8>(reinterpret_cast<const u8*>(s.data()), s.size())); }

bool file_text(const char* path, std::string* out) {
  std::FILE* in = std::fopen(path, "rb");
  if (!in) return false;
  static char chunk[1 << 16];
  for (usize got; (got = std::fread(chunk, 1, sizeof chunk, in)) != 0;) out->append(chunk, got);
  std::fclose(in);
  return true;
}

// The file's lines (the Rust's `lines().enumerate().take(limit)`).
template <class F>
int each_line(const char* path, u64 limit, F&& f) {
  std::string text;
  if (!file_text(path, &text)) return 2;
  usize at = 0;
  for (u64 c = 0; c < limit && at < text.size(); ++c) {
    usize end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string_view line(text.data() + at, end - at);
    at = end + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    f(c, line);
  }
  return 0;
}

// `f` on a thread of its own with the Rust harness's stack (64 MiB), so that
// what a case leaves in thread locals is gone with it. False: it threw.
bool apart(const std::function<void()>& f) {
  struct Call {
    const std::function<void()>* f;
    bool ok;
  } call{&f, true};
  const auto body = [](Call* c) {
    try {
      (*c->f)();
    } catch (...) {
      c->ok = false;
    }
  };
#ifdef _WIN32
  struct Thunk {
    static unsigned __stdcall run(void* p) {
      Call* c = static_cast<Call*>(p);
      try {
        (*c->f)();
      } catch (...) {
        c->ok = false;
      }
      return 0;
    }
  };
  (void)body;
  const uintptr_t h = _beginthreadex(nullptr, 64u << 20, &Thunk::run, &call, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  if (h == 0) return false;
  WaitForSingleObject(reinterpret_cast<HANDLE>(h), INFINITE);
  CloseHandle(reinterpret_cast<HANDLE>(h));
#else
  std::thread t(body, &call);
  t.join();
#endif
  return call.ok;
}

// Whether `e` is one of the errors given where the Rust panics.
bool panicked(const ShaderError& e) {
  return e.reason == lw::kPanicked || e.reason == ir::kUnreachableJoin || e.reason == sh::spill::kPatchPastCode ||
         e.reason == sh::resource::kMalformedProgram || e.reason == sh::structure::kMalformedProgram ||
         e.reason == std::string_view(em::bitcode::kPairsPanicked);
}

// ---- what is printed ----

template <class C, class F>
std::string list(const C& items, F&& f) {
  std::string out = "[";
  bool first = true;
  for (const auto& x : items) {
    if (!first) out += ",";
    first = false;
    out += f(x);
  }
  return out + "]";
}

u32 root_code(sh::RootType r) {
  const u32 raw = static_cast<u32>(r);
  switch (raw) {
    case 0: return 0;
    case 1: return 1;
    case 3: return 2;
    case 4: return 3;
    case 5: return 4;
    case 6: return 5;
    default: return 6 + raw;
  }
}

std::string user_data(const std::vector<em::UserData>& u) {
  return list(u, [](const em::UserData& x) {
    return num(x.index) + "." + num(x.slot) + "." + num(root_code(x.root)) + "." + num(x.dword);
  });
}
std::string pairs(const std::vector<std::pair<u8, u32>>& v) {
  return list(v, [](const std::pair<u8, u32>& x) { return num(x.first) + "." + num(x.second); });
}
std::string bytes(const std::vector<u8>& v) {
  return list(v, [](u8 b) { return num(b); });
}
std::string samplers(const std::vector<std::array<u32, 4>>& v) {
  return list(v, [](const std::array<u32, 4>& w) { return xs(w[0]) + "." + xs(w[1]) + "." + xs(w[2]) + "." + xs(w[3]); });
}
std::string reads(const std::vector<std::tuple<u8, u32, u32, u32>>& v) {
  return list(v, [](const std::tuple<u8, u32, u32, u32>& x) {
    return num(std::get<0>(x)) + "." + num(std::get<1>(x)) + "." + num(std::get<2>(x)) + "." + num(std::get<3>(x));
  });
}
std::string dxil(std::span<const u8> d, bool full) {
  std::string s = "dxil " + num(d.size()) + fmt(" %016llx", static_cast<unsigned long long>(fnv(d)));
  if (full) s += " " + hex(d);
  return s;
}
const char* stage_text(sh::HwStage s) {
  constexpr const char* kNames[8] = {"Ls", "Hs", "Es", "Gs", "Vs", "Ps", "Ms", "Cs"};
  return kNames[static_cast<usize>(s) & 7];
}
u32 bits_of(f32 v) {
  u32 b;
  std::memcpy(&b, &v, 4);
  return b;
}

std::string host_shader(const em::HostShader& s, bool full) {
  std::string out = std::string(stage_text(s.stage)) + " " + dxil(s.dxil, full);
  out += " ud " + user_data(s.user_data);
  out += " smp " + samplers(s.samplers);
  out += " ss " + list(s.static_samplers, [](const em::StaticSampler& t) {
    std::string r;
    for (const u32 v : {t.filter, t.address[0], t.address[1], t.address[2], bits_of(t.mip_lod_bias), t.max_anisotropy,
                        t.comparison, t.border, bits_of(t.min_lod), bits_of(t.max_lod)}) {
      if (!r.empty()) r += ".";
      r += xs(v);
    }
    return r;
  });
  out += " cbv " + bytes(s.root_cbvs) + " srv " + bytes(s.root_srvs) + " uav " + bytes(s.root_uavs);
  out += " riv " + list(s.root_indexed_views, [](const sh::resource::RootIndexedView& v) {
    return num(v.table_slot) + "." + num(v.constant_slot) + "." + num(v.constant_dword) + "." + num(v.byte_offset) + "." +
           num(v.shift);
  });
  out += " hv " + pairs(s.half_views) + " ha " + num(s.half_accesses);
  out += " lds " + num(s.lds_meetings[0]) + "." + num(s.lds_meetings[1]);
  out += " cr " + reads(s.constant_reads) + " sv " + pairs(s.slot_views);
  return out;
}

using Translated = std::expected<em::HostShader, ShaderError>;

// One translation on its own thread, as text.
std::string translated(std::span<const u8> data, bool quad_masked, bool full) {
  std::string out;
  const bool ok = apart([&] {
    const Translated r = quad_masked ? em::translate_quad_masked(data) : em::translate(data);
    if (r) {
      out = "ok " + host_shader(*r, full);
    } else if (panicked(r.error())) {
      out = "panic";
    } else {
      out = "err " + r.error().message();
    }
  });
  return ok ? out : "panic";
}

// A case line: the host's widest wave and the container.
std::pair<u32, std::vector<u8>> a_case(std::string_view line) {
  const usize sp = line.find(' ');
  if (sp == std::string_view::npos) return {0, unhex(line)};
  const std::string wave(line.substr(0, sp));
  char* end = nullptr;
  const unsigned long v = std::strtoul(wave.c_str(), &end, 10);
  return {end != nullptr && *end == 0 && !wave.empty() ? static_cast<u32>(v) : 0, unhex(line.substr(sp + 1))};
}

int translate_run(const char* path, u64 limit, bool full) {
  return each_line(path, limit, [&](u64 c, std::string_view line) {
    const auto [wave, data] = a_case(line);
    em::set_host_max_wave(wave);
    std::string out = num(c) + " " + translated(data, false, full);
    if (c % 4 == 0) out += " | qm " + translated(data, true, full);
    std::printf("%s\n", out.c_str());
  });
}

std::string usage(sh::Usage u) {
  if (u == sh::Usage::Generic) return "G";
  if (u == sh::Usage::ClipDistance) return "C";
  return "O" + num(static_cast<u8>(u));
}
std::string attribute(const sio::Attribute& a) {
  return usage(a.usage) + ":" + num(a.row) + "." + num(a.channel) + (a.high ? "h" : "");
}
std::string input(const sio::Input& i) {
  using I = sio::Input;
  switch (i.kind) {
    case I::VertexId: return "vid";
    case I::PrimitiveId: return "pid";
    case I::InstanceId: return "iid";
    case I::Attribute: return "at" + num(i.row) + "." + num(i.channel);
    case I::Barycentric: return "ba" + num(static_cast<u8>(i.barycentric)) + "." + num(i.index);
    case I::Position: return "pos" + num(i.index);
    case I::FrontFace: return "ff";
    case I::Ancillary: return "anc";
    case I::SampleCoverage: return "cov";
    case I::FixedPosition: return "fix";
    case I::LineStipple: return "ls";
    case I::GroupId: return "g" + num(i.index);
    case I::ThreadIdInGroup: return "t" + num(i.index);
    case I::GroupInfo: return "gi";
    case I::MeshGroup: return "mg";
    case I::MergedWaveInfo: return "mw";
  }
  return "?";
}
std::string target(const sio::Target& t) {
  using T = sio::Target;
  switch (t.kind) {
    case T::Color: return "c" + num(t.index);
    case T::Depth: return "d";
    case T::Null: return "n";
    case T::Position: return "p" + num(t.index);
    case T::Param: return "pa" + usage(t.usage) + ":" + num(t.row);
    case T::Unread: return "u";
    case T::Primitive: return "pr";
    case T::PrimitiveParam: return "pp" + usage(t.usage) + ":" + num(t.row);
  }
  return "?";
}

std::string io_text(const sio::Io& io) {
  std::string out = "in" + list(io.inputs, [](const std::pair<ir::Value, sio::Input>& x) {
    return num(x.first.id) + "=" + input(x.second);
  });
  out += " it" + list(io.interps, [](const std::pair<sio::Site, sio::Interp>& x) {
    const sio::Interp& i = x.second;
    std::string what;
    switch (i.kind) {
      case sio::Interp::Interpolated: {
        std::string first;
        for (const sio::Site& s : i.first) {
          if (!first.empty()) first += ";";
          first += num(s.first) + "." + num(s.second);
        }
        what = "I(" + attribute(i.attribute) + "," + num(static_cast<u8>(i.barycentric)) + "," + first + ")";
        break;
      }
      case sio::Interp::Vertex: what = "V(" + attribute(i.attribute) + "," + num(i.vertex) + ")"; break;
      case sio::Interp::Weighted: what = "W(" + attribute(i.attribute) + ")"; break;
    }
    return num(x.first.first) + "." + num(x.first.second) + "=" + what;
  });
  out += " ex" + list(io.exports, [](const sio::Export& e) {
    std::string values;
    for (usize k = 0; k < e.values.size(); ++k) {
      if (k != 0) values += ";";
      values += e.values[k] ? num(e.values[k]->id) : std::string("-");
    }
    return num(e.site.first) + "." + num(e.site.second) + ":" + target(e.target) + "(" + values + ")" +
           (e.compressed ? "C" : "") + (e.done ? "D" : "");
  });
  out += " init=" + (io.initialized_sgprs ? num(*io.initialized_sgprs) : std::string("-"));
  return out;
}

std::string lowered(const lw::Lowered& l) {
  return dxil(l.dxil, false) + " cmp " + xs(l.cmp_samplers) + " cbv " + bytes(l.root_cbvs) + " srv " + bytes(l.root_srvs) +
         " uav " + bytes(l.root_uavs) + " hv " + pairs(l.half_views) + " ha " + num(l.half_accesses) + " cr " +
         reads(l.constant_reads) + " sv " + pairs(l.slot_views) + " lds " + num(l.lds_meetings[0]) + "." +
         num(l.lds_meetings[1]) + " ud " + user_data(l.user_data) + " smp " + samplers(l.samplers) + " ws " +
         (l.wave_size ? num(*l.wave_size) : std::string("-"));
}

// The rows of a signature part as the driver hands them to the lowering when
// the container has no PSV0: the interpolation DXC's defaults give.
std::expected<std::vector<em::container::SigElement>, ShaderError> rows(const sh::Container& c, sh::FourCC fourcc,
                                                                        bool interpolated) {
  std::vector<em::container::SigElement> out;
  if (const sh::Part* part = c.part(fourcc)) {
    auto r = em::signature(part->data);
    if (!r) return std::unexpected(r.error());
    out = std::move(*r);
  }
  if (interpolated) {
    for (auto& e : out) {
      if (e.kind == 3) e.interp = 4;
      else if (e.kind == 13) e.interp = 1;
      else if (e.kind == 28) e.interp = 2;
      else if ((e.kind == 0 || e.kind == 6 || e.kind == 7) && e.comp == 9) e.interp = 2;
      else if (e.kind == 0) e.interp = 1;
      else e.interp = 0;
    }
  }
  return out;
}

// The stages of the driver apart, on the per-lane form. "panic" alone where the Rust panics.
std::string stages(std::span<const u8> data) {
  const std::string kPanic = "panic";
  const auto c = sh::Container::parse(data);
  if (!c) return "container " + c.error().message();
  const auto native = em::translated_program(*c);
  if (!native) return "program " + native.error().message();
  const auto p = sh::spill::build(*native);
  if (!p) return panicked(p.error()) ? kPanic : "build " + p.error().message();
  const auto st = sh::structure::structure(*p);
  if (!st && panicked(st.error())) return kPanic;
  const auto res = sh::resource::track(*p, native->layout, native->stage, st ? &*st : nullptr);
  if (!res) return panicked(res.error()) ? kPanic : "track " + res.error().message();
  const auto io = sio::raise(*p, *native);
  if (!io) return panicked(io.error()) ? kPanic : "raise " + io.error().message();
  std::string out = "io " + io_text(*io);
  if (!st) return out + " | structure " + st.error().message();
  const bool pixel = native->stage == sh::HwStage::Ps;
  auto inputs = rows(*c, sh::fourcc::kIsg1, pixel);
  if (!inputs) return out + " | signature " + inputs.error().message();
  auto outputs = rows(*c, sh::fourcc::kOsg1, !pixel);
  if (!outputs) return out + " | signature " + outputs.error().message();
  const lw::Parts parts{*native, *p, *st, *io, *res, std::move(*inputs), std::move(*outputs), {}, 0};
  const auto l = lw::lower(parts);
  if (!l) return panicked(l.error()) ? kPanic : out + " | lower err " + l.error().message();
  return out + " | lower " + lowered(*l);
}

int lower_cases(const char* path, u64 limit) {
  return each_line(path, limit, [&](u64 c, std::string_view line) {
    const auto [wave, data] = a_case(line);
    em::set_host_max_wave(wave);
    std::string text;
    if (!apart([&] { text = stages(data); })) text = "panic";
    std::printf("%llu %s\n", static_cast<unsigned long long>(c), text.c_str());
  });
}

// ---- program files ----

std::optional<u32> number(std::string_view s, int base, u64 most) {
  if (s.empty()) return std::nullopt;
  u64 v = 0;
  for (const char ch : s) {
    int d;
    if (ch >= '0' && ch <= '9') d = ch - '0';
    else if (ch >= 'a' && ch <= 'f') d = ch - 'a' + 10;
    else if (ch >= 'A' && ch <= 'F') d = ch - 'A' + 10;
    else return std::nullopt;
    if (d >= base) return std::nullopt;
    v = v * static_cast<u64>(base) + static_cast<u64>(d);
    if (v > most) return std::nullopt;
  }
  return static_cast<u32>(v);
}

// The program of a program file's line as stage `k`: 0 compute, 1 pixel, 2
// vertex. The stage data is made from the case's number alone.
std::optional<sh::NativeProgram> program_as(std::string_view line, usize k, u64 case_number) {
  std::string_view head = line, words;
  const usize bar = line.find(" | ");
  if (bar != std::string_view::npos) {
    head = line.substr(0, bar);
    words = line.substr(bar + 3);
  }
  const usize s1 = head.find(' ');
  if (s1 == std::string_view::npos) return std::nullopt;
  const std::string_view a = head.substr(0, s1);
  std::string_view rest = head.substr(s1 + 1);
  const usize s2 = rest.find(' ');
  const std::string_view b = rest.substr(0, s2);
  if (bar == std::string_view::npos) words = s2 == std::string_view::npos ? std::string_view{} : rest.substr(s2 + 1);
  const auto vgprs = number(b, 10, 0xFFFF);
  if (!vgprs) return std::nullopt;
  sh::NativeProgram n;
  n.wave64 = a == "1";
  n.vgprs = static_cast<u16>(*vgprs);
  for (usize i = 0; i <= words.size();) {
    usize j = words.find(' ', i);
    if (j == std::string_view::npos) j = words.size();
    if (j > i) {
      const auto w = number(words.substr(i, j - i), 16, 0xFFFF'FFFFull);
      if (!w) return std::nullopt;
      for (int byte = 0; byte < 4; ++byte) n.code.push_back(static_cast<u8>(*w >> (8 * byte)));
    }
    i = j + 1;
  }
  const u32 c = static_cast<u32>(case_number);
  if (k == 0) {
    n.stage = sh::HwStage::Cs;
    sh::ComputeIo cs;
    cs.rsrc2 = (4 + c % 13) << 1 | (c / 13 % 16) << 7 | (c / 7 % 4) << 11;
    cs.threads = {1, 1, 1};
    n.io = cs;
  } else if (k == 1) {
    n.stage = sh::HwStage::Ps;
    sh::PsIo ps;
    for (u32 at = 0; at < 4; ++at) {
      sh::PsInput in;
      in.usage = at == 3 ? static_cast<sh::Usage>(2) : sh::Usage::Generic;
      in.row = static_cast<u8>(at);
      in.mask = 0xF;
      in.attr = static_cast<u8>(at);
      in.flat = ((c >> at) & 1) != 0;
      ps.inputs.push_back(in);
    }
    ps.input_addr = ((c * 0x9E37u) >> 3) & 0xFFFF;
    n.io = std::move(ps);
  } else {
    n.stage = sh::HwStage::Vs;
    sh::VsIo vs;
    for (u32 at = 0; at < 1 + c % 3; ++at) {
      sh::VsInput in;
      in.usage = sh::Usage::Generic;
      in.row = static_cast<u8>(at);
      in.mask = static_cast<u8>(1 + (c + at) % 15);
      in.vgpr = static_cast<u8>(4 + 4 * at);
      vs.inputs.push_back(in);
    }
    for (u32 o = 0; o < c % 4; ++o) {
      sh::VsOutput out;
      out.usage = o == 2 ? sh::Usage::ClipDistance : sh::Usage::Generic;
      out.row = static_cast<u8>(1 + o);
      out.param = static_cast<u8>(o | ((c + o) % 9 == 0 ? 0x80u : 0u));
      vs.outputs.push_back(out);
    }
    n.io = std::move(vs);
  }
  return n;
}

int io_cases(const char* path, u64 limit) {
  return each_line(path, limit, [&](u64 c, std::string_view line) {
    std::string out = num(c);
    for (usize k = 0; k < 3; ++k) {
      const auto native = program_as(line, k, c);
      if (!native) {
        out += " x";
        continue;
      }
      std::string r;
      try {
        const auto p = ir::build(native->code, native->wave64, native->vgprs);
        if (!p) {
          r = panicked(p.error()) ? "panic" : "x";
        } else if (const auto io = sio::raise(*p, *native); io) {
          const std::string text = io_text(*io);
          // (in full for every eighth, else its length and hash)
          r = c % 8 == 0 ? text : num(text.size()) + ":" + xs(fnv(text));
        } else {
          r = panicked(io.error()) ? "panic" : "err " + io.error().message();
        }
      } catch (...) {
        r = "panic";
      }
      out += " | " + r;
    }
    std::printf("%s\n", out.c_str());
  });
}

std::string bits(const std::vector<bool>& v) {
  std::string out;
  for (const bool b : v) out += b ? '1' : '0';
  return out;
}
std::string opt_bits(const std::optional<std::vector<bool>>& v) { return v ? bits(*v) : "-"; }
std::string regions(const lw::Regions& v) {
  return list(v, [](const std::pair<usize, std::vector<bool>>& x) { return num(x.first) + ":" + bits(x.second); });
}
std::string opt_regions(const std::optional<lw::Regions>& v) { return v ? regions(*v) : "-"; }
template <class C>
std::string values(const C& v) {
  std::vector<u32> ids;
  for (const ir::Value x : v) ids.push_back(x.id);
  std::sort(ids.begin(), ids.end());
  return list(ids, [](u32 x) { return num(x); });
}
template <class C>
std::string sites(const C& v) {
  std::vector<std::pair<usize, usize>> s(v.begin(), v.end());
  std::sort(s.begin(), s.end());
  return list(s, [](const std::pair<usize, usize>& x) { return num(x.first) + "." + num(x.second); });
}
std::string joined(const std::vector<usize>& v) {
  std::string out;
  for (const usize x : v) {
    if (!out.empty()) out += ";";
    out += num(x);
  }
  return out;
}

// One analysis, in full for every sixteenth case, else its length and hash.
template <class F>
std::string part(u64 c, const char* name, F&& f) {
  std::string text;
  try {
    text = f();
  } catch (...) {
    return std::string(" ") + name + "=panic";
  }
  if (c % 16 == 0 || text.size() <= 20) return std::string(" ") + name + "=" + text;
  return std::string(" ") + name + "=" + num(text.size()) + ":" + xs(fnv(text));
}

std::string alike_text(const em::alike::Alike& a) {
  std::vector<std::pair<u32, usize>> def;
  for (const auto& [v, b] : a.def) def.emplace_back(v.id, b);
  std::sort(def.begin(), def.end());
  return "same" + values(a.same) + " def" +
         list(def, [](const std::pair<u32, usize>& x) { return num(x.first) + "@" + num(x.second); }) + " loops" +
         list(a.loops, [](const auto& l) { return num(l.header) + ":" + bits(l.blocks) + ":" + joined(l.exits); }) +
         " inside" + list(a.inside, [](const std::vector<usize>& v) { return joined(v); }) + " lt" +
         bits(a.left_together) + " tg" + bits(a.together) + " rg" + regions(a.regions) + " all" + bits(a.all) + " own" +
         list(a.own, [](ir::Value v) { return num(v.id); });
}

int analyses_cases(const char* path, u64 limit) {
  return each_line(path, limit, [&](u64 c, std::string_view line) {
    const auto native = program_as(line, 0, c);
    const auto skipped = [&](const char* what) {
      std::printf("%llu %s\n", static_cast<unsigned long long>(c), what);
    };
    if (!native) return skipped("x");
    const auto built = ir::build(native->code, native->wave64, native->vgprs);
    if (!built) return skipped("x");
    const auto structured = sh::structure::structure(*built);
    if (!structured) return skipped("s");
    const ir::Program& p = *built;
    const sh::structure::Structured& st = *structured;
    std::string out = num(c);
    out += part(c, "all", [&] { return opt_bits(lw::all_lane_blocks(st)); });
    out += part(c, "lane", [&] { return opt_regions(lw::lane_regions(st)); });
    out += part(c, "every", [&] { return opt_regions(lw::branch_regions(st, true)); });
    out += part(c, "branch", [&] { return opt_regions(lw::branch_regions(st, false)); });
    out += part(c, "own", [&] { return opt_bits(lw::own_loop_tests(st)); });
    out += part(c, "quad", [&] { return opt_bits(lw::quad_blocks(st)); });
    out += part(c, "esc", [&] {
      const auto e = lw::scalar_escapes(p, st);
      return e ? sites(*e) : std::string("-");
    });
    out += part(c, "local", [&] {
      const auto e = lw::wave_local(p, st);
      return e ? xs(e->first) + ":" + std::string(e->second) : std::string("ok");
    });
    constexpr const char* kReads[3] = {"lrc", "lrp", "lrv"};
    constexpr sh::HwStage kStages[3] = {sh::HwStage::Cs, sh::HwStage::Ps, sh::HwStage::Vs};
    for (usize k = 0; k < 3; ++k) {
      out += part(c, kReads[k], [&] {
        const auto r = lw::lane_reads(p, kStages[k], p.wave64);
        return num(r[0]) + "." + num(r[1]) + "." + num(r[2]);
      });
    }
    out += part(c, "mask", [&] {
      std::string m;
      for (usize b = 0; b < p.blocks.size(); ++b) {
        if (b != 0) m += "/";
        for (const ir::Inst& i : p.blocks[b].insts) m += lw::reads_mask_as_data(st, i) ? '1' : '0';
      }
      return m;
    });
    std::optional<std::vector<bool>> all;
    try {
      all = lw::all_lane_blocks(st);
    } catch (...) {
    }
    if (all) {
      out += part(c, "uniform", [&] { return values(lw::lane_uniform(p, st, *all)); });
      out += part(c, "made", [&] {
        const auto m = em::made::find(p, st, *all);
        return values(m.needed) + sites(m.compares) + sites(m.reads);
      });
    }
    out += part(c, "alike", [&] {
      const auto a = em::alike::find(p, st, {});
      return a ? alike_text(*a) : std::string("-");
    });
    out += part(c, "bits", [&] {
      const auto b = em::own_bits::find(p, st);
      return values(b.totals) + values(b.alike);
    });
    std::printf("%s\n", out.c_str());
  });
}

// ---- the Rust's shader cache ----

bool file_bytes(const std::string& path, std::vector<u8>* out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  static u8 buf[1 << 16];
  for (usize n; (n = std::fread(buf, 1, sizeof buf, f)) != 0;) out->insert(out->end(), buf, buf + n);
  std::fclose(f);
  return true;
}

u32 le32(std::span<const u8> d, usize at) {
  return u32{d[at]} | u32{d[at + 1]} << 8 | u32{d[at + 2]} << 16 | u32{d[at + 3]} << 24;
}

gpu::HostShader as_kept(const em::HostShader& s) {
  gpu::HostShader out;
  out.stage = s.stage;
  out.dxil = s.dxil;
  for (const em::UserData& u : s.user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.samplers = s.samplers;
  out.static_samplers = s.static_samplers;
  out.root_cbvs = s.root_cbvs;
  out.root_srvs = s.root_srvs;
  out.root_uavs = s.root_uavs;
  out.root_indexed_views = s.root_indexed_views;
  out.half_views = s.half_views;
  out.half_accesses = s.half_accesses;
  out.lds_meetings = s.lds_meetings;
  for (const auto& [a, b, c, d] : s.constant_reads) out.constant_reads.push_back({u32{a}, b, c, d});
  out.slot_views = s.slot_views;
  return out;
}

// See the top. The spec's lines (those of `emit key`): a line that is not
// read, the view heap's null slot, the end of the title's slots, the host's
// widest wave, the package version (not hashed since Neo patch upstream/0106),
// then the files of the Rust's `larp_shader::sources()` in its order and its
// shader_cache.rs last. The host-NVIDIA byte (upstream/0105) is this
// process's (LARP_REFDIFF_HOST_NVIDIA=1).
int cache_run(const char* file, const char* cache, const char* spec) {
  std::string text;
  if (!file_text(spec, &text)) return 2;
  std::vector<std::string> lines;
  std::string line;
  for (const char ch : text) {
    if (ch == '\n') {
      if (!line.empty()) lines.push_back(line);
      line.clear();
    } else if (ch != '\r') {
      line += ch;
    }
  }
  if (!line.empty()) lines.push_back(line);
  if (lines.size() < 6) return 2;
  const u32 heap = static_cast<u32>(std::strtoul(lines[1].c_str(), nullptr, 10));
  const u32 title = static_cast<u32>(std::strtoul(lines[2].c_str(), nullptr, 10));
  em::set_host_max_wave(static_cast<u32>(std::strtoul(lines[3].c_str(), nullptr, 10)));
  em::shader::set_view_heap_limit(heap);
  em::shader::set_view_title_limit(title);
  Blake3 build;
  for (usize i = 5; i < lines.size(); ++i) {
    std::vector<u8> source;
    if (!file_bytes(lines[i], &source)) return 2;
    build.pod(static_cast<u64>(source.size()));
    build.update(source);
  }
  build.pod(em::loop_limit());
  build.pod(heap);
  build.pod(title);
  build.pod(static_cast<u8>(em::host_uses_wave32()));
  build.pod(static_cast<u8>(em::host_nvidia()));
  for (const std::string_view name : sh::kSwitches) {
    build.update(name.data(), name.size());
    build.update("=", 1);
    if (const char* value = std::getenv(std::string(name).c_str())) build.update(value, std::strlen(value));
    build.pod(u8{0});
  }
  build.pod(em::shader_opt());
  const std::array<u8, 32> id = build.finish256();
  std::printf("build %s\n", hex(id).c_str());

  std::vector<u8> data;
  if (!file_bytes(file, &data)) return 2;
  u64 found = 0, matched = 0, differed = 0, failed = 0, absent = 0;
  for (usize at = 0; at + 0x20 <= data.size(); ++at) {
    if (std::memcmp(data.data() + at, "DXBC", 4) != 0) continue;
    const u32 total = le32(data, at + 0x18), count = le32(data, at + 0x1c);
    if (!(total > 0x20 && total < (8u << 20) && count > 0 && count < 32 && at + total <= data.size())) continue;
    const std::span<const u8> container(data.data() + at, total);
    const std::array<u8, 32> rules = em::by_hash::rules_for(container);
    const bool diagnostics = em::differs_by_diagnostics(container);
    for (const bool quad_masked : {false, true}) {
      const std::string_view name = quad_masked ? "shader-quad-mask.dxil" : "shader.dxil";
      // larp-pipeline CacheKey: id, 0, version (2), input.
      Blake3 key;
      key.update(name.data(), name.size());
      key.pod(u8{0});
      key.pod(u32{2});
      key.update(id);
      key.pod(static_cast<u8>(em::host_uses_wave32()));
      key.pod(static_cast<u8>(diagnostics));
      key.update(rules);
      key.update(container);
      const std::string h = hex(key.finish256());
      const std::string entry = h.substr(0, 2) + "/" + h.substr(2);
      std::vector<u8> kept;
      std::string result;
      if (!file_bytes(std::string(cache) + "/" + entry, &kept)) {
        ++absent;
        result = "no file";
      } else {
        std::string out;
        std::vector<u8> ours;
        bool ok = false;
        const bool ran = apart([&] {
          const Translated r = quad_masked ? em::translate_quad_masked(container) : em::translate(container);
          if (r) {
            ours = gpu::shader_cache::detail::encode(as_kept(*r));
            ok = true;
          } else {
            out = "error " + r.error().message();
          }
        });
        if (!ran) out = "error (thrown)";
        if (!ok) {
          ++failed;
          result = out;
        } else if (ours == kept) {
          ++matched;
          result = "match " + num(kept.size());
        } else {
          ++differed;
          usize d = 0;
          while (d < ours.size() && d < kept.size() && ours[d] == kept[d]) ++d;
          result = "differ at " + num(d) + " (ours " + num(ours.size()) + ", kept " + num(kept.size()) + ")";
        }
      }
      std::printf("%llu %s %s %s\n", static_cast<unsigned long long>(found), quad_masked ? "qm" : "sh", entry.c_str(),
                  result.c_str());
    }
    ++found;
    at += 3;
  }
  std::printf("containers %llu: match %llu, differ %llu, error %llu, no file %llu\n",
              static_cast<unsigned long long>(found), static_cast<unsigned long long>(matched),
              static_cast<unsigned long long>(differed), static_cast<unsigned long long>(failed),
              static_cast<unsigned long long>(absent));
  return differed == 0 && failed == 0 ? 0 : 1;
}
}  // namespace

// refdiff's modes of this file; -1: `argv` names none of them.
int lower_run(int argc, char** argv) {
  if (argc < 2) return -1;
  // LARP_REFDIFF_HOST_NVIDIA=1: lowered as on an NVIDIA host (Neo patch upstream/0105's user-data rows), as the
  // Rust harness's main does with the same variable.
  if (const char* v = std::getenv("LARP_REFDIFF_HOST_NVIDIA"); v != nullptr && std::string_view(v) == "1") {
    em::set_host_nvidia(true);
  }
  const std::string_view mode = argv[1];
  const auto limit = [&](int at) { return argc > at ? std::strtoull(argv[at], nullptr, 10) : ~0ull; };
  if (mode == "translate") {
    if (argc < 3) return 2;
    return translate_run(argv[2], limit(3), argc > 4);
  }
  if (mode == "translate-cache") {
    if (argc < 5) return 2;
    return cache_run(argv[2], argv[3], argv[4]);
  }
  if (mode == "emit" && argc >= 4) {
    const std::string_view what = argv[2];
    if (what == "lower") return lower_cases(argv[3], limit(4));
    if (what == "io") return io_cases(argv[3], limit(4));
    if (what == "analyses") return analyses_cases(argv[3], limit(4));
  }
  return -1;
}
