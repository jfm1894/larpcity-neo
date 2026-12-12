// refdiff gpu-host-cardwork (gpu-host-13): host.rs's CARD_COMPARE_WIDE and CARD_FETCH (their length, FNV-1a 64 and
// every line), fallback_fetched_mark, inflight_raise, the root signatures (root_param_constants/descriptor,
// root_signature_from_params, card_compare_root_signature, card_fetch_root_signature) on stand-in CardCalls, and
// inflight_tickets_landed over a stand-in CARD_WORK (host_cardwork.cpp) against the Rust's lines verbatim on
// stand-ins (seed 0x4057_0013). Per case one of: the mark (inflight, after, landed or none); the raise (around the
// wrap and 2^31 apart); a root signature (the compare's, the fetch's, or 0-5 parameters of each kind) with the
// serializer failing one in six, giving no blob one in six, and the device failing one in five, the serializer
// saying the description and the device the bytes' length and FNV-1a 32; the tickets landed with CARD_WORK there in
// seven of eight, its CardInflight in five of six, a table of 0-39 dwords (a third INFLIGHT_NONE, the rest about the
// mark), 0-4 brought, 0-3 plans (inflight in three of four) of 0-3 ranges (compared in three of four, some past the
// table). Never two draws in one expression.
#include "larp/gpu/host_cardwork.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace larp;
namespace ho = larp::gpu::host;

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

std::string g_said;
u32 g_ser = 0;
u32 g_cre = 0;

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}

u32 fnv32(std::span<const u8> bytes) {
  u32 h = 0x811c'9dc5u;
  for (const u8 b : bytes) {
    h ^= b;
    h *= 0x0100'0193u;
  }
  return h;
}

std::expected<std::vector<u8>, ho::WinError> stand_serialize(const D3D12_ROOT_SIGNATURE_DESC& d,
                                                            D3D_ROOT_SIGNATURE_VERSION version) {
  // The real one passes no error blob.
  std::string line = std::format("ser v{} n{} s{} {} f{} enone", static_cast<i32>(version), d.NumParameters,
                                 d.NumStaticSamplers, d.pStaticSamplers == nullptr ? "null" : "set",
                                 static_cast<i32>(d.Flags));
  std::vector<u8> bytes;
  for (u32 i = 0; i < d.NumParameters; ++i) {
    const D3D12_ROOT_PARAMETER& p = d.pParameters[i];
    u32 reg = 0, space = 0, values = 0;
    if (p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
      reg = p.Constants.ShaderRegister;
      space = p.Constants.RegisterSpace;
      values = p.Constants.Num32BitValues;
    } else {
      reg = p.Descriptor.ShaderRegister;
      space = p.Descriptor.RegisterSpace;
    }
    line += std::format(" [{} r{} s{} n{} v{}]", static_cast<i32>(p.ParameterType), reg, space, values,
                        static_cast<i32>(p.ShaderVisibility));
    for (const u32 w : {static_cast<u32>(p.ParameterType), reg, space, values, static_cast<u32>(p.ShaderVisibility)}) {
      for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<u8>(w >> (8 * b)));
    }
  }
  say(line);
  if (g_ser == 0) return bytes;
  if (g_ser == 1) return std::unexpected(ho::error_empty());
  return std::unexpected(ho::error_from_hresult(static_cast<i32>(g_ser)));
}

std::expected<ID3D12RootSignature*, ho::WinError> stand_create(ID3D12Device* device, std::span<const u8> bytes) {
  (void)device;
  say(std::format("create m0 n{} h{:08x}", bytes.size(), fnv32(bytes)));
  if (g_cre != 0) return std::unexpected(ho::error_from_hresult(static_cast<i32>(g_cre)));
  // The Rust's stand-in object holds the bytes' length.
  return reinterpret_cast<ID3D12RootSignature*>(static_cast<uptr>(bytes.size()) + 1);
}

u32 val32(Mix& m, u32 base) {
  switch (m.below(5)) {
    case 0: return static_cast<u32>(m.next());
    case 1: {
      const u32 b = m.below(16);
      return base + b - 8;
    }
    case 2: {
      const u32 b = m.below(3);
      return (base ^ 0x8000'0000u) + b - 1;
    }
    case 3: {
      const u32 b = m.below(32);
      return 0xffff'fff0u + b;
    }
    default: return m.below(40);
  }
}

u64 val64(Mix& m) {
  switch (m.below(4)) {
    case 0: return m.next();
    case 1: return m.below(50);
    case 2: {
      const u32 b = m.below(4);
      return ~u64{0} - b;
    }
    default: return m.below(1'000'000);
  }
}

std::string opt(std::optional<u64> v) { return v ? std::to_string(*v) : "-"; }

std::string result(const std::expected<ID3D12RootSignature*, ho::WinError>& r) {
  if (r) return std::format("ok {}", reinterpret_cast<uptr>(*r) - 1);
  return std::format("err {:#x}", static_cast<u32>(r.error().code()));
}

std::string text(std::string_view name, std::string_view t) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const char ch : t) {
    h ^= static_cast<u8>(ch);
    h *= 0x0000'0100'0000'01b3ull;
  }
  std::string out = std::format("{} {} {:016x}\n", name, t.size(), h);
  usize at = 0;
  while (true) {
    const usize nl = t.find('\n', at);
    out += "| ";
    out += t.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl - at);
    out += '\n';
    if (nl == std::string_view::npos) break;
    at = nl + 1;
  }
  return out;
}

std::string one_case(Mix& m, u64 c) {
  const u32 kind = m.below(8);
  std::string out = std::format("{}: k{}", c, kind);
  switch (kind) {
    case 0: {
      const bool inflight = m.below(2) == 1;
      const u64 after = val64(m);
      std::optional<u64> landed;
      if (m.below(3) != 0) landed = val64(m);
      out += std::format(" fb {} {} {} = {}", inflight ? 1 : 0, after, opt(landed),
                         ho::fallback_fetched_mark(inflight, after, landed));
      break;
    }
    case 1: {
      const u32 base = static_cast<u32>(m.next());
      const u32 landed = val32(m, base);
      const u32 k = val32(m, landed);
      out += std::format(" raise {:#x} {:#x} = {:#x}", landed, k, ho::inflight_raise(landed, k));
      break;
    }
    case 2:
    case 3: {
      const u32 which = m.below(3);
      std::vector<D3D12_ROOT_PARAMETER> params;
      if (which == 2) {
        const u32 n = m.below(6);
        for (u32 i = 0; i < n; ++i) {
          const u32 t = m.below(4);
          if (t == 0) {
            const u32 reg = m.below(4);
            const u32 values = m.below(20);
            params.push_back(ho::root_param_constants(reg, values));
          } else {
            const u32 reg = m.below(4);
            params.push_back(ho::root_param_descriptor(static_cast<D3D12_ROOT_PARAMETER_TYPE>(t + 1), reg));
          }
        }
      }
      u32 ser = 0;
      switch (m.below(6)) {
        case 0: ser = 0x8007'0057u; break;
        case 1: ser = 1; break;
        default: ser = 0; break;
      }
      const u32 cre = m.below(5) == 0 ? 0x887a'0005u : 0;
      g_ser = ser;
      g_cre = cre;
      ID3D12Device* const device = nullptr;
      std::expected<ID3D12RootSignature*, ho::WinError> r;
      if (which == 0) r = ho::card_compare_root_signature(device);
      else if (which == 1) r = ho::card_fetch_root_signature(device);
      else r = ho::root_signature_from_params(device, params);
      out += std::format(" root w{} s{:#x} c{:#x} {}", which, ser, cre, result(r));
      break;
    }
    default: {
      const bool has_work = m.below(8) != 0;
      const bool has_inflight = m.below(6) != 0;
      const u32 dwords = m.below(40);
      const u32 extra = m.below(4);
      u32 landed = 0;
      switch (m.below(3)) {
        case 0: landed = static_cast<u32>(m.next()); break;
        case 1: {
          const u32 b = m.below(32);
          landed = 0xffff'fff0u + b;
          break;
        }
        default: landed = m.below(16); break;
      }
      std::vector<u32> table{static_cast<u32>(m.next())};
      for (u32 i = 0; i < dwords; ++i) {
        u32 v = 0;
        if (m.below(3) == 0) v = ho::INFLIGHT_NONE;
        else v = val32(m, landed);
        table.push_back(v);
      }
      std::vector<ho::Brought> brought;
      const u32 nb = m.below(5);
      for (u32 i = 0; i < nb; ++i) {
        const usize offset = m.below(1000);
        const usize len = m.below(1000);
        const u64 sent = m.below(20);
        brought.push_back(ho::Brought{nullptr, offset, len, sent});
      }
      std::vector<ho::CardPlan> plans;
      const u32 np = m.below(4);
      for (u32 i = 0; i < np; ++i) {
        ho::CardPlan plan;
        plan.inflight = m.below(4) != 0;
        plan.sent_as = m.below(20);
        plan.inflight_landed = static_cast<u32>(m.next());
        const u32 nr = m.below(4);
        for (u32 j = 0; j < nr; ++j) {
          ho::CardRange r;
          r.at = m.below(dwords + 8);
          r.span.pieces = m.below(6);
          r.compared = m.below(4) != 0;
          r.span.first = m.below(100);
          r.span.skew = m.below(65536);
          r.span.from = m.below(1000);
          r.span.to = m.below(1000);
          const usize d0 = m.below(1000);
          const usize d1 = m.below(1000);
          r.declared = {d0, d1};
          plan.ranges.push_back(std::move(r));
        }
        plans.push_back(std::move(plan));
      }
      const u64 differs_bytes = u64{dwords} * 4 + extra;
      {
        ho::CardWorkSlot& slot = ho::card_work();
        const std::lock_guard lock(slot.mu);
        slot.work.reset();
        if (has_work) {
          ho::CardWork& w = slot.work.emplace();
          w.differs.size = differs_bytes;
          if (has_inflight) {
            ho::CardInflight& i = w.inflight.emplace();
            i.table.mapping = reinterpret_cast<usize>(table.data());
            i.table.size = table.size() * 4;
            i.fetched.size = 16;
            i.landed = landed;
            i.brought = std::move(brought);
          }
        }
      }
      std::vector<const ho::CardPlan*> refs;
      for (const ho::CardPlan& p : plans) refs.push_back(&p);
      ho::inflight_tickets_landed(refs);
      out += std::format(" it w{} i{} d{}+{} p{}", has_work ? 1 : 0, has_inflight ? 1 : 0, dwords, extra, plans.size());
      std::optional<ho::CardWork> work;
      {
        ho::CardWorkSlot& slot = ho::card_work();
        const std::lock_guard lock(slot.mu);
        work = std::move(slot.work);
        slot.work.reset();
      }
      if (work && work->inflight) {
        out += std::format(" landed {:#x}->{:#x} kept", landed, work->inflight->landed);
        for (const ho::Brought& b : work->inflight->brought) out += std::format(" {}+{}@{}", b.offset, b.len, b.sent);
      } else {
        out += " none";
      }
      break;
    }
  }
  out += '\n';
  out += g_said;
  g_said.clear();
  return out;
}

int cases(u64 n) {
  const ho::CardCalls saved = ho::card_calls();
  ho::CardCalls calls;
  calls.serialize = stand_serialize;
  calls.create_root_signature = stand_create;
  ho::set_card_calls(calls);
  Mix m{0x4057'0013ull};
  std::string out = text("CARD_COMPARE_WIDE", ho::kCardCompareWide);
  out += text("CARD_FETCH", ho::kCardFetch);
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  ho::set_card_calls(saved);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_cardwork_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-cardwork") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
