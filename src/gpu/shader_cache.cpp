#include "larp/gpu/shader_cache.h"

#include <atomic>
#include <cstring>
#include <mutex>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/pipeline/cache.h"

namespace larp::gpu::shader_cache {
namespace {

using Cache = larp::pipeline::Cache;

TranslatorHooks g_hooks;

struct State {
  std::mutex mu;
  std::optional<Cache> cache;
};
State& state() {
  static State& s = *new State;
  return s;
}
std::atomic<u64> g_hits{0}, g_misses{0};

constexpr std::string_view kMagic = "VSH1";
constexpr std::array<shader::HwStage, 8> kStageOrder = {
    shader::HwStage::Ls, shader::HwStage::Hs, shader::HwStage::Es, shader::HwStage::Gs,
    shader::HwStage::Vs, shader::HwStage::Ps, shader::HwStage::Ms, shader::HwStage::Cs,
};

// The Rust's RootType as the entry numbers it: the six named kinds 0 to 5
// (raw 0, 1, 3, 4, 5, 6), and Other(x) as 6 + x.
u32 root_code(shader::RootType r) {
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
shader::RootType root_type(u32 code) {
  static constexpr std::array<u32, 6> kRaw = {0, 1, 3, 4, 5, 6};
  return static_cast<shader::RootType>(code < 6 ? kRaw[code] : code - 6);
}

Translation direct(std::string_view id, std::span<const u8> container) {
  const auto translate = id == kQuadConverter ? g_hooks.translate_quad_masked : g_hooks.translate;
  if (translate == nullptr) return std::unexpected(std::string("no translator is installed"));
  return translate(container);
}

// The cache entry's converter: the build, host wave mode, diagnostics mark,
// rules and container in (kKeyed bytes before the container), the encoded
// translation out. `ran` tells a miss from a hit.
struct Translate final : larp::pipeline::Converter {
  std::string_view name;
  mutable std::atomic<bool> ran{false};
  mutable std::string error;
  explicit Translate(std::string_view id) : name(id) {}
  std::string_view id() const noexcept override { return name; }
  u32 version() const noexcept override { return kVersion; }
  Result<std::vector<u8>> convert(std::span<const u8> input) const noexcept override {
    ran.store(true, std::memory_order_relaxed);
    auto translated = direct(name, input.subspan(kKeyed));
    if (!translated) {
      error = std::move(translated.error());
      return err(Errc::Unsupported);
    }
    LARP_ZONE("shader cache: encode");
    return detail::encode(*translated);
  }
};

Translation cached(const Cache& cache, std::string_view id, const std::array<u8, 32>& build, bool wave32,
                   bool diagnostics, const std::array<u8, 32>& rules, std::span<const u8> container) {
  std::vector<u8> input;
  input.reserve(kKeyed + container.size());
  input.insert(input.end(), build.begin(), build.end());
  input.push_back(wave32 ? 1 : 0);
  input.push_back(diagnostics ? 1 : 0);
  input.insert(input.end(), rules.begin(), rules.end());
  input.insert(input.end(), container.begin(), container.end());
  const Translate converter(id);
  for (int tries = 0; tries < 2; ++tries) {
    const auto path = cache.get_or_convert(converter, input);
    if (!path) {
      // (the Rust's `{e:#}`: the converter and its version, then the cause)
      if (!converter.error.empty())
        return std::unexpected("converter " + std::string(id) + " v" + std::to_string(kVersion) + ": " +
                               converter.error);
      return std::unexpected("shader cache: " + std::string(errc_text(path.error().code)) + " (os error " +
                             std::to_string(path.error().hr) + ")");
    }
    std::optional<HostShader> read;
    {
      LARP_ZONE("shader cache: read");
      if (const auto file = MappedFile::open_read(*path)) read = detail::decode(file->bytes());
    }
    if (read) {
      const bool ran = converter.ran.load(std::memory_order_relaxed);
      (ran ? g_misses : g_hits).fetch_add(1, std::memory_order_relaxed);
      LARP_LOG(Trace, "gpu", "shader cache: an entry", log_arg("path", path->string()),
               log_arg("translated_and_cached", ran));
      return std::move(*read);
    }
    LARP_LOG(Debug, "gpu", "shader cache: entry unreadable, translated again", log_arg("path", path->string()));
    std::error_code ec;
    std::filesystem::remove(*path, ec);
  }
  g_misses.fetch_add(1, std::memory_order_relaxed);
  return direct(id, container);
}

Translation translation(std::span<const u8> container, std::string_view id) {
  State& s = state();
  std::optional<Cache> cache;
  {
    std::lock_guard lock(s.mu);
    cache = s.cache;
  }
  std::array<u8, 32> build{};
  if (cache && (g_hooks.build == nullptr || g_hooks.rules_for == nullptr || !g_hooks.build(&build))) {
    LARP_LOG_ONCE(Warn, "gpu",
                  "shader cache: the translator does not say what it is, every shader is translated afresh");
    cache.reset();
  }
  if (!cache) return direct(id, container);
  const bool wave32 = g_hooks.host_uses_wave32 != nullptr && g_hooks.host_uses_wave32();
  const bool diagnostics = g_hooks.differs_by_diagnostics != nullptr && g_hooks.differs_by_diagnostics(container);
  return cached(*cache, id, build, wave32, diagnostics, g_hooks.rules_for(container), container);
}

void word(std::vector<u8>& out, u32 v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>(v >> (8 * i)));
}
u32 bits_of(f32 v) {
  u32 bits;
  std::memcpy(&bits, &v, 4);
  return bits;
}
f32 float_of(u32 bits) {
  f32 v;
  std::memcpy(&v, &bits, 4);
  return v;
}

struct Reader {
  std::span<const u8> rest;
  bool ok = true;
  std::span<const u8> take(usize n) {
    if (!ok || n > rest.size()) {
      ok = false;
      return {};
    }
    const auto head = rest.first(n);
    rest = rest.subspan(n);
    return head;
  }
  u32 word() {
    const auto b = take(4);
    if (!ok) return 0;
    u32 v;
    std::memcpy(&v, b.data(), 4);
    return v;
  }
  std::vector<u8> list() {
    const u32 n = word();
    const auto b = take(n);
    return {b.begin(), b.end()};
  }
  // A word that must fit a byte.
  u8 byte_word() {
    const u32 v = word();
    if (v > 0xff) ok = false;
    return static_cast<u8>(v);
  }
};

}  // namespace

void set_translator_hooks(const TranslatorHooks& hooks) noexcept { g_hooks = hooks; }
const TranslatorHooks& translator_hooks() noexcept { return g_hooks; }

void use_shader_cache(Path dir) {
  auto cache = Cache::open(std::move(dir));
  if (!cache) {
    LARP_LOG(Warn, "gpu", "shader cache: cannot be opened, every shader is translated afresh",
             log_arg("error", errc_text(cache.error().code)));
    return;
  }
  State& s = state();
  std::lock_guard lock(s.mu);
  if (!s.cache) s.cache = std::move(*cache);
}

std::pair<u64, u64> counts() noexcept {
  return {g_hits.load(std::memory_order_relaxed), g_misses.load(std::memory_order_relaxed)};
}

Translation host_shader(std::span<const u8> container) { return translation(container, kConverter); }

Translation host_shader_quad_masked(std::span<const u8> container) { return translation(container, kQuadConverter); }

namespace detail {

std::vector<u8> encode(const HostShader& s) {
  std::vector<u8> out(kMagic.begin(), kMagic.end());
  const auto stage = std::ranges::find(kStageOrder, s.stage);
  word(out, stage == kStageOrder.end() ? 0 : static_cast<u32>(stage - kStageOrder.begin()));
  word(out, static_cast<u32>(s.dxil.size()));
  out.insert(out.end(), s.dxil.begin(), s.dxil.end());
  word(out, static_cast<u32>(s.user_data.size()));
  for (const UserData& u : s.user_data)
    for (const u32 v : {u.index, u32{u.slot}, root_code(u.root), u.dword}) word(out, v);
  word(out, static_cast<u32>(s.samplers.size()));
  for (const auto& sampler : s.samplers)
    for (const u32 v : sampler) word(out, v);
  word(out, static_cast<u32>(s.static_samplers.size()));
  for (const auto& t : s.static_samplers)
    for (const u32 v : {t.filter, t.address[0], t.address[1], t.address[2], bits_of(t.mip_lod_bias), t.max_anisotropy,
                        t.comparison, t.border, bits_of(t.min_lod), bits_of(t.max_lod)})
      word(out, v);
  for (const auto* slots : {&s.root_cbvs, &s.root_srvs, &s.root_uavs}) {
    word(out, static_cast<u32>(slots->size()));
    out.insert(out.end(), slots->begin(), slots->end());
  }
  word(out, static_cast<u32>(s.root_indexed_views.size()));
  for (const auto& view : s.root_indexed_views)
    for (const u32 v : {u32{view.table_slot}, u32{view.constant_slot}, view.constant_dword, view.byte_offset,
                        u32{view.shift}})
      word(out, v);
  word(out, static_cast<u32>(s.half_views.size()));
  for (const auto& [slot, dword] : s.half_views) {
    word(out, slot);
    word(out, dword);
  }
  word(out, s.half_accesses);
  for (const u32 n : s.lds_meetings) word(out, n);
  word(out, static_cast<u32>(s.constant_reads.size()));
  for (const auto& read : s.constant_reads)
    for (const u32 v : read) word(out, v);
  word(out, static_cast<u32>(s.table_cbvs.size()));
  for (const auto& v : s.table_cbvs)
    for (const u32 field : {u32{v.slot}, v.dword, v.end, v.computed}) word(out, field);
  word(out, static_cast<u32>(s.slot_views.size()));
  for (const auto& [slot, entry] : s.slot_views) {
    word(out, slot);
    word(out, entry);
  }
  return out;
}

std::optional<HostShader> decode(std::span<const u8> bytes) {
  Reader r{bytes};
  const auto magic = r.take(4);
  if (!r.ok || std::memcmp(magic.data(), kMagic.data(), 4) != 0) return std::nullopt;
  HostShader s;
  const u32 stage = r.word();
  if (!r.ok || stage >= kStageOrder.size()) return std::nullopt;
  s.stage = kStageOrder[stage];
  s.dxil = r.list();
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    UserData u;
    u.index = r.word();
    u.slot = r.byte_word();
    u.root = root_type(r.word());
    u.dword = r.word();
    if (r.ok) s.user_data.push_back(u);
  }
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    std::array<u32, 4> sampler{};
    for (u32& v : sampler) v = r.word();
    if (r.ok) s.samplers.push_back(sampler);
  }
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    shader::emit::StaticSampler t;
    t.filter = r.word();
    for (u32& v : t.address) v = r.word();
    t.mip_lod_bias = float_of(r.word());
    t.max_anisotropy = r.word();
    t.comparison = r.word();
    t.border = r.word();
    t.min_lod = float_of(r.word());
    t.max_lod = float_of(r.word());
    if (r.ok) s.static_samplers.push_back(t);
  }
  s.root_cbvs = r.list();
  s.root_srvs = r.list();
  s.root_uavs = r.list();
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    shader::resource::RootIndexedView view;
    view.table_slot = r.byte_word();
    view.constant_slot = r.byte_word();
    view.constant_dword = r.word();
    view.byte_offset = r.word();
    view.shift = r.byte_word();
    if (view.shift >= 32) r.ok = false;
    if (r.ok) s.root_indexed_views.push_back(view);
  }
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    const u8 slot = r.byte_word();
    const u32 dword = r.word();
    if (r.ok) s.half_views.emplace_back(slot, dword);
  }
  s.half_accesses = r.word();
  for (u32& n : s.lds_meetings) n = r.word();
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    std::array<u32, 4> read{};
    read[0] = r.byte_word();
    for (usize i = 1; i < 4; ++i) read[i] = r.word();
    if (r.ok) s.constant_reads.push_back(read);
  }
  const u32 count = r.word();
  if (count > shader::resource::kTableCbvLimit) return std::nullopt;
  for (u32 i = 0; r.ok && i < count; ++i) {
    shader::resource::TableCbv v{r.byte_word(), r.word(), r.word(), r.word()};
    if (v.end > shader::resource::kTableCbvBytes || (v.end == 0 && v.computed == 0)) return std::nullopt;
    s.table_cbvs.push_back(v);
  }
  for (u32 n = r.word(); r.ok && n > 0; --n) {
    const u8 slot = r.byte_word();
    const u32 entry = r.word();
    if (r.ok) s.slot_views.emplace_back(slot, entry);
  }
  if (!r.ok || !r.rest.empty()) return std::nullopt;
  return s;
}

void reset() {
  State& s = state();
  std::lock_guard lock(s.mu);
  s.cache.reset();
}

}  // namespace detail

}  // namespace larp::gpu::shader_cache
