// host.rs's Gone and the LET_GO diagnostics (larp-gpu host.rs at 06c7b857, 1360-1576); see gpu/host_gone.h.
#include "larp/gpu/host_gone.h"

#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "larp/gpu/host_retire.h"

namespace larp::gpu::host {

namespace {

GoneCalls& table() {
  static GoneCalls calls = detail::real_gone_calls();
  return calls;
}

const GoneCalls& calls() { return table(); }

void say(Level level, std::string_view text) {
  if (calls().log) calls().log(level, text);
}

// A &str's Debug: quoted, with `"` and `\` escaped (the texts said here have no other characters to escape).
std::string debug_str(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  out += '"';
  return out;
}

u64 frame_now() { return calls().frame ? calls().frame() : 0; }

// Gone: a minimal COM object whose first field is the table of IUnknown's three methods.
struct Gone {
  const GoneMethods* methods;
  std::atomic<u32> refs;
  const char* what;
  std::string shape;
  // The object, as LET_GO has it.
  usize object;
};

i32 gone_query(void* self, const Guid* iid, void** out);
u32 gone_add_ref(void* self);
u32 gone_release(void* self);

constexpr GoneMethods kGoneMethods{&gone_query, &gone_add_ref, &gone_release};

// LET_GO: the host textures a held slot's null let go of, by address, with what was said of each; LET_GO_N its size.
std::mutex g_let_go_mu;
std::optional<std::unordered_map<usize, std::string>> g_let_go;
std::atomic<usize> g_let_go_n{0};
// let_go_at_null's LOOKS (frame, walks) and SAID; shown_after_let_go's SAID.
std::mutex g_looks_mu;
std::pair<u64, u64> g_looks{std::numeric_limits<u64>::max(), 0};
std::atomic<u64> g_let_go_said{0};
std::atomic<u64> g_shown_said{0};

i32 gone_query(void* self, const Guid* iid, void** out) {
  if (out == nullptr) return kEPointer;
  if (iid != nullptr && *iid == kIidUnknown) {
    gone_add_ref(self);
    *out = self;
    return kSOk;
  }
  *out = nullptr;
  return kENoInterface;
}

u32 gone_add_ref(void* self) {
  return static_cast<Gone*>(self)->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}

u32 gone_release(void* self) {
  const u32 left = static_cast<Gone*>(self)->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
  if (left == 0) {
    // The last reference: made by gone_attach_as.
    const std::unique_ptr<Gone> gone(static_cast<Gone*>(self));
    const std::string_view what = gone->what;
    if (what == kShowsWhat) {
      if (calls().shows_gone) calls().shows_gone(gone->object, gone->shape);
      return left;
    }
    say(Level::Debug, std::format("noted host objects: one gone, {} what={}", gone->shape, debug_str(what)));
    if (what == kLetGoWhat) {
      const std::lock_guard lock(g_let_go_mu);
      if (g_let_go) {
        g_let_go->erase(gone->object);
        g_let_go_n.store(g_let_go->size(), std::memory_order_relaxed);
      }
    }
  }
  return left;
}

std::string first_text(const std::vector<u32>& first) {
  std::string s = "[";
  for (usize i = 0; i < first.size(); ++i) s += std::format("{}{}", i == 0 ? "" : ", ", first[i]);
  return s + "]";
}

}  // namespace

const GoneCalls& gone_calls() noexcept { return table(); }

void set_gone_calls(const GoneCalls& c) { table() = c; }

void detail::gone_reset_for_tests() {
  {
    const std::lock_guard lock(g_let_go_mu);
    g_let_go.reset();
    g_let_go_n.store(0, std::memory_order_relaxed);
  }
  {
    const std::lock_guard lock(g_looks_mu);
    g_looks = {std::numeric_limits<u64>::max(), 0};
  }
  g_let_go_said.store(0, std::memory_order_relaxed);
  g_shown_said.store(0, std::memory_order_relaxed);
}

void gone_attach(ID3D12Resource* object, const char* what, std::string shape) {
  gone_attach_as(object, kGoneKey, what, std::move(shape));
}

void gone_attach_as(ID3D12Resource* object, const Guid& key, const char* what, std::string shape) {
  auto* gone = new Gone{&kGoneMethods, 1, what, std::move(shape), reinterpret_cast<usize>(object)};
  // The IUnknown made here owns the reference it was made with; the host takes one of its own.
  std::expected<void, WinError> set{};
  if (calls().set_private_data_interface) set = calls().set_private_data_interface(object, key, gone);
  if (!set) {
    say(Level::Warn, std::format("noted host objects: one takes no private data; its end is not said error={} what={}",
                                 error_text(set.error()), debug_str(what)));
  }
  gone_release(gone);
}

usize let_go_count() noexcept { return g_let_go_n.load(std::memory_order_relaxed); }

void watch_shown(ID3D12Resource* object, std::string shape) {
  gone_attach_as(object, kShownKey, kShowsWhat.data(), std::move(shape));
}

void let_go_at_null(ID3D12Resource* texture, u32 slot, u64 handle, std::string_view showed,
                    std::function<std::pair<usize, std::vector<u32>>()> others) {
  // The walks of the heap a frame, and the lines since the start.
  constexpr u64 kLetGoLooks = 8;
  constexpr u64 kLetGoSaid = 4000;
  const usize raw = reinterpret_cast<usize>(texture);
  const u64 frame = frame_now();
  // (The slot's reference and the caller's.)
  const u32 refs = calls().references ? calls().references(texture) : 0;
  const u32 beside = refs > 2 ? refs - 2 : 0;
  const GoneShape d = calls().desc ? calls().desc(texture) : GoneShape{};
  const std::string shape = std::format("{}x{}x{} levels={} format={} flags={:#x}", d.width, d.height,
                                        d.depth_or_array_size, d.mip_levels, d.format, static_cast<u32>(d.flags));
  std::string slots;
  if (beside == 0) {
    slots = "none looked for";
  } else {
    bool look = false;
    {
      const std::lock_guard lock(g_looks_mu);
      if (g_looks.first != frame) g_looks = {frame, 0};
      g_looks.second += 1;
      look = g_looks.second <= kLetGoLooks;
    }
    if (look) {
      auto [n, first] = others ? others() : std::pair<usize, std::vector<u32>>{};
      slots = std::format("{} {}", n, first_text(first));
    } else {
      slots = "not looked for (the frame's walks are spent)";
    }
  }
  const std::string said = std::format(
      "slot {} at {:#x}, frame {}, {}, object {:#x}; it showed {}; references beside the slot's {} (other slots of the "
      "heap, lists, staged views, the texture's owner); other slots that keep it: {}",
      slot, handle, frame, shape, raw, showed, beside, slots);
  bool first = false;
  {
    const std::lock_guard lock(g_let_go_mu);
    if (!g_let_go) g_let_go.emplace();
    auto [it, fresh] = g_let_go->insert_or_assign(raw, said);
    first = fresh;
    g_let_go_n.store(g_let_go->size(), std::memory_order_relaxed);
  }
  if (g_let_go_said.fetch_add(1, std::memory_order_relaxed) < kLetGoSaid) {
    say(Level::Trace, std::format("freed view slots: a held slot's null lets go of a host texture{}: {}",
                                  first ? "" : " (let go by another such null before)", said));
  }
  if (first) {
    if (calls().name) {
      calls().name(texture, [&] { return std::format("let go at null: slot {} frame {} {}", slot, frame, shape); });
    }
    gone_attach_as(texture, kLetGoKey, kLetGoWhat.data(), said);
  }
}

void shown_after_let_go(ID3D12Resource* texture, u32 slot, std::string_view by) {
  if (g_let_go_n.load(std::memory_order_relaxed) == 0) return;
  const std::lock_guard lock(g_let_go_mu);
  if (!g_let_go) return;
  const auto it = g_let_go->find(reinterpret_cast<usize>(texture));
  if (it != g_let_go->end() && g_shown_said.fetch_add(1, std::memory_order_relaxed) < 400) {
    say(Level::Debug,
        std::format("freed view slots: slot {} is made ({}) of a host texture a held slot's null let go of (frame {}): {}",
                    slot, by, frame_now(), it->second));
  }
}

void fill_gone_hooks() {
  GoneHooks& hooks = gone_hooks();
  hooks.attach = [](ID3D12Resource* object, const char* what, std::string shape) {
    gone_attach(object, what, std::move(shape));
  };
  hooks.watch_shown = [](ID3D12Resource* object, std::string shape) { watch_shown(object, std::move(shape)); };
  hooks.let_go_at_null = [](ID3D12Resource* texture, u32 slot, u64 handle, std::string_view showed,
                            std::function<std::pair<usize, std::vector<u32>>()> others) {
    let_go_at_null(texture, slot, handle, showed, std::move(others));
  };
  hooks.shown_after_let_go = [](ID3D12Resource* texture, u32 slot, std::string_view by) {
    shown_after_let_go(texture, slot, by);
  };
}

}  // namespace larp::gpu::host
