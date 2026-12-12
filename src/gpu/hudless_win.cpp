#include "larp/gpu/hudless.h"

#include <windows.h>
#include <d3d12.h>

#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/barriers.h"

namespace larp::gpu::hudless {
namespace {

constexpr std::string_view kModule = "larp_gpu::hudless";

HudlessHooks g_hooks;

std::atomic<bool> g_off{false};
std::atomic<bool> g_checked{false};

// The host textures of the last presents (their addresses): the textures the
// title presents (it has two, in turn).
std::array<std::atomic<usize>, 4> g_shown{};
std::atomic<u32> g_shown_next{0};

// A copy of a presented texture taken in front of the interface composite.
struct Copied {
  u64 id = 0;
  // The host texture copied (its address).
  usize target = 0;
  // A reference of this entry's.
  ID3D12Resource* texture = nullptr;

  Copied(u64 i, usize t, ID3D12Resource* owned) noexcept : id(i), target(t), texture(owned) {}
  Copied(Copied&& o) noexcept : id(o.id), target(o.target), texture(std::exchange(o.texture, nullptr)) {}
  Copied& operator=(Copied&& o) noexcept {
    if (this != &o) {
      if (texture != nullptr) texture->Release();
      id = o.id;
      target = o.target;
      texture = std::exchange(o.texture, nullptr);
    }
    return *this;
  }
  ~Copied() {
    if (texture != nullptr) texture->Release();
  }
};

// The copies recorded in lists not submitted yet, and those submitted and not
// presented yet, in submission order.
std::mutex g_pending_lock;
std::vector<Copied> g_pending;
std::mutex g_submitted_lock;
std::vector<Copied> g_submitted;
std::atomic<u64> g_next_id{0};

// The textures the copies go to in turn (a present reads one while later
// lists may already be recorded), with their size and format.
struct HudlessTextures {
  std::array<u32, 2> size{};
  u32 format = 0;
  std::array<ID3D12Resource*, 4> textures{};
};
std::mutex g_textures_lock;
std::optional<HudlessTextures> g_textures;

std::array<std::atomic<u64>, 7> g_counts{};
constexpr usize kCopies = 0, kTagged = 1, kMissing = 2, kComposites = 3, kAgain = 4, kOthers = 5, kBusy = 6;

std::mutex g_seen_lock;
std::vector<usize> g_seen;
std::atomic<bool> g_said_subresources{false};
std::atomic<bool> g_said_format{false};
std::atomic<bool> g_said_first{false};

std::mutex g_report_lock;
std::optional<std::chrono::steady_clock::time_point> g_report;

void let_go(HudlessTextures& t) {
  for (ID3D12Resource*& r : t.textures)
    if (r != nullptr) {
      r->Release();
      r = nullptr;
    }
}

// One of the four textures the colour without the interface is copied to
// (the first of them, from `id` on, that no pending or submitted copy still
// names), made like `target` in the swap chain's format; null if `target` is
// no plain 2D texture of a format that is shown, or all four are in use. A
// reference the caller owns.
ID3D12Resource* hudless_texture(ID3D12Resource* target, u64 id) {
  const D3D12_RESOURCE_DESC desc = target->GetDesc();
  const bool plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1 &&
                     desc.MipLevels == 1 && desc.SampleDesc.Count == 1;
  std::optional<u32> format;
  if (g_hooks.host_swap_format != nullptr) format = g_hooks.host_swap_format(static_cast<u32>(desc.Format));
  if (!plain) format.reset();
  if (!format) {
    if (!g_said_format.exchange(true, std::memory_order_relaxed))
      log_text(Level::Warn, kModule,
               std::format("frame generation: the presented texture cannot be copied for the colour without the "
                           "interface; none is tagged (said once) format={} levels={} samples={}",
                           static_cast<i32>(desc.Format), desc.MipLevels, desc.SampleDesc.Count));
    return nullptr;
  }
  const std::array<u32, 2> size = {static_cast<u32>(desc.Width), desc.Height};
  const std::lock_guard slot(g_textures_lock);
  if (!g_textures || g_textures->size != size || g_textures->format != *format) {
    D3D12_RESOURCE_DESC ours = desc;
    ours.Format = static_cast<DXGI_FORMAT>(*format);
    ours.Flags = D3D12_RESOURCE_FLAG_NONE;
    ours.Alignment = 0;
    HudlessTextures made;
    made.size = size;
    made.format = *format;
    for (ID3D12Resource*& t : made.textures) {
      t = g_hooks.dlssfg_texture != nullptr
              ? g_hooks.dlssfg_texture(&ours, static_cast<u32>(D3D12_RESOURCE_STATE_COPY_DEST))
              : nullptr;
      if (t == nullptr) {
        let_go(made);
        return nullptr;
      }
    }
    if (g_textures) let_go(*g_textures);
    g_textures = made;
  }
  const auto& textures = g_textures->textures;
  // A texture a copy still to be presented names is not written over.
  {
    const std::lock_guard pending(g_pending_lock);
    const std::lock_guard submitted(g_submitted_lock);
    const auto busy = [&](ID3D12Resource* t) {
      for (const Copied& c : g_pending)
        if (c.texture == t) return true;
      for (const Copied& c : g_submitted)
        if (c.texture == t) return true;
      return false;
    };
    for (usize i = 0; i < 4; ++i) {
      const usize pick = (static_cast<usize>(id) + i) % 4;
      if (!busy(textures[pick])) {
        textures[pick]->AddRef();
        return textures[pick];
      }
    }
  }
  g_counts[kBusy].fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

}  // namespace

void set_hudless_hooks(const HudlessHooks& hooks) noexcept { g_hooks = hooks; }
HudlessHooks hudless_hooks() noexcept { return g_hooks; }

bool wanted() {
  if (!g_checked.load(std::memory_order_relaxed)) {
    const auto value = env::var(L"LARP_FG_HUDLESS");
    const bool off = detail::switched_off(value ? std::optional<std::string_view>(*value) : std::nullopt);
    g_off.store(off, std::memory_order_relaxed);
    g_checked.store(true, std::memory_order_relaxed);
    if (off) log_text(Level::Info, kModule, "hudless: LARP_FG_HUDLESS=0, interface capture off");
  }
  return !g_off.load(std::memory_order_relaxed) && g_hooks.dlssfg_generated_each != nullptr &&
         g_hooks.dlssfg_generated_each() != 0;
}

void before_target_draw(const list::HostList* host_list, object::This target, const pipeline::HostPipeline& pipeline,
                        bool triangle) {
  ID3D12Resource* const texture = resource::host_resource(target);
  if (texture == nullptr) return;
  const usize shown = reinterpret_cast<usize>(texture);
  bool presented_one = false;
  for (const auto& s : g_shown) presented_one = presented_one || s.load(std::memory_order_relaxed) == shown;
  if (!presented_one) return;
  const u64 recorded = g_hooks.host_list_hudless != nullptr ? g_hooks.host_list_hudless(host_list) : 0;
  const bool composite = triangle && detail::is_composite(pipeline);
  if (!composite) {
    g_counts[kOthers].fetch_add(1, std::memory_order_relaxed);
    const usize key = reinterpret_cast<usize>(&pipeline);
    const std::lock_guard seen(g_seen_lock);
    bool known = false;
    for (const usize k : g_seen) known = known || k == key;
    if (!known && g_seen.size() < 24) {
      g_seen.push_back(key);
      std::string hashes = "[";
      for (const auto& s : pipeline.stages) {
        if (hashes.size() > 1) hashes += ", ";
        hashes += '"';
        hashes += s.shader->hash;
        hashes += '"';
      }
      hashes += ']';
      log_text(Level::Info, kModule,
               std::format("frame generation: this pipeline draws into the texture the title presents (the scene's "
                           "composite does; an interface drawn here before the interface composite would be in the "
                           "colour without the interface) pipeline={} state={} triangle={} hashes={} "
                           "after_the_copy_in_its_list={}",
                           pipeline.name, pipeline.state, triangle, hashes, recorded != 0));
    }
    return;
  }
  g_counts[kComposites].fetch_add(1, std::memory_order_relaxed);
  if (recorded != 0) {
    g_counts[kAgain].fetch_add(1, std::memory_order_relaxed);
    return;
  }
  const u64 id = g_next_id.fetch_add(1, std::memory_order_relaxed) + 1;
  // The target's host copy and the layout it is in at this point of the
  // list's recording: the copy's barriers bracket from and back to it.
  const std::shared_ptr<resource::HostTexture> host_texture = resource::host_copy(target);
  if (host_texture == nullptr) return;
  std::optional<u32> layout;
  if (g_hooks.host_list_layout_now != nullptr) layout = g_hooks.host_list_layout_now(host_list, *host_texture);
  if (!layout) {
    if (!g_said_subresources.exchange(true, std::memory_order_relaxed))
      log_text(Level::Warn, kModule,
               "frame generation: the presented texture has more than one subresource; no colour without the "
               "interface is copied for it (said once)");
    return;
  }
  ID3D12Resource* const copy = hudless_texture(texture, id);
  if (copy == nullptr) return;
  if (g_hooks.cardzones_own != nullptr) g_hooks.cardzones_own(host_list, kCardCopy);
  // To a layout that holds the copy's read, the copy, back to the layout the
  // draw's own preparation finds it in.
  const auto around = barriers::around(texture, barriers::kWhole, *layout, barriers::kAccessCopySource);
  ID3D12GraphicsCommandList* const commands =
      g_hooks.host_list_commands != nullptr ? g_hooks.host_list_commands(host_list) : nullptr;
  if (commands != nullptr) {
    barriers::record_textures(commands, {&around[0], 1});
    // An open list; the source is in a copy-source layout in it, ours is a
    // copy's destination; same size, one level, formats of one family.
    commands->CopyResource(copy, texture);
    barriers::record_textures(commands, {&around[1], 1});
  }
  if (g_hooks.host_list_keep != nullptr) g_hooks.host_list_keep(host_list, copy);
  // The host copy outlives the title's release of its resource until the
  // list has run.
  if (g_hooks.host_list_hold != nullptr) g_hooks.host_list_hold(host_list, host_texture);
  {
    const std::lock_guard pending(g_pending_lock);
    std::erase_if(g_pending, [id](const Copied& c) { return (id >= c.id ? id - c.id : 0) >= 16; });
    g_pending.emplace_back(id, shown, copy);
  }
  if (g_hooks.host_list_mark_hudless != nullptr) g_hooks.host_list_mark_hudless(host_list, id);
  g_counts[kCopies].fetch_add(1, std::memory_order_relaxed);
  if (!g_said_first.exchange(true, std::memory_order_relaxed)) {
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    log_text(Level::Info, kModule,
             std::format("frame generation: the colour without the interface is copied in front of the title's "
                         "interface composite (first time) width={} height={} format={} pipeline={} state={}",
                         desc.Width, desc.Height, static_cast<i32>(desc.Format), pipeline.name, pipeline.state));
  }
}

void submitted(u64 id) {
  if (id == 0) return;
  std::optional<Copied> copied;
  {
    const std::lock_guard pending(g_pending_lock);
    for (usize i = 0; i < g_pending.size(); ++i)
      if (g_pending[i].id == id) {
        // swap_remove
        copied.emplace(std::move(g_pending[i]));
        if (i + 1 != g_pending.size()) g_pending[i] = std::move(g_pending.back());
        g_pending.pop_back();
        break;
      }
  }
  if (copied) {
    const std::lock_guard submitted_lock(g_submitted_lock);
    if (g_submitted.size() >= 8) g_submitted.erase(g_submitted.begin());
    g_submitted.push_back(std::move(*copied));
  }
}

ID3D12Resource* presented(ID3D12Resource* shown) {
  const usize shown_addr = reinterpret_cast<usize>(shown);
  bool known = false;
  for (const auto& s : g_shown) known = known || s.load(std::memory_order_relaxed) == shown_addr;
  if (!known)
    g_shown[g_shown_next.fetch_add(1, std::memory_order_relaxed) % g_shown.size()].store(shown_addr,
                                                                                         std::memory_order_relaxed);
  ID3D12Resource* first = nullptr;
  {
    const std::lock_guard submitted_lock(g_submitted_lock);
    for (usize i = 0; i < g_submitted.size(); ++i)
      if (g_submitted[i].target == shown_addr) {
        first = std::exchange(g_submitted[i].texture, nullptr);
        g_submitted.erase(g_submitted.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    std::erase_if(g_submitted, [shown_addr](const Copied& c) { return c.target == shown_addr; });
    if (first != nullptr)
      g_counts[kTagged].fetch_add(1, std::memory_order_relaxed);
    else if (wanted())
      g_counts[kMissing].fetch_add(1, std::memory_order_relaxed);
    // Every ten seconds: where the copies stand.
    bool report = false;
    {
      const std::lock_guard report_lock(g_report_lock);
      const auto now = std::chrono::steady_clock::now();
      if (!g_report || now - *g_report >= std::chrono::seconds(10)) {
        g_report = now;
        report = true;
      }
    }
    if (report) {
      const auto take = [](usize n) { return g_counts[n].exchange(0, std::memory_order_relaxed); };
      const u64 copies = take(kCopies), tagged = take(kTagged), missing = take(kMissing);
      const u64 composites = take(kComposites), again = take(kAgain), others = take(kOthers), busy = take(kBusy);
      log_text(Level::Debug, kModule,
               std::format("frame generation: hudless copies, last ten seconds copies={} tagged={} missing={} "
                           "composites={} again={} others={} busy={}",
                           copies, tagged, missing, composites, again, others, busy));
    }
  }
  return first;
}

namespace detail {

bool switched_off(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  const std::string_view v = switches::detail::trimmed(*value);
  return v == "0" || v == "off" || v == "false" || v == "no";
}

bool is_composite(const pipeline::HostPipeline& pipeline) noexcept {
  for (const std::string_view hash : kInterfaceComposite) {
    bool any = false;
    for (const auto& s : pipeline.stages) any = any || (s.shader != nullptr && s.shader->hash == hash);
    if (!any) return false;
  }
  return true;
}

void reset() {
  {
    const std::lock_guard pending(g_pending_lock);
    g_pending.clear();
  }
  {
    const std::lock_guard submitted_lock(g_submitted_lock);
    g_submitted.clear();
  }
  {
    const std::lock_guard slot(g_textures_lock);
    if (g_textures) let_go(*g_textures);
    g_textures.reset();
  }
  for (auto& s : g_shown) s.store(0);
  g_shown_next.store(0);
  g_next_id.store(0);
  for (auto& c : g_counts) c.store(0);
  {
    const std::lock_guard seen(g_seen_lock);
    g_seen.clear();
  }
  g_off.store(false);
  g_checked.store(false);
  {
    const std::lock_guard report_lock(g_report_lock);
    g_report = std::chrono::steady_clock::now();
  }
}

std::array<u64, 7> counts() noexcept {
  std::array<u64, 7> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_counts[i].load(std::memory_order_relaxed);
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::hudless
