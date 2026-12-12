// draw.rs's asks before a draw is recorded (gpu-draw-5a): the host's user-data
// words (host_word, structure_view_address), title memory by address made
// ready (memory_ready), the targets' name for a zone (targets_name), the input
// buffers set on the host list (input_buffers) and the targets' uses noted
// (targets_used). What they ask of modules not ported yet goes through
// DrawHooks.
#include <algorithm>
#include <format>
#include <memory>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";
// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }

void once(std::once_flag& flag, const std::string& text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

// The table at root parameter `slot`, if one is set there.
std::optional<u64> table_at(const std::vector<Root>& roots, u8 slot) noexcept {
  if (slot >= roots.size()) return std::nullopt;
  const auto* t = std::get_if<RootTable>(&roots[slot]);
  if (t == nullptr) return std::nullopt;
  return t->handle;
}

}  // namespace

std::optional<u64> State::structure_view_address(bool cs, u8 slot, u32 dword) const {
  const std::optional<u64> table = table_at(roots_ref(cs), slot);
  if (!table) return std::nullopt;
  const auto hook = draw_hooks().structure_view;
  return hook != nullptr ? hook(*table + u64{dword} * 4) : std::nullopt;
}

u32 State::host_word(bool cs, u32 kind, u8 slot, u32 dword, const MemoryReady* memory) const {
  namespace em = larp::shader::emit;
  // Set between the parts of a large dispatch (`group_base`).
  if (kind == em::shader::kUserGroupBase) return 0;
  // Added to the row of every other user-data read (kUserZero).
  if (kind == em::shader::kUserZero) return 0;
  // The pixels of the quad the draw enables (quad_pipeline).
  if (kind == em::shader::kUserQuadMask) return quad_bits;
  if (kind == em::shader::kUserMemoryBase) return memory != nullptr ? memory->base : 0;
  if (kind == em::shader::kUserViewBias) {
    // (A bind takes it with the list's memo.)
    return view_bias(roots_ref(cs), upload_blocks, slot, [](u64 a) -> ShadowRef {
      return std::static_pointer_cast<shadow::Shadow>(std::const_pointer_cast<void>(descriptor::host::find_in_list(a, 1)));
    });
  }
  // The host structure view a ray query traces (bind binds it); the shader
  // does not read the dword.
  if (kind - em::sites::kUserRtas < u32{em::sites::kRtasViews}) return 0;
  if (kind != em::shader::kUserViewAddress && kind != em::shader::kUserViewAddress + 1) {
    static std::once_flag flag;
    once(flag, std::format("host value: a shader reads one this build does not know, it reads 0 kind={}", kind));
    return 0;
  }
  // The title address of the buffer view at that dword of the table, or of
  // the ray-tracing structure a view names.
  u64 address = 0;
  if (const std::optional<u64> table = table_at(roots_ref(cs), slot)) {
    const auto hook = draw_hooks().view_address;
    if (hook != nullptr) address = hook(*table + u64{dword} * 4).value_or(0);
  }
  if (address == 0) {
    static std::once_flag flag;
    once(flag, std::format("buffer view address: a shader takes it of a view that is not there, it reads 0 "
                           "slot={} dword={}",
                           slot, dword));
  }
  return kind == em::shader::kUserViewAddress ? static_cast<u32>(address) : static_cast<u32>(address >> 32);
}

std::optional<MemoryReady> State::memory_ready(const HostList* list, bool cs, bool writes) {
  if (heaps[0] == 0) return std::nullopt;
  const auto hook = draw_hooks().memory_ready;
  if (hook == nullptr) return std::nullopt;
  std::vector<u64> addresses = std::move(scratch.addresses);
  std::vector<u32> constants = std::move(scratch.constants);
  addresses.clear();
  constants.clear();
  for (const Root& root : roots_ref(cs)) {
    if (const auto* v = std::get_if<RootView>(&root)) {
      addresses.push_back(v->address);
    } else if (const auto* c = std::get_if<RootConstants>(&root)) {
      constants.insert(constants.end(), c->words.begin(), c->words.end());
    }
  }
  std::optional<MemoryReady> ready = hook(list, heaps[0], addresses, constants, writes);
  scratch.addresses = std::move(addresses);
  scratch.constants = std::move(constants);
  return ready;
}

std::string State::targets_name() const {
  std::optional<usize> first;
  if (!targets.empty()) {
    first = targets.front();
  } else if (depth != 0) {
    first = depth;
  }
  const auto hook = draw_hooks().texture_size;
  const std::optional<std::pair<u64, u32>> size = first && hook != nullptr ? hook(*first) : std::nullopt;
  if (!size) return "draws, no target";
  const char* const with_depth = depth != 0 ? " and depth" : "";
  switch (targets.size()) {
    case 0: return std::format("draws {}x{}, depth only", size->first, size->second);
    case 1: return std::format("draws {}x{}, 1 target{}", size->first, size->second, with_depth);
    default: return std::format("draws {}x{}, {} targets{}", size->first, size->second, targets.size(), with_depth);
  }
}

bool State::input_buffers(const HostList* list, u32 slots, bool indexed) {
  const DrawHooks& h = draw_hooks();
  // Before the finds: a change they do not see moves the count after.
  const std::pair<u64, u64> refresh_key =
      h.host_list_refresh_key != nullptr ? h.host_list_refresh_key(list) : std::pair<u64, u64>{};
  const u64 seq_now = descriptor::stage::seq();
  const u64 frame_now = frame::current();
  const InputKey vertex_key{refresh_key, seq_now, frame_now, slots};
  const InputKey index_key{refresh_key, seq_now, frame_now, 0};
  const bool vertex_stands = input_vertex == vertex_key;
  const bool index_stands = !indexed || input_index == index_key;
  // What stands: its copies' use noted.
  for (const InputCopy& c : input_copies) {
    const bool stands = c.index ? indexed && index_stands : vertex_stands;
    if (stands) shadow::Shadow::used_by(c.copy, as_list(list), c.address, c.len, kAsk);
  }
  if (!vertex_stands) {
    input_vertex.reset();
    std::erase_if(input_copies, [](const InputCopy& c) { return !c.index; });
    // Whether every slot the layout reads got its host copy (one without is
    // asked again by the next draw).
    bool whole = true;
    std::array<VertexView, 32> views{};
    usize count = 0;
    for (usize slot = 0; slot < vertex.size(); ++slot) {
      if ((slots & (u32{1} << slot)) == 0) continue;
      count = slot + 1;
      const VertexView v = vertex[slot];
      if (v.address == 0 || v.size == 0) continue;
      const ShadowRef copy = memo.find(v.address, v.size, Asker::Vertex);
      if (!copy) {
        whole = false;
        continue;
      }
      shadow::Shadow::refresh(copy, as_list(list), v.address, v.size, kAsk);
      views[slot] = VertexView{copy->gpu(v.address), v.size, v.stride};
      input_copies.push_back(InputCopy{false, copy, v.address, v.size});
    }
    if (count > 0 && h.vertex_buffers != nullptr) h.vertex_buffers(list, std::span<const VertexView>(views.data(), count));
    if (whole) input_vertex = vertex_key;
  }
  if (!index_stands) {
    input_index.reset();
    std::erase_if(input_copies, [](const InputCopy& c) { return c.index; });
    const IndexView v = index;
    const ShadowRef copy = memo.find(v.address, v.size, Asker::Index);
    if (!copy) return false;
    shadow::Shadow::refresh(copy, as_list(list), v.address, v.size, kAsk);
    const IndexView view{copy->gpu(v.address), v.size, v.format};
    if (h.index_buffer != nullptr) h.index_buffer(list, view);
    input_copies.push_back(InputCopy{true, copy, v.address, v.size});
    input_index = index_key;
  }
  return true;
}

void State::targets_used(const HostList* list) {
  constexpr u32 kRenderTarget = 0x4;
  const DrawHooks& h = draw_hooks();
  const u32 state_now = depth == 0 ? 0 : depth_state;
  const std::pair<u64, u64> key = h.host_list_uses_key != nullptr ? h.host_list_uses_key(list) : std::pair<u64, u64>{};
  if (targets_noted == std::pair{key, state_now}) return;
  if (h.list_uses != nullptr) {
    for (const usize t : targets) h.list_uses(list, t, kRenderTarget);
    if (depth != 0) h.list_uses(list, depth, state_now);
  }
  targets_noted = std::pair{h.host_list_uses_key != nullptr ? h.host_list_uses_key(list) : std::pair<u64, u64>{},
                            state_now};
}

}  // namespace larp::gpu::draw
