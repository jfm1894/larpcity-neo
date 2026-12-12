// host.rs's lists' scratch memory and indirect budget (gpu-host-9a): the chunks lists share, a list's scratch,
// uploads, indirect budget and indirect scratch. Every call outside the file goes through ScratchCalls.
#include "larp/gpu/host_scratch.h"

#include <format>
#include <mutex>

#include "larp/gpu/heaps.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"

namespace larp::gpu::host {

// The real D3D12 calls (host_scratch_win.cpp; null elsewhere).
u64 real_scratch_gpu_address(ID3D12Resource* buffer);
void real_scratch_add_ref(ID3D12Resource* buffer);
void real_scratch_release(ID3D12Resource* buffer);
bool real_has_list2(ID3D12GraphicsCommandList* list);
void real_write_buffer_immediate(ID3D12GraphicsCommandList* list, std::span<const std::pair<u64, u32>> writes);

namespace {

std::atomic<const ScratchCalls*> g_calls{nullptr};

const ScratchCalls& calls() { return scratch_calls(); }

std::array<std::atomic<u64>, 8>& alive() { return report_counters().alive; }

void add(std::atomic<u64>& at, u64 v) { at.fetch_add(v, std::memory_order_relaxed); }
void sub(std::atomic<u64>& at, u64 v) { at.fetch_sub(v, std::memory_order_relaxed); }
void fetch_max(std::atomic<u64>& at, u64 v) {
  u64 now = at.load(std::memory_order_relaxed);
  while (now < v && !at.compare_exchange_weak(now, v, std::memory_order_relaxed)) {
  }
}

// Scratch chunks no list holds (SPARE).
std::mutex g_spare_mu;
Spare<Chunk>& spare() {
  static Spare<Chunk>* const s = new Spare<Chunk>();
  return *s;
}

std::optional<std::pair<ID3D12Resource*, u8*>> mapped(std::optional<MappedBuffer> b) {
  if (!b) return std::nullopt;
  return std::pair{b->buffer, b->data};
}

}  // namespace

ScratchCalls real_scratch_calls() noexcept {
  ScratchCalls c;
  c.host_present = [] { return host() != nullptr; };
  c.defer_host = [](const list::HostList& list, std::function<void()> step) { list.defer_host(std::move(step)); };
  c.keep = [](const list::HostList& list, ID3D12Resource* object) {
    list.keep_resource(object);
    scratch_calls().release(object);
  };
  c.card_mapped_buffer = [](u64 size) -> std::optional<std::pair<ID3D12Resource*, u8*>> {
    Host* const h = host();
    return h != nullptr ? mapped(h->card_mapped_buffer(hostmem::Pool::Bind, size)) : std::nullopt;
  };
  c.upload_buffer = [](hostmem::Pool pool, u64 size) -> std::optional<std::pair<ID3D12Resource*, u8*>> {
    Host* const h = host();
    return h != nullptr ? mapped(h->upload_buffer(pool, size)) : std::nullopt;
  };
  c.shared_buffer = [](u64 size) -> std::optional<std::pair<ID3D12Resource*, u8*>> {
    Host* const h = host();
    return h != nullptr ? mapped(h->shared_buffer(hostmem::Pool::Bind, size)) : std::nullopt;
  };
  c.uav_buffer = [](u64 size) -> ID3D12Resource* {
    Host* const h = host();
    return h != nullptr ? h->uav_buffer(hostmem::Pool::Bind, size) : nullptr;
  };
  c.heaps_buffer = [](u64 size) -> ID3D12Resource* {
    Host* const h = host();
    constexpr u32 kCommon = 0;
    constexpr u32 kAllowUnorderedAccess = 0x4;
    constexpr auto kBind = static_cast<heaps::Pool>(hostmem::Pool::Bind);
    return h != nullptr ? heaps::buffer(h->device, heaps::Kind::Card, kBind, size, kCommon, kAllowUnorderedAccess)
                        : nullptr;
  };
  c.made_at = [](const char* what, u64 bytes, const std::source_location& caller) {
    if (buffer_calls().made_at != nullptr) buffer_calls().made_at(what, bytes, caller);
  };
  c.name = [](ID3D12Resource* object, const std::function<std::string()>& text) { host::name(object, text); };
#ifdef _WIN32
  c.gpu_address = real_scratch_gpu_address;
  c.add_ref = real_scratch_add_ref;
  c.release = real_scratch_release;
  c.has_list2 = real_has_list2;
  c.write_buffer_immediate = real_write_buffer_immediate;
#endif
  return c;
}

const ScratchCalls& scratch_calls() noexcept {
  const ScratchCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const ScratchCalls real = real_scratch_calls();
  return real;
}

void set_scratch_calls(const ScratchCalls& c) noexcept {
  ScratchCalls merged = real_scratch_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.host_present, c.host_present);
  take(merged.card_mapped_buffer, c.card_mapped_buffer);
  take(merged.upload_buffer, c.upload_buffer);
  take(merged.shared_buffer, c.shared_buffer);
  take(merged.uav_buffer, c.uav_buffer);
  take(merged.heaps_buffer, c.heaps_buffer);
  take(merged.made_at, c.made_at);
  take(merged.name, c.name);
  take(merged.gpu_address, c.gpu_address);
  take(merged.add_ref, c.add_ref);
  take(merged.release, c.release);
  take(merged.has_list2, c.has_list2);
  take(merged.write_buffer_immediate, c.write_buffer_immediate);
  take(merged.defer_host, c.defer_host);
  take(merged.keep, c.keep);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new ScratchCalls(merged), std::memory_order_release);
}

ScratchCounters& scratch_counters() noexcept {
  static ScratchCounters counters;
  return counters;
}

// ---- chunks ----

Chunk::Chunk(Chunk&& other) noexcept
    : buffer(std::exchange(other.buffer, nullptr)), data(other.data), gpu(other.gpu), card(other.card) {}

Chunk& Chunk::operator=(Chunk&& other) noexcept {
  if (this != &other) {
    if (buffer != nullptr) calls().release(buffer);
    buffer = std::exchange(other.buffer, nullptr);
    data = other.data;
    gpu = other.gpu;
    card = other.card;
  }
  return *this;
}

Chunk::~Chunk() {
  if (buffer != nullptr) calls().release(buffer);
}

Scratch::~Scratch() { give_chunks(std::move(chunks)); }

std::optional<ScratchBuffer> scratch_buffer(u64 size, const std::source_location& caller) {
  const ScratchCalls& c = calls();
  if (const auto b = c.card_mapped_buffer(size)) {
    c.made_at("card-mapped buffer", size, caller);
    add(scratch_counters().scratch_on_card[0], 1);
    add(scratch_counters().scratch_on_card[1], size);
    return ScratchBuffer{b->first, b->second, true};
  }
  if (const auto b = c.upload_buffer(hostmem::Pool::Bind, size)) return ScratchBuffer{b->first, b->second, false};
  return std::nullopt;
}

std::optional<Chunk> take_chunk(u64 size) {
  {
    std::lock_guard lock(g_spare_mu);
    if (std::optional<Chunk> chunk = spare().take(size)) {
      sub(alive()[3], 1);
      sub(alive()[4], size);
      add(alive()[5], 1);
      return chunk;
    }
  }
  const ScratchCalls& c = calls();
  const std::optional<ScratchBuffer> b = scratch_buffer(size);
  if (!b) return std::nullopt;
  c.name(b->buffer, [] { return std::string("list scratch"); });
  const u64 gpu = c.gpu_address(b->buffer);
  add(alive()[1], 1);
  add(alive()[2], size);
  return Chunk(b->buffer, reinterpret_cast<usize>(b->data), gpu, b->card);
}

void give_chunks(std::vector<std::pair<Chunk, u64>> chunks) {
  if (chunks.empty()) return;
  std::vector<Chunk> freed;
  {
    std::lock_guard lock(g_spare_mu);
    for (auto& [chunk, size] : chunks) {
      if (std::optional<Chunk> back = spare().give(std::move(chunk), size, kSpareMost)) {
        sub(alive()[1], 1);
        sub(alive()[2], size);
        freed.push_back(std::move(*back));
      } else {
        add(alive()[3], 1);
        add(alive()[4], size);
      }
    }
  }
  // Freed outside the lock, in order.
  for (Chunk& chunk : freed) {
    Chunk gone(std::move(chunk));
    (void)gone;
  }
}

void budget_taken(usize at) noexcept {
  ScratchCounters& s = scratch_counters();
  volatile u32* const words = reinterpret_cast<volatile u32*>(at);
  const u32 largest = words[1];
  const u32 all = words[2];
  fetch_max(s.mesh_groups[0], largest);
  add(s.mesh_groups[1], all);
  // Word 0: the budget the last run spent (with the card's copy, as the list's end copied it here).
  const u64 spent = words[0];
  fetch_max(s.budget_spent[0], spent);
  if (spent >= (u64{1} << 27)) add(s.budget_spent[1], 1);
  for (usize k = 0; k < s.clamp_notes.size(); ++k) add(s.clamp_notes[k], words[5 + k]);
  // Words 7 to 9 (diagnostics, indirect.rs's record check) are not read in this build.
  for (usize k = 0; k < 10; ++k) words[k] = 0;
}

namespace detail {
std::pair<usize, u64> spare_state() noexcept {
  std::lock_guard lock(g_spare_mu);
  return {spare().kept.size(), spare().bytes};
}

void clear_spare() noexcept {
  std::vector<std::pair<Chunk, u64>> gone;
  {
    std::lock_guard lock(g_spare_mu);
    gone.swap(spare().kept);
    spare().bytes = 0;
  }
  for (auto& [chunk, size] : gone) {
    sub(alive()[3], 1);
    sub(alive()[4], size);
    sub(alive()[1], 1);
    sub(alive()[2], size);
    Chunk freed(std::move(chunk));
    (void)freed;
  }
}
}  // namespace detail

}  // namespace larp::gpu::host

namespace larp::gpu::list {

namespace {

using host::scratch_calls;

void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, u32 before, u32 after) {
  const host::HostListCalls& c = host::host_list_calls();
  const host::Transition t{resource, before, after};
  if (c.resource_barrier != nullptr) c.resource_barrier(list, std::span(&t, 1));
}

// u64::next_multiple_of as the Rust's release build does it (wrapping past u64::MAX).
u64 next_multiple_of(u64 v, u64 of) {
  const u64 r = v % of;
  return r == 0 ? v : v + (of - r);
}

constexpr u32 kCommon = 0;
constexpr u32 kUnorderedAccess = 0x8;
constexpr u32 kCopyDest = 0x400;
constexpr u32 kCopySource = 0x800;

}  // namespace

std::optional<std::pair<ID3D12Resource*, u8*>> HostList::upload(u64 size) const {
  const host::ScratchCalls& c = scratch_calls();
  const auto b = c.upload_buffer(hostmem::Pool::Upload, size);
  if (!b) return std::nullopt;
  c.name(b->first, [size] { return std::format("list upload {:#x}", size); });
  c.add_ref(b->first);
  {
    std::lock_guard lock(deferred_mu);
    deferred.hold_upload(b->first, size);
  }
  return b;
}

std::optional<std::pair<u64, u8*>> HostList::scratch(u64 len) const {
  const auto at = scratch_at(len, false);
  if (!at) return std::nullopt;
  return std::pair{at->gpu, at->data};
}

std::optional<ScratchPlace> HostList::scratch_view(u64 len) const { return scratch_at(len, true); }

std::optional<ScratchPlace> HostList::scratch_at(u64 len, bool place) const {
  const host::ScratchCalls& c = scratch_calls();
  if (!c.host_present()) return std::nullopt;
  std::lock_guard lock(scratch_mu);
  host::Scratch& s = scratch_;
  len = next_multiple_of(len > 1 ? len : 1, 256);
  if (len > host::kScratchChunk) {
    const std::optional<host::ScratchBuffer> b = host::scratch_buffer(len);
    if (!b) return std::nullopt;
    c.name(b->buffer, [len] { return std::format("list scratch {:#x}", len); });
    const u64 gpu = c.gpu_address(b->buffer);
    ScratchPlace out{place ? b->buffer : nullptr, 0, gpu, b->data};
    {
      std::lock_guard held(deferred_mu);
      deferred.hold_upload(b->buffer, len);
    }
    return out;
  }
  // The chunk in use while `len` fits in what is left of it, else the next one (a list's first chunk may be a
  // small one).
  while (s.current < s.chunks.size() && s.used + len > s.chunks[s.current].second) {
    s.current += 1;
    s.used = 0;
  }
  if (s.current == s.chunks.size()) {
    const u64 size = s.chunks.empty() && len <= host::kScratchFirst ? host::kScratchFirst : host::kScratchChunk;
    std::optional<host::Chunk> chunk = host::take_chunk(size);
    if (!chunk) return std::nullopt;
    s.chunks.emplace_back(std::move(*chunk), size);
    s.used = 0;
  }
  const host::Chunk& chunk = s.chunks[s.current].first;
  const u64 at = s.used;
  s.used += len;
  return ScratchPlace{place ? chunk.buffer : nullptr, at, chunk.gpu + at,
                      reinterpret_cast<u8*>(chunk.data + static_cast<usize>(at))};
}

u64 HostList::scratch_kept() const {
  std::lock_guard lock(scratch_mu);
  u64 bytes = 0;
  for (const auto& chunk : scratch_.chunks) bytes += chunk.second;
  return bytes;
}

void HostList::scratch_reset() const {
  std::lock_guard lock(scratch_mu);
  scratch_.current = 0;
  scratch_.used = 0;
  // Every submission of the list has run: nothing reads its scratch memory any more, and the next list to ask
  // takes it.
  host::give_chunks(std::move(scratch_.chunks));
  scratch_.chunks.clear();
}

std::optional<u64> HostList::budget() const {
  const host::ScratchCalls& c = scratch_calls();
  std::call_once(budget_once, [&] {
    if (!c.host_present()) return;
    if (const auto b = c.shared_buffer(256)) budget_ = std::pair{b->first, reinterpret_cast<usize>(b->second)};
  });
  if (!budget_) return std::nullopt;
  const auto [buffer, data] = *budget_;
  std::call_once(card_budget_once, [&] { card_budget_ = make_card_budget(); });
  ID3D12Resource* const card = card_budget_;
  bool zero = false;
  {
    std::lock_guard lock(deferred_mu);
    if (!deferred.budget_zeroed) {
      deferred.budget_zeroed = true;
      zero = true;
    }
  }
  // The list's own mapped words, written before it runs: taken, then zeroed (budget_taken). Deferred with the lock
  // let go: defer_host takes deferred_mu itself (under it, a std::mutex locked twice threw "resource deadlock would
  // occur" in the game, the first time a list asked for the budget).
  if (zero && c.defer_host != nullptr) c.defer_host(*this, [at = data] { host::budget_taken(at); });
  if (zero && card != nullptr) zero_card_budget(card);
  return c.gpu_address(card != nullptr ? card : buffer);
}

ID3D12Resource* HostList::make_card_budget() const {
  const host::ScratchCalls& c = scratch_calls();
  if (!c.has_list2(list)) return nullptr;
  if (!c.host_present()) return nullptr;
  ID3D12Resource* const buffer = c.uav_buffer(256);
  if (buffer == nullptr) return nullptr;
  c.name(buffer, [] { return std::string("indirect budget"); });
  return buffer;
}

void HostList::zero_card_budget(ID3D12Resource* card) const {
  const host::ScratchCalls& c = scratch_calls();
  if (!c.has_list2(list)) return;
  const u64 at = c.gpu_address(card);
  std::array<std::pair<u64, u32>, 10> zeros;
  for (usize k = 0; k < zeros.size(); ++k) zeros[k] = {at + 4 * k, 0};
  // The buffer is the list's own and in the common state at the start of every recording.
  barrier(list, card, kCommon, kCopyDest);
  c.write_buffer_immediate(list, zeros);
  barrier(list, card, kCopyDest, kUnorderedAccess);
}

void HostList::card_budget_out() const {
  {
    std::lock_guard lock(deferred_mu);
    if (!deferred.budget_zeroed) return;
  }
  if (card_budget_ == nullptr || !budget_) return;
  ID3D12Resource* const card = card_budget_;
  ID3D12Resource* const mapped = budget_->first;
  const host::HostListCalls& h = host::host_list_calls();
  // The mapped buffer is promoted from common to the copy destination.
  barrier(list, card, kUnorderedAccess, kCopySource);
  // The budget spent too, for the frame line (BUDGET_SPENT).
  if (h.copy_buffer_region != nullptr) h.copy_buffer_region(list, mapped, 0, card, 0, 40);
  barrier(list, card, kCopySource, kCommon);
}

ID3D12Resource* HostList::indirect_scratch(u64 size) const {
  const host::ScratchCalls& c = scratch_calls();
  constexpr u64 kStep = u64{64} << 10;
  const u64 needed = size > kStep ? size : kStep;
  std::unique_lock slot(indirect_mu);
  if (indirect_args && indirect_args->second >= needed) {
    c.add_ref(indirect_args->first);
    return indirect_args->first;
  }
  const u64 prev = indirect_args ? indirect_args->second : 0;
  const u64 twice = prev > ~u64{0} / 2 ? ~u64{0} : prev * 2;
  const u64 alloc = next_multiple_of(twice > needed ? twice : needed, kStep);
  // A piece of a heap of ours: a clamp writes a place of it before the execution it is for fetches there.
  if (!c.host_present()) return nullptr;
  ID3D12Resource* buffer = c.heaps_buffer(alloc);
  if (buffer == nullptr) buffer = c.uav_buffer(alloc);
  if (buffer == nullptr) return nullptr;
  c.name(buffer, [alloc] { return std::format("indirect arguments {:#x}", alloc); });
  c.add_ref(buffer);
  const std::optional<std::pair<ID3D12Resource*, u64>> old = std::exchange(indirect_args, std::pair{buffer, alloc});
  slot.unlock();
  if (old) {
    if (c.keep != nullptr) {
      c.keep(*this, old->first);
    } else {
      c.release(old->first);
    }
  }
  return buffer;
}

std::optional<std::pair<ID3D12Resource*, u64>> HostList::indirect_slot(u64 size) const {
  u64 at = 0;
  {
    std::lock_guard lock(deferred_mu);
    at = deferred.indirect_used;
  }
  if (size > ~u64{0} - at) return std::nullopt;
  ID3D12Resource* const buffer = indirect_scratch(at + size);
  if (buffer == nullptr) return std::nullopt;
  {
    std::lock_guard lock(deferred_mu);
    deferred.indirect_used = at + size;
  }
  return std::pair{buffer, at};
}

void HostList::let_go_scratch() const {
  {
    std::lock_guard lock(deferred_mu);
    deferred.clear();
  }
  std::lock_guard lock(scratch_mu);
  host::give_chunks(std::move(scratch_.chunks));
  scratch_.chunks.clear();
}

void HostList::let_go_budget() const {
  const host::ScratchCalls& c = scratch_calls();
  if (budget_) c.release(std::exchange(budget_, std::nullopt)->first);
  if (card_budget_ != nullptr) c.release(std::exchange(card_budget_, nullptr));
  std::lock_guard lock(indirect_mu);
  if (indirect_args) c.release(std::exchange(indirect_args, std::nullopt)->first);
}

}  // namespace larp::gpu::list
