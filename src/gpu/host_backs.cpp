// host.rs's HostList: card constants, defer_fill and copyback's parts of the Deferred (gpu-host-9b2): see
// host_backs.h.
#include "larp/gpu/host_backs.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <span>
#include <utility>

#include "larp/gpu/copyback.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/list.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

BacksCalls real_backs_calls_win() noexcept;

namespace {

std::atomic<const BacksCalls*> g_calls{nullptr};

}  // namespace

BacksCalls real_backs_calls() noexcept { return real_backs_calls_win(); }

const BacksCalls& backs_calls() noexcept {
  if (const BacksCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const BacksCalls real = real_backs_calls();
  return real;
}

void set_backs_calls(const BacksCalls& c) noexcept {
  BacksCalls merged = real_backs_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.pieces_readable, c.pieces_readable);
  take(merged.host, c.host);
  take(merged.constants_buffer, c.constants_buffer);
  take(merged.offset_in, c.offset_in);
  take(merged.left, c.left);
  take(merged.shadow_buffer, c.shadow_buffer);
  take(merged.gpu_address, c.gpu_address);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new BacksCalls(merged), std::memory_order_release);
}

CardConstants::~CardConstants() {
  if (buffer != nullptr) scratch_calls().release(buffer);
}

}  // namespace larp::gpu::host

namespace larp::gpu::list {

std::optional<u64> HostList::card_constants(const shadow::Shadow& shadow, u64 address, u64 len) const {
  const std::optional<std::pair<ID3D12Resource*, u64>> at = card_constants_at(shadow, address, len);
  if (!at) return std::nullopt;
  const u64 gpu = host::backs_calls().gpu_address(at->first) + at->second;
  host::scratch_calls().release(at->first);
  return gpu;
}

std::optional<std::pair<ID3D12Resource*, u64>> HostList::card_constants_at(const shadow::Shadow& shadow, u64 address,
                                                                          u64 len) const {
  const host::BacksCalls& b = host::backs_calls();
  host::Host* const h = b.host();
  if (h == nullptr) return std::nullopt;
  const std::optional<u64> offset = b.offset_in(shadow, address);
  if (!offset) return std::nullopt;
  if (len == 0 || b.left(shadow, address) < len) return std::nullopt;
  const u64 room = (len + 255) / 256 * 256;
  std::lock_guard lock(card_constants_mu);
  host::CardConstants& c = card_constants_;
  if (c.buffer == nullptr) {
    ID3D12Resource* const buffer = b.constants_buffer(h, host::kCardConstantsSize);
    if (buffer == nullptr) return std::nullopt;
    c.buffer = buffer;
    c.used = 0;
    c.readable = false;
  }
  if (c.used + room > host::kCardConstantsSize) return std::nullopt;
  const u64 at = c.used;
  c.used += room;
  // Read as a constant buffer (a root view) and through a raw view (a table's constants): every read state a
  // shader's buffer takes.
  const host::HostListCalls& lc = host::host_list_calls();
  if (c.readable) {
    const host::Transition t{c.buffer, host::kConstantsState, host::kCopyDestState};
    lc.resource_barrier(list, std::span<const host::Transition>(&t, 1));
  }
  // What shaders of this list wrote to the copy before, first.
  lc.uav_barrier(list);
  lc.copy_buffer_region(list, c.buffer, at, b.shadow_buffer(shadow), *offset, len);
  {
    const host::Transition t{c.buffer, host::kCopyDestState, host::kConstantsState};
    lc.resource_barrier(list, std::span<const host::Transition>(&t, 1));
  }
  c.readable = true;
  {
    std::lock_guard reads(card_reads_mu);
    card_reads.emplace_back(reinterpret_cast<usize>(&shadow), static_cast<usize>(address),
                            static_cast<usize>(address + len));
  }
  host::scratch_calls().add_ref(c.buffer);
  return std::pair<ID3D12Resource*, u64>(c.buffer, at);
}

// Like card_constants_at, but copy from the resource the table already
// selected. A second CPU fill could miss GPU writes or a deferred upload.
std::optional<u64> HostList::padded_constants(ID3D12Resource* source, u64 offset, u64 available, u64 len) const {
  const auto& b = host::backs_calls();
  auto* h = b.host();
  if (!h || !source || !available || available > len || len > 65536) return std::nullopt;
  const u64 room = (len + 255) & ~u64{255};
  std::lock_guard lock(card_constants_mu);
  if (available < len && !padding_zeros_) {
    padding_zeros_ = scratch_view(65536);
    if (!padding_zeros_) return std::nullopt;
    std::memset(padding_zeros_->data, 0, 65536);
  }
  if (padded_.empty() || padded_.back()->used + room > host::kCardConstantsSize) {
    auto chunk = std::make_unique<host::CardConstants>();
    chunk->buffer = b.constants_buffer(h, host::kCardConstantsSize);
    if (!chunk->buffer) return std::nullopt;
    padded_.push_back(std::move(chunk));
  }
  auto& c = *padded_.back();
  const u64 at = c.used;
  c.used += room;
  const auto& lc = host::host_list_calls();
  const auto transition = [&](ID3D12Resource* buffer, u32 before, u32 after) {
    const host::Transition t{buffer, before, after};
    lc.resource_barrier(list, std::span<const host::Transition>(&t, 1));
  };
  if (c.readable) transition(c.buffer, host::kConstantsState, host::kCopyDestState);
  // The list's own earlier copy has an explicit read state. Upload
  // buffers are generic read and the fed buffer promotes from COMMON.
  constexpr u32 kCopySource = 0x800;
  if (source == card_constants_.buffer) transition(source, host::kConstantsState, kCopySource);
  lc.uav_barrier(list);
  lc.copy_buffer_region(list, c.buffer, at, source, offset, available);
  if (available < len)
    lc.copy_buffer_region(list, c.buffer, at + available, padding_zeros_->buffer, padding_zeros_->offset, len - available);
  if (source == card_constants_.buffer) transition(source, kCopySource, host::kConstantsState);
  transition(c.buffer, host::kCopyDestState, host::kConstantsState);
  c.readable = true;
  return b.gpu_address(c.buffer) + at;
}

void HostList::card_constants_reset() const {
  std::lock_guard lock(card_constants_mu);
  padded_.clear();
  padding_zeros_.reset();
  // Every submission of the list has run: the buffer is free, and in the common state again.
  if (card_constants_.buffer != nullptr) {
    card_constants_.used = 0;
    card_constants_.readable = false;
  }
}

void HostList::defer_fill(u8* dst, const u8* src, usize len, StepFrom from) const {
  // A piece's address is not memory: its system copy is read (pieces).
  const auto readable =
      static_cast<usize>(host::backs_calls().pieces_readable(reinterpret_cast<u64>(src), static_cast<u64>(len)));
  std::lock_guard lock(deferred_mu);
  if (deferred.at_close.hold(reinterpret_cast<usize>(dst), readable, len, from)) return;
  host::Step s;
  s.kind = host::Step::Kind::Fill;
  s.dst = reinterpret_cast<usize>(dst);
  s.src = readable;
  s.len = len;
  s.from = from;
  deferred.copies.push_back(std::move(s));
}

void HostList::defer_texture_backs(std::vector<copyback::Back> backs) const {
  std::lock_guard lock(deferred_mu);
  for (copyback::Back& b : backs) deferred.texture_backs.push_back(std::move(b));
}

void HostList::note_readback(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len) const {
  const usize end = len > ~usize{0} - address ? ~usize{0} : address + len;
  if (address == end) return;
  std::lock_guard lock(deferred_mu);
  for (copyback::readbacks::Writes& w : deferred.readbacks) {
    if (w.shadow.get() == shadow.get()) {
      w.insert(address, end);
      return;
    }
  }
  copyback::readbacks::Writes w;
  w.shadow = shadow;
  w.ranges.emplace_back(address, end);
  deferred.readbacks.push_back(std::move(w));
}

std::vector<copyback::readbacks::Writes> HostList::readback_writes() const {
  std::lock_guard lock(deferred_mu);
  return deferred.readbacks;
}

void HostList::defer_readback_backs(std::vector<copyback::readbacks::Back> backs) const {
  std::lock_guard lock(deferred_mu);
  for (copyback::readbacks::Back& b : backs) deferred.readback_backs.push_back(std::move(b));
}

}  // namespace larp::gpu::list

namespace larp::gpu::host {

void fill_backs_hooks() noexcept {
  using list::HostList;

  draw::DrawHooks d = draw::draw_hooks();
  d.host_list_defer_fill = [](const HostList* h, u8* to, u64 from, usize len, draw::StepFrom step) {
    h->defer_fill(to, reinterpret_cast<const u8*>(from), len, static_cast<list::StepFrom>(step));
  };
  d.host_list_card_constants = [](const HostList* h, const draw::ShadowRef& copy, u64 address, u64 len) {
    return h->card_constants(*copy, address, len);
  };
  // The buffer as a HostRef that releases the reference card_constants_at gave.
  d.host_list_card_constants_at = [](const HostList* h, const draw::ShadowRef& copy, u64 address,
                                     u64 len) -> std::optional<std::pair<draw::HostRef, u64>> {
    const std::optional<std::pair<ID3D12Resource*, u64>> at = h->card_constants_at(*copy, address, len);
    if (!at) return std::nullopt;
    draw::HostRef buffer(static_cast<void*>(at->first),
                         [](void* b) { scratch_calls().release(static_cast<ID3D12Resource*>(b)); });
    return std::pair<draw::HostRef, u64>(std::move(buffer), at->second);
  };
  draw::set_draw_hooks(d);

  list::ListHooks l = list::list_hooks();
  l.host_list_defer_fill = [](const HostList* h, u8* dst, const u8* src, usize len, list::StepFrom from) {
    h->defer_fill(dst, src, len, from);
  };
  list::set_list_hooks(l);

  // shadow.rs's copies: `list` is the host list the copy is used on.
  shadow::CopyHooks s = shadow::copy_hooks();
  s.note_readback = [](void* list, const shadow::ShadowRef& copy, usize address, usize len) {
    static_cast<const HostList*>(list)->note_readback(copy, address, len);
  };
  shadow::set_copy_hooks(s);

  copyback::readbacks::ReadbacksCalls r = copyback::readbacks::readbacks_calls();
  r.readback_writes = [](const HostList* h) { return h->readback_writes(); };
  r.defer_backs = [](const HostList* h, std::vector<copyback::readbacks::Back> backs) {
    h->defer_readback_backs(std::move(backs));
  };
  copyback::readbacks::set_readbacks_calls(r);

  copyback::CopiesCalls c = copyback::copies_calls();
  c.defer_texture_backs = [](const HostList& h, std::vector<copyback::Back> backs) {
    h.defer_texture_backs(std::move(backs));
  };
  copyback::set_copies_calls(c);
}

}  // namespace larp::gpu::host
