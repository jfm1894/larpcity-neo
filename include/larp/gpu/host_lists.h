// host.rs's lists of the host (gpu-host-15a; host.rs 490-589, 2009-2044, 7805-8039): the host lists made
// (Host::new_list, new_closed_list, counted_list, make_list), the allocator and list pairs of the card copies
// (Host::own_pair), the closed lists of ours (Host::closed_list, prelude_list), the card's clock made at the first
// send (Host::card_clock, on host_report.h's CardClock), the lists sent ahead of a submission (Host::small_list,
// sync_list) and the pools that keep them until their submission has finished (SMALL_LISTS, COPY_LISTS, keep_small,
// keep_copy), with the copy queue's statics (COPIES_UNSIGNALLED, COPY_WAITS, COPY_COUNTS) and what a copy of it is
// (CopyClass, CopyUp) for gpu-host-15b's sends.
//
// The Rust's `Host::` methods are free functions here taking the Host (`new_list(host)`), named as the Rust's.
// Every call outside this file goes through `ListsCalls` (host_lists_win.cpp fills the real ones), so the decisions
// run on stand-ins in tests and the refdiff. Lines go through ListsCalls::log.
//
// Differences from the Rust, all deliberate:
// - CopyUp holds borrowed pointers (the caller keeps both buffers until the submission has finished); the Rust's
//   CopyRef is the same struct (`CopyRef` names it).
// - The card's clock is leaked, as the Rust's static; detail::reset_card_clock forgets it (tests, refdiff).
// - A host list made here owns its command list (HostList::owns_list): its destructor releases it.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_report.h"

struct ID3D12Device;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12GraphicsCommandList7;
struct ID3D12CommandList;
struct ID3D12Fence;
struct ID3D12Resource;

namespace larp::gpu::shadow {
struct Shadow;
}  // namespace larp::gpu::shadow

namespace larp::gpu::host {

// What the lists reach outside this file. Unset entries: the real ones (host_lists_win.cpp).
struct ListsCalls {
  // made::at(what, bytes) (made.rs is not ported; unset: nothing).
  void (*made_at)(const char* what, u64 bytes) = nullptr;
  // allocators::create(kind, device): an open list (a reference of the caller's) and its lease.
  std::expected<std::pair<std::unique_ptr<list::HeldLease>, ID3D12GraphicsCommandList*>, WinError> (*create)(
      usize kind, ID3D12Device* device) = nullptr;
  // allocators::closed_list(kind, device): a closed list on no allocator.
  std::expected<ID3D12GraphicsCommandList*, WinError> (*closed_list)(usize kind, ID3D12Device* device) = nullptr;
  // submitzones::host(|| allocators::open(kind, list)).
  std::expected<std::unique_ptr<list::HeldLease>, WinError> (*open)(usize kind,
                                                                    ID3D12GraphicsCommandList* list) = nullptr;
  // list.cast::<ID3D12GraphicsCommandList7>() and list.cast::<ID3D12CommandList>() (references of the caller's).
  std::expected<ID3D12GraphicsCommandList7*, WinError> (*cast7)(ID3D12GraphicsCommandList* list) = nullptr;
  std::expected<ID3D12CommandList*, WinError> (*cast_command_list)(ID3D12GraphicsCommandList* list) = nullptr;
  // CreateCommandAllocator(DIRECT), CreateCommandList(0, DIRECT, allocator, None), list.Close().
  std::expected<ID3D12CommandAllocator*, WinError> (*create_allocator)(ID3D12Device* device) = nullptr;
  std::expected<ID3D12GraphicsCommandList*, WinError> (*create_list)(ID3D12Device* device,
                                                                     ID3D12CommandAllocator* allocator) = nullptr;
  std::expected<void, WinError> (*close)(ID3D12GraphicsCommandList* list) = nullptr;
  // CreateFence(0, NONE) (null: failed).
  ID3D12Fence* (*create_fence)(ID3D12Device* device) = nullptr;
  // AddRef and Release of any of these objects.
  void (*add_ref)(void* object) = nullptr;
  void (*release)(void* object) = nullptr;
  // A thread named `name` running `body`: the error's text where it could not start.
  std::optional<std::string> (*spawn)(std::string name, std::function<void()> body) = nullptr;
  // card_clock_watch / card_clock_held (host_report.h's; never return).
  void (*clock_watch)(CardClock& clock, usize queue) = nullptr;
  void (*clock_held)(CardClock& clock, usize queue) = nullptr;
  // cardzones::layer(list, ahead, name), cardzones::layer_close(list).
  void (*layer)(ID3D12GraphicsCommandList* list, bool ahead, const char* name) = nullptr;
  void (*layer_close)(ID3D12GraphicsCommandList* list) = nullptr;
  // barriers::sync_on(list).is_ok().
  bool (*sync_on)(ID3D12GraphicsCommandList* list) = nullptr;
  // tracing's lines (target larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
};
[[nodiscard]] const ListsCalls& lists_calls() noexcept;
// Sets the table: set entries replace the real ones.
void set_lists_calls(const ListsCalls& calls) noexcept;
[[nodiscard]] ListsCalls real_lists_calls() noexcept;

// A reference to a list of ours (ListsCalls::release at its end).
class ListRef {
 public:
  ListRef() = default;
  explicit ListRef(ID3D12GraphicsCommandList* list) noexcept : list_(list) {}
  ListRef(ListRef&& other) noexcept : list_(std::exchange(other.list_, nullptr)) {}
  ListRef& operator=(ListRef&& other) noexcept {
    if (this != &other) {
      reset();
      list_ = std::exchange(other.list_, nullptr);
    }
    return *this;
  }
  ListRef(const ListRef&) = delete;
  ListRef& operator=(const ListRef&) = delete;
  ~ListRef() { reset(); }
  [[nodiscard]] ID3D12GraphicsCommandList* get() const noexcept { return list_; }
  explicit operator bool() const noexcept { return list_ != nullptr; }
  // The reference handed over.
  [[nodiscard]] ID3D12GraphicsCommandList* take() noexcept { return std::exchange(list_, nullptr); }
  void reset() noexcept;

 private:
  ID3D12GraphicsCommandList* list_ = nullptr;
};

// host.rs's Small: a list of ours sent ahead of a submission, open, and the lease of its allocator (members in
// reverse so that they go in the Rust's order: the lease, then the list).
struct Small {
  ListRef list;
  std::unique_ptr<list::HeldLease> lease;
};

// SmallList: (submission, lease, list, the copies it names), let go in the Rust's order.
struct SmallList {
  std::vector<std::shared_ptr<shadow::Shadow>> held;
  ListRef list;
  std::unique_ptr<list::HeldLease> lease;
  u64 number = 0;
};
// CopyList: (submission, lease, list).
struct CopyList {
  ListRef list;
  std::unique_ptr<list::HeldLease> lease;
  u64 number = 0;
};

// What a copy on the copy queue carries (for the counts only).
enum class CopyClass : usize { Heap = 0, Object = 1, Taken = 2, Pieces = 3 };
inline constexpr usize kCopyClasses = 4;
inline constexpr usize kCopyListCount = 2 * kCopyClasses;
inline constexpr usize kCopySignalCount = 2 * kCopyClasses + 1;

// A copy the copy queue makes (CopyUp / CopyRef): `len` bytes from `offset` of upload buffer `from` to offset `at`
// of buffer `to` (borrowed).
struct CopyUp {
  CopyClass class_ = CopyClass::Heap;
  ID3D12Resource* to = nullptr;
  ID3D12Resource* from = nullptr;
  u64 offset = 0;
  u64 at = 0;
  u64 len = 0;
};
using CopyRef = CopyUp;

// The statics of the lists sent ahead (the Rust's names in the comments).
struct ListPools {
  std::mutex small_mu;
  std::vector<SmallList> small_lists;  // SMALL_LISTS
  std::mutex copy_mu;
  std::vector<CopyList> copy_lists;  // COPY_LISTS
  // Copies sent to the copy queue its fence is not yet signalled behind.
  std::atomic<bool> copies_unsignalled{false};  // COPIES_UNSIGNALLED
  // Since the last frame line: submissions whose queue went behind copies it was not behind yet; of them those
  // with a wait put on the queue.
  std::array<std::atomic<u64>, 2> copy_waits{};  // COPY_WAITS
  // Per CopyClass, the copies and their bytes; then the copy queue's lists and its fence signals.
  std::array<std::atomic<u64>, 2 * kCopyClasses + 2> copy_counts{};  // COPY_COUNTS
};
[[nodiscard]] ListPools& list_pools() noexcept;

// Keeps `sent`, closed and sent ahead of submission `number`, with the copies it names (SMALL_LISTS).
void keep_small(u64 number, Small sent, std::vector<std::shared_ptr<shadow::Shadow>> held);
// Keeps `copy`, closed and sent ahead of submission `number` on the copy queue (COPY_LISTS).
void keep_copy(u64 number, Small copy);

// Host::new_list: a new host list, open for recording on one of this thread's allocators.
[[nodiscard]] std::expected<std::unique_ptr<list::HostList>, WinError> new_list(const Host& host);
// Host::new_closed_list: a new list, closed and on no allocator (HostList::reset opens it).
[[nodiscard]] std::expected<std::unique_ptr<list::HostList>, WinError> new_closed_list(const Host& host);
// Host::own_pair: an allocator and a closed list of their own, for the card copies' lists (none: not made, said).
[[nodiscard]] std::optional<Prelude> own_pair(const Host& host);
// Host::closed_list: a closed list of `kind` (allocators::kDirect / kCopy) on no allocator (none: said).
[[nodiscard]] ListRef closed_list(const Host& host, usize kind);
// Host::prelude_list: closed_list for a host list's prelude or list behind, counted as a prelude (LISTS[1]).
[[nodiscard]] ListRef prelude_list(const Host& host);
// Host::card_clock: the card's clock, made at the first send with its two threads per host queue (null: its
// fences could not be made; asked once).
[[nodiscard]] CardClock* card_clock(const Host& host);
// Host::small_list: a list for the sends ahead of a submission, open on one of this thread's allocators: one
// whose submission has finished, or a new one (none: said).
[[nodiscard]] std::optional<Small> small_list(const Host& host);
// Host::sync_list: a small list with the title's wait for earlier work recorded, closed and kept until submission
// `number` has finished (a reference of the caller's; null: none).
[[nodiscard]] ID3D12CommandList* sync_list(const Host& host, u64 number);

// Sets present's PresentCalls::new_list, list.rs's ListHooks host_new_list/host_new_closed_list/host_list_drop and
// HostList's HostListCalls::prelude_list from these on host(); every other entry kept. Nothing of the running
// program calls it yet (host-21's install will).
void fill_lists_hooks();

namespace detail {
// Forgets the card's clock (leaked) so the next card_clock makes one again (tests, refdiff).
void reset_card_clock() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
