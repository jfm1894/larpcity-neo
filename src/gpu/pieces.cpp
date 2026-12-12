// Port of larp-gpu pieces.rs (rel-src 06c7b857): see gpu/pieces.h.
#include "larp/gpu/pieces.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <format>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "larp/core/log.h"

namespace larp::gpu::pieces {

namespace {

constexpr std::string_view kModule = "larp_gpu::pieces";
constexpr auto kRelaxed = std::memory_order_relaxed;

PiecesCalls g_calls;

// The reserved range: start and length (0 before `open`).
std::atomic<u64> g_range[2] = {0, 0};
std::atomic<usize> g_classes[2] = {0, 0};

struct Piece {
  // Which making this is (a copy queued for an older one is dropped).
  u64 id = 0;
  // The slot of its buffer, its offset there and its bytes (on 256).
  u32 slot = 0;
  u64 offset = 0;
  u64 len = 0;
  // The system copy: the buffer object's memory, and the bytes it uses.
  usize system = 0;
  usize used = 0;
  usize object = 0;
  // A program was declared to write it.
  bool written = false;
  // The chunks of its buffer it lies on, where the buffer is a reserved one.
  HostRef span;

  [[nodiscard]] bool meets(usize a, usize b) const noexcept { return system < b && a < system + std::max<usize>(used, 1); }
};

// What waits for the submissions started at a release to finish: units of a large buffer (slot, first, n, span),
// or an own buffer's slots.
struct Rest {
  bool own = false;
  u32 slot = 0;
  u32 first = 0;
  u32 n = 0;
  HostRef span;
};

struct Upload {
  HostRef buffer;
  u8* data = nullptr;
  u64 used = 0;
};

// Upload memory a cut lacks: a buffer of its own of `len` bytes, or a new upload buffer.
struct Want {
  bool own = false;
  u64 len = 0;
};

// Upload memory made for a Want.
struct Made {
  bool own = false;
  HostRef buffer;
  u8* data = nullptr;
  Upload upload;
};

// A cut of upload memory: the buffer, the offset in it, where the CPU writes the bytes.
struct Cut {
  HostRef buffer;
  u64 offset = 0;
  u8* data = nullptr;
};

std::pair<u64, u64> submissions() { return g_calls.submissions ? g_calls.submissions() : std::pair<u64, u64>{0, 0}; }

bool in_arena(usize at, usize len) { return g_calls.in_arena && g_calls.in_arena(at, len); }

void say(bool warn, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(warn, text);
  } else {
    log_text(warn ? Level::Warn : Level::Debug, kModule, text);
  }
}

// The host copy object of each slot (an own buffer's in each of its slots), read at every bind without the state's
// lock.
std::shared_mutex g_shadows_lock;
std::vector<ShadowRef> g_shadows;

u32 slot_of(u64 address) { return static_cast<u32>((address - g_range[0].load(kRelaxed)) / kLarge); }

u64 slot_address(u32 slot) { return g_range[0].load(kRelaxed) + u64{slot} * kLarge; }

// Once per process (the Rust's static Onces).
std::atomic<bool> g_said_slots{false};
std::atomic<bool> g_said_buffer{false};
std::atomic<bool> g_said_upload{false};
std::atomic<bool> g_said_refused[3] = {false, false, false};

void said_once(std::atomic<bool>& once, const char* text) {
  if (!once.exchange(true)) say(true, text);
}

// A first-in first-out queue in one block of memory (std::deque allocates for every element of this size): the
// same order, front and end as the deque's.
template <class T>
struct Fifo {
  std::vector<T> items;
  usize head = 0;

  [[nodiscard]] bool empty() const noexcept { return head == items.size(); }
  [[nodiscard]] T& front() { return items[head]; }
  void pop_front() {
    // What the element held is let go here, as the deque's element was.
    items[head] = T{};
    if (++head == items.size()) {
      items.clear();
      head = 0;
    }
  }
  template <class... A>
  void emplace_back(A&&... a) {
    // Before the block would grow: the popped elements in front go, where they are half of it or more.
    if (head != 0 && items.size() == items.capacity() && head >= items.size() - head) {
      items.erase(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(head));
      head = 0;
    }
    items.emplace_back(std::forward<A>(a)...);
  }
};

struct State {
  // By first slot.
  std::map<u32, Buffer> buffers;
  // Slots taken, by any buffer.
  std::vector<bool> taken;
  // By address.
  std::map<u64, Piece> pieces;
  // By each kReach bytes of the arena its system copy meets.
  std::unordered_map<usize, std::vector<u64>> by_system;
  // A buffer object's piece.
  std::unordered_map<usize, u64> by_object;
  Fifo<std::pair<u64, Rest>> resting;
  // Copies waiting for the next submission, and their bytes.
  std::vector<CopyUp> copies;
  u64 bytes = 0;
  std::optional<Upload> upload;
  u64 next_id = 0;
  u64 large_made = 0;
  u64 own_made = 0;
  // The free runs' index of each large buffer, by its slot (detail::Fit; empty until its list is first asked).
  std::vector<detail::Fit> fits;
  // Nodes that left `pieces`, `by_system` (their vectors empty, their room kept) and `by_object`, taken for the
  // next entries: a piece ended and a piece made cost no free and allocation on the title's submitting thread.
  // A node is made only where none is spare, so there are never more than a table held at once.
  std::vector<std::map<u64, Piece>::node_type> spare_pieces;
  std::vector<std::unordered_map<usize, std::vector<u64>>::node_type> spare_parts;
  std::vector<std::unordered_map<usize, u64>::node_type> spare_objects;

  [[nodiscard]] detail::Fit& fit_of(u32 slot) {
    if (slot >= fits.size()) fits.resize(usize{slot} + 1);
    return fits[slot];
  }

  // pieces.insert_or_assign(address, piece), in a spare node where there is one.
  void put_piece(u64 address, Piece&& piece) {
    if (spare_pieces.empty()) {
      pieces.insert_or_assign(address, std::move(piece));
      return;
    }
    auto node = std::move(spare_pieces.back());
    spare_pieces.pop_back();
    node.key() = address;
    node.mapped() = std::move(piece);
    auto put = pieces.insert(std::move(node));
    if (!put.inserted) {
      put.position->second = std::move(put.node.mapped());
      spare_pieces.push_back(std::move(put.node));
    }
  }

  // by_system[part], a new entry in a spare node where there is one.
  [[nodiscard]] std::vector<u64>& part_at(usize part) {
    if (spare_parts.empty()) return by_system[part];
    auto node = std::move(spare_parts.back());
    spare_parts.pop_back();
    node.key() = part;
    auto put = by_system.insert(std::move(node));
    if (!put.inserted) spare_parts.push_back(std::move(put.node));
    return put.position->second;
  }

  // by_object[object] = address, a new entry in a spare node where there is one.
  void put_object(usize object, u64 address) {
    if (spare_objects.empty()) {
      by_object[object] = address;
      return;
    }
    auto node = std::move(spare_objects.back());
    spare_objects.pop_back();
    node.key() = object;
    node.mapped() = address;
    auto put = by_object.insert(std::move(node));
    if (!put.inserted) {
      put.position->second = address;
      spare_objects.push_back(std::move(put.node));
    }
  }

  // The piece holding `address`.
  [[nodiscard]] const std::pair<const u64, Piece>* at(u64 address) const {
    auto it = pieces.upper_bound(address);
    if (it == pieces.begin()) return nullptr;
    --it;
    if (address < it->first + std::max(it->second.len, kUnit)) return &*it;
    return nullptr;
  }

  // Live pieces whose system range meets `[a, b)`, by address.
  [[nodiscard]] std::vector<u64> meeting(usize a, usize b) const {
    std::vector<u64> found;
    const usize last = (std::max(b, a + 1) - 1) / kReach;
    for (usize part = a / kReach; part <= last; ++part) {
      const auto there = by_system.find(part);
      if (there == by_system.end()) continue;
      for (const u64 address : there->second) {
        const auto p = pieces.find(address);
        if (p != pieces.end() && p->second.meets(a, b)) found.push_back(address);
      }
    }
    if (found.size() > 1) {
      std::sort(found.begin(), found.end());
      found.erase(std::unique(found.begin(), found.end()), found.end());
    }
    return found;
  }

  void store_next_rest() {
    next_rest().store(resting.empty() ? ~u64{0} : resting.front().first, std::memory_order_release);
  }

  static std::atomic<u64>& next_rest();

  // What waited for submissions that have now finished is free again; what is let go, for the caller to drop
  // outside the lock.
  std::vector<SettledDrop> settle() {
    const u64 finished = submissions().second;
    std::vector<SettledDrop> dropped;
    while (!resting.empty() && resting.front().first <= finished) {
      Rest rest = std::move(resting.front().second);
      resting.pop_front();
      if (!rest.own) {
        const auto b = buffers.find(rest.slot);
        if (b != buffers.end() && b->second.free) {
          detail::give(*b->second.free, fit_of(rest.slot), rest.first, rest.n);
        }
        if (rest.span) dropped.push_back(SettledDrop{false, std::move(rest.span), {}});
      } else {
        const auto b = buffers.find(rest.slot);
        if (b != buffers.end()) {
          Buffer buffer = std::move(b->second);
          buffers.erase(b);
          std::unique_lock shadows(g_shadows_lock);
          for (u32 s = rest.slot; s < rest.slot + buffer.slots; ++s) {
            taken[s] = false;
            if (s < g_shadows.size()) g_shadows[s] = nullptr;
          }
          // Views staged there answer no more.
          const u64 start = slot_address(rest.slot);
          if (g_calls.stage_changed) g_calls.stage_changed(start, start + u64{buffer.slots} * kLarge);
          dropped.push_back(SettledDrop{true, {}, std::move(buffer)});
        }
      }
    }
    store_next_rest();
    return dropped;
  }

  // The first run of `n` free slots.
  [[nodiscard]] std::optional<u32> free_slots(u32 n) const {
    u32 run = 0;
    for (usize i = 0; i < taken.size(); ++i) {
      run = taken[i] ? 0 : run + 1;
      if (run == n) return static_cast<u32>(i + 1 - n);
    }
    return std::nullopt;
  }

  // A buffer of `slots` slots, `size` bytes, its host copy over its slots' addresses; `large` with all its units free.
  std::optional<u32> new_buffer(u32 slots, u64 size, bool large) {
    if (taken.empty()) taken.assign(static_cast<usize>(g_range[1].load(kRelaxed) / kLarge), false);
    const auto slot = free_slots(slots);
    if (!slot) {
      said_once(g_said_slots,
                "pieces: their address range is full; buffers made from now on are served from title memory (said "
                "once; counted)");
      return std::nullopt;
    }
    if (!g_calls.host_present || !g_calls.host_present()) return std::nullopt;
    // A large buffer is a reserved one where the host can: in the common state, as a committed one is.
    HostRef sparse;
    if (large) {
      if (g_calls.sparse_new) sparse = g_calls.sparse_new(size);
      if (!sparse && g_calls.sparse_whole) g_calls.sparse_whole();
    }
    HostRef resource;
    if (sparse) {
      if (g_calls.note_buffer) {
        g_calls.note_buffer("streamed geometry's pieces, reserved", g_calls.sparse_resource(sparse), size);
      }
      resource = g_calls.sparse_resource(sparse);
    } else if (g_calls.uav_buffer) {
      resource = g_calls.uav_buffer(size);
    }
    if (!resource) {
      said_once(g_said_buffer,
                "pieces: no buffer on the card for more pieces; buffers made from now on are served from title "
                "memory (said once; counted)");
      return std::nullopt;
    }
    const u64 start = slot_address(*slot);
    if (g_calls.name) {
      g_calls.name(resource, std::format("pieces {:#x}+{:#x}, {}", start, size, large ? "large" : "a piece's own"));
    }
    ShadowRef shadow = g_calls.make_shadow ? g_calls.make_shadow(resource, start, size) : nullptr;
    {
      std::unique_lock shadows(g_shadows_lock);
      for (u32 s = *slot; s < *slot + slots; ++s) {
        taken[s] = true;
        if (s < g_shadows.size()) g_shadows[s] = shadow;
      }
      if (g_calls.stage_changed) g_calls.stage_changed(start, start + u64{slots} * kLarge);
    }
    Buffer b{std::move(resource), slots, std::nullopt, std::move(sparse)};
    if (large) b.free = std::map<u32, u32>{{0u, kUnits}};
    buffers.insert_or_assign(*slot, std::move(b));
    // The slot's index of free runs is built from this buffer's list at its first use.
    fit_of(*slot).most.clear();
    if (large) {
      ++large_made;
    } else {
      ++own_made;
    }
    return slot;
  }

  struct Room {
    u32 slot = 0;
    u64 offset = 0;
    HostRef span;
  };

  // Room for a piece of `len` bytes: its slot and offset, and the chunks it holds of a reserved buffer.
  std::optional<Room> room(u64 len) {
    if (len > kOwn) {
      const u64 size = (len + kTail + 0xFFFF) / 0x10000 * 0x10000;
      const auto slot = new_buffer(static_cast<u32>((size + kLarge - 1) / kLarge), size, false);
      if (!slot) return std::nullopt;
      return Room{*slot, 0, nullptr};
    }
    const u32 n = static_cast<u32>(len / kUnit);
    std::optional<std::pair<u32, u32>> found;
    for (auto& [slot, b] : buffers) {
      if (!b.free) continue;
      if (const auto first = detail::take_units(*b.free, fit_of(slot), n)) {
        found = std::pair{slot, *first};
        break;
      }
    }
    if (!found) {
      const auto slot = new_buffer(1, kLarge, true);
      if (!slot) return std::nullopt;
      const auto b = buffers.find(*slot);
      if (b == buffers.end() || !b->second.free) return std::nullopt;
      const auto first = detail::take_units(*b->second.free, fit_of(*slot), n);
      if (!first) return std::nullopt;
      found = std::pair{*slot, *first};
    }
    const auto [slot, first] = *found;
    const u64 offset = u64{first} * kUnit;
    const auto b = buffers.find(slot);
    if (b == buffers.end()) return std::nullopt;
    HostRef span;
    if (b->second.sparse) {
      span = g_calls.sparse_span ? g_calls.sparse_span(b->second.sparse, offset, len) : nullptr;
      if (!span) {
        if (b->second.free) detail::give(*b->second.free, fit_of(slot), first, n);
        return std::nullopt;
      }
    }
    return Room{slot, offset, std::move(span)};
  }

  // The piece at `address` is released: its space rests until the submissions started now have finished, and the
  // staged views' entries of the views the title made of it end.
  void release(u64 address) { release(address, by_object.end()); }

  // The same, where the caller found `known` in by_object (its end: nothing found): the object's entry is not
  // looked up again where it is that one.
  void release(u64 address, std::unordered_map<usize, u64>::iterator known) {
    const auto it = pieces.find(address);
    if (it == pieces.end()) return;
    // Its node waits for the next piece made.
    auto node = pieces.extract(it);
    Piece p = std::move(node.mapped());
    spare_pieces.push_back(std::move(node));
    if (g_calls.stage_left) g_calls.stage_left(address, address + std::max<u64>(p.len, 1));
    const usize last = (p.system + std::max<usize>(p.used, 1) - 1) / kReach;
    for (usize part = p.system / kReach; part <= last; ++part) {
      const auto there = by_system.find(part);
      if (there == by_system.end()) continue;
      std::erase(there->second, address);
      if (there->second.empty()) spare_parts.push_back(by_system.extract(there));
    }
    const auto o = known != by_object.end() && known->first == p.object ? known : by_object.find(p.object);
    if (o != by_object.end() && o->second == address) spare_objects.push_back(by_object.extract(o));
    const u64 started = submissions().first;
    const auto b = buffers.find(p.slot);
    const bool own = b != buffers.end() && !b->second.free;
    Rest rest;
    if (own) {
      rest = Rest{true, p.slot, 0, 0, nullptr};
    } else {
      rest = Rest{false, p.slot, static_cast<u32>(p.offset / kUnit), static_cast<u32>(p.len / kUnit), std::move(p.span)};
    }
    resting.emplace_back(started, std::move(rest));
    store_next_rest();
  }

  // `len` bytes of upload memory cut from the current upload buffer, or what must be made first (`want`). `made`:
  // memory made for an earlier Want of the same `len`. What is not used any more is handed back in `spare`.
  bool cut(u64 len, std::optional<Made> made, Cut& out, std::optional<Made>& spare, Want& want) {
    if (len > kOwnUpload) {
      if (made && made->own) {
        out = Cut{std::move(made->buffer), 0, made->data};
        return true;
      }
      want = Want{true, len};
      return false;
    }
    const u64 len16 = (len + 15) / 16 * 16;
    if (!upload || upload->used + len16 > kUpload) {
      if (made && !made->own) {
        std::optional<Upload> old = std::move(upload);
        upload = std::move(made->upload);
        if (old) spare = Made{false, nullptr, nullptr, std::move(*old)};
      } else {
        want = Want{false, 0};
        return false;
      }
    } else {
      spare = std::move(made);
    }
    if (!upload) {
      want = Want{false, 0};
      return false;
    }
    const u64 at = upload->used;
    upload->used += len16;
    out = Cut{upload->buffer, at, upload->data + at};
    return true;
  }
};

std::mutex g_state_lock;
std::optional<State> g_state;
// Lock-free mirrors of State::copies non-empty and the earliest State::resting submission number, so take skips the
// lock when idle.
std::atomic<bool> g_has_copies{false};
std::atomic<u64> g_next_rest{~u64{0}};
// Signalled when a submission took what waited.
std::condition_variable g_drained;

std::atomic<u64>& State::next_rest() { return g_next_rest; }

State& state_or_new() {
  if (!g_state) g_state.emplace();
  return *g_state;
}

void reap(std::vector<SettledDrop>&& dropped) {
  if (g_calls.reap_now) g_calls.reap_now(std::move(dropped));
}

// The upload memory `want` asks for. Called with no lock held: a creation is a driver call.
std::optional<Made> make_upload(const Want& want) {
  if (!g_calls.host_present || !g_calls.host_present()) return std::nullopt;
  if (!g_calls.upload_buffer) return std::nullopt;
  if (want.own) {
    auto made = g_calls.upload_buffer(want.len);
    if (!made) return std::nullopt;
    return Made{true, std::move(made->first), made->second, {}};
  }
  auto made = g_calls.upload_buffer(kUpload);
  if (!made) return std::nullopt;
  if (g_calls.name) g_calls.name(made->first, "the pieces' upload memory");
  return Made{false, nullptr, nullptr, Upload{std::move(made->first), made->second, 0}};
}

// `len` bytes of upload memory. The lock protects the table only: memory to be made is made with the lock let go,
// then the cut is made with it (the spare let go after the lock).
std::optional<Cut> upload(u64 len) {
  Want want;
  {
    std::lock_guard g(g_state_lock);
    Cut cut;
    std::optional<Made> spare;
    if (state_or_new().cut(len, std::nullopt, cut, spare, want)) return cut;
  }
  std::optional<Made> made = make_upload(want);
  if (!made) return std::nullopt;
  Cut cut;
  std::optional<Made> spare;
  Want again;
  {
    std::lock_guard g(g_state_lock);
    if (!state_or_new().cut(len, std::move(made), cut, spare, again)) return std::nullopt;
  }
  spare.reset();
  return cut;
}

void wait_for_room(u64 len) {
  std::unique_lock g(g_state_lock);
  const auto full = [len] { return g_state && g_state->bytes > 0 && g_state->bytes + len > kMost; };
  if (full()) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (full()) {
      if (std::chrono::steady_clock::now() >= until) break;
      g_drained.wait_until(g, until);
    }
  }
  state_or_new().bytes += len;
}

void release_room(u64 len) {
  std::lock_guard g(g_state_lock);
  if (g_state) g_state->bytes = g_state->bytes > len ? g_state->bytes - len : 0;
}

void go_up(u64 address, u64 id, usize system, usize len, u64 at) {
  if (len == 0) return;
  wait_for_room(len);
  const auto cut = upload(len);
  if (!cut) {
    said_once(g_said_upload, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
    release_room(len);
    return;
  }
  if (g_calls.read_title) {
    (void)g_calls.read_title(reinterpret_cast<const u8*>(system), std::span<u8>(cut->data, len));
  }
  std::lock_guard g(g_state_lock);
  State& s = state_or_new();
  const auto p = s.pieces.find(address);
  const Buffer* b = nullptr;
  if (p != s.pieces.end() && p->second.id == id) {
    const auto bi = s.buffers.find(p->second.slot);
    if (bi != s.buffers.end()) b = &bi->second;
  }
  if (b == nullptr) {
    s.bytes = s.bytes > len ? s.bytes - len : 0;
    return;
  }
  s.copies.push_back(CopyUp{kCopyClassPieces, b->resource, cut->buffer, cut->offset, p->second.offset + at, len});
  g_has_copies.store(true, std::memory_order_release);
}

}  // namespace

const PiecesCalls& pieces_calls() noexcept { return g_calls; }
void set_pieces_calls(const PiecesCalls& calls) noexcept { g_calls = calls; }

void open(usize base, usize len) {
  const u64 slots = u64{len} / kLarge;
  g_range[0].store(base, kRelaxed);
  g_range[1].store(slots * kLarge, kRelaxed);
  {
    std::unique_lock shadows(g_shadows_lock);
    g_shadows.assign(static_cast<usize>(slots), nullptr);
  }
  say(false, std::format("pieces: buffers of streamed memory are named by addresses in this range base={:#x} len={:#x} "
                         "slots={}",
                         base, slots * kLarge, slots));
}

void not_reserved(usize len) {
  say(true, std::format("pieces: their address range could not be reserved; streamed buffers are served from title "
                        "memory len={:#x}",
                        len));
}

bool holds(u64 at, u64 len) noexcept {
  (void)len;
  return at - g_range[0].load(kRelaxed) < g_range[1].load(kRelaxed);
}

void classes(usize placed, usize vertex) noexcept {
  g_classes[0].store(placed, kRelaxed);
  g_classes[1].store(vertex, kRelaxed);
}

std::optional<u64> make(usize object, usize vtable, usize system, usize len, u16 bind) {
  (void)vtable;
  (void)bind;
  if (g_range[1].load(kRelaxed) == 0) return std::nullopt;
  if (!in_arena(system, std::max<usize>(len, 1))) {
    // The object was made before, over memory in the arena, and not ended since: that piece is not its any more.
    std::lock_guard g(g_state_lock);
    if (g_state) {
      if (const auto old = g_state->by_object.find(object); old != g_state->by_object.end()) {
        g_state->release(old->second, old);
      }
    }
    return std::nullopt;
  }
  const u64 plen = (std::max<u64>(len, 1) + kUnit - 1) / kUnit * kUnit;
  std::vector<SettledDrop> settled_drop;
  u64 address = 0;
  u64 id = 0;
  {
    std::lock_guard g(g_state_lock);
    State& s = state_or_new();
    settled_drop = s.settle();
    // The same object made again with no end between: its piece is not the title's any more.
    if (const auto old = s.by_object.find(object); old != s.by_object.end()) s.release(old->second, old);
    auto room = s.room(plen);
    if (!room) return std::nullopt;
    address = slot_address(room->slot) + room->offset;
    s.next_id += 1;
    id = s.next_id;
    s.put_piece(address, Piece{id, room->slot, room->offset, plen, system, len, object, false,
                                             std::move(room->span)});
    const usize last = (system + std::max<usize>(len, 1) - 1) / kReach;
    for (usize part = system / kReach; part <= last; ++part) s.part_at(part).push_back(address);
    s.put_object(object, address);
  }
  if (!settled_drop.empty()) reap(std::move(settled_drop));
  go_up(address, id, system, len, 0);
  return address;
}

void unmade(u64 address) {
  std::lock_guard g(g_state_lock);
  if (g_state) g_state->release(address);
}

void ended(usize object, usize system) {
  if (g_range[1].load(kRelaxed) == 0) return;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  if (const auto a = g_state->by_object.find(object); a != g_state->by_object.end()) {
    g_state->release(a->second, a);
  } else {
    (void)in_arena(system, 1);  // counted (diagnostics) where in the arena
  }
}

std::vector<CopyUp> take() {
  if (!g_has_copies.load(std::memory_order_acquire) &&
      g_next_rest.load(std::memory_order_acquire) > submissions().second) {
    return {};
  }
  std::vector<SettledDrop> settled_drop;
  std::vector<CopyUp> copies;
  u64 had = 0;
  {
    std::lock_guard g(g_state_lock);
    if (!g_state) return {};
    settled_drop = g_state->settle();
    copies = std::move(g_state->copies);
    g_state->copies.clear();
    g_has_copies.store(false, std::memory_order_release);
    had = g_state->bytes;
    g_state->bytes = 0;
  }
  if (!settled_drop.empty()) reap(std::move(settled_drop));
  if (had != 0) g_drained.notify_all();
  return copies;
}

void filled(usize system, usize len) {
  if (g_range[1].load(kRelaxed) == 0 || len == 0) return;
  struct Found {
    u64 address;
    u64 id;
    usize from;
    usize n;
    u64 at;
  };
  std::vector<Found> found;
  {
    std::lock_guard g(g_state_lock);
    if (!g_state) return;
    const usize a = system;
    const usize b = system + len;
    for (const u64 address : g_state->meeting(a, b)) {
      const auto p = g_state->pieces.find(address);
      if (p == g_state->pieces.end()) continue;
      const usize from = std::max(a, p->second.system);
      const usize to = std::min(b, p->second.system + p->second.used);
      if (to > from) found.push_back(Found{address, p->second.id, from, to - from, u64{from - p->second.system}});
    }
  }
  for (const Found& f : found) go_up(f.address, f.id, f.from, f.n, f.at);
}

void released(usize system, usize len) {
  if (g_range[1].load(kRelaxed) == 0) return;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  for (const u64 address : g_state->meeting(system, system + std::max<usize>(len, 1))) g_state->release(address);
}

ShadowRef answer(u64 address) {
  if (!holds(address, 1)) return nullptr;
  std::shared_lock shadows(g_shadows_lock);
  const u32 slot = slot_of(address);
  if (slot >= g_shadows.size()) return nullptr;
  return g_shadows[slot];
}

std::optional<u64> system(u64 address) {
  if (!holds(address, 1)) return std::nullopt;
  std::lock_guard g(g_state_lock);
  if (!g_state) return std::nullopt;
  const auto* p = g_state->at(address);
  if (p == nullptr) return std::nullopt;
  return u64{p->second.system} + (address - p->first);
}

u64 readable(u64 at, u64 len, Reader reader) {
  (void)reader;
  if (!holds(at, len)) return at;
  std::lock_guard g(g_state_lock);
  const auto* p = g_state ? g_state->at(at) : nullptr;
  if (p == nullptr) return at;
  return u64{p->second.system} + (at - p->first);
}

std::optional<u64> readable_unwritten(u64 at, u64 len, Reader reader) {
  (void)reader;
  if (!holds(at, len)) return at;
  std::lock_guard g(g_state_lock);
  const auto* p = g_state ? g_state->at(at) : nullptr;
  if (p == nullptr) return at;
  if (p->second.written) return std::nullopt;
  return u64{p->second.system} + (at - p->first);
}

void gpu_written(u64 address, u64 len) {
  (void)len;
  std::lock_guard g(g_state_lock);
  if (!g_state) return;
  const auto* p = g_state->at(address);
  if (p == nullptr) return;
  g_state->pieces.find(p->first)->second.written = true;
}

void refused(Refused what, u64 at, u64 len) {
  static constexpr const char* kRefusals[3] = {"post-build sizes", "list writes", "title copies in memory"};
  const usize k = static_cast<usize>(what);
  if (!g_said_refused[k].exchange(true)) {
    say(true, std::format("pieces: a write of the layer's own at a piece's address is refused ({}; said once per "
                          "kind, counted) at={:#x} len={}",
                          kRefusals[k], at, len));
  }
}

std::optional<u64> alias_source(usize object, u64 size) {
  (void)size;
  if (g_range[1].load(kRelaxed) == 0) return std::nullopt;
  std::lock_guard g(g_state_lock);
  if (!g_state) return std::nullopt;
  const auto a = g_state->by_object.find(object);
  if (a == g_state->by_object.end()) return std::nullopt;
  return a->second;
}

namespace detail {

void reset_for_tests() {
  {
    std::lock_guard g(g_state_lock);
    g_state.reset();
  }
  {
    std::unique_lock shadows(g_shadows_lock);
    g_shadows.clear();
  }
  g_range[0].store(0, kRelaxed);
  g_range[1].store(0, kRelaxed);
  g_classes[0].store(0, kRelaxed);
  g_classes[1].store(0, kRelaxed);
  g_has_copies.store(false);
  g_next_rest.store(~u64{0});
}

namespace {

// The first `n` units of the free run at `it`, a run of `n` units or more, are taken.
void take_at(std::map<u32, u32>& free, std::map<u32, u32>::iterator it, u32 n) {
  const u32 rest = it->second > n ? it->second - n : 0;
  if (rest == 0) {
    free.erase(it);
    return;
  }
  // The rest of the run keeps its node, keyed anew (no free and allocation on the title's submitting thread).
  const u32 from = it->first + n;
  auto node = free.extract(it);
  node.key() = from;
  node.mapped() = rest;
  if (const auto r = free.insert(std::move(node)); !r.inserted) r.position->second = rest;
}

static_assert((u64{kFitLeaves} << kFitShift) >= kUnits);

// The index's entry of the units a run at `unit` starts in (the last entry: every unit from its first on).
usize fit_leaf(u32 unit) { return usize{kFitLeaves} + std::min<u32>(unit >> kFitShift, kFitLeaves - 1); }

// The index of the runs as they are.
void fit_build(Fit& fit, const std::map<u32, u32>& free) {
  fit.most.assign(usize{kFitLeaves} * 2, u32{0});
  for (const auto& [first, len] : free) {
    u32& entry = fit.most[fit_leaf(first)];
    entry = std::max(entry, len);
  }
  for (usize i = kFitLeaves - 1; i >= 1; --i) fit.most[i] = std::max(fit.most[2 * i], fit.most[2 * i + 1]);
}

// A free run of `len` units starts at `first` now: no number over it is under `len`.
void fit_raise(Fit& fit, u32 first, u32 len) {
  for (usize i = fit_leaf(first); i >= 1 && fit.most[i] < len; i /= 2) fit.most[i] = len;
}

}  // namespace

std::optional<u32> take_units(std::map<u32, u32>& free, u32 n) {
  const auto it = std::find_if(free.begin(), free.end(), [n](const auto& e) { return e.second >= n; });
  if (it == free.end()) return std::nullopt;
  const u32 first = it->first;
  take_at(free, it, n);
  return first;
}

namespace {

// give, and the run the given units are in afterwards: its first unit and its units.
std::pair<u32, u32> give_run(std::map<u32, u32>& free, u32 first, u32 n) {
  auto it = free.lower_bound(first);
  if (it != free.begin()) {
    const auto before = std::prev(it);
    if (before->first + before->second == first) {
      // The run before grows in place (its key stays), taking the run after too.
      u32 total = before->second + n;
      if (const auto after = free.find(first + n); after != free.end()) {
        total += after->second;
        free.erase(after);
      }
      before->second = total;
      return {before->first, total};
    }
  }
  if (const auto after = free.find(first + n); after != free.end()) {
    // The run after takes the given units in front of it: its node, keyed anew.
    const u32 total = n + after->second;
    auto node = free.extract(after);
    node.key() = first;
    node.mapped() = total;
    if (const auto r = free.insert(std::move(node)); !r.inserted) r.position->second = total;
    return {first, total};
  }
  free.insert_or_assign(first, n);
  return {first, n};
}

}  // namespace

void give(std::map<u32, u32>& free, u32 first, u32 n) { (void)give_run(free, first, n); }

std::optional<u32> take_units(std::map<u32, u32>& free, Fit& fit, u32 n) {
  // No units: the scan's answer (the first run, left as it is); the index stays as it is.
  if (n == 0) return take_units(free, n);
  if (fit.most.empty()) fit_build(fit, free);
  std::vector<u32>& most = fit.most;
  // most[1] under n: no run has n units.
  while (most[1] >= n) {
    // The lowest entry that may have a run of n units: every run that starts under its units is shorter.
    usize i = 1;
    while (i < kFitLeaves) i = most[2 * i] >= n ? 2 * i : 2 * i + 1;
    const u32 block = static_cast<u32>(i - kFitLeaves);
    const bool last = block + 1 == kFitLeaves;
    const u32 end = (block + 1) << kFitShift;
    u32 longest = 0;
    for (auto it = free.lower_bound(block << kFitShift); it != free.end() && (last || it->first < end); ++it) {
      const u32 len = it->second;
      if (len >= n) {
        // The lowest run of n units or more: the one the scan from the list's start finds.
        const u32 first = it->first;
        take_at(free, it, n);
        if (len > n) fit_raise(fit, first + n, len - n);
        return first;
      }
      longest = std::max(longest, len);
    }
    // No run that starts in these units has n: the entry is their longest now, and the next that may is tried.
    most[i] = longest;
    for (i /= 2; i >= 1; i /= 2) most[i] = std::max(most[2 * i], most[2 * i + 1]);
  }
  return std::nullopt;
}

void give(std::map<u32, u32>& free, Fit& fit, u32 first, u32 n) {
  const auto [at, len] = give_run(free, first, n);
  if (fit.most.empty()) {
    fit_build(fit, free);
  } else {
    fit_raise(fit, at, len);
  }
}

}  // namespace detail

}  // namespace larp::gpu::pieces
