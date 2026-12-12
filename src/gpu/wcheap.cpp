// wcheap.rs (larp-gpu at 06c7b857) but diagnostics: see gpu/wcheap.h.
#include "larp/gpu/wcheap.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::wcheap {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

WcheapCalls real_calls() noexcept {
  WcheapCalls c;
  c.in_wc_heap = [](usize at, usize len) { return regions::in_wc_heap(at, len); };
  c.in_coherent = [](usize at, usize len) { return regions::in_coherent(at, len); };
  c.meets_wc_heap = [](usize at, usize len) { return regions::meets_wc_heap(at, len); };
  c.take = [](usize start, usize len) { return regions::take(start, len); };
  c.untake = [](usize start) { return regions::untake(start); };
  c.touches_taken = [](usize at, usize len) { return regions::touches_taken(at, len); };
  c.in_taken = [](usize at, usize len) { return regions::in_taken(at, len); };
  c.taken_meeting = [](usize at, usize len) { return regions::taken_meeting(at, len); };
  c.decide = [](u16 bind, u16 mem_flags, usize start, usize len) { return bufobj::decide(bind, mem_flags, start, len); };
  c.make_object = [](usize start, usize len, u16 bind, u16 mem_flags, bufobj::Heap heap, bool by_api, bool borrowed) {
    return bufobj::Object::make(start, len, bind, mem_flags, heap, by_api, borrowed);
  };
  c.created = [](const bufobj::ObjectRef& object) { return bufobj::created(object); };
  c.allocated_over = [](usize start, usize len) { return bufobj::allocated_over(start, len); };
  c.left_out = [](bufobj::Out why) { bufobj::left_out(why); };
  c.created_borrowed = [](const bufobj::ObjectRef& object) { return bufobj::created_borrowed(object); };
  c.meets = [](usize start, usize len) { return bufobj::meets(start, len); };
  c.borrowed_out = [](bufobj::Out why) { bufobj::borrowed_out(why); };
  c.released = [](usize start) { return bufobj::released(start); };
  c.released_borrowed = [](usize start) { return bufobj::released_borrowed(start); };
  c.at = [](usize start) { return bufobj::at(start); };
  c.holding = [](usize address) { return bufobj::holding(address); };
  c.leave = [](const bufobj::Object& object, bufobj::Leave why) { object.leave(why); };
  c.lock_opened = [](const bufobj::Object& object) { bufobj::lock_opened(object); };
  c.lock_closing = [](const bufobj::Object& object) { return bufobj::lock_closing(object); };
  c.closed = [](const bufobj::Object& object, bufobj::Closed how) { bufobj::closed(object, how); };
  c.register_object = [](const bufobj::ObjectRef& object) { shadow::register_object(object); };
  c.let_go_object = [](const bufobj::ObjectRef& object) { shadow::let_go_object(object); };
  c.let_go_taken = [](u64 start) { return shadow::let_go_taken(start); };
  c.meets_registered = [](usize start, usize len) { return shadow::meets_registered(start, len); };
  c.taken_written = [](u64 start) { return shadow::taken_written(start); };
  c.object_written = [](const bufobj::ObjectRef& object) { return shadow::object_written(object); };
  c.rb_created = [](usize start, usize len, bool coherent) { copyback::readbacks::created(start, len, coherent); };
  c.rb_released = [](usize start) { return copyback::readbacks::released(start); };
  c.rb_at = [](usize start) { return copyback::readbacks::at(start); };
  c.rb_locked = [](copyback::readbacks::Readback& rb, bool read) { copyback::readbacks::locked(rb, read); };
  c.rb_closing = [](copyback::readbacks::Readback& rb) { copyback::readbacks::closing(rb); };
  c.end = [](usize from, usize to, finals::Ended why) { finals::end(from, to, why); };
  c.end_origin = [](finals::Class cls, usize origin, finals::Ended why) { finals::end_origin(cls, origin, why); };
  c.make = [](finals::Class cls, usize start, usize end, usize origin, const char* how) {
    return finals::make(cls, start, end, origin, how);
  };
  c.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::wcheap", text); };
  return c;
}

#define LARP_WCHEAP_FILL(e) \
  if (out.e == nullptr) out.e = real.e;

WcheapCalls filled(const WcheapCalls& in) noexcept {
  const WcheapCalls real = real_calls();
  WcheapCalls out = in;
  LARP_WCHEAP_FILL(in_wc_heap)
  LARP_WCHEAP_FILL(in_coherent)
  LARP_WCHEAP_FILL(meets_wc_heap)
  LARP_WCHEAP_FILL(take)
  LARP_WCHEAP_FILL(untake)
  LARP_WCHEAP_FILL(touches_taken)
  LARP_WCHEAP_FILL(in_taken)
  LARP_WCHEAP_FILL(taken_meeting)
  LARP_WCHEAP_FILL(decide)
  LARP_WCHEAP_FILL(make_object)
  LARP_WCHEAP_FILL(created)
  LARP_WCHEAP_FILL(allocated_over)
  LARP_WCHEAP_FILL(left_out)
  LARP_WCHEAP_FILL(created_borrowed)
  LARP_WCHEAP_FILL(meets)
  LARP_WCHEAP_FILL(borrowed_out)
  LARP_WCHEAP_FILL(released)
  LARP_WCHEAP_FILL(released_borrowed)
  LARP_WCHEAP_FILL(at)
  LARP_WCHEAP_FILL(holding)
  LARP_WCHEAP_FILL(leave)
  LARP_WCHEAP_FILL(lock_opened)
  LARP_WCHEAP_FILL(lock_closing)
  LARP_WCHEAP_FILL(closed)
  LARP_WCHEAP_FILL(register_object)
  LARP_WCHEAP_FILL(let_go_object)
  LARP_WCHEAP_FILL(let_go_taken)
  LARP_WCHEAP_FILL(meets_registered)
  LARP_WCHEAP_FILL(taken_written)
  LARP_WCHEAP_FILL(object_written)
  LARP_WCHEAP_FILL(rb_created)
  LARP_WCHEAP_FILL(rb_released)
  LARP_WCHEAP_FILL(rb_at)
  LARP_WCHEAP_FILL(rb_locked)
  LARP_WCHEAP_FILL(rb_closing)
  LARP_WCHEAP_FILL(end)
  LARP_WCHEAP_FILL(end_origin)
  LARP_WCHEAP_FILL(make)
  LARP_WCHEAP_FILL(warn)
  return out;
}

#undef LARP_WCHEAP_FILL

WcheapCalls& calls_cell() noexcept {
  static WcheapCalls calls = real_calls();
  return calls;
}

const WcheapCalls& C() noexcept { return calls_cell(); }

// What the title's creation of a buffer under way on this thread says
// (`creating`), and what was taken inside it.
struct Creating {
  u16 bind = 0;
  u16 mem_flags = 0;
  // The creation allocates the memory (from the heap for cpu_kind 0/1).
  bool allocates = false;
  bool initial_data = false;
  // Inside the ring fill: a ring member.
  bool ring = false;
  // Inside the creation of rings whose members are taken.
  bool taken_ring = false;
  // Inside the creation of rings whose members are buffer objects.
  bool object_ring = false;
  // The resource the layer registered inside it: (start, bytes, taken).
  struct Registered {
    usize start;
    usize len;
    bool taken;
  };
  std::optional<Registered> registered;
  // Taken as a readback object.
  bool readback = false;
  // The class's rule for it, once its memory is known.
  std::optional<std::expected<bufobj::Heap, bufobj::Out>> decided;
};

thread_local std::optional<Creating> t_creating;
// The buffer object the layer registered inside the creation under way on this thread.
thread_local bufobj::ObjectRef t_object;
// Ring fill calls open on this thread.
thread_local u32 t_ring_depth = 0;
// Calls open on this thread of the functions that make the rings whose members are taken.
thread_local u32 t_taken_ring_depth = 0;
// Calls open on this thread of the functions that make the rings whose members are buffer objects.
thread_local u32 t_object_ring_depth = 0;

void step(u32& depth, bool entering) noexcept { depth = entering ? depth + 1 : (depth == 0 ? 0 : depth - 1); }

// The bind flags the take is for: unordered access, or a copy destination.
bool take_bind(u16 bind) noexcept { return (bind & 0x80) != 0 || bind == 0x104 || bind == 0x108; }

// The bind the class's rule is asked with for the creation `c`: a member of a
// ring made inside object_rings_making's functions is asked without its
// copy-destination bit (0x100).
u16 class_bind(const Creating& c) noexcept {
  return c.object_ring && (c.bind & 0x80) == 0 ? static_cast<u16>(c.bind & ~u16{0x100}) : c.bind;
}

std::atomic<bool> g_borrowed_releases{false};
// Read locks on taken buffers since the start (must be 0).
std::atomic<u64> g_read_locks_taken{0};
// Creations over a taken buffer whose release was not seen, since the start (must be 0).
std::atomic<u64> g_stale_takes{0};
// The registration away from the buffer's memory is said once.
std::atomic<bool> g_said_away{false};

// A write lock seen open, by its pointer.
struct Open {
  usize end = 0;
  // Locks opened on the range and not yet unlocked.
  u32 openers = 0;
};
std::mutex g_open_lock;
std::map<usize, Open> g_open;

// Whether `resource` is a taken buffer (its range is the GPU's).
bool is_taken(const Resource& resource) {
  return resource.len > 0 && C().touches_taken(resource.memory, resource.len) &&
         C().in_taken(resource.memory, resource.len);
}

// The buffer object of the class that `lock` is on: the object at the lock's
// resource's memory, else the one holding its pointer.
bufobj::ObjectRef lock_object(const Lock& lock) {
  bufobj::ObjectRef object;
  if (lock.resource) object = C().at(lock.resource->memory);
  if (object == nullptr) object = C().holding(lock.ptr);
  if (object == nullptr || !object->in_class()) return nullptr;
  return object;
}

// At the return of a creation that allocated `resource`'s memory: the object
// of the class, if the creation made one, goes into its registry (registered
// now if no resource of the API was), and objects still registered over its
// memory whose release was not seen are let go. Whether it is of the class
// and at the buffer's memory.
bool object_created(const Resource& resource) {
  if (!t_creating) return false;
  Creating c = *t_creating;
  bufobj::ObjectRef object = std::exchange(t_object, nullptr);
  if (object != nullptr) {
    if (object->start != resource.memory && !g_said_away.exchange(true, kRelaxed)) {
      C().warn(std::format("buffer objects: the resource registered inside a creation is not at the buffer's memory "
                           "(said once) registered={:#x} memory={:#x}",
                           object->start, resource.memory));
    }
  } else if (!c.registered && resource.memory != 0 && resource.len > 0 && !resource.texture()) {
    const auto decided = C().decide(class_bind(c), c.mem_flags, resource.memory, resource.len);
    c.decided = decided;
    t_creating = c;
    if (decided) {
      object = C().make_object(resource.memory, resource.len, c.bind, c.mem_flags, *decided, false, false);
      C().register_object(object);
    }
  }
  const std::vector<bufobj::ObjectRef> stale =
      object != nullptr ? C().created(object) : C().allocated_over(resource.memory, resource.len);
  for (const bufobj::ObjectRef& gone : stale) C().let_go_object(gone);
  return object != nullptr && object->start == resource.memory;
}

// At the return of a creation that allocated `resource`'s memory (mem_flags
// bit 2), in either heap: the take this creation made, if any, returned.
// Another take still standing over memory just allocated is one whose
// release was not seen: it is given back (counted; must not happen).
std::optional<usize> stale_takes_of(const Resource& resource) {
  std::optional<usize> mine;
  if (t_creating && t_creating->registered && t_creating->registered->taken) mine = t_creating->registered->start;
  if (resource.memory == 0 || resource.len == 0 || (resource.mem_flags & 4) == 0) return mine;
  for (const usize start : C().taken_meeting(resource.memory, resource.len)) {
    if (mine && *mine == start) continue;
    // A readback object's entry goes with its take, as at its release.
    C().rb_released(start);
    C().untake(start);
    C().let_go_taken(static_cast<u64>(start));
    if (g_stale_takes.fetch_add(1, kRelaxed) == 0) {
      C().warn(std::format("a buffer was created over a buffer the GPU owns whose release was not seen: the old one "
                           "is given back (said once; counted) taken={:#x} memory={:#x} len={} bind={:#x}",
                           start, resource.memory, resource.len, resource.bind));
    }
  }
  return mine;
}

}  // namespace

const WcheapCalls& wcheap_calls() noexcept { return C(); }

void set_wcheap_calls(const WcheapCalls& calls) noexcept { calls_cell() = filled(calls); }

void ring_filling(bool entering) noexcept { step(t_ring_depth, entering); }

void taken_rings_making(bool entering) noexcept { step(t_taken_ring_depth, entering); }

void object_rings_making(bool entering) noexcept { step(t_object_ring_depth, entering); }

void creating(u16 bind, u16 mem_flags, bool allocates, bool initial_data) {
  const bool ring = t_ring_depth > 0;
  Creating c;
  c.bind = bind;
  c.mem_flags = mem_flags;
  c.allocates = allocates;
  c.initial_data = initial_data;
  c.ring = ring;
  c.taken_ring = ring && t_taken_ring_depth > 0;
  c.object_ring = ring && t_object_ring_depth > 0;
  t_creating = c;
  t_object = nullptr;
}

shadow::Registered registering(usize start, usize len) {
  using Kind = shadow::Registered::Kind;
  shadow::Registered out;
  if (!t_creating) return out;
  Creating c = *t_creating;
  if (c.registered) return out;
  // A readback object, in either heap: the readback mark and a GPU-write
  // bind, memory the creation allocated. The GPU's from now on.
  if (c.allocates && (c.bind & 0x80) != 0 && ((c.mem_flags >> 3) & 2) != 0 && (c.mem_flags & 0x1F80) != 0x980 &&
      len > 0) {
    const bool coherent = C().in_coherent(start, len);
    if ((coherent || C().in_wc_heap(start, len)) && C().take(start, len)) {
      c.registered = Creating::Registered{start, len, true};
      c.readback = true;
      c.decided = std::unexpected(bufobj::Out::ReadbackObject);
      t_creating = c;
      C().rb_created(start, len, coherent);
      out.kind = Kind::Taken;
      out.data = true;
      return out;
    }
  }
  const bool candidate = c.allocates && take_bind(class_bind(c)) && (c.mem_flags & 3) <= 1 &&
                         (c.mem_flags & 0x1F80) != 0x980 && C().in_wc_heap(start, len);
  // Why a candidate is not taken (counted by the diagnostics): a member of a
  // ring whose members are not taken, a readback ring, or its range is the
  // GPU's in part already.
  bool left = false;
  if (candidate) {
    if (c.ring && !c.taken_ring) {
      left = true;
    } else if (((c.mem_flags >> 3) & 2) != 0) {
      left = true;
    } else if (!C().take(start, len)) {
      left = true;
    }
  }
  const bool taken = candidate && !left;
  c.registered = Creating::Registered{start, len, taken};
  // A buffer object of the class (the API's creation is its registration).
  // A taken buffer is left out of that class for its GPU-write bind.
  bufobj::ObjectRef object;
  if (taken) {
    c.decided = std::unexpected(bufobj::Out::GpuWrite);
  } else if (c.allocates && len > 0 && (c.mem_flags & 0x1F80) != 0x980) {
    const auto decided = C().decide(class_bind(c), c.mem_flags, start, len);
    c.decided = decided;
    if (decided) object = C().make_object(start, len, c.bind, c.mem_flags, *decided, true, false);
  }
  t_creating = c;
  if (object != nullptr) {
    t_object = object;
    out.kind = Kind::Uploaded;
    out.object = std::move(object);
    return out;
  }
  if (taken) {
    out.kind = Kind::Taken;
    out.data = c.initial_data;
  }
  return out;
}

void create_ended(bool ok) {
  // An object registered inside a creation that failed: its resource's
  // release takes its entry out.
  t_object = nullptr;
  if (!t_creating) return;
  const Creating c = *t_creating;
  t_creating.reset();
  if (ok && c.decided && !c.decided->has_value()) C().left_out(c.decided->error());
  if (c.registered && c.registered->taken) {
    const usize start = c.registered->start;
    if (c.readback) {
      if (!ok) {
        C().rb_released(start);
        C().untake(start);
        C().let_go_taken(static_cast<u64>(start));
      }
    } else if (!ok) {
      C().untake(start);
      C().let_go_taken(static_cast<u64>(start));
    }
  }
}

void created_borrowed(const Resource& resource) {
  using bufobj::Out;
  if (!g_borrowed_releases.load(kRelaxed) || resource.memory == 0 || resource.len == 0 || resource.texture()) return;
  const usize start = resource.memory;
  const usize len = resource.len;
  if (!C().in_wc_heap(start, 0) && !C().in_coherent(start, 0)) return;
  if (!t_creating) return;
  const Creating c = *t_creating;
  std::expected<bufobj::Heap, Out> decided = std::unexpected(Out::Api);
  if (!c.registered) {
    decided = C().decide(class_bind(c), c.mem_flags, start, len);
    if (decided && (C().meets_registered(start, len) || C().meets(start, len))) decided = std::unexpected(Out::Over);
  }
  bufobj::ObjectRef object;
  if (decided) object = C().make_object(start, len, c.bind, c.mem_flags, *decided, false, true);
  if (object != nullptr) {
    if (C().created_borrowed(object)) {
      C().register_object(object);
    } else {
      decided = std::unexpected(Out::Over);
    }
  }
  if (!decided) C().borrowed_out(decided.error());
}

void borrowed_releases_seen() noexcept { g_borrowed_releases.store(true, kRelaxed); }

void buffer_releasing(const Resource& resource) {
  if (resource.memory == 0 || (resource.mem_flags & 4) != 0) return;
  if (const bufobj::ObjectRef object = C().released_borrowed(resource.memory)) C().let_go_object(object);
}

void locked(const Lock& lock) {
  if (lock.ptr == 0 || lock.size == 0) return;
  // A readback object: a read lock finds the newest copy landed.
  if (lock.resource) {
    if (const ReadbackRef rb = C().rb_at(lock.resource->memory)) {
      C().rb_locked(*rb, lock.mode == 1);
      return;
    }
  }
  // A buffer object of the class: a read lock takes it out of the class; a
  // write lock is noted open on it. Nothing is final in it.
  if (const bufobj::ObjectRef object = lock_object(lock)) {
    if (lock.mode == 1) {
      C().leave(*object, bufobj::Leave::ReadLock);
    } else {
      C().lock_opened(*object);
    }
    return;
  }
  // A read lock on a buffer the GPU owns: the title reads GPU output there,
  // which title memory does not hold (must be 0).
  if (lock.mode == 1) {
    if (lock.resource && is_taken(*lock.resource)) {
      if (g_read_locks_taken.fetch_add(1, kRelaxed) == 0) {
        const Resource& resource = *lock.resource;
        C().warn(std::format("a read lock on a buffer the GPU owns: the title reads GPU output that title memory does "
                             "not hold (said once; counted) memory={:#x} len={} bind={:#x}",
                             resource.memory, resource.len, resource.bind));
      }
    }
    return;
  }
  if (lock.size > ~usize{0} - lock.ptr) return;
  const usize end = lock.ptr + lock.size;
  if (!C().meets_wc_heap(lock.ptr, lock.size)) return;
  C().end(lock.ptr, end, finals::Ended::LockOpened);
  const std::lock_guard guard(g_open_lock);
  Open& entry = g_open.try_emplace(lock.ptr, Open{end, 0}).first->second;
  entry.end = std::max(entry.end, end);
  entry.openers += 1;
}

void unlocking(const Lock& lock) {
  if (lock.ptr == 0 || lock.size == 0) return;
  // A readback object: a CPU write found at the close goes up whole.
  if (lock.resource) {
    if (const ReadbackRef rb = C().rb_at(lock.resource->memory)) {
      C().rb_closing(*rb);
      return;
    }
  }
  // A buffer object of the class: the whole object goes up from title
  // memory, whether the lock's opening was seen or not.
  if (lock.mode != 1) {
    if (const bufobj::ObjectRef object = lock_object(lock)) {
      C().lock_closing(*object);
      const bufobj::Closed how = C().object_written(object);
      C().closed(*object, how);
      return;
    }
  }
  if (!lock.resource) return;
  const Resource resource = *lock.resource;
  if (!C().meets_wc_heap(lock.ptr, lock.size)) return;
  std::optional<bool> seen;
  {
    const std::lock_guard guard(g_open_lock);
    if (const auto it = g_open.find(lock.ptr); it != g_open.end()) {
      it->second.openers -= 1;
      const bool last = it->second.openers == 0;
      if (last) g_open.erase(it);
      seen = last;
    }
  }
  // A taken buffer: no final range; the whole buffer goes up from title
  // memory to its copy ahead of the next submission.
  if (seen && lock.mode != 1 && is_taken(resource)) {
    (void)C().taken_written(static_cast<u64>(resource.memory));
    return;
  }
  const auto sat = [](usize a, usize b) { return b > ~usize{0} - a ? ~usize{0} : a + b; };
  const usize start = std::max(lock.ptr, resource.memory);
  const usize end = std::min(sat(lock.ptr, lock.size), sat(resource.memory, resource.len));
  // Why an unlock in the heap made nothing final (counted by the
  // diagnostics): no lock seen open, another still open, not a write lock,
  // a texture, not memory the buffer owns from this heap.
  bool final_now = false;
  if (!seen || !*seen || lock.mode != 2 || resource.texture()) {
  } else if (!resource.owned_here() || start >= end || !C().in_wc_heap(start, end - start)) {
  } else {
    final_now = true;
  }
  if (final_now) C().make(finals::Class::WcHeap, start, end, resource.memory, "an unlock");
}

void created(const Resource& resource, bool initial_data) {
  // A buffer object of the class: no final range is made for it.
  const bool uploaded = object_created(resource);
  const std::optional<usize> mine = stale_takes_of(resource);
  if (resource.memory == 0 || resource.len == 0 || !resource.owned_here()) return;
  if (resource.len > ~usize{0} - resource.memory) return;
  const usize end = resource.memory + resource.len;
  if (!C().in_wc_heap(resource.memory, resource.len)) return;
  const bool taken = mine.has_value() && C().in_taken(resource.memory, resource.len);
  // A taken buffer and a buffer object have no final range: nothing
  // refreshes their copies.
  if (taken || uploaded) {
    C().end(resource.memory, end, finals::Ended::Allocated);
    return;
  }
  if (initial_data) {
    C().make(finals::Class::WcHeap, resource.memory, end, resource.memory, "a creation with initial data");
  } else {
    C().end(resource.memory, end, finals::Ended::Allocated);
  }
}

void released(usize memory, u8 cpu_kind) {
  if (memory == 0) return;
  // A buffer object of the class (either heap, in the class or not): its
  // entry goes, however it was registered.
  if (const bufobj::ObjectRef object = C().released(memory)) C().let_go_object(object);
  // A readback object (either heap): no longer the GPU's.
  if (C().rb_released(memory)) {
    C().untake(memory);
    C().let_go_taken(static_cast<u64>(memory));
    return;
  }
  if (cpu_kind > 1) return;
  if (C().untake(memory)) C().let_go_taken(static_cast<u64>(memory));
  C().end_origin(finals::Class::WcHeap, memory, finals::Ended::BufferReleased);
}

u64 read_locks_taken() noexcept { return g_read_locks_taken.load(kRelaxed); }

u64 stale_takes() noexcept { return g_stale_takes.load(kRelaxed); }

void install() {
  shadow::ShadowHooks h = shadow::shadow_hooks();
  h.registering = &registering;
  h.stale_entry = [](bool had_copy) { stale_entry(had_copy); };
  shadow::set_shadow_hooks(h);
}

namespace detail {

std::vector<std::tuple<usize, usize, u32>> open_locks() {
  const std::lock_guard guard(g_open_lock);
  std::vector<std::tuple<usize, usize, u32>> out;
  for (const auto& [ptr, o] : g_open) out.emplace_back(ptr, o.end, o.openers);
  return out;
}

void reset_for_tests() {
  t_creating.reset();
  t_object = nullptr;
  t_ring_depth = 0;
  t_taken_ring_depth = 0;
  t_object_ring_depth = 0;
  g_borrowed_releases.store(false, kRelaxed);
  g_read_locks_taken.store(0, kRelaxed);
  g_stale_takes.store(0, kRelaxed);
  const std::lock_guard guard(g_open_lock);
  g_open.clear();
}

}  // namespace detail

}  // namespace larp::gpu::wcheap
