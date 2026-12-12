// cardzones.rs's list side (gpu-mods-c-3): a list's marks and their timestamps on the card (a query heap and a
// read-back buffer per list, made at its first mark and kept), their close and their landing (the sums and the
// profiler's rows), the layer's own lists recorded for a submission and those an owner lands itself. Every D3D12
// call goes through CardzonesCalls.
#include <algorithm>
#include <atomic>
#include <bit>
#include <mutex>
#include <utility>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::cardzones {
namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

// The closes since the start (PROBES), for kProbeEvery.
std::atomic<u64> g_probes{0};

// The layer's own lists recorded on this thread for the submission it prepares, in the order they were closed.
thread_local std::vector<Layer> t_layers;

// Layers whose runs were read, or will not be: their timestamps are used again by the next layer (kept for the
// process, as the Rust's static).
std::mutex g_spare_mu;
std::vector<Layer>& spare() {
  static auto* layers = new std::vector<Layer>();
  return *layers;
}

bool connected() {
  const CardzonesCalls& c = cardzones_calls();
  return c.tracy_connected != nullptr && c.tracy_connected();
}

// What a mark of the layer's own work under `name` is told from the one before it by (OnList::key).
u64 key(const char* name) { return reinterpret_cast<u64>(name) | 1; }

// A heap of `count` timestamps and its read-back buffer, mapped: one for each mark the list may take, the close's,
// and the one a close that measures its read-back takes. What was made is given back if a later step fails (the
// buffer first, then the heap).
std::optional<Stamps> stamps(u32 count) {
  const CardzonesCalls& c = cardzones_calls();
  void* device = c.device != nullptr ? c.device() : nullptr;
  if (device == nullptr) return std::nullopt;
  void* heap = c.create_query_heap(device, count);
  if (heap == nullptr) return std::nullopt;
  void* back = c.create_readback(device, u64{count} * 8 * 2);
  if (back == nullptr) {
    c.release(heap);
    return std::nullopt;
  }
  void* at = c.map(back);
  if (at == nullptr) {
    c.release(back);
    c.release(heap);
    return std::nullopt;
  }
  c.committed(back);
  Stamps s;
  s.heap = heap;
  s.back = back;
  s.at = static_cast<const u64*>(at);
  s.count = count;
  return s;
}

// A mark of `zones`, the marks of `list`, open.
void marked(ID3D12GraphicsCommandList* list, OnList& zones, u64 key, const char* scope, std::string name) {
  zones.key.store(key, kRelaxed);
  const std::scoped_lock lock(zones.mu);
  Marks& m = zones.m;
  if (m.marks.empty()) {
    m.on = times() || connected();
    if (m.on && !m.stamps.has_value()) {
      m.stamps = stamps(static_cast<u32>(limit()) + 2);
      m.on = m.stamps.has_value();
    }
  }
  if (!m.on) return;
  if (m.marks.size() == limit()) {
    full();
    return;
  }
  const u32 at = static_cast<u32>(m.marks.size());
  if (m.stamps.has_value()) cardzones_calls().end_query(list, m.stamps->heap, at);
  m.marks.push_back(Mark{scope, std::move(name)});
}

std::string name_of(const void* context) { return std::string(static_cast<const char*>(context)); }

usize closed_of(const OnList& zones) {
  const std::scoped_lock lock(zones.mu);
  return zones.m.closed;
}

}  // namespace

Stamps::Stamps(Stamps&& other) noexcept
    : heap(std::exchange(other.heap, nullptr)),
      back(std::exchange(other.back, nullptr)),
      at(std::exchange(other.at, nullptr)),
      count(std::exchange(other.count, 0)) {}

Stamps& Stamps::operator=(Stamps&& other) noexcept {
  if (this != &other) {
    Stamps gone(std::move(*this));
    heap = std::exchange(other.heap, nullptr);
    back = std::exchange(other.back, nullptr);
    at = std::exchange(other.at, nullptr);
    count = std::exchange(other.count, 0);
  }
  return *this;
}

Stamps::~Stamps() {
  if (heap == nullptr && back == nullptr) return;
  const CardzonesCalls& c = cardzones_calls();
  if (c.release == nullptr) return;
  if (heap != nullptr) c.release(heap);
  if (back != nullptr) c.release(back);
}

void OnList::reset() noexcept {
  if (!on()) return;
  key.store(0, kRelaxed);
  const std::scoped_lock lock(mu);
  m.marks.clear();
  m.on = false;
  m.closed = 0;
  m.probed = false;
}

void discard(const list::HostList& list) noexcept { list.zones.reset(); }

void mark(const list::HostList& list, u64 what, std::string (*name)(const void* context), const void* context) {
  detail::mark_on(list.list, list.zones, what, name, context);
}

void own(const list::HostList& list, const char* name) {
  detail::mark_on(list.list, list.zones, reinterpret_cast<u64>(name), &name_of, name);
}

void close(const list::HostList& list) {
  if (!on()) return;
  detail::close_on(list.list, list.zones);
}

void landed(usize queue, const list::HostList& list, Sending sent) {
  if (!on()) return;
  detail::landed_on(queue, list.zones, sent);
}

void layer(ID3D12GraphicsCommandList* list, bool ahead, const char* name) {
  if (!on() || !(times() || connected())) return;
  std::optional<Layer> was;
  {
    const std::scoped_lock lock(g_spare_mu);
    if (!spare().empty()) {
      was = std::move(spare().back());
      spare().pop_back();
    }
  }
  Layer layer;
  if (was.has_value()) {
    layer = std::move(*was);
  } else {
    // One mark, the close's, and a measured read-back's.
    std::optional<Stamps> s = stamps(3);
    if (!s.has_value()) return;
    layer.zones = std::make_unique<OnList>();
    const std::scoped_lock lock(layer.zones->mu);
    layer.zones->m.stamps = std::move(s);
  }
  layer.zones->reset();
  layer.list = reinterpret_cast<usize>(list);
  layer.queue = queues::kGraphics;
  layer.ahead = ahead;
  layer.at.reset();
  layer.sent = Sending{};
  marked(list, *layer.zones, key(name), nullptr, std::string(name));
  t_layers.push_back(std::move(layer));
}

void layer_close(ID3D12GraphicsCommandList* list) {
  if (!on()) return;
  const usize at = reinterpret_cast<usize>(list);
  for (auto it = t_layers.rbegin(); it != t_layers.rend(); ++it) {
    if (it->list != at || closed_of(*it->zones) != 0) continue;
    detail::close_on(list, *it->zones);
    // (A send ahead goes to its queue right after its close.)
    if (it->ahead && times()) {
      const CardzonesCalls& c = cardzones_calls();
      if (c.host_present != nullptr && c.host_present()) it->sent = sending_now(queues::kGraphics);
    }
    return;
  }
}

void layers_before(usize run, usize queue) {
  if (!on()) return;
  for (Layer& l : t_layers) {
    if (l.ahead || l.at.has_value()) continue;
    l.at = run;
    l.queue = queue;
  }
}

std::vector<Layer> layers_sent(usize runs, usize queue) {
  if (!on()) return {};
  layers_before(runs, queue);
  std::vector<Layer> layers = std::exchange(t_layers, {});
  std::stable_sort(layers.begin(), layers.end(), [](const Layer& a, const Layer& b) {
    const usize aa = a.at.value_or(0);
    const usize ba = b.at.value_or(0);
    if (aa != ba) return aa < ba;
    return !a.ahead < !b.ahead;
  });
  return layers;
}

void layers_unread() {
  if (!on()) return;
  (void)sent_at();
  std::vector<Layer> layers = std::exchange(t_layers, {});
  const std::scoped_lock lock(g_spare_mu);
  for (Layer& l : layers) spare().push_back(std::move(l));
}

void layers_landed(std::vector<Layer>& layers, usize run, Sending sent) {
  if (layers.empty()) return;
  usize n = 0;
  while (n < layers.size() && layers[n].at.value_or(0) <= run) ++n;
  std::vector<Layer> done;
  done.reserve(n);
  for (usize i = 0; i < n; ++i) done.push_back(std::move(layers[i]));
  layers.erase(layers.begin(), layers.begin() + static_cast<std::ptrdiff_t>(n));
  for (Layer& l : done) detail::landed_on(l.queue, *l.zones, l.ahead ? l.sent : sent);
  const std::scoped_lock lock(g_spare_mu);
  for (Layer& l : done) spare().push_back(std::move(l));
}

void OwnerLanded::begin(ID3D12GraphicsCommandList* list, const char* name) {
  if (!times()) return;
  zones_.reset();
  {
    const std::scoped_lock lock(zones_.mu);
    // Its marks, the close's, and a measured read-back's.
    if (!zones_.m.stamps.has_value()) zones_.m.stamps = stamps(static_cast<u32>(kMarks) + 2);
    if (!zones_.m.stamps.has_value()) return;
  }
  marked(list, zones_, key(name), nullptr, std::string(name));
}

void OwnerLanded::mark(ID3D12GraphicsCommandList* list, const char* name) {
  if (!times()) return;
  const u64 k = key(name);
  if (zones_.key.load(kRelaxed) == k) return;
  usize taken = 0;
  {
    const std::scoped_lock lock(zones_.mu);
    taken = zones_.m.marks.size();
  }
  if (taken == 0) return;
  if (taken == kMarks) {
    full();
    return;
  }
  marked(list, zones_, k, nullptr, std::string(name));
}

void OwnerLanded::close(ID3D12GraphicsCommandList* list) {
  if (!times()) return;
  detail::close_on(list, zones_);
  if (closed_of(zones_) != 0) sent_ = sending_now(queues::kGraphics);
}

void OwnerLanded::not_sent() {
  if (times()) zones_.reset();
}

void OwnerLanded::landed() {
  if (!times()) return;
  detail::landed_on(queues::kGraphics, zones_, sent_);
  zones_.reset();
}

namespace detail {

void mark_on(ID3D12GraphicsCommandList* list, OnList& zones, u64 what, std::string (*name)(const void* context),
             const void* context) {
  if (!on()) return;
  const char* s = scope();
  const u64 phase = s == nullptr ? 0 : std::rotl(reinterpret_cast<u64>(s), 32);
  const u64 k = (what ^ phase) | 1;
  if (zones.key.load(kRelaxed) != k) marked(list, zones, k, s, name(context));
}

void close_on(ID3D12GraphicsCommandList* list, OnList& zones) {
  const std::scoped_lock lock(zones.mu);
  Marks& m = zones.m;
  const u32 count = static_cast<u32>(m.marks.size());
  if (!m.on || count == 0) return;
  if (!m.stamps.has_value()) return;
  const Stamps& s = *m.stamps;
  // One close in so many measures what the read-back takes: the same read-back first, into the buffer's second
  // half, and a timestamp behind it. The read-back that counts then takes that timestamp too.
  bool probed = false;
  if (times()) probed = g_probes.fetch_add(1, kRelaxed) % kProbeEvery == 0;
  const CardzonesCalls& c = cardzones_calls();
  c.end_query(list, s.heap, count);
  if (probed) {
    const u64 half = u64{s.count} * 8;
    c.resolve(list, s.heap, 0, count + 1, s.back, half);
    c.end_query(list, s.heap, count + 1);
  }
  c.resolve(list, s.heap, 0, count + 1 + (probed ? 1u : 0u), s.back, 0);
  m.closed = usize{count} + 1;
  m.probed = probed;
}

void landed_on(usize queue, OnList& zones, Sending sent) {
  const std::scoped_lock lock(zones.mu);
  const Marks& m = zones.m;
  if (!m.stamps.has_value() || m.closed != m.marks.size() + 1) return;
  // The mapped buffer the list's run copied `closed` timestamps into; the run is over.
  const std::span<const u64> t(m.stamps->at, m.closed + (m.probed ? 1 : 0));
  if (times()) landed_sums(queue, m.marks, t, m.closed, m.probed, sent);
  if constexpr (kTracy) {
    if (!connected()) return;
    const CardzonesCalls& c = cardzones_calls();
    void* row = c.row != nullptr ? c.row(queue) : nullptr;
    if (row == nullptr) return;
    row_zones(row, m.marks, t);
  }
}

void row_zones(void* row, std::span<const Mark> marks, std::span<const u64> t) {
  const CardzonesCalls& c = cardzones_calls();
  usize i = 0;
  while (i < marks.size()) {
    const char* scope = marks[i].scope;
    usize end = marks.size();
    for (usize j = i + 1; j < marks.size(); ++j) {
      if (marks[j].scope != scope) {
        end = j;
        break;
      }
    }
    if (scope != nullptr) c.row_begin(row, scope, static_cast<i64>(t[i]));
    for (usize k = i; k < end; ++k) {
      c.row_begin(row, marks[k].name, static_cast<i64>(t[k]));
      c.row_end(row, static_cast<i64>(t[k + 1]));
    }
    if (scope != nullptr) c.row_end(row, static_cast<i64>(t[end]));
    i = end;
  }
}

}  // namespace detail

}  // namespace larp::gpu::cardzones
