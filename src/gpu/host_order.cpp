// host.rs's ordering of the host queues and its sends (gpu/host_order.h); every outside call through OrderCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_order.h"

#include <algorithm>
#include <format>
#include <mutex>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::host {

namespace {

OrderCalls filled(const OrderCalls& calls) {
  const OrderCalls real = real_order_calls();
  OrderCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.completed, real.completed);
  fill(r.wait, real.wait);
  fill(r.signal, real.signal);
  fill(r.execute, real.execute);
  fill(r.clock_calibration, real.clock_calibration);
  fill(r.timestamp_frequency, real.timestamp_frequency);
  fill(r.set_marker, real.set_marker);
  fill(r.sending, real.sending);
  fill(r.behind, real.behind);
  fill(r.card_clock, real.card_clock);
  fill(r.submit_zone, real.submit_zone);
  fill(r.fail, real.fail);
  return r;
}

OrderCalls& table() {
  static OrderCalls calls = filled(OrderCalls{});
  return calls;
}

// pix::with_utf16_nul's text: `name` (UTF-8) as UTF-16 (str::encode_utf16; the text is valid UTF-8, a stray byte is
// taken as U+FFFD) without NUL units, at most kMaxOutputChars of them, and a NUL.
constexpr usize kMaxOutputChars = 1024;  // pix/wire.rs's MAX_OUTPUT_CHARS
std::vector<char16_t> utf16_nul(std::string_view name) {
  std::vector<char16_t> out;
  out.reserve(name.size() + 1);
  for (usize i = 0; i < name.size();) {
    const u8 b = static_cast<u8>(name[i]);
    u32 cp = 0xfffd;
    usize n = 1;
    if (b < 0x80) {
      cp = b;
    } else if ((b & 0xe0) == 0xc0 && i + 1 < name.size()) {
      cp = ((b & 0x1fu) << 6) | (static_cast<u8>(name[i + 1]) & 0x3fu);
      n = 2;
    } else if ((b & 0xf0) == 0xe0 && i + 2 < name.size()) {
      cp = ((b & 0x0fu) << 12) | ((static_cast<u8>(name[i + 1]) & 0x3fu) << 6) | (static_cast<u8>(name[i + 2]) & 0x3fu);
      n = 3;
    } else if ((b & 0xf8) == 0xf0 && i + 3 < name.size()) {
      cp = ((b & 0x07u) << 18) | ((static_cast<u8>(name[i + 1]) & 0x3fu) << 12) |
           ((static_cast<u8>(name[i + 2]) & 0x3fu) << 6) | (static_cast<u8>(name[i + 3]) & 0x3fu);
      n = 4;
    }
    auto put = [&](char16_t unit) {
      if (unit != 0 && out.size() < kMaxOutputChars) out.push_back(unit);
    };
    if (cp >= 0x10000) {
      cp -= 0x10000;
      put(static_cast<char16_t>(0xd800 + (cp >> 10)));
      put(static_cast<char16_t>(0xdc00 + (cp & 0x3ff)));
    } else {
      put(static_cast<char16_t>(cp));
    }
    i += n;
  }
  out.push_back(u'\0');
  return out;
}

}  // namespace

const OrderCalls& order_calls() noexcept { return table(); }

void set_order_calls(const OrderCalls& calls) noexcept { table() = filled(calls); }

bool order(Host& host, usize queue, u64 value, usize why) {
  const OrderCalls& c = table();
  const usize other = queues::other(queue);
  const std::lock_guard waited_lock(host.waited.lock);
  std::array<u64, 2>& waited = host.waited.value;
  if (value <= waited[queue] || c.completed(host.fences[other]) >= value) return false;
  if (auto r = c.wait(host.queues[queue], host.fences[other], value); !r) {
    c.fail(std::format("a host queue could not be told to wait for the other ({})", error_text(r.error())));
    return false;
  }
  waited[queue] = value;
  queues::waited(queue, why);
  c.behind(queue, cardzones::kWaitOther);
  // For the card's clock: the queue stands at this wait once what was sent to it so far has run, until the other
  // reaches `value`.
  if (CardClock* clock = c.card_clock(host)) {
    {
      const std::lock_guard lock(clock->lock);
      card_clock_wait(clock->state, queue, value);
    }
    clock->waits[queue].notify_one();
  }
  return true;
}

std::optional<std::pair<u64, u64>> queue_clock(Host& host, usize queue) {
  const OrderCalls& c = table();
  const auto calibration = c.clock_calibration(host.queues[queue]);
  if (!calibration) return std::nullopt;
  const auto frequency = c.timestamp_frequency(host.queues[queue]);
  if (!frequency) return std::nullopt;
  return std::pair{calibration->first, *frequency};
}

void queue_pix_set_marker(Host& host, u32 kind, std::string_view name) {
  const usize queue = queues::for_kind(kind);
  const std::lock_guard guard(host.pix_queue_events[queue]);
  const std::vector<char16_t> wide = utf16_nul(name);
  table().set_marker(host.queues[queue], wide);
}

std::expected<u64, WinError> signal(Host& host, std::array<u64, 2>& submitted, usize queue) {
  submitted[queue] += 1;
  const u64 value = submitted[queue];
  if (auto r = table().signal(host.queues[queue], host.fences[queue], value); !r) return std::unexpected(r.error());
  host.signalled[queue].store(value, std::memory_order_release);
  return value;
}

std::expected<u64, WinError> send_lists(Host& host, std::array<u64, 2>& submitted, usize queue,
                                        std::span<ID3D12CommandList* const> lists) {
  const OrderCalls& c = table();
  if (!lists.empty()) {
    c.sending(queue);
    c.execute(host.queues[queue], lists);
  }
  queues::sent(queue, false);
  return signal(host, submitted, queue);
}

std::expected<std::pair<std::vector<u64>, u64>, WinError> send_groups(Host& host, std::array<u64, 2>& submitted,
                                                                      usize queue,
                                                                      std::span<ID3D12CommandList* const> lists,
                                                                      std::span<const usize> ends) {
  const OrderCalls& c = table();
  std::vector<u64> marks;
  marks.reserve(ends.size());
  usize start = 0;
  for (const usize end : ends) {
    c.sending(queue);
    c.execute(host.queues[queue], lists.subspan(start, end - start));
    const auto mark = signal(host, submitted, queue);
    if (!mark) return std::unexpected(mark.error());
    marks.push_back(*mark);
    queues::marked(queue);
    start = end;
  }
  const auto last = send_lists(host, submitted, queue, lists.subspan(start));
  if (!last) return std::unexpected(last.error());
  return std::pair{std::move(marks), *last};
}

bool has_flights(Host& host, usize of, u64 floor) {
  const u64 latest = host.signalled[of].load(std::memory_order_acquire);
  if (latest <= floor) return false;
  const u64 done = table().completed(host.fences[of]);
  return latest > std::max(floor, done);
}

bool flights(Host& host, usize of, u64 floor, const std::function<void(std::span<const FlightAt>, u64)>& f) {
  const OrderCalls& c = table();
  const u64 latest = host.signalled[of].load(std::memory_order_acquire);
  u64 waited = 0;
  {
    const std::lock_guard lock(host.waited.lock);
    waited = host.waited.value[queues::other(of)];
  }
  const u64 done = c.completed(host.fences[of]);
  floor = std::max(floor, done);
  if (latest <= floor) return false;
  const std::lock_guard lock(line_mutex());
  std::vector<FlightAt> at;
  for (const Late& item : line_locked().line) {
    const Flight* flight = std::get_if<Flight>(&item);
    if (flight != nullptr && flight->queue == of && flight->fence > floor)
      at.push_back(FlightAt{flight->fence, flight->touch_ref()});
  }
  if (at.empty()) return false;
  f(at, waited);
  return true;
}

void graphics_send(Host& host, usize kind, const std::function<bool(const Touch&)>& touches) {
  host.sends_made.store(true, std::memory_order_relaxed);
  std::optional<std::pair<u64, bool>> decided;
  (void)flights(host, queues::kCompute, 0, [&](std::span<const FlightAt> at, u64 waited) {
    std::vector<const FlightAt*> live;
    for (const FlightAt& f : at)
      if (f.fence > waited) live.push_back(&f);
    if (live.empty()) return;
    const u64 latest = live.back()->fence;
    const bool named = std::any_of(live.begin(), live.end(),
                                   [&](const FlightAt* f) { return f->touch == nullptr || touches(*f->touch); });
    decided = std::pair{latest, named};
  });
  if (decided) {
    const auto [latest, named] = *decided;
    const usize why = named ? queues::kWhySend : queues::kWhyUntold;
    if (order(host, queues::kGraphics, latest, why) && !named) queues::untold_send(kind);
  }
}

void sends_signal(Host& host, std::array<u64, 2>& submitted, bool late) {
  if (!host.sends_made.exchange(false, std::memory_order_relaxed) || !late) return;
  const auto value = signal(host, submitted, queues::kGraphics);
  if (value) {
    host.sends_at.store(*value, std::memory_order_release);
  } else {
    table().fail(std::format("the sends to the graphics queue could not be followed by a signal ({})",
                             error_text(value.error())));
  }
}

void tiles_send(Host& host, bool unmaps, const std::function<void(void* queue)>& send) {
  const OrderCalls& c = table();
  send_tile_mappings(
      unmaps, [&] { relay_calls().behind_copies(host, queues::kGraphics); },
      [&] { graphics_send(host, queues::kSendTiles, [](const Touch&) { return false; }); },
      [&] { host.sends_made.store(true, std::memory_order_relaxed); },
      [&] { c.submit_zone([&] { send(host.queues[queues::kGraphics]); }); });
}

void send_tile_mappings(bool unmaps, const std::function<void()>& wait_for_copies,
                        const std::function<void()>& order_graphics_send,
                        const std::function<void()>& mark_graphics_send, const std::function<void()>& send) {
  if (unmaps) {
    wait_for_copies();
    order_graphics_send();
  } else {
    mark_graphics_send();
  }
  send();
}

void geometry_tiles_sent(Host& host) {
  const OrderCalls& c = table();
  const u64 value = host.tiles_sent.load(std::memory_order_relaxed) + 1;
  if (auto r = c.signal(host.queues[queues::kGraphics], host.tiles_fence, value); !r) {
    c.fail(std::format("the tile mappings' fence could not be signalled on the graphics queue ({})",
                       error_text(r.error())));
    return;
  }
  host.tiles_sent.store(value, std::memory_order_relaxed);
}

void copies_behind_tiles(Host& host) {
  const OrderCalls& c = table();
  const u64 value = host.tiles_sent.load(std::memory_order_relaxed);
  if (value <= host.tiles_waited.load(std::memory_order_relaxed)) return;
  host.tiles_waited.store(value, std::memory_order_relaxed);
  if (c.completed(host.tiles_fence) >= value) return;
  if (auto r = c.wait(host.copy_queue, host.tiles_fence, value); !r) {
    c.fail(std::format("the copy queue could not be told to wait for the tile mappings ({})", error_text(r.error())));
    return;
  }
  pieces::copies_waited();
}

}  // namespace larp::gpu::host
