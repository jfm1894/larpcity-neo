// host.rs's PIX events on the host queues (gpu/host_pix.h).
#include "larp/gpu/host_pix.h"

#include <array>
#include <mutex>
#include <vector>

#include "larp/gpu/queues.h"

namespace larp::gpu::host {

namespace {

PixQueueCalls filled(const PixQueueCalls& calls) {
  const PixQueueCalls real = real_pix_queue_calls();
  PixQueueCalls r = calls;
  if (r.begin_event == nullptr) r.begin_event = real.begin_event;
  if (r.end_event == nullptr) r.end_event = real.end_event;
  return r;
}

PixQueueCalls& table() {
  static PixQueueCalls calls = filled(PixQueueCalls{});
  return calls;
}

std::array<pix::QueueEventStack, 2>& stacks() {
  static std::array<pix::QueueEventStack, 2> s;
  return s;
}

// pix::with_utf16_nul's text: `name` (UTF-8) as UTF-16 (str::encode_utf16; the text is valid UTF-8, a stray byte is
// taken as U+FFFD) without NUL units, at most kMaxOutputChars of them, and a NUL (as host_order.cpp's).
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

// queue_begin_event_raw / queue_end_event_raw on `queue`.
pix::QueueEventStack::EmitBegin begin_on(void* queue) {
  return [queue](std::string_view name) {
    const std::vector<char16_t> wide = utf16_nul(name);
    table().begin_event(queue, wide);
  };
}
pix::QueueEventStack::EmitEnd end_on(void* queue) {
  return [queue] { table().end_event(queue); };
}

}  // namespace

const PixQueueCalls& pix_queue_calls() noexcept { return table(); }
void set_pix_queue_calls(const PixQueueCalls& calls) noexcept { table() = filled(calls); }

pix::QueueEventStack& queue_pix_events(usize queue) noexcept { return stacks()[queue]; }

pix::BeginOutcome queue_pix_begin_event(Host& host, u32 kind, u64 owner, std::string_view name) {
  const usize queue = queues::for_kind(kind);
  const std::lock_guard lock(host.pix_queue_events[queue]);
  return stacks()[queue].begin(owner, name, begin_on(host.queues[queue]));
}

void queue_pix_end_event(Host& host, u32 kind, u64 owner) {
  const usize queue = queues::for_kind(kind);
  const std::lock_guard lock(host.pix_queue_events[queue]);
  stacks()[queue].end(owner, begin_on(host.queues[queue]), end_on(host.queues[queue]));
}

void queue_pix_drop_owner(Host& host, u32 kind, u64 owner) {
  const usize queue = queues::for_kind(kind);
  const std::lock_guard lock(host.pix_queue_events[queue]);
  stacks()[queue].drop_owner(owner, begin_on(host.queues[queue]), end_on(host.queues[queue]));
}

namespace detail {
void reset_queue_pix_for_tests() noexcept {
  stacks()[0] = pix::QueueEventStack{};
  stacks()[1] = pix::QueueEventStack{};
}
}  // namespace detail

}  // namespace larp::gpu::host
