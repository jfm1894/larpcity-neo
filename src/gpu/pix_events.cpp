// pix/events.rs's QueueEventStack (gpu/pix_events.h).
#include "larp/gpu/pix_events.h"

#include <algorithm>
#include <limits>

namespace larp::gpu::pix {

namespace {

// Vec::swap_remove.
template <class T>
void swap_remove(std::vector<T>& v, usize pos) {
  if (pos + 1 != v.size()) v[pos] = std::move(v.back());
  v.pop_back();
}

}  // namespace

BeginOutcome QueueEventStack::begin(u64 owner, std::string_view name, const EmitBegin& emit_begin) {
  for (auto& [id, count] : overflow_) {
    if (id == owner) {
      if (count != std::numeric_limits<u32>::max()) count += 1;  // saturating_add
      return BeginOutcome::Overflowed;
    }
  }
  if (entries_.size() >= kMaxQueueEventDepth) {
    if (overflow_.size() < kMaxQueueOverflowOwners) {
      overflow_.emplace_back(owner, 1);
      return BeginOutcome::Overflowed;
    }
    return BeginOutcome::Dropped;
  }
  emit_begin(name);
  entries_.emplace_back(owner, std::string(name));
  return BeginOutcome::Pushed;
}

bool QueueEventStack::end(u64 owner, const EmitBegin& emit_begin, const EmitEnd& emit_end) {
  for (usize pos = 0; pos < overflow_.size(); ++pos) {
    if (overflow_[pos].first == owner) {
      if (overflow_[pos].second > 1) {
        overflow_[pos].second -= 1;
      } else {
        swap_remove(overflow_, pos);
      }
      return true;
    }
  }
  usize pos = entries_.size();
  for (usize i = entries_.size(); i-- > 0;) {
    if (entries_[i].first == owner) {
      pos = i;
      break;
    }
  }
  if (pos == entries_.size()) return false;
  if (pos + 1 == entries_.size()) {
    emit_end();
    entries_.pop_back();
    return true;
  }
  const usize tail_len = entries_.size() - pos - 1;
  for (usize i = 0; i <= tail_len; ++i) emit_end();
  std::vector<std::pair<u64, std::string>> reopened(std::make_move_iterator(entries_.begin() + pos + 1),
                                                    std::make_move_iterator(entries_.end()));
  entries_.erase(entries_.begin() + pos + 1, entries_.end());
  entries_.pop_back();
  for (auto& [id, name] : reopened) {
    emit_begin(name);
    entries_.emplace_back(id, std::move(name));
  }
  return true;
}

usize QueueEventStack::drop_owner(u64 owner, const EmitBegin& emit_begin, const EmitEnd& emit_end) {
  for (usize pos = 0; pos < overflow_.size(); ++pos) {
    if (overflow_[pos].first == owner) {
      swap_remove(overflow_, pos);
      break;
    }
  }
  usize first = entries_.size();
  for (usize i = 0; i < entries_.size(); ++i) {
    if (entries_[i].first == owner) {
      first = i;
      break;
    }
  }
  if (first == entries_.size()) return 0;
  const usize unwind_len = entries_.size() - first;
  for (usize i = 0; i < unwind_len; ++i) emit_end();
  if (std::all_of(entries_.begin() + first, entries_.end(), [owner](const auto& e) { return e.first == owner; })) {
    entries_.resize(first);
    return unwind_len;
  }
  usize closed = 0;
  std::vector<std::pair<u64, std::string>> drained(std::make_move_iterator(entries_.begin() + first),
                                                   std::make_move_iterator(entries_.end()));
  entries_.erase(entries_.begin() + first, entries_.end());
  for (auto& [id, name] : drained) {
    if (id == owner) {
      closed += 1;
    } else {
      emit_begin(name);
      entries_.emplace_back(id, std::move(name));
    }
  }
  return closed;
}

}  // namespace larp::gpu::pix
