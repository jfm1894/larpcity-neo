// slotfree.rs's calls outside the module (gpu-mods-c-1): the real SlotfreeCalls.
#include <cstring>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/slotfree.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::slotfree {

SlotfreeCalls real_slotfree_calls() noexcept {
  SlotfreeCalls c;
  c.clear_record = [](u64 slot) {
    const descriptor::Writing writing(slot);
    // The slot's record, which the title gave up with this call and which no thread writes until the pool hands the
    // slot out again; the push writes this word.
    const u32 zero = 0;
    std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(slot)), &zero, sizeof zero);
  };
  c.frame_current = [] { return frame::current(); };
  c.host_started = [] { return host::started(); };
  c.host_finished = [] { return host::finished(); };
  c.texevents_slot_returning = [](u64 slot) { texevents::slot_returning(slot); };
  c.view_slot_returning = [](u64 slot) { descriptor::view_slot_returning(slot); };
  c.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::slotfree", text); };
  return c;
}

}  // namespace larp::gpu::slotfree
