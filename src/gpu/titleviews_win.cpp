// titleviews.rs in the running program: install() sets TitleviewsCalls' real entry (watch::views_mapped) and fills
// titleviews.rs's entries in safecopy's and heapfeed's tables, each table read first so others' entries stay.
// watch's (aliases_of_block, aliases_of_range, views_gone) are set in watch's real_watch_calls(); the runtime's
// title_memory_view in watch::fill_gpu_hooks().
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/titleviews.h"
#include "larp/gpu/watch.h"

namespace larp::gpu::titleviews {

void install() {
  TitleviewsCalls c = titleviews_calls();
  c.views_mapped = [](usize at, usize len) { watch::views_mapped(at, len); };
  set_titleviews_calls(c);

  safecopy::SafecopyHooks sc = safecopy::safecopy_hooks();
  sc.titleviews_shown = shown;
  safecopy::set_safecopy_hooks(sc);

  heapfeed::HeapfeedHooks hf = heapfeed::heapfeed_hooks();
  hf.titleviews_shown = shown;
  heapfeed::set_heapfeed_hooks(hf);
}

}  // namespace larp::gpu::titleviews
