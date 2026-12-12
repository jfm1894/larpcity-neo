# Graphics queue gaps

The evidence supports both late submissions and copy dependencies. The recent
logs cannot put a precise share on either. Treat the older zone measurements
as a breakdown from a different build and workload.

## Evidence

Line numbers below use this worktree, the two play.log.err files, and the
handoff's GPU work and idle reports (sections 0, 1, 3 and 4).

* The older run17 lines 1147, 1168 and 1189 (work report line 19) give
  45.84 ms of zones and 11.94 ms between zones per roughly 57.9 ms frame.
  In src/gpu/cardzones.cpp:223-242 the split is at the calibrated host
  send. The roughly 9 ms before send includes time inside the layer.
  A wait tag on the next list indicates a dependency, not its duration.
  Full tracing adds work including about 0.8 ms of readbacks (work report
  line 210). The older untraced run11 measured 1.6 to 6.6 ms with both
  queues empty, overlapping submission work (idle report lines 14-20).
* r49-t7pw lines 81-83 and r48-t7 lines 80-82 show the feeder, list
  skipping and batching already enabled. Neither file contains detailed
  graphics zone, gap or queue fence lines. In r49-t7pw lines 382-384,
  5,825 draws took 60.7 ms, 4.4 ms preparing, 0.0 ms CPU time waiting
  for GPU submissions and about 77% busy. Lines 434-436 have 5,805 draws,
  58.6 ms, 8.9 ms preparing, 0.0 ms waiting and 81% busy. That implies
  roughly 14.0 and 11.1 ms with both queues empty, respectively. Even
  charging all preparation to the gap leaves time outside that counter.
  It excludes lock acquisition, early uploads and final submission
  (src/gpu/host_submit.cpp:178-233,437-483,516-521). The busy estimate
  tracks both queues empty (host_report.cpp:250-291,370-385), so it
  misses graphics starvation during compute and counts queued waits as
  busy. The headline GPU ms is CPU waiting, not shader runtime
  (host_land.cpp:233-259, host_submit.cpp:532-563, host_meter.cpp:218-222).
* Pipeline stalls are separate outliers. r49-t7pw lines 415-417 show
  11,053 ms waiting and an 11,118 ms present interval. r48-t7 lines
  370-372 show 12,760 and 12,814 ms. Exclude such windows from steady
  comparisons. A snapshot of zero unfinished submissions (r48-t7:363,
  r49-t7pw:421) alone cannot prove a one-flight limit.

## Queue dependencies and decisions

* The title enters queue_win.cpp:414-424. submit_cut at 314-368 sends
  the ready prefix and holds parts with unmet values. Other calls or a
  100 us watcher retry (192,235-257). A blocking fence can settle flights
  (fence_win.cpp:52-76). host_execute.cpp:190-257 submits ahead and only
  throttles at 256 lists (include/larp/gpu/host_pure.h:136). The relay
  waits for the oldest outstanding flight off-thread (host_land.cpp:262-309).
  Read hazards, stale memory, low result space and synchronous work can
  still wait (host_submit.cpp:187-210,263-321,387-394,533-555). Run11
  reported 9 submissions and 0.0 settles or list-cap waits per frame
  (idle report section 1). No evidence supports relaxing these protections.
* run17 recorded 12.56 ms in nine title calls per frame. Older samples
  attributed 68 of 161 submit samples to combined sends, 20 to texture
  sends and 20 to group submission, with overlap (idle report lines
  18-36). host_order.cpp:142-174 already batches lists, splitting at
  observable writes (host_submit.cpp:363-366,492-515). About 0.8 ms
  across 186 intra-submission boundaries in the older trace does not mean
  186 driver submits. Combining across signals could delay dependent work.
* Graphics uploads run on the direct queue (host_texsends.cpp:47-60,
  208-300,328-370). The work report section 3 puts each below 0.27 ms.
  Gaps after uploads can include the following copy wait. The older
  trace had 8.5 copy dependencies per frame, 8.4 incomplete at enqueue
  and 1.7-1.8 ms after send tagged with copy waits (idle report section 1).
  The roughly 5,914 copies or 30.13 MB per frame cost CPU recording and
  ordering. The title can index the fed heap indirectly. Keep the waits
  before lists and dependent copies (host_submit.cpp:428-434,481,533,
  host_relay.cpp:307-309), tile unmaps and mappings (host_order.cpp:236-278)
  and compute handoffs (host_order.cpp:93-115,206-223).
* The feeder wakes every 500 us, tries the submission lock and takes up to
  1,024 entries (host_land.cpp:148-163, host_sends.cpp:452-484 and the
  corresponding headers). The title drains the remainder under the same
  lock. Each partial drain used to move the entire remaining vector under
  the feed lock. For a hypothetical backlog of 8,192 entries with no
  appends this shifts 28,672 entries over seven partial drains.
  LARP_OPT_FEED_CURSOR=1 compacts when at least half was taken, moving
  7,168 in this example (heapfeed_win.cpp:191-223). A final full drain
  discards any consumed prefix. FIFO, adjacent coalescing, staging cuts
  and submission retirement numbers stay the same.
* LARP_OPT_EARLY_COPY_SIGNAL=1 signals the combined batch and feeder
  immediately after copy_send_refs, before processing upload lifetimes
  and any graphics readback upload (host_sends.cpp:162-204,407-449,470-484).
  The signal remains after every copy and barrier. The existing dirty bit
  suppresses a duplicate signal. Each consumer still checks the same fence
  value at its original point. Neither option changes bytes or shaders.
* r49-t7pw:87 and r48-t7:86 report tearing enabled. Present uses interval
  zero and can grow the list pool (host_show.cpp:238-256,308-327).
  There is no explicit DXGI frame latency cap or waitable object here.
  The generated-frame pacer is conditional (dlssfg_switch.cpp:84-101,
  117-141). Neither log announces it on. Pre-tick driver sleeps
  (reflex_win.cpp:244-251) averaged 0.0 ms at r49-t7pw:384,436 and
  r48-t7:410. They can be nonzero, e.g. r48-t7:360-362 with 2.6 ms
  at 96% busy, 7,618 draws and 57.8 ms/frame. Run11 had only 0.00-0.14
  prior presents unfinished on average. No pacing change is justified.
* Scratch first tries card-mapped storage and falls back to upload
  (host_scratch.cpp:156-166). The work report section 3 gives 187 chunks
  and 76 MB on card in run11. Depth twins took about 0.66 ms of actual
  work. Neither is a demonstrated synchronization gap.

## Next measurement

Both new switches default off. Compare baseline, each alone and both with
matching draws, the same scene and the existing feeder on. Leave detailed
card timing off. Compare the minute line with the five-second frame lines.
A change in fence counts alone does not establish a speedup.

The INFO line starting with "graphics queue idle estimate" uses elapsed
microseconds divided by actual presented frames, including partial intervals
at boundaries (host_report.cpp:181-236). Existing fence watchers track the
end of graphics work and pending dependencies (host_report_win.cpp:120-191).
No extra GPU commands or timing readbacks are inserted. Multiple feeder waits
before work share one observation. Only observed waits with work queued
count toward copy or compute. Empty time overlapping a DXGI Present is
assigned to Present, then submission-holder work to layer preparation.
The remainder is time awaiting the next submission, including possible
CPU waits, contention, pacing and work outside the measured holder. This
is an estimate of exposed gaps, not proof of which CPU thread was late.
Observer wake latency can miss short waits or extend them, and sends are
clock notifications, not individual lists. Intra-list and driver bubbles
are invisible. Generated presents do not add title frames to the divisor.

For CPU follow-up the handoff lines 50-65 summarize p3-h33.txt at 18.7 fps.
The submitting thread was 86% busy, 29.7 ms in the title and 16.1 ms in
the layer. Largest layer entries were heap creation 3.9 ms, map release
2.9 ms, placed SRV creation 2.7 ms, deferred slot release 1.4 ms and
layer dispatch 1.2 ms. The 1.7 ms of process reads is inclusive within
the first path (pieces.cpp:562-563). These are historical samples, not
re-symbolized against a different binary or attributed to the latest runs.
