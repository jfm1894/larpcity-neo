// queues.rs (gpu-mods-c-1): the host's two queues. The title's graphics queue's submissions run on host queue
// kGraphics, those of its four compute queues on kCompute (one host queue for the four), in the order they are
// submitted; LARP_ONE_QUEUE=1 runs them all on kGraphics. The places of the reasons a queue waits for the other
// (kWhy*), of the layer's sends behind the compute flights (kSend*) and of the title's bottom-of-pipe writes (kWrite*).
// The counts queues.rs keeps of these and its report line are diagnostics only (compiled out of release builds):
// the functions that count are here, doing nothing, for the callers.
#pragma once

#include <array>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::queues {

// The host queue of the title's graphics queue, of the layer's own sends, presents and synchronous submissions; that
// of the title's compute queues.
inline constexpr usize kGraphics = 0;
inline constexpr usize kCompute = 1;

// The type of host queue kCompute: D3D12_COMMAND_LIST_TYPE_DIRECT (a second direct queue; queues.rs's comment).
inline constexpr u32 kComputeType = 0;

// Whether LARP_ONE_QUEUE's value (nullopt: not set) asks for one queue: "1" with Unicode white space round it.
[[nodiscard]] bool parse_one_queue(std::optional<std::string_view> value) noexcept;
// LARP_ONE_QUEUE=1, read once (said at info level where on).
[[nodiscard]] bool one() noexcept;

// The title's queue kind (D3D12_COMMAND_LIST_TYPE: 2 compute) as the host queue its submissions run on.
[[nodiscard]] inline usize for_kind(u32 kind) noexcept { return kind == 2 && !one() ? kCompute : kGraphics; }

// The other host queue.
[[nodiscard]] constexpr usize other(usize queue) noexcept { return 1 - queue; }

// A host queue's name for the log.
[[nodiscard]] constexpr const char* name(usize queue) noexcept { return queue == kCompute ? "compute" : "graphics"; }

// Why a host queue was told to wait for the other: a value wait of the title's met by a flight's bottom-of-pipe write;
// a texture or range both touch; a send of the layer's touching what a flight names; could not tell; a title list's
// wait for earlier work; the relay's fetch of card copies' pieces.
inline constexpr usize kWhyTitle = 0;
inline constexpr usize kWhyShared = 1;
inline constexpr usize kWhySend = 2;
inline constexpr usize kWhyUntold = 3;
inline constexpr usize kWhySetup = 4;
inline constexpr usize kWhyFetch = 5;

// The kinds of the layer's sends to the graphics queue that go behind the compute flights.
inline constexpr usize kSendReadback = 0;
inline constexpr usize kSendEventTextures = 1;
inline constexpr usize kSendMipHandles = 2;
inline constexpr usize kSendObjectTextures = 3;
inline constexpr usize kSendCopies = 4;
inline constexpr usize kSendTiles = 5;

// Kinds of the title's bottom-of-pipe writes, and what became of a value write.
inline constexpr usize kWriteValue32 = 0;
inline constexpr usize kWriteValue64 = 1;
inline constexpr usize kWriteGpuClock = 2;
inline constexpr usize kWriteSystemClock = 3;
inline constexpr usize kWriteWaited = 4;
inline constexpr usize kWriteEnded = 5;
inline constexpr usize kWriteJoined = 6;
inline constexpr usize kWriteNoList = 7;

// queues.rs's counts (diagnostics builds only): nothing in a release build.
inline void repeated(usize, bool, bool) noexcept {}
inline void submitted(usize) noexcept {}
inline void sent(usize, bool) noexcept {}
inline void waited(usize, usize) noexcept {}
inline void untold_textures(usize, std::array<u32, 2>, bool) noexcept {}
inline void untold_send(usize) noexcept {}
inline void settled() noexcept {}
inline void unordered(usize, std::array<u64, 3>) noexcept {}
inline void write(usize) noexcept {}
inline void marked(usize) noexcept {}
inline void met_at(bool) noexcept {}

}  // namespace larp::gpu::queues
