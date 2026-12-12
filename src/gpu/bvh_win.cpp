// bvh.rs's real calls (host memory reads, pieces' readable copies, the title's arena entries and the DLL's
// prebuild called as the title calls them, the info line). See gpu/bvh.h. The rt.rs entries stay null until rt.rs
// is ported; apps/larp still places the Rust's hooks until the switch-on.
#include "larp/core/log.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/pieces.h"

namespace larp::gpu::bvh {

BvhCalls real_bvh_calls() noexcept {
  BvhCalls c;
  c.read_into = [](u64 at, std::span<u8> dst) {
    return host::read_into(reinterpret_cast<const u8*>(static_cast<usize>(at)), dst);
  };
  c.pieces_readable = [](u64 at, u64 len) { return pieces::readable(at, len, pieces::Reader::PackedIndices); };
  c.arena_size = [](u64 entry, u64 arena, u64 at) {
    using Size = u64 (*)(u64, u64);
    return reinterpret_cast<Size>(static_cast<usize>(entry))(arena, at);
  };
  c.arena_owns = [](u64 entry, u64 arena, u64 at) {
    using Owns = u8 (*)(u64, u64);
    return reinterpret_cast<Owns>(static_cast<usize>(entry))(arena, at);
  };
  c.console_prebuild = [](usize function, usize self, const u8* inputs, const u8* stream, u8* info) {
    using Prebuild = void (*)(usize, const u8*, const u8*, u8*);
    reinterpret_cast<Prebuild>(function)(self, inputs, stream, info);
  };
  c.said_hooked = [] {
    LARP_LOG(Info, "gpu",
             "ray-tracing structure builder: the title's calls into it are hooked (prebuild, build, rehydrate, "
             "copy), and its structure memory's two functions (a block, a free); the host answers them while it has "
             "ray tracing");
  };
  return c;
}

}  // namespace larp::gpu::bvh
