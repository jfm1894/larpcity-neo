// formatviews.rs's real calls (host()?.format_casting(), the info line) and install(). See gpu/formatviews.h.
#include "larp/gpu/formatviews.h"

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texture.h"

namespace larp::gpu::formatviews {

FormatviewsCalls real_formatviews_calls() noexcept {
  FormatviewsCalls r;
  r.host_casting = []() -> std::optional<HostCasting> {
    host::Host* const h = host::host();
    if (h == nullptr) return std::nullopt;
    const host::Casting c = h->format_casting();
    return HostCasting{c.device, c.relaxed, c.device10};
  };
  r.said = [](bool relaxed, bool device10) {
    LARP_LOG(Info, "gpu",
             "format views: a texture shaders write in a format the pair table casts is made castable to the format "
             "it is read in, and the views placed at its memory in that format are views of it (without the host's "
             "answer: copied into a texture of their own)",
             log_arg("relaxed_format_casting", relaxed), log_arg("device10", device10));
  };
  return r;
}

namespace {

N of(resource::CastCount n) noexcept {
  switch (n) {
    case resource::CastCount::Made: return N::Made;
    case resource::CastCount::Alive: return N::Alive;
    case resource::CastCount::AliveBytes: return N::AliveBytes;
    case resource::CastCount::AliveViewed: return N::AliveViewed;
    case resource::CastCount::NoCap: return N::NoCap;
    case resource::CastCount::Failed: return N::Failed;
    case resource::CastCount::TitleLists: return N::TitleLists;
  }
  return N::TitleLists;
}

N of(descriptor::host::FormatCount n) noexcept {
  switch (n) {
    case descriptor::host::FormatCount::OtherFamily: return N::OtherFamily;
    case descriptor::host::FormatCount::Views: return N::Views;
    case descriptor::host::FormatCount::LeftShape: return N::LeftShape;
    case descriptor::host::FormatCount::LeftNotCastable: return N::LeftNotCastable;
  }
  return N::OtherFamily;
}

}  // namespace

void install() noexcept {
  resource::ResourceHooks r = resource::resource_hooks();
  r.formatviews_pair = [](u32 written, u32 read) { return pair(written, read); };
  r.formatviews_casts_for = [](u32 format, u32 flags, u32 samples, std::span<const u32> title) {
    return casts_for(format, flags, samples, title);
  };
  r.formatviews_casting = [] { return casting() != nullptr; };
  r.formatviews_add = [](resource::CastCount n, u64 by) { add(of(n), by); };
  r.formatviews_sub = [](resource::CastCount n, u64 by) { sub(of(n), by); };
  resource::set_resource_hooks(r);
  descriptor::host::HostHooks d = descriptor::host::host_hooks();
  d.formatviews_add = [](descriptor::host::FormatCount n, u64 by) { add(of(n), by); };
  descriptor::host::set_host_hooks(d);
  texture::AliasCalls a = texture::alias_calls();
  a.formatviews_copies = [] { add(N::Copies, 1); };
  texture::set_alias_calls(a);
}

}  // namespace larp::gpu::formatviews
