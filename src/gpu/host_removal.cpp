// host.rs's device-removed report, debug layer messages and target views (gpu/host_removal.h); every outside call
// through RemovalCalls.
// shadow_copy.h first: <windows.h> defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_removal.h"
#include "larp/gpu/host_planes.h"

#include <format>
#include <utility>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host_pure.h"

namespace larp::gpu::host {

namespace {

RemovalCalls filled(const RemovalCalls& calls) {
  const RemovalCalls real = real_removal_calls();
  RemovalCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.has_dred, real.has_dred);
  fill(r.page_fault, real.page_fault);
  fill(r.breadcrumbs, real.breadcrumbs);
  fill(r.dred_on, real.dred_on);
  fill(r.shadow_near, real.shadow_near);
  fill(r.near_heaps, real.near_heaps);
  fill(r.list_of, real.list_of);
  fill(r.notes_of, real.notes_of);
  fill(r.pipelines_of, real.pipelines_of);
  fill(r.stored, real.stored);
  fill(r.get_message, real.get_message);
  fill(r.clear_messages, real.clear_messages);
  fill(r.warn, real.warn);
  fill(r.create_heap, real.create_heap);
  fill(r.heap_start, real.heap_start);
  fill(r.release_heap, real.release_heap);
  fill(r.create_rtv, real.create_rtv);
  fill(r.create_dsv, real.create_dsv);
  fill(r.in_texture, real.in_texture);
  fill(r.fail, real.fail);
  return r;
}

RemovalCalls& table() {
  static RemovalCalls calls = filled(RemovalCalls{});
  return calls;
}

const RemovalCalls& c() { return table(); }

// The UTF-8 of one code point.
void push_utf8(std::string& out, u32 cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xc0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3f));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xe0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
    out += static_cast<char>(0x80 | (cp & 0x3f));
  } else {
    out += static_cast<char>(0xf0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
    out += static_cast<char>(0x80 | (cp & 0x3f));
  }
}

// PCWSTR::to_string: the units up to the NUL, String::from_utf16 (none: an unpaired surrogate).
std::optional<std::string> utf16_strict(const wchar_t* w) {
  std::string out;
  for (usize i = 0; w[i] != 0; ++i) {
    const u32 u = static_cast<u16>(w[i]);
    if (u >= 0xd800 && u < 0xdc00) {
      const u32 v = static_cast<u16>(w[i + 1]);
      if (v < 0xdc00 || v >= 0xe000) return std::nullopt;
      push_utf8(out, 0x10000 + ((u - 0xd800) << 10) + (v - 0xdc00));
      ++i;
    } else if (u >= 0xdc00 && u < 0xe000) {
      return std::nullopt;
    } else {
      push_utf8(out, u);
    }
  }
  return out;
}

// {:?} of a Vec<String>.
std::string debug_list(std::span<const std::string> items) {
  std::string out = "[";
  for (usize i = 0; i < items.size(); ++i) {
    if (i > 0) out += ", ";
    out += detail::debug_str(items[i]);
  }
  return out + "]";
}

// {:?} of a BTreeSet<String>.
std::string debug_set(const std::set<std::string, std::less<>>& items) {
  std::string out = "{";
  bool first = true;
  for (const std::string& s : items) {
    if (!first) out += ", ";
    first = false;
    out += detail::debug_str(s);
  }
  return out + "}";
}

// The run whose command list is `list` (none: null or not one of them).
std::optional<usize> run_of(std::span<const list::HostList* const> runs, const ID3D12GraphicsCommandList* list) {
  if (list == nullptr) return std::nullopt;
  for (usize i = 0; i < runs.size(); ++i)
    if (c().list_of(*runs[i]) == list) return i;
  return std::nullopt;
}

static_assert(sizeof(D3D12_AUTO_BREADCRUMB_OP) == sizeof(i32));

// TARGET_VIEWS: this thread's heaps, made at its first view, let go at its end.
struct TargetViews {
  void* rtvs = nullptr;
  void* dsvs = nullptr;
  bool made = false;
  void let_go() noexcept {
    if (made) {
      c().release_heap(rtvs);
      c().release_heap(dsvs);
    }
    rtvs = dsvs = nullptr;
    made = false;
  }
  ~TargetViews() { let_go(); }
};

TargetViews& views() {
  thread_local TargetViews v;
  return v;
}

}  // namespace

const RemovalCalls& removal_calls() noexcept { return table(); }
void set_removal_calls(const RemovalCalls& calls) noexcept { table() = filled(calls); }

namespace detail {

std::string debug_str(std::string_view text) {
  std::string out = "\"";
  for (const char ch : text) {
    const auto u = static_cast<u8>(ch);
    switch (ch) {
      case '\0': out += "\\0"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      case '\n': out += "\\n"; break;
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      default:
        if (u < 0x20 || u == 0x7f) {
          out += std::format("\\u{{{:x}}}", u);
        } else {
          out += ch;
        }
    }
  }
  return out + "\"";
}

void reset_target_views_for_tests() noexcept { views().let_go(); }

}  // namespace detail

std::string removal_data(const Host& host, std::span<const list::HostList* const> runs) {
  if (!c().has_dred(host.device)) {
    // vkd3d-proton has only the settings, as stubs: no data.
    return c().dred_on() ? std::string("; no device-removed data from this D3D12") : std::string();
  }
  std::string text;
  std::optional<u64> fault_va;
  if (const std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> fault = c().page_fault(host.device);
      fault.has_value() && fault->PageFaultVA != 0) {
    const u64 raw = fault->PageFaultVA;
    // What we name is matched against the address the GPU used: Intel's runtime hands it back cut to 48 bits.
    const u64 va = sign_extended_fault(raw).value_or(raw);
    fault_va = va;
    text += std::format("; page fault at {:#x}", raw);
    if (va != raw) {
      text += std::format(" (read as {:#x}: the runtime gave the address without its sign-extended top 16 bits)", va);
    }
    const std::pair<const char*, const D3D12_DRED_ALLOCATION_NODE1*> heads[] = {
        {"inside", fault->pHeadExistingAllocationNode},
        {"inside freed", fault->pHeadRecentFreedAllocationNode},
    };
    for (const auto& [what, head] : heads) {
      std::vector<std::string> names;
      for (const D3D12_DRED_ALLOCATION_NODE1* n = head; n != nullptr && names.size() < 8; n = n->pNext) {
        const std::string name = n->ObjectNameW == nullptr ? std::string("unnamed")
                                                            : utf16_strict(n->ObjectNameW).value_or(std::string());
        names.push_back(std::format("{} (type {})", name, static_cast<i32>(n->AllocationType)));
      }
      if (!names.empty()) text += std::format("; {} {}", what, debug_list(names));
    }
    text += c().shadow_near(va);
    text += c().near_heaps(va);
  }
  // The plain output: the extended one (with marker texts) came back without stopped lists on this host.
  const std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, WinError> crumbs = c().breadcrumbs(host.device);
  if (!crumbs.has_value()) {
    // Without the settings the runtime answers DXGI_ERROR_UNSUPPORTED (0x887A0004), which reads like the removal's
    // reason: it is not.
    if (!c().dred_on()) {
      text +=
          "; no breadcrumbs: device-removed data is off (LARP_D3D12_DRED=1 records the command each list stopped at "
          "and the faulting address)";
      return text;
    }
    text += std::format("; no breadcrumbs ({})", error_text(crumbs.error()));
    return text;
  }
  // Every list's progress (done/count), in the runtime's order.
  std::vector<std::string> progress;
  for (const D3D12_AUTO_BREADCRUMB_NODE* p = crumbs->pHeadAutoBreadcrumbNode; p != nullptr; p = p->pNext) {
    const u32 done = p->pLastBreadcrumbValue != nullptr ? *p->pLastBreadcrumbValue : 0;
    const std::optional<usize> index = run_of(runs, p->pCommandList);
    progress.push_back(std::format("{}/{} {}", done, p->BreadcrumbCount,
                                   index.has_value() ? std::format("Some({})", *index) : std::string("None")));
  }
  text += std::format("; breadcrumbs (done/count, list) {}", debug_list(progress));
  // No list in flight and no faulting address: the GPU was not stopped in a command of ours.
  if (progress.empty() && !fault_va.has_value()) {
    text +=
        "; no list was in flight and no page fault: the device was removed outside our command lists (on NVIDIA "
        "check the shader heap: larp.exe nv-profile)";
  }
  for (const D3D12_AUTO_BREADCRUMB_NODE* p = crumbs->pHeadAutoBreadcrumbNode; p != nullptr; p = p->pNext) {
    const u32 done = p->pLastBreadcrumbValue != nullptr ? *p->pLastBreadcrumbValue : 0;
    if (done < p->BreadcrumbCount && p->pCommandHistory != nullptr) {
      const std::span<const i32> history(reinterpret_cast<const i32*>(p->pCommandHistory), p->BreadcrumbCount);
      text += std::format("; a list stopped at command {} of {} (op {})", done, p->BreadcrumbCount, history[done]);
      const std::optional<usize> run = run_of(runs, p->pCommandList);
      // The k-th marker command is the k-th note.
      std::vector<std::pair<u32, std::string>> markers;
      if (run.has_value()) {
        const std::vector<list::Note> notes = c().notes_of(*runs[*run]);
        usize k = 0;
        for (usize at = 0; at < history.size() && k < notes.size(); ++at) {
          if (history[at] != static_cast<i32>(D3D12_AUTO_BREADCRUMB_OP_SETMARKER)) continue;
          const auto& [note, range] = notes[k++];
          std::string place;
          if (fault_va.has_value() && range.has_value()) place = fault_in(*fault_va, *range);
          markers.emplace_back(static_cast<u32>(at), note + place);
        }
      }
      if (done > 0) {
        text += in_flight(history, markers, done);
      } else if (run.has_value()) {
        text += std::format(", its pipelines {}", debug_set(c().pipelines_of(*runs[*run])));
      }
    }
  }
  return text;
}

std::optional<std::string> log_messages(const Host& host) {
  void* queue = host.messages;
  if (queue == nullptr) return std::nullopt;
  std::optional<std::string> first_error;
  // Each message is read into a buffer of the size the queue reports, then the queue is emptied.
  const u64 count = c().stored(queue);
  for (u64 i = 0; i < count; ++i) {
    usize size = 0;
    if (c().get_message(queue, i, nullptr, &size) < 0 || size == 0) continue;
    std::vector<u64> buffer((size + 7) / 8);
    auto* message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
    if (c().get_message(queue, i, message, &size) >= 0) {
      const D3D12_MESSAGE& m = *message;
      std::string text = detail::utf8_lossy(std::string_view(m.pDescription, m.DescriptionByteLength));
      while (!text.empty() && text.back() == '\0') text.pop_back();
      c().warn(std::format("D3D12 debug layer: {} id={} severity={}", text, static_cast<i32>(m.ID),
                           static_cast<i32>(m.Severity)));
      if (static_cast<i32>(m.Severity) <= static_cast<i32>(D3D12_MESSAGE_SEVERITY_ERROR) && !first_error.has_value()) {
        first_error = text;
      }
    }
  }
  c().clear_messages(queue);
  return first_error;
}

std::pair<usize, usize> target_views(const Host& host) {
  TargetViews& v = views();
  if (!v.made) {
    auto heap = [&host](D3D12_DESCRIPTOR_HEAP_TYPE kind, u32 count) -> void* {
      std::expected<void*, WinError> made = c().create_heap(host.device, kind, count);
      if (!made.has_value()) {
        c().fail(std::format("no heap for a thread's target views ({})", error_text(made.error())));
        return nullptr;
      }
      return *made;
    };
    void* rtvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kTargetSlots);
    void* dsvs = nullptr;
    try {
      dsvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
    } catch (...) {
      // The Rust drops the render target heap made before the failure.
      if (rtvs != nullptr) c().release_heap(rtvs);
      throw;
    }
    v.rtvs = rtvs;
    v.dsvs = dsvs;
    v.made = true;
  }
  return {c().heap_start(v.rtvs), c().heap_start(v.dsvs)};
}

usize rtv(const Host& host, u32 slot, ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc) {
  // (A list binds no more targets than there are slots: the Rust's debug_assert is a release build's nothing.)
  slot %= kTargetSlots;
  // A view of a mip or slice the host texture does not have is a typed null view instead (a render target view's
  // description is laid out as an unordered access view's): the host would draw into memory that is not the texture's.
  if (resource != nullptr && desc != nullptr &&
      !c().in_texture(resource, descriptor::host::view_words(*desc), 2, true)) {
    resource = nullptr;
  }
  usize handle = target_views(host).first;
  handle += static_cast<usize>(static_cast<u32>(slot * host.rtv_size));
  c().create_rtv(host.device, resource, desc, handle);
  return handle;
}

usize dsv(const Host& host, ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc) {
  const usize handle = target_views(host).second;
  c().create_dsv(host.device, resource, desc, handle);
  return handle;
}

}  // namespace larp::gpu::host
