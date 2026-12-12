// dlssfg.rs's calls outside itself (dlssfg.h DlssfgCalls): the real ones.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <thread>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/mfg.h"
#include "larp/gpu/overlay.h"
#include "larp/gpu/planes.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/residency.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/slfg.h"

namespace larp::gpu::dlssfg {

namespace {

std::string narrow(const wchar_t* text, int len) {
  if (len <= 0) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, text, len, nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(n > 0 ? n : 0), '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, text, len, out.data(), n, nullptr, nullptr);
  return out;
}

std::wstring widen(std::string_view text) {
  const int len = static_cast<int>(text.size());
  if (len == 0) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), len, nullptr, 0);
  std::wstring out(static_cast<usize>(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, text.data(), len, out.data(), n);
  return out;
}

std::optional<std::string> env_var(const char* name) {
  const std::wstring wide = widen(name);
  const wchar_t* value = _wgetenv(wide.c_str());
  if (value == nullptr) return std::nullopt;
  return narrow(value, static_cast<int>(std::wcslen(value)));
}

std::optional<std::vector<u8>> read_all(const std::filesystem::path& path) {
  std::FILE* f = _wfopen(path.c_str(), L"rb");
  if (f == nullptr) return std::nullopt;
  std::vector<u8> out;
  u8 buf[1 << 14];
  usize got = 0;
  while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + got);
  const bool failed = std::ferror(f) != 0;
  std::fclose(f);
  if (failed) return std::nullopt;
  return out;
}

// dlss::model_folder: LARP_DLSS_PATH, or `dlss\` beside the program where it is a folder.
std::optional<std::filesystem::path> model_folder() {
  if (std::optional<std::string> named = dlss::folder_of(env_var("LARP_DLSS_PATH"))) return widen(*named);
  wchar_t exe[1024];
  const DWORD n = GetModuleFileNameW(nullptr, exe, 1024);
  if (n == 0 || n >= 1024) return std::nullopt;
  const std::filesystem::path dir = std::filesystem::path(std::wstring(exe, n)).parent_path() / L"dlss";
  std::error_code e;
  if (!std::filesystem::is_directory(dir, e)) return std::nullopt;
  return dir;
}

std::string real_dlssg_version() {
  const auto loaded = []() -> std::optional<std::array<u16, 4>> {
    const HMODULE module = GetModuleHandleW(L"nvngx_dlssg.dll");
    if (module == nullptr) return std::nullopt;
    wchar_t path[1024];
    const DWORD length = GetModuleFileNameW(module, path, 1024);
    // The whole buffer: a path cut short.
    if (length == 0 || length >= 1024) return std::nullopt;
    const std::optional<std::vector<u8>> file = read_all(std::filesystem::path(std::wstring(path, length)));
    if (!file) return std::nullopt;
    return file_version(*file);
  };
  const auto in_folder = []() -> std::optional<std::array<u16, 4>> {
    const std::optional<std::filesystem::path> folder = model_folder();
    if (!folder) return std::nullopt;
    const std::optional<std::vector<u8>> file = read_all(*folder / L"nvngx_dlssg.dll");
    if (!file) return std::nullopt;
    return file_version(*file);
  };
  const std::optional<std::array<u16, 4>> l = loaded();
  const std::optional<std::array<u16, 4>> f = l ? std::nullopt : in_folder();
  return dlssg_version_said(l, f);
}


// Part 2's: the host's device, the host list's command list, our textures.
D3D12_HEAP_PROPERTIES default_heap() {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  return heap;
}

std::optional<std::expected<ID3D12Resource*, std::string>> real_create_texture(const D3D12_RESOURCE_DESC* desc,
                                                                               i32 state) {
  host::Host* h = host::host();
  if (h == nullptr) return std::nullopt;
  const D3D12_HEAP_PROPERTIES heap = default_heap();
  ID3D12Resource* made = nullptr;
  const HRESULT hr = h->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc,
                                                        static_cast<D3D12_RESOURCE_STATES>(state), nullptr,
                                                        IID_PPV_ARGS(&made));
  if (FAILED(hr)) return std::unexpected(host::error_text(host::error_from_thread(static_cast<i32>(hr))));
  return made;
}

void real_texture_made(ID3D12Resource* texture) {
  hostmem::committed(hostmem::Pool::FrameGen, default_heap(), texture);
  if (host::Host* h = host::host_if_initialized()) {
    residency::set_resource(h->device, texture, residency::Priority::Critical);
  }
}

void real_transitions(const list::HostList* list, ID3D12Resource* a, ID3D12Resource* b, i32 before, i32 after) {
  const D3D12_RESOURCE_BARRIER barriers[2] = {
      host::transition(host::Transition{a, static_cast<u32>(before), static_cast<u32>(after)}),
      host::transition(host::Transition{b, static_cast<u32>(before), static_cast<u32>(after)}),
  };
  list->list->ResourceBarrier(2, barriers);
}
// Part 3c's: our fence, lists of our own, the swap chain, the planes and the layer's panel over our pictures.
std::string hr_text(HRESULT hr) { return host::error_text(host::error_from_thread(static_cast<i32>(hr))); }

void* real_create_fence() {
  host::Host* h = host::host();
  if (h == nullptr) return nullptr;
  ID3D12Fence* fence = nullptr;
  if (FAILED(h->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return nullptr;
  return fence;
}

std::expected<ID3D12CommandAllocator*, std::string> real_create_allocator() {
  host::Host* h = host::host();
  if (h == nullptr) return std::unexpected(std::string(kNoHostDevice));
  ID3D12CommandAllocator* allocator = nullptr;
  const HRESULT hr = h->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
  if (FAILED(hr)) return std::unexpected(hr_text(hr));
  return allocator;
}

std::expected<ID3D12GraphicsCommandList*, std::string> real_create_list(ID3D12CommandAllocator* allocator) {
  host::Host* h = host::host();
  if (h == nullptr) return std::unexpected(std::string(kNoHostDevice));
  ID3D12GraphicsCommandList* list = nullptr;
  const HRESULT hr =
      h->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr, IID_PPV_ARGS(&list));
  if (FAILED(hr)) return std::unexpected(hr_text(hr));
  return list;
}

std::expected<void, std::string> real_run_own(ID3D12GraphicsCommandList* list, void* fence, u64 value) {
  host::Host* h = host::host();
  if (h == nullptr) return std::unexpected(std::string(kNoHostDevice));
  auto* queue = static_cast<ID3D12CommandQueue*>(h->queues[queues::kGraphics]);
  ID3D12CommandList* lists[] = {list};
  queue->ExecuteCommandLists(1, lists);
  const HRESULT hr = queue->Signal(static_cast<ID3D12Fence*>(fence), value);
  if (FAILED(hr)) return std::unexpected(hr_text(hr));
  return {};
}

std::expected<ID3D12Resource*, std::string> real_back_buffer(void* swap_chain) {
  auto* chain = static_cast<IDXGISwapChain3*>(swap_chain);
  const UINT index = chain->GetCurrentBackBufferIndex();
  ID3D12Resource* back = nullptr;
  const HRESULT hr = chain->GetBuffer(index, IID_PPV_ARGS(&back));
  if (FAILED(hr)) return std::unexpected(hr_text(hr));
  return back;
}

void real_planes_record(ID3D12GraphicsCommandList* list, ID3D12Resource* back, std::array<u32, 2> size, i32 format,
                        ID3D12Resource* plane, i32 viewed, bool blend) {
  host::Host* h = host::host();
  if (h == nullptr) return;
  (void)planes::record(h->device, list, back, size, static_cast<u32>(format), plane, static_cast<u32>(viewed), blend);
}

std::shared_ptr<void> real_overlay_record(ID3D12GraphicsCommandList* list, ID3D12Resource* back, i32 format,
                                          u32 width, u32 height) {
  host::Host* h = host::host();
  if (h == nullptr) return nullptr;
  std::vector<ID3D12Resource*> read = overlay::record(h->device, list, back, static_cast<u32>(format), width, height);
  if (read.empty()) return nullptr;
  return std::shared_ptr<void>(new std::vector<ID3D12Resource*>(std::move(read)), [](void* p) {
    auto* v = static_cast<std::vector<ID3D12Resource*>*>(p);
    for (ID3D12Resource* r : *v) r->Release();
    delete v;
  });
}

void add_presenting_calls(DlssfgCalls& c) {
  c.create_fence = real_create_fence;
  c.fence_completed = [](void* fence) -> u64 { return static_cast<ID3D12Fence*>(fence)->GetCompletedValue(); };
  c.add_ref_object = [](void* object) {
    if (object != nullptr) static_cast<IUnknown*>(object)->AddRef();
  };
  c.create_allocator = real_create_allocator;
  c.create_list = real_create_list;
  c.close_list = [](ID3D12GraphicsCommandList* list) -> std::expected<void, std::string> {
    const HRESULT hr = list->Close();
    if (FAILED(hr)) return std::unexpected(hr_text(hr));
    return {};
  };
  c.reset_allocator = [](ID3D12CommandAllocator* allocator) -> std::expected<void, std::string> {
    const HRESULT hr = allocator->Reset();
    if (FAILED(hr)) return std::unexpected(hr_text(hr));
    return {};
  };
  c.reset_list = [](ID3D12GraphicsCommandList* list,
                    ID3D12CommandAllocator* allocator) -> std::expected<void, std::string> {
    const HRESULT hr = list->Reset(allocator, nullptr);
    if (FAILED(hr)) return std::unexpected(hr_text(hr));
    return {};
  };
  c.run_own = real_run_own;
  c.back_buffer = real_back_buffer;
  c.barrier = [](ID3D12GraphicsCommandList* list, ID3D12Resource* resource, i32 before, i32 after) {
    const D3D12_RESOURCE_BARRIER b =
        host::transition(host::Transition{resource, static_cast<u32>(before), static_cast<u32>(after)});
    list->ResourceBarrier(1, &b);
  };
  c.copy_whole = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
    list->CopyResource(to, from);
  };
  c.exposure_active = [] { return planes::exposure_active(); };
  c.aspect_viewport = [](std::array<u32, 2> size) { return planes::aspect_viewport(size).has_value(); };
  c.planes_record = real_planes_record;
  c.overlay_shown = [] { return overlay::shown(); };
  c.overlay_record = real_overlay_record;
  c.present = [](void* swap_chain, u32 flags) -> i32 {
    host::graphics_present(true);
    const HRESULT result = static_cast<IDXGISwapChain3*>(swap_chain)->Present(0, flags);
    host::graphics_present(false);
    return static_cast<i32>(result);
  };
  c.presented = [](i32 result) { host::presented(result); };
  c.now = [] { return std::chrono::steady_clock::now(); };
  c.sleep = [](std::chrono::nanoseconds d) { std::this_thread::sleep_for(d); };
}

// Part 3d1's: the pacer's thread and the host it needs.
void add_pacer_calls(DlssfgCalls& c) {
  c.start_pacer = [] {
    try {
      std::thread t(pacer_thread);
      SetThreadDescription(t.native_handle(), L"larp-frame-pacer");
      t.detach();
    } catch (const std::system_error&) {
      // As the Rust's spawn: a thread that could not start is let be.
    }
  };
  c.frame_thread = [] { host::frame_thread(); };
  c.has_host = [] { return host::host() != nullptr; };
}

void add_present_calls(DlssfgCalls& c) {
  c.hudless_presented = [](ID3D12Resource* shown) { return hudless::presented(shown); };
  c.bracket = [](const resource::HostTexture& texture, u32 access) { return barriers::bracket(texture, access); };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) {
    barriers::record_textures(list, textures);
  };
  c.barriers = [](ID3D12GraphicsCommandList* list, std::span<const Transition> b) {
    std::vector<D3D12_RESOURCE_BARRIER> all;
    all.reserve(b.size());
    for (const Transition& t : b) {
      all.push_back(host::transition(
          host::Transition{t.resource, static_cast<u32>(t.before), static_cast<u32>(t.after)}));
    }
    list->ResourceBarrier(static_cast<UINT>(all.size()), all.data());
  };
  c.frames_generated = [] { host::frames_generated(); };
}

}  // namespace

DlssfgCalls real_dlssfg_calls() noexcept {
  DlssfgCalls c;
  c.effective_max_generated = [](u32 raw) { return mfg::effective_max_generated(raw); };
  c.mfg_status_note = [] { return mfg::status_note(); };
  c.upscaler_on = [] { return dlss::on(); };
  c.env = env_var;
  c.dlssg_version = real_dlssg_version;
  c.host_resource = [](object::This resource) { return resource::host_resource(resource); };
  c.desc = [](ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) { *out = texture->GetDesc(); };
  c.create_texture = real_create_texture;
  c.texture_made = real_texture_made;
  c.release = [](ID3D12Resource* texture) { texture->Release(); };
  c.uses = [](const list::HostList* list, object::This resource, u32 state) { list::uses(list, resource, state); };
  c.cardzones_own = [](const list::HostList* list, const char* name) { cardzones::own(*list, name); };
  c.transitions = real_transitions;
  c.copy_resource = [](const list::HostList* list, ID3D12Resource* to, ID3D12Resource* from) {
    list->list->CopyResource(to, from);
  };
  c.hold = [](const list::HostList* list, std::shared_ptr<void> thing) { list->hold(std::move(thing)); };
  c.ngx = [] { return dlss::ngx(); };
  c.model_folder_named = [] { return dlss::model_folder().has_value(); };
  c.unlock_loaded_providers = [] { mfg::try_unlock_loaded_providers(); };
  c.ffx_prepare = [](ffx::Library library) { return ffx::prepare(library); };
  c.ffx_versions = [](ffx::Library library, u64 create_desc_type) { return ffx::versions(library, create_desc_type); };
  c.log_video_memory = [](const char* when) {
    if (host::Host* h = host::host()) host::log_video_memory(h->adapter, when);
  };
  c.release_object = [](void* object) {
    if (object != nullptr) static_cast<IUnknown*>(object)->Release();
  };
  add_presenting_calls(c);
  add_pacer_calls(c);
  add_present_calls(c);
  c.slfg_status = [] { return slfg::status(); };
  c.slfg_live = [] { return slfg::live(); };
  // i18n and log: their fallbacks (the key, core log).
  return c;
}

}  // namespace larp::gpu::dlssfg
