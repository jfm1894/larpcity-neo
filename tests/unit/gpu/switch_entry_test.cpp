// gpu/switch_entry.h, in larp_switch_test (a process of its own per CTest run): the runtime's GpuEntry made from
// the C++ modules without a device, and install_cpp_gpu() handing it and the callbacks to the runtime.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/switch_entry.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "check.h"
#include "larp/gpu/device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/object.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/switch_on.h"
#include "larp/hle/modules/d3d12x.h"

using namespace larp;
namespace lg = larp::gpu;

#define CK(...) CHECK((__VA_ARGS__))

TEST(switch_entry_table_without_device) {
  const hle::d3d12x::GpuEntry e = lg::cpp_gpu_entry();
  CK(e.name != nullptr && std::string_view(e.name) == lg::kCppGpuName);
  CK(e.create_device != nullptr && e.configure_virtual_memory != nullptr);
  CK(e.serialize_root_signature != nullptr && e.serialize_versioned_root_signature != nullptr &&
     e.create_root_signature_deserializer != nullptr);
  CK(e.use_allocator != nullptr && e.on_failure != nullptr);
  CK(e.use_shader_cache != nullptr && e.use_pipeline_cache != nullptr && e.shader_replace_open != nullptr);
  CK(e.feed_watchdog_at != nullptr && e.cardmem_ask != nullptr);
  CK(e.configure_graphics_pipeline_residency != nullptr && e.set_default_present_cap != nullptr &&
     e.set_native_output != nullptr);
  CK(e.stacks_at_stall != nullptr);
  // Making the table filled nothing in the runtime, switched nothing on, and made no device.
  CK(hle::d3d12x::gpu_entry().create_device != e.create_device);
  CK(!lg::switched_on() && !lg::cpp_gpu_installed());

  // The entries answer as device.rs does, without a device: no parameters or no interface id is refused.
  CK(e.create_device(nullptr, nullptr, nullptr, nullptr) == lg::object::kInvalidArg);
  const u32 parameters[4] = {};
  CK(e.create_device(nullptr, parameters, nullptr, nullptr) == lg::object::kInvalidArg);
  const std::array<u8, 16> other{1, 2, 3};
  void* out = nullptr;
  CK(e.create_device(nullptr, parameters, other.data(), &out) == lg::object::kNoInterface && out == nullptr);
  CK(e.configure_virtual_memory(nullptr) == lg::object::kInvalidArg);
  lg::device::VirtualMemory vm{};
  CK(e.configure_virtual_memory(&vm) == lg::object::kOk && vm.lowest != 0 && vm.highest > vm.lowest);
}

TEST(switch_entry_error_text) {
  std::array<char, 8> buf{};
  buf.fill('x');
  lg::switch_entry_detail::give_error("abc", buf.data(), buf.size());
  CK(std::strcmp(buf.data(), "abc") == 0);
  buf.fill('x');
  lg::switch_entry_detail::give_error("a longer text", buf.data(), buf.size());  // cut to the buffer
  CK(std::strlen(buf.data()) == 7 && std::memcmp(buf.data(), "a longe", 7) == 0);
  buf.fill('x');
  lg::switch_entry_detail::give_error("abc", buf.data(), 1);
  CK(buf[0] == '\0' && buf[1] == 'x');
  lg::switch_entry_detail::give_error("abc", nullptr, 0);  // nowhere to write: nothing
  lg::switch_entry_detail::give_error("abc", buf.data(), 0);
  CK(buf[0] == '\0' && buf[1] == 'x');
}

TEST(switch_entry_install_cpp) {
  CK(hle::d3d12x::gpu_entry().create_device == nullptr);  // a process of its own: nothing installed before
  CK(lg::host::every_report() == nullptr);
  CK(!lg::regions::pool_pages(0, 0).has_value());
  CK(_putenv("LARP_GPU=cpp") == 0);
  CK(lg::cpp_gpu_selected());
  CK(std::string_view(lg::install_cpp_gpu()) == lg::kCppGpuName);
  CK(lg::cpp_gpu_installed() && lg::switched_on());
  // The runtime's entry is the C++ table.
  const hle::d3d12x::GpuEntry& e = hle::d3d12x::gpu_entry();
  CK(e.name != nullptr && std::string_view(e.name) == lg::kCppGpuName);
  CK(e.create_device == lg::cpp_gpu_entry().create_device);
  // The callbacks: every report, the presenter window's messages, the runtime's mapped pages.
  CK(lg::host::every_report() != nullptr);
  const lg::host::WindowMessageHandler handler = lg::host::on_presenter_message(nullptr);
  CK(handler != nullptr);
  (void)lg::host::on_presenter_message(handler);
  CK(lg::regions::pool_pages(0, 0).has_value());  // asked through hle::xmem: nothing mapped, but an answer
  // Once per process.
  void (*const report)() = lg::host::every_report();
  CK(std::string_view(lg::install_cpp_gpu()) == lg::kCppGpuName);
  CK(lg::host::every_report() == report);
  CK(_putenv("LARP_GPU=") == 0);
}
