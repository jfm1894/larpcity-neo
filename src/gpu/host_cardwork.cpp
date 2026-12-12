// host.rs's own work on copies in the card's memory (gpu/host_cardwork.h): the statics, the root parameters and
// signatures through CardCalls, and the tickets of the fetch inside flights.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_cardwork.h"

#include <algorithm>

#include "larp/gpu/host_flights.h"

namespace larp::gpu::host {

namespace {

CardCalls g_calls = real_card_calls();

const CardCalls& c() noexcept { return g_calls; }

}  // namespace

const CardCalls& card_calls() noexcept { return g_calls; }

void set_card_calls(const CardCalls& calls) noexcept {
  const CardCalls real = real_card_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.serialize, real.serialize);
  fill(g_calls.create_root_signature, real.create_root_signature);
}

CardWorkSlot& card_work() noexcept {
  static CardWorkSlot slot;
  return slot;
}

bool card_work_there() {
  CardWorkSlot& slot = card_work();
  const std::lock_guard lock(slot.mu);
  return slot.work.has_value();
}

RelayFetch& relay_fetch() noexcept {
  static RelayFetch fetch;
  return fetch;
}

QueueOrder& queue_order() noexcept {
  static QueueOrder order;
  return order;
}

CardCounters& card_counters() noexcept {
  static CardCounters counters;
  return counters;
}

bool inflight_fetch() { return late(); }

D3D12_ROOT_PARAMETER root_param_constants(u32 shader_register, u32 num_32bit_values) noexcept {
  D3D12_ROOT_PARAMETER p{};
  p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p.Constants.ShaderRegister = shader_register;
  p.Constants.RegisterSpace = 0;
  p.Constants.Num32BitValues = num_32bit_values;
  p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  return p;
}

D3D12_ROOT_PARAMETER root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE parameter_type, u32 shader_register) noexcept {
  D3D12_ROOT_PARAMETER p{};
  p.ParameterType = parameter_type;
  p.Descriptor.ShaderRegister = shader_register;
  p.Descriptor.RegisterSpace = 0;
  p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  return p;
}

std::expected<ID3D12RootSignature*, WinError> root_signature_from_params(ID3D12Device* device,
                                                                         std::span<const D3D12_ROOT_PARAMETER> params) {
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<UINT>(params.size());
  desc.pParameters = params.data();
  desc.NumStaticSamplers = 0;
  desc.pStaticSamplers = nullptr;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  auto bytes = c().serialize(desc, D3D_ROOT_SIGNATURE_VERSION_1);
  if (!bytes) return std::unexpected(std::move(bytes.error()));
  return c().create_root_signature(device, *bytes);
}

std::expected<ID3D12RootSignature*, WinError> card_compare_root_signature(ID3D12Device* device) {
  const std::array<D3D12_ROOT_PARAMETER, 4> params{
      root_param_constants(0, 6),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
  };
  return root_signature_from_params(device, params);
}

std::expected<ID3D12RootSignature*, WinError> card_fetch_root_signature(ID3D12Device* device) {
  const std::array<D3D12_ROOT_PARAMETER, 5> params{
      root_param_constants(0, 8),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
      root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
  };
  return root_signature_from_params(device, params);
}

void inflight_tickets_landed(std::span<const CardPlan* const> plans) {
  CardWorkSlot& slot = card_work();
  const std::lock_guard lock(slot.mu);
  if (!slot.work.has_value()) return;
  CardWork& work = *slot.work;
  const usize dwords = static_cast<usize>(work.differs.size / 4);
  if (!work.inflight.has_value()) return;
  CardInflight& inflight = *work.inflight;
  // The mapping of the tickets; these plans' fetches have run.
  const u32* const table = reinterpret_cast<const u32*>(inflight.table.mapping) + 1;
  for (const CardPlan* plan : plans) {
    if (!plan->inflight) continue;
    for (const CardRange& r : plan->ranges) {
      if (!r.compared) continue;
      for (u32 p = 0; p < r.span.pieces; ++p) {
        const usize at = static_cast<usize>(r.at + p);
        if (at >= dwords) continue;
        const u32 k = table[at];
        if (k != INFLIGHT_NONE) inflight.landed = inflight_raise(inflight.landed, k);
      }
    }
  }
  // Every flight still to land was sent after these: what fetches the old way brought up to them concerns none of
  // them.
  if (!plans.empty()) {
    u64 last = 0;
    for (const CardPlan* plan : plans) last = std::max(last, plan->sent_as);
    std::erase_if(inflight.brought, [last](const Brought& b) { return !(b.sent > last); });
  }
}

}  // namespace larp::gpu::host
