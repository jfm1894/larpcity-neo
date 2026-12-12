// indirect.rs's tables, layouts and the clamp's HLSL (gpu-mods-a-1); see gpu/indirect.h. The tables and the
// source are indirect.rs's, verbatim.
#include "larp/gpu/indirect.h"

#include <algorithm>

namespace larp::gpu::indirect {

namespace {

// The programs whose indirect dispatches are executed in parts (bound_split):
// by their writer's arithmetic the record can pass kPart groups in x at a
// render size the layer gives. By hash, in order.
constexpr std::string_view kOver[] = {
    "0ea6fac38d096770",  // DenoiseShadowMaskLDSPacked: by content
    "1f1fbd86759b3da2",  // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    "2dc364df5d3278b8",  // FinalGather_0_1_1_0: 115,200 at 1440p
    "34992f2b65a789a5",  // TemporalResolve1_Alpha: 129,600 at 2160p
    "559d9f0184e15fe3",  // TraceShadowRays_Checkerboard: by content
    "71883e40620a567a",  // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    "940c2635dc1312f4",  // FinalGather_1_1_1_0: 115,200 at 1440p
    "b96880482a17f632",  // ProjDecalReduceClassification_Vectorized
    "c4183d3cbee28e8e",  // ProjDecalResolve_Vectorized
    "cad2edef5ecea3ba",  // Transmission: 129,600 at 2160p
    "e4a9f58e3acfcf7b",  // ProjDecalResolve_Scalarized
};

// The programs whose record's bound is read (Bound), by hash, in order.
constexpr std::pair<std::string_view, Bound> kBounded[] = {
    {"0184869d6e47e5fa", Bound::Writer},  // Gather_Classified_8
    {"037ba4fa5aecbf89", Bound::Writer},  // Gather_Classified_15
    {"06796b9a23b4a7b1", Bound::Writer},  // GatherRaymarchedLocalLightsClassified13
    {"0a4eca09cad151c0", Bound::Writer},  // Gather_Classified_31
    {"0d6e8ac93ccea91b", Bound::Writer},  // GatherRaymarchedLocalLightsClassified6
    {"13f18b271bfdaca6", Bound::Writer},  // GatherRaymarchedLocalLightsClassified28
    {"1ac5f63486c4698b", Bound::Writer},  // GatherRaymarchedLocalLightsClassified30
    {"20ab5ea44cad8dca", Bound::Writer},  // GatherRaymarchedLocalLightsClassified3
    {"26cf79a814c4a7c8", Bound::Writer},  // Gather_Classified_25
    {"2854b7f2e22168ed", Bound::Screen},  // NearPlaneTileClassificationSingleRender_UseEarlyOut
    {"2862e80ae0bfbd1f", Bound::Writer},  // Gather_Classified_5
    {"2d1a812e23c2b70f", Bound::Writer},  // GatherRaymarchedLocalLightsClassified11
    {"2dc1a06791036e46", Bound::Writer},  // GatherRaymarchedLocalLightsClassified8
    {"374e035a642e7955", Bound::Screen},  // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    {"38c735dff962d023", Bound::Writer},  // Sweep
    {"3b471c122be79b3e", Bound::Cpu},  // BatchCullMeshlets
    {"481d8caa494c661c", Bound::Writer},  // Gather_Classified_22
    {"4a88a9732b2f30c4", Bound::Writer},  // GatherRaymarchedLocalLightsClassified10
    {"4c97c2ac777ebc3c", Bound::Writer},  // GatherRaymarchedLocalLightsClassified5
    {"4c9cd93d98b9347f", Bound::Writer},  // GatherRaymarchedLocalLightsClassified15
    {"4fed4bf6248dbea2", Bound::Writer},  // GatherRaymarchedLocalLightsClassified29
    {"542917a7b1af4dcd", Bound::Writer},  // GatherRaymarchedLocalLightsClassified21
    {"5b919f378a79b1a1", Bound::Writer},  // GatherRaymarchedLocalLightsClassified19
    {"5d31643ffcd84085", Bound::Writer},  // Gather_Classified_27
    {"5d6ccbb896943e8f", Bound::Screen},  // NearPlaneTileClassificationSingleRender
    {"5e197ce95da2d6ad", Bound::Writer},  // GatherRaymarchedLocalLightsClassified22
    {"63381c3250b287fa", Bound::Screen},  // SpatialFilter_Std
    {"6697dff15287e544", Bound::Writer},  // GatherRaymarchedLocalLightsClassified16
    {"6f47c21364591991", Bound::Screen},  // NearPlaneTileClassificationSingleRender_BoundsCheck
    {"7398df71d31fc190", Bound::Writer},  // GatherRaymarchedLocalLightsClassified4
    {"756fa3f4e4b4e935", Bound::Writer},  // Gather_Classified_29
    {"764ca63daec9c616", Bound::Cpu},  // BatchCullMeshlets_ParaboloidShadows
    {"776d835da5ffa646", Bound::Writer},  // Gather_Classified_18
    {"782e8e19cfa21ce1", Bound::Writer},  // GatherRaymarchedLocalLightsClassified12
    {"7a071f906f98311b", Bound::Writer},  // GatherRaymarchedLocalLightsClassified20
    {"7c1419b5888b6d38", Bound::Writer},  // Gather_Classified_4
    {"7cd148448c6f5f5e", Bound::Screen},  // ClearTileSingleRender
    {"84eafa50504bc9ef", Bound::Writer},  // Gather_Classified_16
    {"85f8e9aba7fde2a6", Bound::Writer},  // Gather_Classified_20
    {"87df99711607dd60", Bound::Writer},  // Gather_Classified_19
    {"8a7b68076089f7a8", Bound::Writer},  // Gather_Classified_17
    {"8bbcbda6008eaa37", Bound::Writer},  // Gather_Classified_2
    {"8d0899ce5fcf72a7", Bound::Writer},  // GatherRaymarchedLocalLightsClassified9
    {"90f66a7ce8cd6085", Bound::Writer},  // Gather_Classified_7
    {"9146291b38ea9ce1", Bound::Cpu},  // BatchCullInitArgs
    {"915ed81ea580a276", Bound::Writer},  // Gather_Classified_3
    {"919bafe017d59512", Bound::Writer},  // Gather_Classified_11
    {"95233550c259a69e", Bound::Writer},  // GatherRaymarchedLocalLightsClassified31
    {"962a7cfc5520cf4f", Bound::Writer},  // GatherRaymarchedLocalLightsClassified7
    {"982f3cccd5c04294", Bound::Writer},  // ReconstructRaymarchClassifiedNoAlpha
    {"9c15f00bc28065f6", Bound::Writer},  // GatherRaymarchedLocalLightsClassified0
    {"9c6637ef8c1f1d96", Bound::Writer},  // Gather_Classified_13
    {"a76402b7158613cf", Bound::Writer},  // Gather_Classified_23
    {"a9983f75e1e974a1", Bound::Writer},  // GatherRaymarchedLocalLightsClassified14
    {"aa1b3f9d32f16240", Bound::Screen},  // FillTileSingleRender
    {"ab8bd5a9904baf76", Bound::Writer},  // GatherRaymarchedLocalLightsClassified2
    {"b3077d23eaff71b8", Bound::Writer},  // Gather_Classified_14
    {"b461734931c923ed", Bound::Writer},  // GatherRaymarchedLocalLightsClassified18
    {"b4939788e50c1ed7", Bound::Writer},  // Gather_Classified_12
    {"b90ad53ea8b086b0", Bound::Writer},  // GatherRaymarchedLocalLightsClassified26
    {"bba90b2f0ff2eada", Bound::Writer},  // Gather_Classified_9
    {"bc6ca78d5425c179", Bound::Writer},  // Gather_Classified_1
    {"c33149466b5352ed", Bound::Writer},  // Gather_Classified_28
    {"c5c4a7e31b5aa399", Bound::Writer},  // GatherRaymarchedLocalLightsClassified27
    {"c7feccae4e01e454", Bound::Writer},  // Gather_Classified_0
    {"ce30cb330ef34306", Bound::Writer},  // Gather_Classified_10
    {"d1934235b4c1a802", Bound::Writer},  // GatherRaymarchedLocalLightsClassified17
    {"d6328cc01ebc6026", Bound::Screen},  // FillTileSingleRender_BoundsCheck
    {"d650520811a54b13", Bound::Screen},  // ClearTileSingleRender_BoundsCheck
    {"d9978c76c746d809", Bound::Writer},  // ReconstructRaymarchClassifiedFull
    {"dafaedf3b3cf3c09", Bound::Writer},  // GatherRaymarchedLocalLightsClassified1
    {"db18772fff8e2c62", Bound::Writer},  // Gather_Classified_21
    {"dd1a1a8167ae636e", Bound::Writer},  // Gather_Classified_24
    {"df3aef23e6df0b24", Bound::Writer},  // Gather_Classified_6
    {"e1efefa86dc88889", Bound::Writer},  // ComputeTimestep
    {"e5008781a83e9e6d", Bound::Writer},  // Gather_Classified_26
    {"e510f34f4e2abadb", Bound::Writer},  // GatherRaymarchedLocalLightsClassified23
    {"e71c92f2a86c8760", Bound::Writer},  // GatherRaymarchedLocalLightsClassified24
    {"e8dae012dd07a9ba", Bound::Cpu},  // BatchCullMeshlets_ParaboloidShadows_Prev
    {"ede59e0c382bd4d9", Bound::Writer},  // Gather_Classified_30
    {"fb251bdc3c450bd3", Bound::Writer},  // GatherRaymarchedLocalLightsClassified25
    {"fc5e66f8f873d3bb", Bound::Cpu},  // BatchCullMeshlets_Prev
    {"ff6fdf23ce0b9048", Bound::Screen},  // SpatialFilter
};

}  // namespace

std::optional<Bound> bounded(std::string_view hash) noexcept {
  if (std::binary_search(std::begin(kOver), std::end(kOver), hash)) return std::nullopt;
  const auto* at = std::lower_bound(std::begin(kBounded), std::end(kBounded), hash,
                                    [](const std::pair<std::string_view, Bound>& e, std::string_view h) { return e.first < h; });
  if (at != std::end(kBounded) && at->first == hash) return at->second;
  return Bound::Unread;
}

std::optional<u32> min_stride(u32 kind) noexcept {
  switch (kind) {
    case 0: return 16;
    case 1: return 20;
    case 2:
    case 10: return 12;
    default: return std::nullopt;
  }
}

std::optional<u64> validate_layout(std::array<u32, 3> spec, u64 src_offset, std::optional<u64> count_offset) noexcept {
  const auto [kind, stride, records] = spec;
  const auto least = min_stride(kind);
  if (!least) return std::nullopt;
  if (stride < *least || stride % 4 != 0 || src_offset % 4 != 0) return std::nullopt;
  if (count_offset && *count_offset % 4 != 0) return std::nullopt;
  // u32 times u32 never passes u64.
  const u64 bytes = u64{stride} * u64{records};
  if (bytes > 0xFFFF'FFFFull) return std::nullopt;
  return bytes;
}

namespace detail {
std::span<const std::string_view> over() noexcept { return kOver; }
std::span<const std::pair<std::string_view, Bound>> bounded_table() noexcept { return kBounded; }
}  // namespace detail

// Written for both compilers D3DCompile may be: Microsoft's and, under Wine,
// vkd3d-shader's (indirect.rs's note).
const std::string_view kSource = R"hlsl(
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as SPLIT records of at most 65,535 groups in x each. Bit 3:
    // the check below.
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 2;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint changed_count;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    if ((has_count & 8u) != 0) {
        if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    uint3 orig = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        changed_count = 0;
        group_all_fit = 0;
    }
    if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        orig = uint3(want.x, want.y, 0u);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = given;
        uint3 g = min(given, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && given.x <= SPLIT * 65535u) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        orig = g;
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2 && asked != 0) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // Pre-sum the group's cost once, breaking immediately with sticky
        // `BUDGET + 1u` on overflow so `BUDGET - total_cost` can never
        // underflow or wrap 32-bit unsigned arithmetic. When the whole group
        // fits, the CAS retries in O(1) and skips the per-record `fits[]`
        // pass; otherwise we fall back to the exact lane-order saturating walk.
        uint total_cost = 0;
        for (uint j = 0; j < n; j++) {
            uint c = costs[j];
            if (c > BUDGET - total_cost) {
                total_cost = BUDGET + 1u;
                break;
            }
            total_cost += c;
        }
        if (total_cost == 0) {
            group_all_fit = 1u;
        } else {
            uint before;
            InterlockedOr(budget[0], 0, before);
            bool all_fit = false;
            while (before < BUDGET) {
                uint next;
                if (total_cost <= BUDGET - before) {
                    next = before + total_cost;
                    all_fit = true;
                } else {
                    all_fit = false;
                    next = before;
                    for (uint j = 0; j < n; j++) {
                        uint c = costs[j];
                        if (c > 0 && next < BUDGET) {
                            next = (BUDGET - next <= c) ? BUDGET : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev;
                InterlockedCompareExchange(budget[0], before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            if (all_fit && before < BUDGET) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1;
                    if (c > 0) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                    }
                    fits[k] = fit;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool over = active && group_all_fit == 0u && fits[gi] == 0u;
    if (active) {
        // Diagnostics, budget words 5 and 6: aggregate changed records in
        // group-shared memory instead of issuing per-thread global atomics,
        // reusing the cached original words instead of re-reading src_args.
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != orig.x || out2.y != orig.y;
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != orig.x || out3.y != orig.y || out3.z != orig.z;
        }
        if (changed) {
            uint was;
            InterlockedAdd(changed_count, 1u, was);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        if (rkind > 2 && all_asked != 0) {
            InterlockedMax(budget[1], largest_asked, was);
            InterlockedAdd(budget[2], all_asked, was);
        }
        InterlockedAdd(budget[6], n, was);
        if (changed_count != 0) {
            InterlockedAdd(budget[5], changed_count, was);
        }
    }
    if (!active) {
        return;
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args[dst_at + part * 3u] = x;
                dst_args[dst_at + part * 3u + 1u] = groups.y;
                dst_args[dst_at + part * 3u + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
)hlsl";

}  // namespace larp::gpu::indirect
