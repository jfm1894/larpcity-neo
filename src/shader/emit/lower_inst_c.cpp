// `impl Lower` of emit/lower.rs, lines 9063 to 10071: descriptor handles, what a descriptor
// names of the tables and the view heap, and heap indices.
#include <algorithm>

#include "larp/shader/spill.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

[[nodiscard]] bool null_scalar(const gfx10::Operand& op) {
  return op.kind == gfx10::Operand::Scalar && op.code == gfx10::kNull;
}

[[nodiscard]] bool contains(const std::vector<resource::Site>& sites, resource::Site site) {
  return std::find(sites.begin(), sites.end(), site) != sites.end();
}

[[nodiscard]] bool heap_root(RootType root) {
  return root == RootType::Table || root == RootType::ResourceHeap || root == RootType::SamplerHeap;
}

void split_preds_dag(const ir::Program& p, const std::vector<bool>* whole, const resource::Source& src,
                     std::set<const resource::Source*>& visited, std::vector<usize>& out) {
  if (!visited.insert(&src).second) {
    return;
  }
  switch (src.kind) {
    case resource::Source::Phi:
      for (const usize q : p.blocks[src.block].preds) {
        if (!(whole != nullptr && q < whole->size() && (*whole)[q])) {
          out.push_back(q);
        }
      }
      for (const resource::Source& a : src.args) split_preds_dag(p, whole, a, visited, out);
      break;
    case resource::Source::Select:
      for (const resource::Source& a : src.args) split_preds_dag(p, whole, a, visited, out);
      break;
    default:
      break;
  }
}

void walk_leaves(const resource::Source& src, std::vector<const resource::Source*>& leaves) {
  switch (src.kind) {
    case resource::Source::Phi:
    case resource::Source::Select:
    case resource::Source::Lanes:
      for (const resource::Source& a : src.args) walk_leaves(a, leaves);
      break;
    case resource::Source::LanePhi:
      for (const std::optional<resource::Source>& a : src.lane_args) {
        if (a) walk_leaves(*a, leaves);
      }
      break;
    default:
      leaves.push_back(&src);
      break;
  }
}

}  // namespace

// The byte offset a buffer descriptor built around a root descriptor adds
// (constant and computed parts); none for other descriptors.
std::pair<u32, std::optional<V>> Lower::built_offset(const resource::Source& src) {
  if (src.kind == resource::Source::Built) {
    const resource::Address& address = src.address;
    std::optional<V> x;
    if (address.dynamic) x = i32_of(*address.dynamic);
    if (const std::optional<V> bias = root_bias(address.param)) {
      x = x ? s_.m.bin(cur_, Bin::Add, *x, *bias) : *bias;
    }
    return {address.offset, x};
  }
  return {0, std::nullopt};
}

// For a root view the host binds as a raw view that may begin before
// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
// to offsets through it. Every root UAV, and the root SRVs of programs
// with a spilled user-data table (the others keep the views they
// have).
std::optional<V> Lower::root_bias(usize param) {
  if (param >= x_.native.layout.size()) return std::nullopt;
  const RootParam rp = x_.native.layout[param];
  if (rp.root != RootType::Descriptor) {
    return std::nullopt;
  }
  std::optional<ResourceType> kind;
  for (const UsedResource& u : x_.native.used) {
    if (u.user_data == rp.user_data) {
      kind = u.kind;
      break;
    }
  }
  bool biased = false;
  if (kind == ResourceType::Uav) {
    biased = true;
  } else if (kind == ResourceType::Srv) {
    biased = spill::is_spilled(x_.native);
  }
  if (!biased) return std::nullopt;
  return host_word(static_cast<RootType>(shader::kUserViewBias), rp.slot, 0);
}

// The used-resource entry a descriptor loaded from a table falls in.
const UsedResource* Lower::used_kind(const resource::Source& src) {
  if (src.kind == resource::Source::Phi || src.kind == resource::Source::Select ||
      src.kind == resource::Source::Lanes) {
    if (src.args.empty()) return nullptr;
    return used_kind(src.args.front());
  }
  if (src.kind == resource::Source::LanePhi) {
    for (const std::optional<resource::Source>& a : src.lane_args) {
      if (!a) continue;
      if (const UsedResource* u = used_kind(*a)) return u;
    }
    return nullptr;
  }
  if (src.kind == resource::Source::Built) {
    if (src.address.param >= x_.native.layout.size()) return nullptr;
    const RootParam& rp = x_.native.layout[src.address.param];
    for (const UsedResource& u : x_.native.used) {
      if (u.root == RootType::Descriptor && u.user_data == rp.user_data) return &u;
    }
    return nullptr;
  }
  if (src.kind != resource::Source::Loaded && src.kind != resource::Source::Fetched) {
    return nullptr;
  }
  const auto a = scalar_.find(src.load);
  if (a == scalar_.end()) return nullptr;
  if (a->second.param >= x_.native.layout.size()) return nullptr;
  const RootParam& rp = x_.native.layout[a->second.param];
  if (rp.root != RootType::Table) {
    return nullptr;
  }
  const u32 dword = (a->second.offset / 4) + u32{src.first};
  // (`max_by_key`: the last of the entries with the greatest offset)
  const UsedResource* best = nullptr;
  for (const UsedResource& u : x_.native.used) {
    if (u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords <= dword) {
      if (best == nullptr || u.table_offset_dwords >= best->table_offset_dwords) best = &u;
    }
  }
  return best;
}

// AMD `amdxc64` (RX 9060 XT / 9070 / 9070 XT) crash fix (port of DexNom/VIctory PR 62 / Darner amd.rs):
// `amdxc64` dereferences a null pointer (`0xC0000005` / `exit -1073741819`) during shader
// compilation when a buffer's `getDimensions` size query shares a uniform heap handle with
// the buffer's loads. Giving the size query its own non-uniform handle prevents merging.
V Lower::size_view_handle(resource::Site site, u8 first, const resource::Source& src, std::pair<u32, u32> props,
                          bool buffer) {
  if (!buffer || contains(x_.res.waterfall.loads, site)) {
    return handle(site, src, false, props);
  }
  V index = heap_index(site, first, false);
  index = listed(src, index, false, props);
  return s_.heap_handle(cur_, index, false, true, props);
}

// A handle for the descriptor `src` read at `site`.
V Lower::handle(resource::Site site, const resource::Source& src, bool sampler, std::pair<u32, u32> props) {
  switch (src.kind) {
    case resource::Source::Loaded: {
      const std::tuple<usize, resource::Site, u8, bool, std::pair<u32, u32>> key{cur_, src.load, src.first, sampler,
                                                                                 props};
      if (const auto h = handles_.find(key); h != handles_.end()) {
        return h->second;
      }
      V index = heap_index(src.load, src.first, sampler);
      index = listed(src, index, sampler, props);
      // A waterfall loop's load at the first lane's offset reads
      // each lane's own entry (see `resource::Waterfall`).
      const bool per_lane = contains(x_.res.waterfall.loads, src.load);
      const V h = s_.heap_handle(cur_, index, sampler, per_lane, props);
      handles_[key] = h;
      return h;
    }
    case resource::Source::Constant: {
      if (!sampler) fail("a constant resource descriptor");
      if (src.constant.size() < 4) fail("a sampler constant");
      const std::array<u32, 4> words{src.constant[0], src.constant[1], src.constant[2], src.constant[3]};
      // Keyed by the words and the comparison: one sampler used with
      // and without comparison is two static samplers, each of the
      // kind its operations need (#250).
      const bool cmp = (props.first & 0x8000) != 0;
      const u64 cmps = s_.cmp_samplers;
      std::optional<usize> found;
      for (usize n = 0; n < samplers_.size(); ++n) {
        if (samplers_[n] == words && (((cmps >> (n & 63)) & 1) != 0) == cmp) {
          found = n;
          break;
        }
      }
      usize n = 0;
      if (found) {
        n = *found;
      } else {
        n = samplers_.size();
        if (n >= 64) {
          fail("more than 64 immediate samplers");
        }
        samplers_.push_back(words);
        if (cmp) {
          s_.cmp_samplers |= u64{1} << n;
        }
      }
      return s_.sampler_handle(cur_, static_cast<u32>(n));
    }
    case resource::Source::Built: {
      const resource::Address& address = src.address;
      if (address.param >= x_.native.layout.size()) fail("a descriptor built around a table in the code");
      const RootParam rp = x_.native.layout[address.param];
      std::optional<ResourceType> kind;
      for (const UsedResource& u : x_.native.used) {
        if (u.user_data == rp.user_data) {
          kind = u.kind;
          break;
        }
      }
      if (rp.root == RootType::Descriptor) {
        if ((kind == ResourceType::Cbv || !kind) && props.first == 13) {
          return s_.root_cbv_handle(rp.slot);
        }
        if (kind == ResourceType::Srv && props.first == 11) {
          return s_.root_srv_handle(rp.slot);
        }
        // A root UAV: a raw buffer whether the access reads
        // (11) or writes (11 with the UAV bit). Indexed
        // accesses reach here as raw ones at index times the
        // entry's stride (`buffer`).
        if (kind == ResourceType::Uav && (props.first == 11 || props.first == 0x100b)) {
          return s_.root_uav_handle(rp.slot);
        }
        if (kind == ResourceType::Srv && props.first == 0x100b) {
          fail("a write through a root SRV");
        }
      }
      fail("a typed root view");
    }
    case resource::Source::Phi: {
      static_cast<void>(site);
      const bool per_lane = split_join(src);
      V phi = descriptor_phi(src.block, src.args, sampler, 8);
      phi = listed(src, phi, sampler, props);
      return s_.heap_handle(cur_, phi, sampler, per_lane, props);
    }
    case resource::Source::Select: {
      const bool per_lane = split_join(src);
      V index = select_index(src.value, src.args, sampler);
      index = listed(src, index, sampler, props);
      return s_.heap_handle(cur_, index, sampler, per_lane, props);
    }
    case resource::Source::Fetched:
    case resource::Source::Lanes:
    case resource::Source::LanePhi: {
      // A descriptor each lane has its own of (a waterfall loop
      // reads it from the first active lane): each lane's heap
      // index, non-uniform.
      V index = lane_heap_index(src, sampler);
      index = listed(src, index, sampler, props);
      return s_.heap_handle(cur_, index, sampler, true, props);
    }
  }
  panic("unreachable");
}

// `all_lane_blocks` of the program's structure, made once for every attempt (the Rust's
// OnceCell of `Fixed`).
const std::vector<bool>* Lower::whole_blocks() {
  if (!whole_blocks_) whole_blocks_ = all_lane_blocks(x_.st);
  return *whole_blocks_ ? &**whole_blocks_ : nullptr;
}

// For a handle made from the scalar descriptor `src`: whether it can differ between lanes
// (`joined_alike`). Where it can, the console still holds one descriptor for the
// wave: the per-lane branches whose lanes meet again at its joins run their regions for
// the whole wave there. In a compute program the driver's `widen` can make them so: the
// lowering names the joins' predecessors in such regions and stops with `kLaneMask`,
// the retry takes those branches wave-wide, and the joins are then alike. That is done
// only in a thread group of one console wave, where that wave is one host wave and the
// program is lowered in its plain form. Elsewhere (another stage; a group of several
// console waves; a wave64 program on a host of 32-lane waves, whose
// retries are the forms of the driver's `emit_forms` for such programs; lane pairs or each
// host wave on its own; a program with an indirect exit, whose per-lane regions are not
// known), or where the retry failed (`with_split_joins`), each lane keeps its own
// descriptor and the handle is non-uniform (`NonUniformResourceIndex`).
bool Lower::split_join(const resource::Source& src) {
  if (joined_alike(src)) {
    return false;
  }
  // (a group of one console wave: in a group of several the waves would decide the
  // branch each on its own, and a group barrier in its region would wait for waves that
  // never enter it, as the driver's `widen` says)
  const u32 wave = x_.native.wave64 ? 64 : 32;
  const std::vector<bool>* whole = whole_blocks();
  bool one_wave = false;
  if (const auto* cs = std::get_if<ComputeIo>(&x_.native.io)) {
    u32 product = 1;
    for (const u32 t : cs->threads) product *= t;
    one_wave = product <= wave;
  }
  const bool widenable = one_wave && !(x_.native.wave64 && host_uses_wave32()) && !emit::detail::lane_pairs &&
                         !detail::switches.local_waves && whole != nullptr;
  if (!widenable || detail::switches.split_joins) {
    return true;
  }
  std::vector<usize> preds;
  std::set<const resource::Source*> visited;
  split_preds_dag(x_.p, whole, src, visited, preds);
  for (const usize q : preds) need(q);
  split_join_needed_ = true;
  return true;
}

// Whether every lane that reaches a use of the scalar descriptor `src`
// holds the same one. The console keeps it in SGPRs, one for the wave,
// but a branch on a lane mask (`s_cbranch_execz`, `vccz`) is the lane's
// own branch here (structure.h), so a descriptor joined where
// such a branch's lanes meet again is the one each lane's own path
// brought: that join counts only where every predecessor is a block all
// lanes run (as for `lane_uniform`). The choice of a select is SCC,
// the same in every lane. A handle made from a descriptor that is not
// alike is marked non-uniform (`NonUniformResourceIndex`).
bool Lower::joined_alike(const resource::Source& src) {
  const resource::Source* key = &src;
  if (const auto cached = joined_alike_memo_.find(key); cached != joined_alike_memo_.end()) {
    return cached->second;
  }
  bool ans = false;
  switch (src.kind) {
    case resource::Source::Phi: {
      const std::vector<bool>* wb = whole_blocks();
      ans = true;
      for (const usize q : x_.p.blocks[src.block].preds) {
        if (!(wb != nullptr && q < wb->size() && (*wb)[q])) {
          ans = false;
          break;
        }
      }
      if (ans) {
        for (const resource::Source& a : src.args) {
          if (!joined_alike(a)) {
            ans = false;
            break;
          }
        }
      }
      break;
    }
    case resource::Source::Select:
      ans = true;
      for (const resource::Source& a : src.args) {
        if (!joined_alike(a)) {
          ans = false;
          break;
        }
      }
      break;
    case resource::Source::Fetched:
    case resource::Source::Lanes:
    case resource::Source::LanePhi:
      ans = false;
      break;
    case resource::Source::Loaded:
    case resource::Source::Built:
    case resource::Source::Constant:
      ans = true;
      break;
  }
  joined_alike_memo_[key] = ans;
  return ans;
}

// The heap slot of the view handle with `props` that `index`, the
// word of `src`, makes, in the current block. A raw handle of a shader
// view read through a table's list takes the word either way
// (`in_heap`): the heap view's slot where the word names bytes
// in it, and the view's shift (`view_shift`) is then their
// offset. Every other handle takes the word as a slot, and what `src`
// may name of a table is noted for the host
// (`HostShader::slot_views`).
V Lower::listed(const resource::Source& src, V index, bool sampler, std::pair<u32, u32> props) {
  if (sampler) {
    return index;
  }
  if (props != std::pair<u32, u32>{11, 0}) {
    note_slot(src);
    return index;
  }
  if (through_tables(src, false)) {
    return std::get<1>(in_heap(index));
  }
  return index;
}

// Whether the dwords the descriptor load `inst` at `site` writes are
// read as numbers: as an operand of an instruction that does not take
// them as its descriptor (the uses of `resource::Descriptor`),
// directly or through phis. A copy or a spill of them counts: what
// reads the copy is not followed.
bool Lower::read_as_numbers(resource::Site site, const ir::Inst& inst) {
  const ir::Program& p = x_.p;
  const Readers& r = readers_;
  // What the load writes, and every phi that merges one of those (the least set closed
  // under that).
  std::set<ir::Value> values;
  for (const auto& w : inst.writes) values.insert(w.second);
  std::vector<ir::Value> work(values.begin(), values.end());
  while (!work.empty()) {
    const ir::Value v = work.back();
    work.pop_back();
    const auto phis = r.phis.find(v);
    if (phis == r.phis.end()) continue;
    for (const ir::Value phi : phis->second) {
      if (values.insert(phi).second) {
        work.push_back(phi);
      }
    }
  }
  const auto taken = r.taken.find(site);
  const std::set<resource::Site>* takes = taken != r.taken.end() ? &taken->second : nullptr;
  // (any use at all: the order of the values does not matter)
  for (const ir::Value v : values) {
    const auto insts = r.insts.find(v);
    if (insts == r.insts.end()) continue;
    for (const resource::Site& use : insts->second) {
      if (takes != nullptr && takes->contains(use)) continue;
      const ir::Inst& at = p.blocks[use.first].insts[use.second];
      const std::vector<ir::Reg> operands = ir::operand_reads(p, at);
      for (const auto& rd : at.reads) {
        if (values.contains(rd.second) && std::find(operands.begin(), operands.end(), rd.first) != operands.end()) {
          return true;
        }
      }
    }
  }
  return false;
}

// The word of what `src` names is taken as a view's slot alone (a
// handle that is no raw shader view's, a measure of the view). For
// `HostShader::slot_views`: the table entry the code loads
// from a fixed place; every entry of the table where the place is not
// fixed (an offset the code computes, a lane's own entry).
void Lower::note_slot(const resource::Source& src) {
  for (const resource::Source* leaf : src.leaves()) {
    if (leaf->kind != resource::Source::Loaded && leaf->kind != resource::Source::Fetched) {
      continue;
    }
    const auto a = scalar_.find(leaf->load);
    if (a == scalar_.end()) {
      continue;
    }
    if (a->second.param >= x_.native.layout.size()) {
      continue;
    }
    const RootParam& rp = x_.native.layout[a->second.param];
    if (rp.root != RootType::Table) {
      continue;
    }
    const bool fixed = leaf->kind == resource::Source::Loaded && !a->second.dynamic &&
                       !contains(x_.res.waterfall.loads, leaf->load);
    const u32 entry = fixed ? (a->second.offset / 4 + u32{leaf->first}) / 8 : kEveryEntry;
    slot_entries_.insert({rp.slot, entry});
  }
}

// A table list's word `entry` read either way, in the current block:
// whether its top bit says the bytes lie in the heap view
// (`shader::kConstantsInHeap`, `shader::kBytesInHeap`); the heap slot of
// the raw view to read them through, the heap view's then and else the
// word; and the byte at which they begin in the heap view (the low 28
// bits, in units of 16 bytes), which means nothing otherwise.
std::tuple<V, V, V> Lower::in_heap(V entry) {
  const usize c = cur_;
  const V zero = s_.m.i32_const(0);
  const V top = s_.m.i32_const(31);
  const V flag = s_.m.bin(c, Bin::LShr, entry, top);
  const V in_heap = s_.m.cmp(c, pred::kNe, flag, zero);
  const V heap_view = s_.m.i32_const(shader::heap_view_slot());
  const V slot = s_.m.select(c, in_heap, heap_view, entry);
  // (The shift drops the flag: offsets are below 2^32 bytes.)
  const V four = s_.m.i32_const(4);
  const V offset = s_.m.bin(c, Bin::Shl, entry, four);
  return {in_heap, slot, offset};
}

// Whether a descriptor `src` picks from is loaded through a root
// parameter of type `Table` (`all`: every one of them).
bool Lower::through_tables(const resource::Source& src, bool all) {
  std::vector<const resource::Source*> leaves;
  walk_leaves(src, leaves);
  const auto tabled = [&](const resource::Source* leaf) -> bool {
    if (leaf->kind != resource::Source::Loaded && leaf->kind != resource::Source::Fetched) return false;
    const auto a = scalar_.find(leaf->load);
    if (a == scalar_.end()) return false;
    if (a->second.param >= x_.native.layout.size()) return false;
    return x_.native.layout[a->second.param].root == RootType::Table;
  };
  if (all) {
    return !leaves.empty() && std::all_of(leaves.begin(), leaves.end(), tabled);
  }
  return std::any_of(leaves.begin(), leaves.end(), tabled);
}

// The constants of the constant view `src` names in a descriptor
// table, in the current block: the handle of a raw buffer view that
// holds them and the byte in it at which they begin (a multiple of
// 16). None for a constant view that is not a table's (a root view, a
// descriptor the program picks from the view heap by an index it
// computes): those are constant buffer views of the host.
//
// The console code reads constants with scalar loads from the address
// in the view's descriptor; here the dword the stage's lists hold for
// a table's constant view (`shader::kSlotTables`) says where
// its bytes lie. With the top bit set
// (`shader::kConstantsInHeap`) they are in title memory the
// card reads in place: the low 28 bits are their offset, in units of 16
// bytes, in the raw view of that memory at view-heap slot
// `shader::heap_view_slot`. Otherwise the dword is the heap
// slot of a raw view that begins at the constants.
std::optional<std::pair<V, V>> Lower::table_constants(const resource::Source& src) {
  if (!through_tables(src, false)) {
    return std::nullopt;
  }
  if (!through_tables(src, true)) {
    fail("a constant view chosen between a table's and another descriptor");
  }
  V entry{};
  bool per_lane = false;
  switch (src.kind) {
    case resource::Source::Loaded: {
      const std::tuple<usize, resource::Site, u8> key{cur_, src.load, src.first};
      if (const auto found = constants_.find(key); found != constants_.end()) {
        return found->second;
      }
      entry = heap_index(src.load, src.first, false);
      // A waterfall loop's load at the first lane's offset reads
      // each lane's own entry (see `resource::Waterfall`).
      per_lane = contains(x_.res.waterfall.loads, src.load);
      break;
    }
    case resource::Source::Phi:
      per_lane = split_join(src);
      entry = descriptor_phi(src.block, src.args, false, 8);
      break;
    case resource::Source::Select:
      per_lane = split_join(src);
      entry = select_index(src.value, src.args, false);
      break;
    case resource::Source::Fetched:
    case resource::Source::Lanes:
    case resource::Source::LanePhi:
      entry = lane_heap_index(src, false);
      per_lane = true;
      break;
    case resource::Source::Built:
    case resource::Source::Constant:
      return std::nullopt;
  }
  const usize c = cur_;
  const V zero = s_.m.i32_const(0);
  const auto [in_heap, slot, offset] = this->in_heap(entry);
  const V at = s_.m.select(c, in_heap, offset, zero);
  const V h = s_.heap_handle(c, slot, false, per_lane, {11, 0});
  if (src.kind == resource::Source::Loaded) {
    constants_[std::tuple<usize, resource::Site, u8>{c, src.load, src.first}] = {h, at};
  }
  return std::pair<V, V>{h, at};
}

// The 16 bytes of row `row` of the constants at byte `at` of raw
// buffer `h` (`table_constants`), as the load's result: four
// floats to read as integers.
V Lower::constants_row(V h, V at, u32 row) {
  if (x_.options.table_bounds) return s_.table_row(cur_, h, at, row);
  const usize c = cur_;
  const V k = s_.m.i32_const(row << 4);
  const V byte = s_.m.bin(c, Bin::Add, at, k);
  const V iu = s_.m.undef(s_.t.i32);
  const V mask = s_.m.i8_const(15);
  const V align = s_.m.i32_const(4);
  return s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, byte, iu, mask, align});
}

// The dword at the computed byte `a` (taken down to a dword's start,
// as a constant buffer's rows are read) of the constants at byte `at`
// of raw buffer `h` (`table_constants`).
V Lower::constants_dword(V h, V at, V a) {
  const usize c = cur_;
  const V whole = s_.m.i32_const(~u32{3});
  a = s_.m.bin(c, Bin::And, a, whole);
  const V byte = s_.m.bin(c, Bin::Add, at, a);
  const V iu = s_.m.undef(s_.t.i32);
  const V mask = s_.m.i8_const(1);
  const V align = s_.m.i32_const(4);
  const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, byte, iu, mask, align});
  const V x = s_.m.extract(c, r, 0);
  return as_int(x);
}

// A read of the table's constant view `src` names, for
// `HostShader::constant_reads`: of its bytes up to `end`, or
// (none) at an offset the code computes. A view the code does not
// load from a fixed place in its table is not noted.
void Lower::note_constants(const resource::Source& src, std::optional<u32> end) {
  const std::optional<std::pair<u8, u32>> place = table_place(src);
  if (!place) {
    return;
  }
  std::pair<u32, u32>& e = constant_reads_.try_emplace(*place, 0u, 0u).first->second;
  if (end) {
    e.first = std::max(e.first, *end);
  } else {
    e.second += 1;
  }
}

// The heap index of a descriptor chosen by SCC (uniform) between two
// loaded ones, in the current block.
V Lower::select_index(ir::Value scc, std::span<const resource::Source> args, bool sampler) {
  if (args.size() != 2 || args[0].kind != resource::Source::Loaded || args[1].kind != resource::Source::Loaded) {
    fail("a descriptor chosen by a condition");
  }
  const resource::Site a = args[0].load;
  const u8 fa = args[0].first;
  const resource::Site b = args[1].load;
  const u8 fb = args[1].first;
  const Val got = get(scc);
  if (got.kind != Val::Bit) fail("SCC without a value");
  const V cond = got.v;
  const V set = heap_index(a, fa, sampler);
  const V clear = heap_index(b, fb, sampler);
  return s_.m.select(cur_, cond, set, clear);
}

// The heap index a descriptor phi picks. Each predecessor computes its
// heap index at its end and the join picks one with a phi; a
// predecessor whose descriptor is itself chosen by control flow (a
// phi of an earlier join, which dominates it) gives that join's phi,
// at most `depth` joins deep.
V Lower::descriptor_phi(usize block, std::span<const resource::Source> args, bool sampler, u32 depth) {
  constexpr Why kWhy = "a descriptor chosen by control flow";
  const ir::Program& p = x_.p;
  std::vector<std::pair<V, usize>> incoming;
  const std::vector<usize>& preds = p.blocks[block].preds;
  for (usize n = 0; n < preds.size() && n < args.size(); ++n) {
    const usize q = preds[n];
    const resource::Source& arg = args[n];
    if (!block_[q]) {
      continue;
    }
    const usize tail = some_or(tail_[q], kWhy);
    const auto edge = edges_.find({q, block});
    const usize at = edge != edges_.end() ? edge->second : tail;
    V index{};
    if (arg.kind == resource::Source::Loaded) {
      const usize here = cur_;
      cur_ = at;
      const std::expected<V, Why> got = attempt([&] { return heap_index(arg.load, arg.first, sampler); });
      cur_ = here;
      if (!got) fail(got.error());
      index = *got;
    } else if (arg.kind == resource::Source::Phi && depth > 0) {
      index = descriptor_phi(arg.block, arg.args, sampler, depth - 1);
    } else {
      fail(kWhy);
    }
    incoming.emplace_back(index, at);
  }
  const usize join = some_or(block_[block], kWhy);
  const V phi = s_.m.phi(join, s_.t.i32);
  s_.m.set_phi(phi, std::move(incoming));
  return phi;
}

// By hash (`by_hash`'s chosen samplers): for a sampler `src` that control flow picks
// from immediate samplers (a phi whose every edge gives one), a handle for each sampler it
// can be, in the current block, and the number among them of the one the lanes came by: a
// phi at the join of each edge's number, its incoming values placed as in
// `descriptor_phi`. None for any other sampler, or with the list off.
std::optional<std::pair<std::vector<V>, V>> Lower::chosen_samplers(resource::Site site, const resource::Source& src,
                                                                   std::pair<u32, u32> props) {
  constexpr Why kWhy = "a descriptor chosen by control flow";
  if (src.kind != resource::Source::Phi) {
    return std::nullopt;
  }
  const usize block = src.block;
  const std::vector<resource::Source>& args = src.args;
  if (!by_hash::current_lowering().chosen_samplers ||
      !std::all_of(args.begin(), args.end(), [](const resource::Source& a) {
        return a.kind == resource::Source::Constant && a.constant.size() >= 4;
      })) {
    return std::nullopt;
  }
  const ir::Program& p = x_.p;
  std::vector<const resource::Source*> kinds;
  std::vector<V> handles;
  std::vector<std::pair<V, usize>> incoming;
  const std::vector<usize>& preds = p.blocks[block].preds;
  for (usize k = 0; k < preds.size() && k < args.size(); ++k) {
    const usize q = preds[k];
    const resource::Source& arg = args[k];
    if (!block_[q]) {
      continue;
    }
    const usize tail = some_or(tail_[q], kWhy);
    const auto edge = edges_.find({q, block});
    const usize at = edge != edges_.end() ? edge->second : tail;
    usize n = 0;
    const auto known =
        std::find_if(kinds.begin(), kinds.end(), [&](const resource::Source* kind) { return *kind == arg; });
    if (known != kinds.end()) {
      n = static_cast<usize>(known - kinds.begin());
    } else {
      handles.push_back(handle(site, arg, true, props));
      kinds.push_back(&arg);
      n = kinds.size() - 1;
    }
    const V number = s_.m.i32_const(static_cast<u32>(n));
    incoming.emplace_back(number, at);
  }
  if (handles.empty()) {
    fail(kWhy);
  }
  const usize join = some_or(block_[block], kWhy);
  const V phi = s_.m.phi(join, s_.t.i32);
  s_.m.set_phi(phi, std::move(incoming));
  return std::pair<std::vector<V>, V>{std::move(handles), phi};
}

// The bytes per element of the buffer view `src` names, if the program
// picks it from the view heap at an index it computes (root type
// `ResourceHeap`): read from the host's table by heap slot in the
// current block, without the bits that say more of the view
// (`shader::kViewStrideBits`).
std::optional<V> Lower::slot_stride(const resource::Source& src) {
  const std::optional<V> word = slot_word(src);
  if (!word) return std::nullopt;
  const V bits = s_.m.i32_const(shader::kViewStrideBits);
  return s_.m.bin(cur_, Bin::And, *word, bits);
}

// Whether the typed buffer view `src` names is one of an integer format,
// and whether a signed one (`shader::kViewInteger`), as
// `slot_stride` reads the host's table (none: a view the
// program does not pick from the heap).
std::optional<std::pair<V, V>> Lower::integer_view(const resource::Source& src) {
  const std::optional<V> word = slot_word(src);
  if (!word) {
    return std::nullopt;
  }
  const usize c = cur_;
  const V zero = s_.m.i32_const(0);
  const auto test = [&](u32 which) -> V {
    const V bit = s_.m.i32_const(which);
    const V x = s_.m.bin(c, Bin::And, *word, bit);
    return s_.m.cmp(c, pred::kNe, x, zero);
  };
  const V int_ = test(shader::kViewInteger);
  const V signed_ = test(shader::kViewSigned);
  return std::pair<V, V>{int_, signed_};
}

// The host's dword for the buffer view `src` names, if the program
// picks it from the view heap: its stride and kind
// (`shader::kSlotStrides`), in the current block.
std::optional<V> Lower::slot_word(const resource::Source& src) {
  if (src.kind != resource::Source::Loaded) {
    return std::nullopt;
  }
  bool heap = false;
  if (const auto a = scalar_.find(src.load); a != scalar_.end() && a->second.param < x_.native.layout.size()) {
    heap = x_.native.layout[a->second.param].root == RootType::ResourceHeap;
  }
  if (!heap) {
    return std::nullopt;
  }
  const std::tuple<usize, resource::Site, u8> key{cur_, src.load, src.first};
  if (const auto v = strides_.find(key); v != strides_.end()) {
    return v->second;
  }
  const usize c = cur_;
  V slot = heap_index(src.load, src.first, false);
  // Inside the table whatever the index (lanes that do not run
  // compute one too): a root view has no bounds of its own.
  const V last = s_.m.i32_const(shader::kSlotStridesCount - 1);
  const bitcode::Ty i32t = s_.t.i32;
  slot = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {slot, last});
  const V two = s_.m.i32_const(2);
  const V byte = s_.m.bin(c, Bin::Shl, slot, two);
  const V h = s_.root_srv_handle(shader::kSlotStrides);
  const V iu = s_.m.undef(s_.t.i32);
  const V mask = s_.m.i8_const(1);
  const V align = s_.m.i32_const(4);
  const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, byte, iu, mask, align});
  const V f = s_.m.extract(c, r, 0);
  const V v = as_int(f);
  strides_[key] = v;
  return v;
}

// The bytes by which the raw view of the buffer descriptor `src` begins
// before the console's view (`shader.rs` `SLOT_SHIFTS`), for a
// descriptor from a table or the view heap: read from the host's table
// by the heap slot the handle is made from, in the current block. None
// for root views (their bias is `root_bias`) and constant
// descriptors.
std::optional<V> Lower::view_shift(const resource::Source& src) {
  V index{};
  switch (src.kind) {
    case resource::Source::Built:
    case resource::Source::Constant:
      return std::nullopt;
    case resource::Source::Loaded: {
      const std::tuple<usize, resource::Site, u8> key{cur_, src.load, src.first};
      if (const auto v = shifts_.find(key); v != shifts_.end()) {
        return v->second;
      }
      const V at = heap_index(src.load, src.first, false);
      const V v = listed_shift(src, at);
      shifts_[key] = v;
      return v;
    }
    case resource::Source::Phi:
      index = descriptor_phi(src.block, src.args, false, 8);
      break;
    case resource::Source::Select:
      index = select_index(src.value, src.args, false);
      break;
    case resource::Source::Fetched:
    case resource::Source::Lanes:
    case resource::Source::LanePhi:
      index = lane_heap_index(src, false);
      break;
  }
  return listed_shift(src, index);
}

// `view_shift` of `index`, the word of `src`: of a view read
// through a table's list, the offset of its bytes in the heap view
// where the word names them there (`in_heap`), as the raw
// handle of `listed` is then the heap view's.
V Lower::listed_shift(const resource::Source& src, V index) {
  if (!through_tables(src, false)) {
    return shift_at(index);
  }
  const auto [in_heap, _, offset] = this->in_heap(index);
  const V shift = shift_at(index);
  return s_.m.select(cur_, in_heap, offset, shift);
}

// The dword of the host's table of view shifts at heap slot `index`
// (`shader.rs` `SLOT_SHIFTS`), in the current block.
V Lower::shift_at(V index) {
  const usize c = cur_;
  // Inside the table whatever the index: a root view has no bounds of
  // its own (the heap's slots all lie below its end).
  const V last = s_.m.i32_const(shader::kSlotStridesCount - 1);
  const bitcode::Ty i32t = s_.t.i32;
  const V slot = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {index, last});
  const V two = s_.m.i32_const(2);
  const V byte = s_.m.bin(c, Bin::Shl, slot, two);
  const V h = s_.root_srv_handle(shader::kSlotShifts);
  const V iu = s_.m.undef(s_.t.i32);
  const V mask = s_.m.i8_const(1);
  const V align = s_.m.i32_const(4);
  const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, byte, iu, mask, align});
  const V f = s_.m.extract(c, r, 0);
  return as_int(f);
}

// The byte offset `off` through a raw view that begins `shift` bytes
// early, in the current block: `off + shift`, or `off` itself where the
// sum passes 2^32. An offset of 2^32 - 4, say (an element below index
// 0), lies outside the console's view and outside the host's, and must
// not wrap onto the bytes the host's view has before the console's.
V Lower::shifted(V off, V shift) {
  const usize c = cur_;
  const V biased = s_.m.bin(c, Bin::Add, off, shift);
  const V wrapped = s_.m.cmp(c, pred::kIult, biased, shift);
  return s_.m.select(c, wrapped, off, biased);
}

// The heap index of a descriptor that may differ between lanes,
// computed in the current block (or, chosen by control flow, at the
// join).
V Lower::lane_heap_index(const resource::Source& src, bool sampler) {
  switch (src.kind) {
    case resource::Source::Loaded:
      return heap_index(src.load, src.first, sampler);
    case resource::Source::Fetched:
      return fetched_index(src.load, src.first, sampler);
    case resource::Source::Lanes:
    case resource::Source::Select: {
      if (src.args.size() != 2) {
        fail("a descriptor chosen per lane");
      }
      const resource::Source& a = src.args[0];
      const resource::Source& b = src.args[1];
      V cond{};
      if (src.kind == resource::Source::Lanes) {
        const auto m = x_.st.masks.find(src.value);
        if (m == x_.st.masks.end()) fail("a descriptor chosen per lane by an untracked mask");
        cond = boolean(m->second, cur_);
      } else {
        const Val got = get(src.value);
        if (got.kind != Val::Bit) fail("SCC without a value");
        cond = got.v;
      }
      const V set = lane_heap_index(a, sampler);
      const V clear = lane_heap_index(b, sampler);
      return s_.m.select(cur_, cond, set, clear);
    }
    case resource::Source::LanePhi: {
      // Each predecessor computes its heap index at its end (what
      // it reads is there: the dwords are, on that edge); the join
      // picks the one of the edge the lane came by. An edge no
      // lane reading it takes gives index 0.
      const usize block = src.block;
      const usize join = some_or(block_[block], "a per-lane descriptor chosen by control flow");
      std::vector<std::pair<V, usize>> incoming;
      const std::vector<usize>& preds = x_.p.blocks[block].preds;
      for (usize n = 0; n < preds.size() && n < src.lane_args.size(); ++n) {
        const usize q = preds[n];
        const std::optional<resource::Source>& arg = src.lane_args[n];
        if (!block_[q]) {
          continue;
        }
        const usize tail = some_or(tail_[q], "a per-lane descriptor joined from a later block");
        const auto edge = edges_.find({q, block});
        const usize at = edge != edges_.end() ? edge->second : tail;
        V index{};
        if (arg) {
          const usize here = cur_;
          cur_ = at;
          const std::expected<V, Why> got = attempt([&] { return lane_heap_index(*arg, sampler); });
          cur_ = here;
          if (!got) fail(got.error());
          index = *got;
        } else {
          index = s_.m.i32_const(0);
        }
        incoming.emplace_back(index, at);
      }
      const V phi = s_.m.phi(join, s_.t.i32);
      s_.m.set_phi(phi, std::move(incoming));
      return phi;
    }
    default:
      fail("a per-lane descriptor from neither a heap load nor a choice of them");
  }
}

// The heap index of the descriptor at dword `first` of what the global
// load at `load` reads, in each lane: its address (base plus offsets)
// over the descriptor size.
V Lower::fetched_index(resource::Site load, u8 first, bool sampler) {
  constexpr Why kWhy = "a per-lane descriptor load";
  const auto found = scalar_.find(load);
  if (found == scalar_.end()) fail("an untracked descriptor load");
  const resource::Address a = found->second;
  if (a.param >= x_.native.layout.size() || !heap_root(x_.native.layout[a.param].root)) {
    fail("a descriptor outside the heaps");
  }
  const RootType root = x_.native.layout[a.param].root;
  const ir::Inst& li = x_.p.blocks[load.first].insts[load.second];
  const auto* fields = std::get_if<gfx10::fields::Flat>(&li.fields);
  if (fields == nullptr || !fields->addr || fields->addr->kind != gfx10::Operand::Vector) {
    fail(kWhy);
  }
  const u8 reg = fields->addr->code;
  const usize c = cur_;
  // The low dword of the address: SGPR base plus VGPR offset, or the
  // VGPR pair's low half (heap addresses fit in 32 bits).
  V at = i32_of(some_or(li.read(ir::Reg::v(reg)), kWhy));
  if (fields->saddr && fields->saddr->kind == gfx10::Operand::Scalar && fields->saddr->code != gfx10::kNull) {
    const V base = i32_of(some_or(li.read(ir::Reg::s(fields->saddr->code)), kWhy));
    at = s_.m.bin(c, Bin::Add, base, at);
  }
  const V k = s_.m.i32_const(static_cast<u32>(static_cast<i32>(fields->offset)) + 4 * u32{first});
  at = s_.m.bin(c, Bin::Add, at, k);
  return heap_slot(root, at, sampler);
}

// The heap index of the descriptor at dword `first` of what the scalar
// load at `load` reads, computed in the current block.
V Lower::heap_index(resource::Site load, u8 first, bool sampler) {
  const auto found = scalar_.find(load);
  if (found == scalar_.end()) fail("an untracked descriptor load");
  const resource::Address a = found->second;
  if (a.param >= x_.native.layout.size() || !heap_root(x_.native.layout[a.param].root)) {
    fail("a descriptor outside the heaps");
  }
  const RootType root = x_.native.layout[a.param].root;
  const ir::Inst& li = x_.p.blocks[load.first].insts[load.second];
  const auto* fields = std::get_if<gfx10::fields::Smem>(&li.fields);
  if (fields == nullptr) {
    fail("a descriptor load");
  }
  if (fields->base.kind != gfx10::Operand::Scalar) {
    fail("a descriptor load");
  }
  const u8 code = fields->base.code;
  const usize c = cur_;
  const ir::Value base = some_or(li.read(ir::Reg::s(code)), "a descriptor load");
  V addr = i32_of(base);
  const V k = s_.m.i32_const(static_cast<u32>(fields->offset) + 4 * u32{first});
  addr = s_.m.bin(c, Bin::Add, addr, k);
  if (!null_scalar(fields->soffset)) {
    const V so = operand(li, fields->soffset);
    addr = s_.m.bin(c, Bin::Add, addr, so);
  }
  return heap_slot(root, addr, sampler);
}

// The heap index of the descriptor at byte `addr` of what a root
// parameter of type `root` points at, in the current block: `addr`
// over the descriptor size. A view table's descriptor is the slot in
// dword `addr / 32` of the stage's lists
// (`shader::kSlotTables`), and an index the program computes
// into the view heap stops at the end of the title's slots
// (`shader::view_title_limit`, a null slot).
V Lower::heap_slot(RootType root, V addr, bool sampler) {
  const usize c = cur_;
  if (x_.options.table_bounds && !sampler && root == RootType::Table) {
    return as_int(s_.m.extract(c, s_.table_slot(c, addr), 0));
  }
  const V shift = s_.m.i32_const(sampler ? 4 : 5);
  const V index = s_.m.bin(c, Bin::LShr, addr, shift);
  if (sampler) {
    return index;
  }
  const bitcode::Ty i32t = s_.t.i32;
  if (root == RootType::Table) {
    const V two = s_.m.i32_const(2);
    const V byte = s_.m.bin(c, Bin::Shl, index, two);
    const V h = s_.root_srv_handle(shader::kSlotTables);
    const V iu = s_.m.undef(i32t);
    const V mask = s_.m.i8_const(1);
    const V align = s_.m.i32_const(4);
    const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, byte, iu, mask, align});
    const V f = s_.m.extract(c, r, 0);
    return as_int(f);
  }
  if (root == RootType::ResourceHeap) {
    const u32 limit = shader::view_title_limit();
    if (limit == 0) {
      return index;
    }
    // (`dx.op.binary` UMin, as `Shader::heap_handle` clamps)
    const V end = s_.m.i32_const(limit);
    return s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {index, end});
  }
  return index;
}

}  // namespace larp::shader::emit::lower
