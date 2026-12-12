// lower.rs `impl Lower`, second part: `run` (one attempt at the whole program), the program's inputs, values
// by their DXIL form (`get`), and the user data.
#include <algorithm>
#include <bit>
#include <string>

#include "larp/shader/spill.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// The first row after every element's: `inputs.filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0)`.
[[nodiscard]] u32 free_row(const std::vector<container::SigElement>& inputs) {
  u32 row = 0;
  for (const container::SigElement& e : inputs) {
    if (e.row) row = std::max(row, *e.row + 1);
  }
  return row;
}

}  // namespace

Lowered Lower::run() {
  // (the Rust's test-only record of heap handles is not ported: diagnostics)
  const ir::Program& p = x_.p;
  halves_only_ = places_read_as_halves();
  if (const u32 limit = table_cbv_limit()) rank_table_cbvs(limit);
  const std::vector<usize> order = ir::reverse_postorder(p.blocks);
  for (usize n = 0; n < order.size(); ++n) {
    rpo_[order[n]] = n;
  }
  for (usize n = 0; n < order.size(); ++n) {
    const usize b = order[n];
    block_[b] = n == 0 ? s_.entry : s_.m.new_block();
  }
  // Loop headers count iterations (`kLoopLimit`), but those of loops
  // that count to a literal (emit/counted): they end by what
  // the code states.
  std::optional<counted::Counted> counted_values;
  for (const usize b : order) {
    const auto back = [&](usize q) { return block_[q].has_value() && rpo_[b] <= rpo_[q]; };
    bool header = false;
    for (const usize q : p.blocks[b].preds) {
      if (back(q)) {
        header = true;
        break;
      }
    }
    if (header) {
      if (!counted_values) counted_values.emplace(p);
      header = !counted_values->passes(b, back).has_value();
    }
    if (header) {
      const usize blk = must(block_[b], "reachable");
      const V phi = s_.m.phi(blk, s_.t.i32);
      counters_.insert_or_assign(b, std::pair{phi, std::vector<std::pair<V, usize>>{}});
    }
  }
  if (!left_.empty()) {
    // the innermost region around each block is that of the branch lowered last
    // (every region lies behind its branch, `ir::unfit`)
    for (usize k = 0; k < left_.size(); ++k) {
      const ir::Left& site = left_[k];
      for (usize b = 0; b < p.blocks.size(); ++b) {
        if (!site.region[b]) continue;
        const auto later = [&](usize o) { return rpo_[left_[o].block] < rpo_[site.block]; };
        if (rpo_[site.block] != ~usize{0} && (!inner_[b].has_value() || later(*inner_[b]))) {
          inner_[b] = k;
        }
      }
    }
    ways_ = ir::ways(p);
  }
  cur_ = s_.entry;
  find_sections();
  inputs();
  if (s_.pixel && detail::switches.quad_mask) {
    const auto it = std::find_if(s_.inputs.begin(), s_.inputs.end(),
                                 [](const container::SigElement& e) { return e.kind == 3; });
    if (it == s_.inputs.end()) panic("declared in `Lower::new`");
    const usize position = static_cast<usize>(it - s_.inputs.begin());
    const V mask = host_word(static_cast<RootType>(shader::kUserQuadMask), 0, 0);
    const usize entry = s_.entry;
    s_.kill_by_quad_mask(entry, position, mask);
  }
  if (s_.mesh) {
    const emit::Mesh mesh = *s_.mesh;
    or_unsupported(0, [&] { mesh_prologue(mesh); });
    block_[order[0]] = cur_;
  }
  for (const usize b : order) {
    cur_ = must(block_[b], "reachable");
    cur_ir_ = b;
    std::vector<usize> preds;
    for (const usize q : p.blocks[b].preds) {
      if (block_[q].has_value()) preds.push_back(q);
    }
    bool all_exported = !preds.empty();
    for (usize k = 0; all_exported && k < preds.size(); ++k) {
      all_exported = exported_out(preds[k]);
    }
    exported_[b] = all_exported;
    for (usize i = 0; i < p.blocks[b].phis.size(); ++i) {
      const ir::Phi& phi = p.blocks[b].phis[i];
      Val val;
      if (phi.reg.is_s() && (phi.reg.n() == ir::kExec || phi.reg.n() == ir::kExec + 1)) {
        val = Val::missing("a lane mask");
      } else if (const auto bad = bad_.find(phi.value); bad != bad_.end()) {
        val = Val::missing(bad->second);
      } else if (phi.reg.is_scc()) {
        const V v = s_.m.phi(cur_, s_.t.i1);
        data_phis_.emplace_back(v, b, i);
        val = Val::bit(v);
      } else {
        const V v = s_.m.phi(cur_, s_.t.i32);
        data_phis_.emplace_back(v, b, i);
        val = Val::i32(v);
      }
      if (made_of_.makes.contains(phi.value)) {
        // a join of values made of scalars: the join of their numbers
        const V m = s_.m.phi(cur_, s_.t.i32);
        made_phis_.emplace_back(m, b, i);
        made_.insert_or_assign(phi.value, m);
      }
      vals_.insert_or_assign(phi.value, val);
      // a join of values made of scalars: what the scalars made, joined alike
      if (scalars_.needed.contains(phi.value) && !bad_.contains(phi.value)) {
        const V v = s_.m.phi(cur_, s_.t.i32);
        free_phis_.emplace_back(v, b, i);
        free_.insert_or_assign(phi.value, v);
      }
    }
    if (lds_meet_.has_value() && lds_meet_->second[b].start) {
      const bool left = b < lds_left_.start.size() && lds_left_.start[b];
      lds_counts_[left ? 1 : 0] += 1;
      if (!left) {
        lds_meeting();
      }
    }
    usize i = 0;
    mode16_ = round16_[b];
    while (i < p.blocks[b].insts.size()) {
      inst(b, i);
      mode16_ = round16_after(p.blocks[b].insts[i], mode16_);
      std::optional<usize> end;
      if (const auto sb = sections_.find(b); sb != sections_.end()) {
        if (const auto sec = sb->second.find(i); sec != sb->second.end()) end = sec->second.end;
      }
      if (end) {
        close_span();
        for (usize j = i + 1; j < *end; ++j) {
          section_inst(b, j, i);
          mode16_ = round16_after(p.blocks[b].insts[j], mode16_);
        }
        i = *end;
        continue;
      }
      i += 1;
    }
    close_span();
    mask_ok_ = mask_data_ == MaskData::Console;
    if (lds_meet_.has_value() && lds_meet_->second[b].exit) {
      const bool left = b < lds_left_.exit.size() && lds_left_.exit[b];
      lds_counts_[left ? 1 : 0] += 1;
      if (!left) {
        lds_meeting();
      }
    }
    tail_[b] = cur_;
    exit(b);
  }
  if (split_join_needed_) {
    throw unsupported(0, kLaneMask);
  }
  fill_phis();
  settle_left();
  // A join made after the joins were filled would go out with no edge, which the host's
  // converter faults on: the program is refused instead.
  if (!(pending_masks_.empty() && made_phis_.empty() && data_phis_.empty() && free_phis_.empty())) {
    throw unsupported(0, "a join made after the joins were filled");
  }
  if (emit::detail::lane_pairs) {
    if (const char* why = s_.pair_lanes(kMeetingMode); why != nullptr) {
      throw unsupported(0, why);
    }
  }
  Lowered l;
  for (const auto& u : user_reads_) {
    l.user_data.push_back(u.second);
  }
  s_.samplers = static_cast<u32>(samplers_.size());
  for (const auto& r : s_.root_cbvs) l.root_cbvs.push_back(r.first);
  for (const auto& r : s_.root_srvs) l.root_srvs.push_back(r.first);
  for (const auto& r : s_.root_uavs) l.root_uavs.push_back(r.first);
  l.table_cbvs = std::move(table_cbvs_);
  l.cmp_samplers = s_.cmp_samplers;
  l.wave_size = s_.wave_size;
  // (the Rust's test-only list of typed buffer accesses is not ported: diagnostics)
  l.dxil = s_.finish();
  // `Shader::finish` gives nothing where the Rust panics.
  if (l.dxil.empty()) panic("Shader::finish");
  l.half_views.assign(half_views_.begin(), half_views_.end());
  half_views_.clear();
  l.half_accesses = half_accesses_;
  l.lds_meetings = lds_counts_;
  for (const auto& [place, read] : constant_reads_) {
    l.constant_reads.emplace_back(place.first, place.second, read.first, read.second);
  }
  l.slot_views.assign(slot_entries_.begin(), slot_entries_.end());
  slot_entries_.clear();
  l.samplers = std::move(samplers_);
  return l;
}

bool Lower::exported_out(usize b) { return exported_[b] || has_done_export(b); }

bool Lower::has_done_export(usize b) {
  for (usize i = 0; i < x_.p.blocks[b].insts.size(); ++i) {
    const auto it = exports_.find(resource::Site{b, i});
    if (it != exports_.end() && it->second->done) return true;
  }
  return false;
}

// Values of the program's input registers.
void Lower::inputs() {
  std::map<ir::Value, io::Input> io_inputs;
  for (const auto& in : x_.io.inputs) {
    io_inputs.insert_or_assign(in.first, in.second);
  }
  for (const auto& [reg, v] : x_.p.inputs) {
    const auto in = io_inputs.find(v);
    const bool known = in != io_inputs.end();
    Val val;
    if (reg.is_s() && params_.contains(v)) {
      continue;  // loaded on first use
    }
    // Most programs only interpolate with them: loaded on first
    // use as a value (`get`).
    if (reg.is_v() && known && in->second.kind == io::Input::Barycentric) {
      continue;
    }
    if (reg.is_s()) {
      const u8 n = reg.n();
      if (known) {
        val = input(in->second);
      } else if (n <= 105 && x_.io.initialized_sgprs.has_value() && n >= *x_.io.initialized_sgprs) {
        // Above the SGPRs the hardware initializes, a register
        // holds what the last wave left, so no program depends
        // on it: a read the paths only seem to allow (a branch
        // past the write, taken only with one past the read)
        // reads zero, as VGPRs do.
        val = Val::i32(s_.m.i32_const(0));
      } else if (n >= ir::kParked) {
        // A scalar parked in a VGPR lane (`ir::unspill`), read where the
        // paths only seem to allow it before any save: the lane of a VGPR
        // nobody wrote, and VGPRs nobody set read as zero.
        val = Val::i32(s_.m.i32_const(0));
      } else {
        val = Val::missing("a hardware SGPR input");
      }
    } else if (reg.is_scc()) {
      val = Val::missing("SCC on entry");
    } else if (known) {
      val = input(in->second);
    } else {
      // Registers no one set read as zero (the validator
      // refuses reads of undef).
      val = Val::i32(s_.m.i32_const(0));
    }
    vals_.insert_or_assign(v, val);
  }
}

Val Lower::input(const io::Input& in) {
  u8 kind = 0;
  u8 col = 0;
  switch (in.kind) {
    case io::Input::VertexId:
      kind = 1, col = 0;
      break;
    case io::Input::InstanceId:
      kind = 2, col = 0;
      break;
    case io::Input::Position:
      kind = 3, col = in.index;
      break;
    case io::Input::Attribute: {
      const std::optional<std::pair<usize, u8>> found = find_input(in.row, in.channel);
      if (found) return load_input(found->first, found->second);
      return Val::missing("a vertex input the signature lacks");
    }
    case io::Input::Barycentric:
      return barycentric(in.barycentric, in.index);
    case io::Input::PrimitiveId:
      return Val::missing("the primitive id");
    // The console code tests it against 0 (`v_cmp_ne_u32`), as the
    // host's value can be.
    case io::Input::FrontFace:
      kind = 13, col = 0;
      break;
    case io::Input::ThreadIdInGroup:
      return thread_id(in.index);
    case io::Input::GroupId: {
      const Val id = compute_id("groupId.i32", 94, in.index);
      if (!one_dimensional()) {
        return id;
      }
      if (id.kind != Val::I32) panic("unreachable");
      const V base = host_word(static_cast<RootType>(shader::kUserGroupBase), 0, 0);
      return Val::i32(s_.m.bin(s_.entry, Bin::Add, id.v, base));
    }
    case io::Input::GroupInfo:
      return Val::missing("the thread-group info SGPR");
    case io::Input::MeshGroup: {
      const Val g = compute_id("groupId.i32", 94, 0);
      if (g.kind != Val::I32) panic("unreachable");
      const V n = s_.m.i32_const(x_.mesh_stride);
      return Val::i32(s_.m.bin(s_.entry, Bin::Mul, g.v, n));
    }
    case io::Input::MergedWaveInfo: {
      // shortcut: only the wave index (bits 24-27) is set; the
      // console's other bits (lane counts) are read by no program.
      const V f = mesh_thread();
      const u32 lanes = wave();
      const V shift = s_.m.i32_const(static_cast<u32>(std::countr_zero(lanes)));
      const V w = s_.m.bin(s_.entry, Bin::LShr, f, shift);
      const V k24 = s_.m.i32_const(24);
      return Val::i32(s_.m.bin(s_.entry, Bin::Shl, w, k24));
    }
    default:
      return Val::missing("a pixel system input");
  }
  const u32 free = free_row(s_.inputs);
  const auto it = std::find_if(s_.inputs.begin(), s_.inputs.end(),
                               [kind](const container::SigElement& e) { return e.kind == kind; });
  usize id = 0;
  if (it != s_.inputs.end()) {
    id = static_cast<usize>(it - s_.inputs.begin());
    if (kind != 3) {
      if (!s_.inputs[id].row) s_.inputs[id].row = free;
    }
  } else if (kind >= 3) {
    return Val::missing("a pixel system input the signature lacks");
  } else {
    // The console signature leaves out vertex and instance ids; PC
    // gives them a row after the others.
    const u32 row = free_row(s_.inputs);
    static constexpr std::array<std::string_view, 3> kNames = {"", "SV_VertexID", "SV_InstanceID"};
    container::SigElement e;
    e.name = std::string(kNames[kind]);
    e.index = 0;
    e.kind = kind;
    e.comp = 5;
    e.interp = 0;
    e.row = row;
    e.col = 0;
    e.cols = 1;
    e.usage = 0;
    e.half = false;
    s_.inputs.push_back(std::move(e));
    id = s_.inputs.size() - 1;
  }
  return load_input(id, col);
}

// Whether the program is a compute program that reads its group's
// number in x alone, with room for a dword of the host's among its user data
// (the host's root signature holds 64 dwords, views included).
bool Lower::one_dimensional() {
  constexpr u32 kMost = 20;
  const auto reads = [&](u8 c) {
    const io::Input want = io::Input::group_id(c);
    for (const auto& i : x_.io.inputs) {
      if (i.second == want) return true;
    }
    return false;
  };
  u32 words = 0;
  for (const RootParam& e : x_.native.layout) {
    words = std::max(words, static_cast<u32>(e.user_data) + e.sgprs);
  }
  return std::holds_alternative<ComputeIo>(x_.native.io) && reads(0) && !reads(1) && !reads(2) && words <= kMost &&
         !spill::is_spilled(x_.native);
}

// A component of a compute thread or group id, read in the entry block.
Val Lower::compute_id(std::string_view name, u32 opcode, u8 c) {
  const usize entry = s_.entry;
  const V k = s_.m.i32_const(static_cast<u32>(c));
  return Val::i32(s_.op(entry, name, Attr::ReadNone, s_.t.i32, opcode, {k}));
}

std::optional<std::pair<usize, u8>> Lower::find_input(u8 row, u8 channel) {
  for (usize id = 0; id < s_.inputs.size(); ++id) {
    const container::SigElement& e = s_.inputs[id];
    if (!e.row) continue;
    const u32 r = *e.row;
    // the channel is only past `col` when the condition holds.
    if (r == static_cast<u32>(row) && channel >= e.col && channel < static_cast<u8>(e.col + e.cols)) {
      return std::pair{id, static_cast<u8>(channel - e.col)};
    }
  }
  return std::nullopt;
}

Val Lower::load_input(usize id, u8 col) {
  if (s_.inputs[id].half) {
    // shortcut: 16-bit vertex inputs (the fetch routine's) are not
    // unpacked; pixel inputs are (`interp`).
    return Val::missing("a 16-bit input");
  }
  return load_any_input(id, col);
}

// An input element's channel as declared (16-bit ones as 32-bit floats).
Val Lower::load_any_input(usize id, u8 col) {
  container::SigElement& e = s_.inputs[id];
  e.usage = static_cast<u8>(e.usage | static_cast<u8>(1u << (col & 7)));
  const bool int_ = e.comp != 9;
  const bool bit = e.comp == 1;
  const bitcode::Ty ty = bit ? s_.t.i1 : int_ ? s_.t.i32 : s_.t.f32;
  const std::string_view suffix = bit ? ".i1" : int_ ? ".i32" : ".f32";
  const usize entry = s_.entry;
  const V a0 = s_.m.i32_const(static_cast<u32>(id));
  const V a1 = s_.m.i32_const(0);
  const V a2 = s_.m.i8_const(col);
  const V a3 = s_.m.undef(s_.t.i32);
  const V v = s_.op(entry, std::string("loadInput") + std::string(suffix), Attr::ReadNone, ty, 4, {a0, a1, a2, a3});
  if (bit) {
    const V z = s_.m.cast(entry, Cast::ZExt, v, s_.t.i32);
    return Val::i32(z);
  }
  if (int_) {
    return Val::i32(v);
  }
  return Val::i32(s_.m.cast(entry, Cast::Bitcast, v, s_.t.i32));
}

// The DXIL form of an IR value.
Val Lower::get(ir::Value v) {
  if (phi_at_.contains(v)) {
    read_phis_.insert(v);
  }
  // an operand of an instruction that makes a value of scalars: what the scalars made
  // of it, which is the register's value in every lane that runs the instruction
  if (free_on_) {
    if (const auto f = free_.find(v); f != free_.end()) {
      return Val::i32(f->second);
    }
  }
  const bool is_mask = x_.st.masks.contains(v) || x_.st.highs.contains(v);
  if (const auto it = vals_.find(v); it != vals_.end()) {
    const Val val = it->second;
    if (val.kind == Val::Missing) {
      if (mask_ok_ && is_mask) return Val::i32(mask_dword(v));
      fail(val.why);
    }
    return val;
  } else if (mask_ok_ && is_mask) {
    return Val::i32(mask_dword(v));
  }
  if (const auto pm = params_.find(v); pm != params_.end()) {
    const Val val = user(pm->second.first, pm->second.second);
    vals_.insert_or_assign(v, val);
    return val;
  }
  if (lazy_barycentric(v)) {
    return vals_.at(v);
  }
  fail("a value defined after its use");
}

// Loads `v` if it is a barycentric input VGPR not loaded yet (see
// `inputs`): false if it is not one (the Rust's None); throws where the Rust gives Some(Err).
bool Lower::lazy_barycentric(ir::Value v) {
  const io::Input* found = nullptr;
  for (const auto& in : x_.io.inputs) {
    if (in.second.kind == io::Input::Barycentric && in.first == v) {
      found = &in.second;
      break;
    }
  }
  if (found == nullptr) return false;
  const Val val = barycentric(found->barycentric, found->index);
  vals_.insert_or_assign(v, val);
  if (val.kind == Val::Missing) fail(val.why);
  return true;
}

// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
// `SV_Barycentrics` declared with the same interpolation mode.
//
// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
// the weights of vertices 1 and 2. The host's weights (x, y, z) are
// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
// input): i is y and j is z.
// shortcut: triangles only; on lines and points the console's i and j
// are not checked against the host's weights.
Val Lower::barycentric(io::Barycentric kind, u8 index) {
  const std::optional<u8> found_mode = interp_mode(kind);
  if (!found_mode) {
    return Val::missing("pull-model barycentrics");
  }
  const u8 mode = *found_mode;
  if (index > 1) {
    return Val::missing("pull-model barycentrics");
  }
  // One element per interpolation mode (the console's own, if its
  // signature declares one): DXIL allows two.
  const auto bary = [](const container::SigElement& e) { return e.kind == 28; };
  usize id = 0;
  const auto it = std::find_if(s_.inputs.begin(), s_.inputs.end(), [&](const container::SigElement& e) {
    return bary(e) && (e.interp == mode || e.usage == 0);
  });
  if (it != s_.inputs.end()) {
    id = static_cast<usize>(it - s_.inputs.begin());
  } else {
    const u32 count = static_cast<u32>(std::count_if(s_.inputs.begin(), s_.inputs.end(), bary));
    if (count >= 2) {
      return Val::missing("barycentrics of a third interpolation mode");
    }
    // A system value the validator wants unpacked (packing
    // location -1), like other non-packed system values.
    container::SigElement e;
    e.name = "SV_Barycentrics";
    e.index = count;
    e.kind = 28;
    e.comp = 9;
    e.interp = mode;
    e.row = std::nullopt;
    e.col = 0;
    e.cols = 3;
    e.usage = 0;
    e.half = false;
    s_.inputs.push_back(std::move(e));
    id = s_.inputs.size() - 1;
  }
  container::SigElement& e = s_.inputs[id];
  if (e.col != 0 || e.cols < 3) {
    return Val::missing("a console barycentrics element without i and j");
  }
  e.row = std::nullopt;
  e.interp = mode;
  s_.flags |= flags::kBarycentrics;
  return load_any_input(id, static_cast<u8>(index + 1));
}

V Lower::i32_of(ir::Value v) {
  const Val val = get(v);
  switch (val.kind) {
    case Val::I32:
      return val.v;
    case Val::Bit:
      return s_.m.cast(cur_, Cast::ZExt, val.v, s_.t.i32);
    default:
      fail(val.why);
  }
}

// A user-data dword: a root parameter's value.
Val Lower::user(usize param, u32 dword) {
  const RootParam rp = x_.native.layout[param];
  switch (rp.root) {
    case RootType::ResourceHeap:
    case RootType::SamplerHeap:
      return Val::i32(s_.m.i32_const(0));
    case RootType::Constants:
    case RootType::Table:
      break;
    default:
      return Val::missing("a root descriptor");
  }
  const u32 index = static_cast<u32>(rp.user_data) + dword - user_first();
  UserData u;
  u.index = index;
  u.slot = rp.slot;
  u.root = rp.root;
  u.dword = dword;
  user_reads_.insert_or_assign(index, u);
  return Val::i32(user_at(index));
}

// The user-data index that is dword 0 of the host's user data: 0, or
// 16 for a program with a spilled user-data table, whose parameters
// all sit at 16 and above. (The host's root signature has 64 dwords:
// a builder stage with constants up to index 45, eight root views,
// their biases and the memory directory would not fit with 16 dwords
// nothing reads in front.)
u32 Lower::user_first() { return spill::is_spilled(x_.native) ? 16 : 0; }

// A user-data dword no register of the console's holds: one the host
// computes when it binds (`root` says what, an `Other` code of
// shader.h), placed after the layout's own dwords.
V Lower::host_word(RootType root, u8 slot, u32 dword) {
  std::optional<u32> known;
  for (const auto& entry : user_reads_) {
    const UserData& u = entry.second;
    if (u.root == root && u.slot == slot && u.dword == dword) {
      known = u.index;
      break;
    }
  }
  u32 index = 0;
  if (known) {
    index = *known;
  } else {
    const u32 first = user_first();
    u32 most = 0;
    for (const RootParam& e : x_.native.layout) {
      most = std::max(most, static_cast<u32>(e.user_data) + e.sgprs);
    }
    index = most > first ? most - first : 0;
    while (user_reads_.contains(index)) {
      index += 1;
    }
    UserData u;
    u.index = index;
    u.slot = slot;
    u.root = root;
    u.dword = dword;
    user_reads_.insert_or_assign(index, u);
  }
  return user_at(index);
}

// lower.rs `user_zero_for`: whether a program of `stage` adds the host's zero
// to its user-data rows on a host that is NVIDIA's (`nvidia`) or not: on
// NVIDIA, in the stages of a graphics pipeline (shader::kUserZero); compute
// programs and other GPUs read their rows as before. (Neo patch upstream/0105.)
static bool user_zero_for(bool nvidia, HwStage stage) { return nvidia && stage != HwStage::Cs; }

// lower.rs `user_zero_wanted` (its test overrides are not ported).
static bool user_zero_wanted(HwStage stage) { return user_zero_for(host_nvidia(), stage); }

// User-data dword `index`, loaded in the entry block.
V Lower::user_at(u32 index) {
  s_.user_data = std::max(s_.user_data, index + 1);
  if (!user_data_) {
    const V made = s_.user_data_handle();
    user_data_ = made;
  }
  const V h = *user_data_;
  const usize entry = s_.entry;
  V row = s_.m.i32_const(index / 4);
  // The row plus a dword the host sets to 0 (shader::kUserZero, which says why).
  if (!(user_zero_loading_ || !user_zero_wanted(x_.native.stage))) {
    V zero;
    if (user_zero_) {
      zero = *user_zero_;
    } else {
      user_zero_loading_ = true;
      const V z = host_word(static_cast<RootType>(shader::kUserZero), 0, 0);
      user_zero_loading_ = false;
      user_zero_ = z;
      zero = z;
    }
    row = s_.m.bin(entry, Bin::Add, row, zero);
  }
  const V r = s_.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s_.t.cbuf_ret, 59, {h, row});
  return s_.m.extract(entry, r, index % 4);
}

// Whether some instruction computes with `v` (scalar or vector
// arithmetic), rather than only naming it in a descriptor operand,
// moving it (at most `depth` moves are followed) or comparing it: a
// waterfall loop keeps a descriptor's dwords per lane, reads the first
// lane's back and compares the lanes' with them.
bool Lower::computed_with(ir::Value v, u32 depth) { return computed_with_readers(x_.p, readers_, v, depth); }

// The title address (low dword, bits from 32 up) of the buffer view
// whose descriptor the scalar load at `site` reads from the start of
// a table entry, as the host tells it when it binds (shader.h
// `kUserViewAddress`); none for anything else. (The console's
// descriptor holds more in the second dword, the stride from bit 16
// up; code that takes the address masks those away.)
std::optional<std::pair<V, V>> Lower::view_address(resource::Site site) {
  const auto it = scalar_.find(site);
  if (it == scalar_.end()) return std::nullopt;
  const resource::Address a = it->second;
  if (a.param >= x_.native.layout.size()) return std::nullopt;
  const RootParam rp = x_.native.layout[a.param];
  if (rp.root != RootType::Table || a.dynamic.has_value() || a.offset % 32 != 0) {
    return std::nullopt;
  }
  const u32 dword = a.offset / 4;
  // (`max_by_key`: the last of the greatest)
  const UsedResource* used = nullptr;
  for (const UsedResource& u : x_.native.used) {
    if (u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords <= dword) {
      if (used == nullptr || u.table_offset_dwords >= used->table_offset_dwords) used = &u;
    }
  }
  if (used == nullptr) return std::nullopt;
  if (used->dwords != 4 || !(used->kind == ResourceType::Srv || used->kind == ResourceType::Uav)) {
    return std::nullopt;
  }
  const V lo = host_word(static_cast<RootType>(shader::kUserViewAddress), rp.slot, dword);
  const V hi = host_word(static_cast<RootType>(shader::kUserViewAddress + 1), rp.slot, dword);
  return std::pair{lo, hi};
}

// For a program of by_hash's counted views: the used-resource entry of the buffer view
// whose four dwords the scalar load at `site` reads from the start of a table entry, a
// shader resource view with a stride; none for anything else and for every other program.
const UsedResource* Lower::counted_view(resource::Site site, u32 count) {
  if (!by_hash::current_lowering().counted || count != 4) {
    return nullptr;
  }
  const auto it = scalar_.find(site);
  if (it == scalar_.end()) return nullptr;
  const resource::Address& a = it->second;
  if (a.dynamic.has_value() || a.offset % 4 != 0) {
    return nullptr;
  }
  const resource::Source src = resource::Source::loaded(site, 0);
  const UsedResource* u = used_kind(src);
  if (u != nullptr && u->kind == ResourceType::Srv && u->dwords == 4 && u->stride > 0 &&
      u->table_offset_dwords == a.offset / 4) {
    return u;
  }
  return nullptr;
}

}  // namespace larp::shader::emit::lower
