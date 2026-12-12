#include "larp/shader/emit/bitcode.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>

namespace larp::shader::emit::bitcode {

namespace {
constexpr usize kNone = std::numeric_limits<usize>::max();
constexpr u32 kNoId = std::numeric_limits<u32>::max();

constexpr u64 kModuleBlock = 8;
constexpr u64 kParamattrBlock = 9;
constexpr u64 kParamattrGroupBlock = 10;
constexpr u64 kConstantsBlock = 11;
constexpr u64 kFunctionBlock = 12;
constexpr u64 kValueSymtabBlock = 14;
constexpr u64 kMetadataBlock = 15;
constexpr u64 kTypeBlock = 17;

void chars(std::vector<u64>& out, std::string_view s) {
  for (const char c : s) out.push_back(static_cast<u8>(c));
}

// The bitstream: little-endian 32-bit words filled from bit 0.
class Writer {
 public:
  void emit(u64 v, u32 width) {
    cur_ |= v << bits_;
    bits_ += width;
    while (bits_ >= 32) {
      words_.push_back(static_cast<u32>(cur_));
      cur_ >>= 32;
      bits_ -= 32;
    }
  }

  void vbr(u64 v, u32 width) {
    const u64 hi = u64{1} << (width - 1);
    while (v >= hi) {
      emit((v & (hi - 1)) | hi, width);
      v >>= width - 1;
    }
    emit(v, width);
  }

  void align() {
    if (bits_ > 0) {
      words_.push_back(static_cast<u32>(cur_));
      cur_ = 0;
      bits_ = 0;
    }
  }

  void bytes(std::string_view b) {
    for (const char x : b) emit(static_cast<u8>(x), 8);
  }

  void enter(u64 id, u32 width) {
    emit(1, abbrev_width());  // ENTER_SUBBLOCK
    vbr(id, 8);
    vbr(width, 4);
    align();
    words_.push_back(0);
    stack_.emplace_back(width, words_.size());
  }

  void exit() {
    emit(0, abbrev_width());  // END_BLOCK
    align();
    const usize start = stack_.back().second;
    stack_.pop_back();
    words_[start - 1] = static_cast<u32>(words_.size() - start);
  }

  // An unabbreviated record.
  void record(u64 code, std::span<const u64> ops) {
    emit(3, abbrev_width());
    vbr(code, 6);
    vbr(ops.size(), 6);
    for (const u64 o : ops) vbr(o, 6);
  }
  void record(u64 code, std::initializer_list<u64> ops) { record(code, std::span<const u64>(ops.begin(), ops.size())); }
  void record(u64 code, std::string_view s) {
    std::vector<u64> r;
    chars(r, s);
    record(code, r);
  }

  std::vector<u8> finish() {
    align();
    std::vector<u8> out;
    out.reserve(words_.size() * 4);
    for (const u32 w : words_)
      for (u32 k = 0; k < 4; ++k) out.push_back(static_cast<u8>(w >> (8 * k)));
    return out;
  }

 private:
  [[nodiscard]] u32 abbrev_width() const { return stack_.empty() ? 2 : stack_.back().first; }

  std::vector<u32> words_;
  u64 cur_ = 0;
  u32 bits_ = 0;
  // Per open block: abbreviation width, index of its length word.
  std::vector<std::pair<u32, usize>> stack_;
};
}  // namespace

Succs successors(const std::optional<Term>& term) noexcept {
  if (term && term->kind == Term::Br) return {{term->taken, 0}, 1};
  if (term && term->kind == Term::CondBr) return {{term->taken, term->other}, 2};
  return {};
}

V Module::fail() const noexcept {
  failed_ = true;
  return V::constant(0);
}

const TypeDef* Module::type_def(Ty t) const noexcept { return t.id < types_.size() ? &types_[t.id] : nullptr; }

Ty Module::ty(TypeDef def) {
  if (const auto it = type_ids_.find(def); it != type_ids_.end()) return Ty{it->second};
  const u32 t = static_cast<u32>(types_.size());
  types_.push_back(def);
  type_ids_.emplace(std::move(def), t);
  return Ty{t};
}

Ty Module::void_ty() { return ty({}); }
Ty Module::int_ty(u32 bits) {
  TypeDef d;
  d.kind = TypeDef::Int;
  d.n = bits;
  return ty(std::move(d));
}
Ty Module::float_ty() {
  TypeDef d;
  d.kind = TypeDef::Float;
  return ty(std::move(d));
}
Ty Module::half_ty() {
  TypeDef d;
  d.kind = TypeDef::Half;
  return ty(std::move(d));
}
Ty Module::double_ty() {
  TypeDef d;
  d.kind = TypeDef::Double;
  return ty(std::move(d));
}
Ty Module::ptr(Ty to) { return ptr_in(to, 0); }
Ty Module::ptr_in(Ty to, u32 space) {
  TypeDef d;
  d.kind = TypeDef::Ptr;
  d.of = to;
  d.n = space;
  return ty(std::move(d));
}
Ty Module::array(u32 n, Ty of) {
  TypeDef d;
  d.kind = TypeDef::Array;
  d.n = n;
  d.of = of;
  return ty(std::move(d));
}
Ty Module::named_struct(std::string_view name, std::vector<Ty> fields) {
  TypeDef d;
  d.kind = TypeDef::Struct;
  d.name = std::string(name);
  d.list = std::move(fields);
  return ty(std::move(d));
}
Ty Module::func_ty(Ty ret, std::vector<Ty> params) {
  TypeDef d;
  d.kind = TypeDef::Func;
  d.of = ret;
  d.list = std::move(params);
  return ty(std::move(d));
}

V Module::constant(Ty ty, Const c) {
  std::pair<Ty, Const> key{ty, std::move(c)};
  if (const auto it = const_ids_.find(key); it != const_ids_.end()) return V::constant(it->second);
  const u32 i = static_cast<u32>(consts_.size());
  consts_.push_back(key);
  const_ids_.emplace(std::move(key), i);
  return V::constant(i);
}

V Module::int_const(Ty ty, i64 v) {
  Const c;
  c.kind = Const::Int;
  c.value = v;
  return constant(ty, std::move(c));
}
V Module::i32_const(u32 v) {
  const Ty t = int_ty(32);
  return int_const(t, static_cast<i32>(v));
}
V Module::i8_const(u8 v) {
  const Ty t = int_ty(8);
  return int_const(t, static_cast<i8>(v));
}
V Module::bool_const(bool v) {
  const Ty t = int_ty(1);
  return int_const(t, v ? -1 : 0);
}
V Module::f32_const(u32 bits) {
  const Ty t = float_ty();
  Const c;
  c.kind = Const::Float;
  c.value = bits;
  return constant(t, std::move(c));
}
V Module::undef(Ty ty) { return constant(ty, {}); }
V Module::aggregate(Ty ty, std::span<const V> fields) {
  Const c;
  c.kind = Const::Aggregate;
  c.fields.reserve(fields.size());
  for (const V f : fields) {
    if (f.kind != V::Const) return fail();  // aggregate of a non-constant
    c.fields.push_back(f.index);
  }
  return constant(ty, std::move(c));
}

std::optional<i64> Module::int_value(V v) const {
  if (v.kind != V::Const) return std::nullopt;
  if (v.index >= consts_.size()) {
    fail();
    return std::nullopt;
  }
  const Const& c = consts_[v.index].second;
  if (c.kind != Const::Int) return std::nullopt;
  return c.value;
}

void Module::replace_const(V old, V to) {
  if (old.kind != V::Const || to.kind != V::Const) return;
  if (old.index >= consts_.size() || to.index >= consts_.size()) {
    fail();
    return;
  }
  if (old.index != to.index) consts_[old.index] = consts_[to.index];
}

std::optional<V> Module::existing_dx_op(std::string_view name, Ty ret, Ty opcode_ty, std::span<const V> args) const {
  std::string full = "dx.op.";
  full += name;
  const auto it = func_ids_.find(full);
  if (it == func_ids_.end()) return std::nullopt;
  const TypeDef* def = type_def(funcs_[it->second].ty);
  if (def == nullptr || def->kind != TypeDef::Func) return std::nullopt;
  if (def->of != ret || def->list.size() != 1 + args.size() || def->list[0] != opcode_ty) return std::nullopt;
  for (usize i = 0; i < args.size(); ++i) {
    if (def->list[1 + i] != type_of(args[i])) return std::nullopt;
  }
  return V::func(it->second);
}

V Module::function(std::string_view name, Ty ty, std::optional<Attr> attr, bool body) {
  if (const auto it = func_ids_.find(name); it != func_ids_.end()) return V::func(it->second);
  const u32 i = static_cast<u32>(funcs_.size());
  funcs_.push_back({std::string(name), ty, attr, body});
  func_ids_.emplace(std::string(name), i);
  return V::func(i);
}

V Module::global(std::string_view name, Ty ty, u32 space) {
  const Ty ptr = ptr_in(ty, space);
  globals_.push_back({std::string(name), ty, ptr, space, std::nullopt});
  return V::global(static_cast<u32>(globals_.size()) - 1);
}

V Module::constant_global(std::string_view name, V init) {
  // A global initialised with a non-constant.
  if (init.kind != V::Const || init.index >= consts_.size()) return fail();
  const Ty ty = consts_[init.index].first;
  const V g = global(name, ty, 0);
  globals_[g.index].init = init.index;
  return g;
}

usize Module::new_block() {
  blocks_.emplace_back();
  return blocks_.size() - 1;
}

Ty Module::type_of(V v) const {
  switch (v.kind) {
    case V::Global:
      if (v.index < globals_.size()) return globals_[v.index].ptr;
      break;
    case V::Const:
      if (v.index < consts_.size()) return consts_[v.index].first;
      break;
    case V::Inst:
      if (v.index < insts_.size()) return insts_[v.index].ty;
      break;
    case V::Func:
      if (v.index < funcs_.size()) {
        // The function pointer type must have been made.
        TypeDef d;
        d.kind = TypeDef::Ptr;
        d.of = funcs_[v.index].ty;
        if (const auto it = type_ids_.find(d); it != type_ids_.end()) return Ty{it->second};
      }
      break;
  }
  fail();
  return Ty{0};
}

V Module::push(usize block, Ty ty, Op op) {
  if (block >= blocks_.size()) return fail();
  const u32 i = static_cast<u32>(insts_.size());
  insts_.push_back({ty, std::move(op)});
  // Terminators are kept apart, so a block can still grow at its end.
  blocks_[block].body.push_back(i);
  return V::inst(i);
}

V Module::bin(usize block, Bin op, V a, V b) {
  const Ty ty = type_of(a);
  if (failed_) return fail();
  Op o;
  o.kind = Op::Bin;
  o.code = static_cast<u32>(op);
  o.a = a;
  o.b = b;
  return push(block, ty, std::move(o));
}
V Module::cast(usize block, Cast op, V v, Ty to) {
  Op o;
  o.kind = Op::Cast;
  o.code = static_cast<u32>(op);
  o.a = v;
  return push(block, to, std::move(o));
}
V Module::cmp(usize block, u8 pred, V a, V b) {
  const Ty t = int_ty(1);
  Op o;
  o.kind = Op::Cmp;
  o.code = pred;
  o.a = a;
  o.b = b;
  return push(block, t, std::move(o));
}
V Module::select(usize block, V c, V t, V f) {
  const Ty ty = type_of(t);
  if (failed_) return fail();
  Op o;
  o.kind = Op::Select;
  o.a = c;
  o.b = t;
  o.c = f;
  return push(block, ty, std::move(o));
}
V Module::extract(usize block, V agg, u32 index) {
  const Ty at = type_of(agg);
  if (failed_) return fail();
  const TypeDef* d = type_def(at);
  if (d == nullptr) return fail();
  Ty ty;
  if (d->kind == TypeDef::Struct) {
    if (index >= d->list.size()) return fail();
    ty = d->list[index];
  } else if (d->kind == TypeDef::Array) {
    ty = d->of;
  } else {
    return fail();  // extractvalue from something else
  }
  Op o;
  o.kind = Op::Extract;
  o.a = agg;
  o.code = index;
  return push(block, ty, std::move(o));
}
V Module::call(usize block, V f, std::vector<V> args) {
  if (f.kind != V::Func || f.index >= funcs_.size()) return fail();  // call of a non-function
  const TypeDef* d = type_def(funcs_[f.index].ty);
  if (d == nullptr || d->kind != TypeDef::Func) return fail();
  Op o;
  o.kind = Op::Call;
  o.code = f.index;
  o.args = std::move(args);
  return push(block, d->of, std::move(o));
}
V Module::phi(usize block, Ty ty) {
  if (block >= blocks_.size()) return fail();
  const u32 i = static_cast<u32>(insts_.size());
  Op o;
  o.kind = Op::Phi;
  insts_.push_back({ty, std::move(o)});
  blocks_[block].phis.push_back(i);
  return V::inst(i);
}
V Module::element(usize block, V ptr, V index) {
  const Ty pt = type_of(ptr);
  if (failed_) return fail();
  const TypeDef* p = type_def(pt);
  if (p == nullptr || p->kind != TypeDef::Ptr) return fail();  // element of a non-pointer
  const Ty arr = p->of;
  const u32 space = p->n;
  const TypeDef* a = type_def(arr);
  if (a == nullptr || a->kind != TypeDef::Array) return fail();  // element of a non-array
  const Ty elem = a->of;
  const Ty ty = ptr_in(elem, space);
  const V zero = i32_const(0);
  Op o;
  o.kind = Op::Gep;
  o.ty = arr;
  o.a = ptr;
  o.args = {zero, index};
  return push(block, ty, std::move(o));
}
V Module::load(usize block, V ptr) {
  const Ty pt = type_of(ptr);
  if (failed_) return fail();
  const TypeDef* p = type_def(pt);
  if (p == nullptr || p->kind != TypeDef::Ptr) return fail();  // load from a non-pointer
  Op o;
  o.kind = Op::Load;
  o.a = ptr;
  return push(block, p->of, std::move(o));
}
void Module::store(usize block, V ptr, V value) {
  const Ty v = void_ty();
  Op o;
  o.kind = Op::Store;
  o.a = ptr;
  o.b = value;
  push(block, v, std::move(o));
}
V Module::atomic(usize block, Rmw op, V ptr, V value) {
  const Ty ty = type_of(value);
  if (failed_) return fail();
  Op o;
  o.kind = Op::AtomicRmw;
  o.code = static_cast<u32>(op);
  o.a = ptr;
  o.b = value;
  return push(block, ty, std::move(o));
}
V Module::cmpxchg(usize block, V ptr, V expected, V to) {
  const Ty value = type_of(to);
  if (failed_) return fail();
  const Ty i1 = int_ty(1);
  TypeDef d;
  d.kind = TypeDef::Struct;
  d.list = {value, i1};
  const Ty pair = ty(std::move(d));
  Op o;
  o.kind = Op::CmpXchg;
  o.a = ptr;
  o.b = expected;
  o.c = to;
  const V r = push(block, pair, std::move(o));
  if (failed_) return fail();
  return extract(block, r, 0);
}

void Module::set_phi(V phi, std::vector<std::pair<V, usize>> incoming) {
  if (phi.kind != V::Inst || phi.index >= insts_.size()) {
    fail();
    return;
  }
  Op o;
  o.kind = Op::Phi;
  o.incoming = std::move(incoming);
  insts_[phi.index].op = std::move(o);
}
void Module::terminate(usize block, Term t) {
  if (block >= blocks_.size()) {
    fail();
    return;
  }
  blocks_[block].term = t;
}

std::optional<Term> Module::term(usize block) const {
  if (block >= blocks_.size()) {
    fail();
    return std::nullopt;
  }
  return blocks_[block].term;
}

Md Module::md_str(std::string_view s) {
  MdDef d;
  d.kind = MdDef::Str;
  d.str = std::string(s);
  mds_.push_back(std::move(d));
  return Md{static_cast<u32>(mds_.size()) - 1};
}
Md Module::md_value(V v) {
  const Ty ty = type_of(v);
  if (failed_) return Md{0};
  MdDef d;
  d.kind = MdDef::Value;
  d.ty = ty;
  d.value = v;
  mds_.push_back(std::move(d));
  return Md{static_cast<u32>(mds_.size()) - 1};
}
Md Module::md_node(std::vector<std::optional<Md>> ops) {
  MdDef d;
  d.kind = MdDef::Node;
  d.ops = std::move(ops);
  mds_.push_back(std::move(d));
  return Md{static_cast<u32>(mds_.size()) - 1};
}
void Module::named_md(std::string_view name, std::vector<Md> nodes) { named_.emplace_back(std::string(name), std::move(nodes)); }

// Which instructions are written: every body instruction, the branch
// conditions, and whatever they read, transitively (a phi nothing reads is
// dropped). A worklist visits each instruction once, so a long chain of
// merges costs one pass, not one pass per merge. False where the Rust
// indexes past its instructions.
bool Module::live(std::vector<bool>& out) const {
  out.assign(insts_.size(), false);
  std::vector<u32> work;
  bool ok = true;
  const auto mark = [&](V v) {
    if (v.kind != V::Inst || !ok) return;
    if (v.index >= out.size()) {
      ok = false;
      return;
    }
    if (!out[v.index]) {
      out[v.index] = true;
      work.push_back(v.index);
    }
  };
  for (const Block& b : blocks_) {
    for (const u32 i : b.body) mark(V::inst(i));
    if (b.term && b.term->kind == Term::CondBr) mark(b.term->cond);
  }
  while (ok && !work.empty()) {
    const u32 i = work.back();
    work.pop_back();
    for_each_operand(insts_[i].op, mark);
  }
  return ok;
}

void Module::single_latches() {
  if (failed_) return;
  split_shared_latches();
  if (failed_) return;
  unify_latches();
}

namespace {
// Whether `a` dominates `b`, by the immediate dominators of analyze.
bool dominates(const std::vector<usize>& idom, usize a, usize b) {
  for (;;) {
    if (a == b) return true;
    if (b == 0 || b >= idom.size() || idom[b] == kNone) return false;
    b = idom[b];
  }
}
}  // namespace

// A block that branches back to two loop headers (the inner loop's, and the
// outer's: "continue the outer loop" from inside the inner one) gets a latch
// block of its own for the outer loop, so each loop has one. dxil-spirv's
// structurizer never finished on a compute program with such a block.
void Module::split_shared_latches() {
  Analysis an;
  if (!analyze(an)) {
    fail();
    return;
  }
  for (const usize u : an.rpo) {
    const std::optional<Term> term = blocks_[u].term;
    if (!term || term->kind != Term::CondBr) continue;
    const V c = term->cond;
    const usize t = term->taken;
    const usize f = term->other;
    if (t == f || !dominates(an.idom, t, u) || !dominates(an.idom, f, u)) continue;
    // The outer header dominates the inner one.
    const bool outer_is_t = dominates(an.idom, t, f);
    const usize outer = outer_is_t ? t : f;
    const usize latch = new_block();
    terminate(latch, Term::br(outer));
    const std::vector<u32> phis = blocks_[outer].phis;
    for (const u32 p : phis) {
      Op& op = insts_[p].op;
      if (op.kind != Op::Phi) continue;
      for (auto& x : op.incoming)
        if (x.second == u) x.second = latch;
    }
    blocks_[u].term = outer_is_t ? Term::cond_br(c, latch, f) : Term::cond_br(c, t, latch);
  }
}

// A loop header reached by two or more back edges ("continue" from two
// places) gets one latch block they all go through, as DXC's loops have
// (LLVM's loop-simplify). dxil-spirv's structurizer never finished on
// compute programs with such a header (the title's irradiance cache
// shading).
void Module::unify_latches() {
  Analysis an;
  if (!analyze(an)) {
    fail();
    return;
  }
  for (const usize h : an.rpo) {
    std::vector<usize> back;
    for (const usize u : an.preds[h])
      if (dominates(an.idom, h, u)) back.push_back(u);
    std::ranges::sort(back);
    back.erase(std::unique(back.begin(), back.end()), back.end());
    if (back.size() < 2) continue;
    const auto is_back = [&](usize b) { return std::ranges::find(back, b) != back.end(); };
    const usize latch = new_block();
    terminate(latch, Term::br(h));
    const std::vector<u32> phis = blocks_[h].phis;
    for (const u32 p : phis) {
      const Ty ty = insts_[p].ty;
      if (insts_[p].op.kind != Op::Phi) continue;
      std::vector<std::pair<V, usize>> round;
      std::vector<std::pair<V, usize>> kept;
      for (const auto& x : insts_[p].op.incoming) (is_back(x.second) ? round : kept).push_back(x);
      if (round.empty()) continue;
      const V first = round.front().first;
      V v = first;
      if (!std::ranges::all_of(round, [&](const auto& x) { return x.first == first; })) {
        v = phi(latch, ty);
        set_phi(v, std::move(round));
      }
      kept.emplace_back(v, latch);
      set_phi(V::inst(p), std::move(kept));
    }
    const auto to = [&](usize b) { return b == h ? latch : b; };
    for (const usize u : back) {
      std::optional<Term>& term = blocks_[u].term;
      if (!term) continue;
      if (term->kind == Term::Br) {
        term = Term::br(to(term->taken));
      } else if (term->kind == Term::CondBr) {
        term = Term::cond_br(term->cond, to(term->taken), to(term->other));
      }
    }
  }
}

// The blocks reached from the entry, in postorder of a depth-first walk that
// takes each block's successors in order. False where the Rust indexes past
// its blocks (no entry, a branch to a block that does not exist).
bool Module::postorder(std::vector<usize>& post) const {
  const usize n = blocks_.size();
  if (n == 0) return false;
  std::vector<bool> seen(n, false);
  std::vector<std::pair<usize, usize>> stack{{0, 0}};
  seen[0] = true;
  while (!stack.empty()) {
    const usize b = stack.back().first;
    const usize k = stack.back().second++;
    const Succs s = successors(blocks_[b].term);
    if (k >= s.len) {
      post.push_back(b);
      stack.pop_back();
      continue;
    }
    const usize to = s.to[k];
    if (to >= n) return false;
    if (!seen[to]) {
      seen[to] = true;
      stack.emplace_back(to, 0);
    }
  }
  return true;
}

// Reverse postorder from the entry, predecessors, immediate dominators
// (Cooper, Harvey and Kennedy; kNone for unreachable blocks).
bool Module::analyze(Analysis& out) const {
  const usize n = blocks_.size();
  if (!postorder(out.rpo)) return false;
  std::ranges::reverse(out.rpo);
  const std::vector<usize>& rpo = out.rpo;
  std::vector<usize> order(n, kNone);
  for (usize i = 0; i < rpo.size(); ++i) order[rpo[i]] = i;
  out.preds.assign(n, {});
  for (const usize b : rpo)
    for (const usize s : successors(blocks_[b].term)) out.preds[s].push_back(b);
  std::vector<usize>& idom = out.idom;
  idom.assign(n, kNone);
  idom[0] = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    for (usize r = 1; r < rpo.size(); ++r) {
      const usize b = rpo[r];
      usize to = kNone;
      for (const usize p : out.preds[b]) {
        if (idom[p] == kNone) continue;
        if (to == kNone) {
          to = p;
          continue;
        }
        usize x = p;
        usize y = to;
        while (x != y) {
          while (order[x] > order[y]) {
            x = idom[x];
            if (x >= n) return false;
          }
          while (order[y] > order[x]) {
            y = idom[y];
            if (y >= n) return false;
          }
        }
        to = x;
      }
      if (to != idom[b]) {
        idom[b] = to;
        changed = true;
      }
    }
  }
  return true;
}

std::optional<std::vector<u8>> Module::write() const {
  if (failed_) return std::nullopt;
  Writer w;
  w.bytes("BC\xC0\xDE");
  w.enter(kModuleBlock, 3);
  w.record(1, {1});  // VERSION: relative value ids

  // Attribute groups 1-4 and one list per group.
  w.enter(kParamattrGroupBlock, 3);
  w.record(3, {1, 0xFFFF'FFFF, 0, 18, 0, 20});
  w.record(3, {2, 0xFFFF'FFFF, 0, 18});
  w.record(3, {3, 0xFFFF'FFFF, 0, 18, 0, 21});
  w.record(3, {4, 0xFFFF'FFFF, 0, 12, 0, 18});
  w.exit();
  w.enter(kParamattrBlock, 3);
  for (u64 id = 1; id <= 4; ++id) w.record(2, {id});
  w.exit();

  // The operands of variable-length records, reused across them.
  std::vector<u64> r;

  w.enter(kTypeBlock, 4);
  w.record(1, {u64{types_.size()}});
  for (const TypeDef& t : types_) {
    switch (t.kind) {
      case TypeDef::Void:
        w.record(2, {});
        break;
      case TypeDef::Float:
        w.record(3, {});
        break;
      case TypeDef::Half:
        w.record(10, {});
        break;
      case TypeDef::Double:
        w.record(4, {});
        break;
      case TypeDef::Int:
        w.record(7, {u64{t.n}});
        break;
      case TypeDef::Ptr:
        w.record(8, {u64{t.of.id}, u64{t.n}});
        break;
      case TypeDef::Array:
        w.record(11, {u64{t.n}, u64{t.of.id}});
        break;
      case TypeDef::Struct:
        r.assign(1, u64{0});
        for (const Ty f : t.list) r.push_back(f.id);
        if (t.name) {
          w.record(19, std::string_view(*t.name));
          w.record(20, r);
        } else {
          w.record(18, r);
        }
        break;
      case TypeDef::Func:
        r.assign({0, u64{t.of.id}});
        for (const Ty p : t.list) r.push_back(p.id);
        w.record(21, r);
        break;
    }
  }
  w.exit();

  w.record(2, std::string_view("dxil-ms-dx"));
  w.record(3, std::string_view("e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"));
  const u64 first_const = u64{globals_.size()} + u64{funcs_.size()};
  for (const Global& g : globals_) {
    // [type, address space << 2 | explicit type | constant, init id + 1,
    // linkage (external 0, internal 3), log2 alignment + 1, section]
    const u64 constant = g.init ? 1 : 0;
    const u64 init = g.init ? first_const + u64{*g.init} + 1 : 0;
    const u64 linkage = g.init ? 3 : 0;
    w.record(7, {u64{g.ty.id}, (u64{g.space} << 2) | 2 | constant, init, linkage, 3, 0});
  }
  for (const Func& f : funcs_) {
    // [type, cc, isproto, linkage, paramattr, align, section, visibility,
    // gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
    const u64 attr = f.attr ? static_cast<u64>(*f.attr) : 0;
    w.record(8, {u64{f.ty.id}, 0, f.body ? u64{0} : u64{1}, 0, attr, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  }

  // Value ids: globals, functions, constants, instructions.
  const u32 globals = static_cast<u32>(globals_.size());
  const u32 funcs = globals + static_cast<u32>(funcs_.size());
  w.enter(kConstantsBlock, 4);
  std::optional<Ty> current;
  for (const auto& [ty, c] : consts_) {
    if (current != ty) {
      w.record(1, {u64{ty.id}});
      current = ty;
    }
    switch (c.kind) {
      case Const::Undef:
        w.record(3, {});
        break;
      case Const::Int:
        w.record(4, {signed_vbr(c.value)});
        break;
      case Const::Float:
        w.record(6, {static_cast<u64>(c.value)});
        break;
      case Const::Aggregate:
        r.clear();
        for (const u32 i : c.fields) r.push_back(static_cast<u32>(funcs + i));
        w.record(7, r);
        break;
    }
  }
  w.exit();

  // Phis nothing reads are left out (one register per phi makes many).
  std::vector<bool> live;
  if (!this->live(live)) return std::nullopt;

  // Blocks are laid out in reverse postorder, so every block follows its
  // forward predecessors (drivers take a branch to an earlier block for a
  // loop's back edge).
  const usize n = blocks_.size();
  std::vector<usize> post;
  if (!postorder(post)) return std::nullopt;
  std::ranges::reverse(post);
  constexpr u64 kNoPos = std::numeric_limits<u64>::max();
  std::vector<u64> pos(n, kNoPos);
  for (usize k = 0; k < post.size(); ++k) pos[post[k]] = k;
  // An empty latch (only a branch back to its loop header) is folded into
  // its one predecessor, so the exiting block is the latch as in DXC's
  // loops; the AMD driver hangs on divergent loops otherwise.
  std::vector<std::vector<usize>> preds(n);
  for (const usize b : post)
    for (const usize s : successors(blocks_[b].term)) preds[s].push_back(b);
  // Per block: (predecessor, header) if it is folded.
  std::vector<std::optional<std::pair<usize, usize>>> fold(n);
  for (const usize b : post) {
    const Block& blk = blocks_[b];
    if (!blk.term || blk.term->kind != Term::Br || !blk.phis.empty() || !blk.body.empty() || preds[b].size() != 1)
      continue;
    const usize h = blk.term->taken;
    const usize p = preds[b][0];
    if (!(pos[h] < pos[b])) continue;
    const Succs ps = successors(blocks_[p].term);
    if (ps.contains(h)) continue;
    // Not into the latch of another loop: one block would close two loops
    // (see split_shared_latches).
    bool other = false;
    for (const usize s : ps) other = other || (s != b && pos[s] <= pos[p]);
    if (other) continue;
    fold[b] = std::pair{p, h};
  }
  std::vector<usize> layout;
  for (const usize b : post)
    if (!fold[b]) layout.push_back(b);
  pos.assign(n, kNoPos);
  for (usize k = 0; k < layout.size(); ++k) pos[layout[k]] = k;

  // Set where the Rust panics below.
  bool bad = false;
  // Branch targets and phi blocks through folded latches.
  const auto target = [&](usize t) -> u64 {
    if (t >= n) {
      bad = true;
      return 0;
    }
    return fold[t] ? pos[fold[t]->second] : pos[t];
  };
  const auto from = [&](usize b) -> u64 {
    if (b >= n) {
      bad = true;
      return 0;
    }
    return fold[b] ? pos[fold[b]->first] : pos[b];
  };
  const auto is_void = [&](Ty t) {
    const TypeDef* d = type_def(t);
    if (d == nullptr) {
      bad = true;
      return true;
    }
    return d->kind == TypeDef::Void;
  };

  // Instruction value ids, in layout order.
  const u32 base = funcs + static_cast<u32>(consts_.size());
  std::vector<u32> ids(insts_.size(), kNoId);
  u32 next = base;
  // Calls `f` with each instruction of `b` that is written.
  const auto each_inst = [&](const Block& b, auto&& f) {
    for (const u32 i : b.phis)
      if (live[i]) f(i);
    for (const u32 i : b.body) f(i);
  };
  for (const usize b : layout) {
    each_inst(blocks_[b], [&](u32 i) {
      if (!is_void(insts_[i].ty)) ids[i] = next++;
    });
  }
  if (bad) return std::nullopt;
  const auto abs = [&](V v) -> u32 {
    switch (v.kind) {
      case V::Global:
        return v.index;
      case V::Func:
        return globals + v.index;
      case V::Const:
        return funcs + v.index;
      case V::Inst:
        break;
    }
    // A use of a void value, or of one that is not written.
    if (v.index >= ids.size() || ids[v.index] == kNoId) {
      bad = true;
      return 0;
    }
    return ids[v.index];
  };

  w.enter(kMetadataBlock, 3);
  for (const MdDef& m : mds_) {
    switch (m.kind) {
      case MdDef::Str:
        w.record(1, std::string_view(m.str));
        break;
      case MdDef::Value:
        w.record(2, {u64{m.ty.id}, u64{abs(m.value)}});
        break;
      case MdDef::Node:
        r.clear();
        for (const auto& o : m.ops) r.push_back(o ? u64{o->id} + 1 : 0);
        w.record(3, r);
        break;
    }
  }
  for (const auto& [name, nodes] : named_) {
    w.record(4, std::string_view(name));
    r.clear();
    for (const Md m : nodes) r.push_back(m.id);
    w.record(10, r);
  }
  w.exit();
  // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
  w.enter(kMetadataBlock, 3);
  static constexpr std::array<std::string_view, 14> kKinds = {
      "dbg",         "tbaa",    "prof",        "fpmath",                         "range",   "tbaa.struct",     "invariant.load",
      "alias.scope", "noalias", "nontemporal", "llvm.mem.parallel_loop_access", "nonnull", "dereferenceable", "dereferenceable_or_null",
  };
  for (usize id = 0; id < kKinds.size(); ++id) {
    r.assign(1, id);
    chars(r, kKinds[id]);
    w.record(6, r);
  }
  w.exit();

  w.enter(kValueSymtabBlock, 4);
  {
    u64 i = 0;
    for (const Global& g : globals_) {
      r.assign(1, i++);
      chars(r, g.name);
      w.record(1, r);
    }
    for (const Func& f : funcs_) {
      r.assign(1, i++);
      chars(r, f.name);
      w.record(1, r);
    }
  }
  w.exit();

  w.enter(kFunctionBlock, 4);
  w.record(1, {u64{layout.size()}});
  u32 inst_id = base;
  // A value that must be defined before its use.
  const auto rel = [&](V v) -> u64 {
    const u32 a = abs(v);
    if (!(a < inst_id)) bad = true;  // forward reference outside a phi
    return u64{static_cast<u32>(inst_id - a)};
  };
  for (const usize bi : layout) {
    const Block& b = blocks_[bi];
    each_inst(b, [&](u32 i) {
      const Inst& inst = insts_[i];
      const Op& op = inst.op;
      switch (op.kind) {
        case Op::Bin: {
          const u64 x = rel(op.a);
          const u64 y = rel(op.b);
          w.record(2, {x, y, u64{op.code}});
          break;
        }
        case Op::Cast:
          w.record(3, {rel(op.a), u64{inst.ty.id}, u64{op.code}});
          break;
        case Op::Cmp: {
          const u64 x = rel(op.a);
          const u64 y = rel(op.b);
          w.record(28, {x, y, u64{op.code}});
          break;
        }
        case Op::Select: {
          const u64 t = rel(op.b);
          const u64 f = rel(op.c);
          const u64 c = rel(op.a);
          w.record(29, {t, f, c});
          break;
        }
        case Op::Extract:
          w.record(26, {rel(op.a), u64{op.code}});
          break;
        case Op::Call: {
          if (op.code >= funcs_.size()) {
            bad = true;
            break;
          }
          r.assign({0, u64{1} << 15, u64{funcs_[op.code].ty.id}});
          r.push_back(rel(V::func(op.code)));
          for (const V a : op.args) r.push_back(rel(a));
          w.record(34, r);
          break;
        }
        case Op::Phi:
          r.assign(1, inst.ty.id);
          for (const auto& [v, pb] : op.incoming) {
            r.push_back(signed_vbr(i64{inst_id} - i64{abs(v)}));
            r.push_back(from(pb));
          }
          w.record(16, r);
          break;
        case Op::Gep:
          r.assign({0, u64{op.ty.id}, rel(op.a)});
          for (const V x : op.args) r.push_back(rel(x));
          w.record(43, r);
          break;
        // Alignment 4 (log2 + 1), not volatile.
        case Op::Load:
          w.record(20, {rel(op.a), u64{inst.ty.id}, 3, 0});
          break;
        case Op::Store: {
          const u64 p = rel(op.a);
          const u64 v = rel(op.b);
          w.record(44, {p, v, 3, 0});
          break;
        }
        // Sequentially consistent, across threads.
        case Op::AtomicRmw: {
          const u64 p = rel(op.a);
          const u64 v = rel(op.b);
          w.record(38, {p, v, u64{op.code}, 0, 6, 1});
          break;
        }
        case Op::CmpXchg: {
          const u64 p = rel(op.a);
          const u64 c = rel(op.b);
          const u64 x = rel(op.c);
          w.record(46, {p, c, x, 0, 6, 1, 6, 0});
          break;
        }
      }
      if (!is_void(inst.ty)) ++inst_id;
    });
    if (!b.term) return std::nullopt;  // unterminated block
    switch (b.term->kind) {
      case Term::Ret:
        w.record(10, {});
        break;
      case Term::Br:
        w.record(11, {target(b.term->taken)});
        break;
      case Term::CondBr: {
        const u32 a = abs(b.term->cond);
        if (!(a < inst_id)) bad = true;
        const u64 t = target(b.term->taken);
        const u64 f = target(b.term->other);
        w.record(11, {t, f, u64{static_cast<u32>(inst_id - a)}});
        break;
      }
    }
    if (bad) return std::nullopt;
  }
  w.exit();
  w.exit();
  if (bad) return std::nullopt;
  return w.finish();
}

}  // namespace larp::shader::emit::bitcode
