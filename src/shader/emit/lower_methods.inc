// The methods of `Lower` in lower.rs's order (the number is the Rust line at release 06c7b857).
// `throws WhyErr`: the Rust returns Result<_, Why>; `throws Stop`: Result<_, Stop>.
// Included inside `struct Lower` (lower_impl.h).
  V code_dword(V byte);  // throws WhyErr  // 3108
  void flat(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 3188
  void find_sections();  // 3284
  void section_inst(usize b, usize i, usize start);  // 3322
  V shape(const wave::Shape& shape, bool own);  // throws WhyErr  // 3348
  V active_f64_sum(ir::Value lo, ir::Value hi, ir::Value mask, bool high);  // throws WhyErr  // 3524
  V add_halves(V a, V b);  // 3593
  V half_sum(V x);  // throws WhyErr  // 3617
  Lowered run();  // throws Stop  // 3669
  bool exported_out(usize b);  // 3850
  bool has_done_export(usize b);  // 3854
  void inputs();  // throws Stop  // 3860
  Val input(const io::Input& input);  // 3899
  bool one_dimensional();  // 3993
  Val compute_id(std::string_view name, u32 opcode, u8 c);  // 4000
  std::optional<std::pair<usize, u8>> find_input(u8 row, u8 channel);  // 4008
  Val load_input(usize id, u8 col);  // 4018
  Val load_any_input(usize id, u8 col);  // 4028
  Val get(ir::Value v);  // throws WhyErr  // 4072
  bool lazy_barycentric(ir::Value v);  // throws WhyErr; true: the Rust's Some(())  // 4106
  Val barycentric(io::Barycentric kind, u8 index);  // 4129
  V i32_of(ir::Value v);  // throws WhyErr  // 4178
  Val user(usize param, u32 dword);  // 4187
  u32 user_first();  // 4213
  V host_word(RootType root, u8 slot, u32 dword);  // 4224
  V user_at(u32 index);  // 4260
  bool computed_with(ir::Value v, u32 depth);  // 4288
  std::optional<std::pair<V, V>> view_address(resource::Site site);  // 4298
  const UsedResource* counted_view(resource::Site site, u32 count);  // 4328
  std::pair<V, V> address_plus(V lo, V hi, i32 off);  // 4349
  std::pair<V, V> memory(V lo, V hi, std::optional<V> guard);  // 4376
  std::vector<V> memory_group(V lo, V hi, std::optional<V> guard, u8 count, const std::function<std::vector<V>(V, V, std::pair<u8, u8>)>& access);  // 4449
  std::vector<V> memory_load(V lo, V hi, std::optional<V> guard, u8 count);  // 4520
  void memory_flat(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 4547
  void memory_smem(const ir::Inst& inst);  // throws WhyErr  // 4723
  V mask_dword(ir::Value v);  // throws WhyErr  // 4771
  V operand(const ir::Inst& inst, const gfx10::Operand& op);  // throws WhyErr  // 4833
  V f16_operand(const ir::Inst& inst, const gfx10::Operand& op);  // throws WhyErr  // 4856
  V as_float(V x);  // 4863
  V as_int(V f);  // 4867
  static std::optional<std::pair<u8, bool>> sdwa_src(const ir::Inst& inst, usize k);  // 4873
  V select_bits(V x, u8 sel, bool sext);  // 4884
  V fsrc(const ir::Inst& inst, usize k);  // throws WhyErr  // 4899
  bool same_fsrc(const ir::Inst& inst, usize j, usize k);  // 4951
  V src(const ir::Inst& inst, usize k);  // throws WhyErr  // 4965
  V unary(u32 op, V f);  // 4985
  V binary(u32 op, V a, V b);  // 4996
  V max_min(bool max, V a, V b);  // 5010
  V fmad(V a, V b, V c);  // 5026
  bool rcp_quantized(const ir::Inst& inst);  // 5047 (Neo patch upstream/0101)
  V rcp_rounded(V a, V r);  // 5101 (Neo patch upstream/0101)
  bool use_native_half(const gfx10::Valu& v) const;
  V half_arithmetic(std::string_view op, V a, V b, std::optional<V> acc);
  V f16_narrow(V f);  // 5046
  V f16_bits(V f, bool rtz);  // 5056
  V bfe(V a, V off, V width, bool signed_);  // 5132
  V is_nan_f32(V f);  // 5165
  V med3(V a, V b, V third);  // 5177
  V fract(V a, f32 threshold, f32 below_one);  // 5198
  V trig_turns(V x, bool cosine);  // 5216
  V mul_hi(V a, V b, bool signed_);  // 5234
  V legacy_mul(const ir::Inst& inst, V a, V b);  // 5255
  V boolean(structure::Bool b, usize at);  // throws WhyErr  // 5273
  V lowered(structure::Bool b, bool reordered, usize at);  // throws WhyErr  // 5283
  V atom(structure::Atom atom, usize at);  // throws WhyErr  // 5322
  std::optional<V> wave_base();  // 5384
  V console_thread();  // 5410
  V console_lane();  // 5426
  void group_sync(usize block);  // 5444
  usize ir_block(usize block);  // 5453
  std::pair<V, V> exchange_halves(usize at, V mine);  // 5464
  V exchange_pair(u32 slot);  // 5505
  V scc_some(ir::Value scc);  // throws WhyErr  // 5532
  V wave_wide(usize b, structure::Bool when);  // throws WhyErr  // 5562
  bool all_lanes(usize b);  // 5606
  V lane_bit(usize at, V lo, std::optional<V> hi);  // 5613
  std::optional<V> guard(usize b, usize i);  // throws WhyErr  // 5643
  std::optional<Gone> gone(usize b);  // throws WhyErr  // 5702
  std::optional<Gone> gone_site(usize k);  // throws WhyErr  // 5710
  void open_span(V live);  // 5823
  void close_span();  // 5835
  void spanned(const ir::Inst& inst, V live, const std::function<void()>& lower);  // throws WhyErr  // 5859
  void settle_left();  // throws Stop  // 5904
  bool alone(usize k);  // 5973
  bool steady(usize k, std::span<const usize> more);  // 5980
  void set(std::optional<ir::Value> v, Val val);  // 6021
  void write(const ir::Inst& inst, ir::Reg reg, V x, std::optional<V> guard);  // 6028
  void write_placed(const ir::Inst& inst, ir::Reg reg, V x, std::optional<V> guard);  // 6037
  V kept(const ir::Inst& inst, ir::Reg reg, bool float_);  // 6058
  static std::optional<std::pair<u8, u8>> sdwa_dst(const ir::Inst& inst);  // 6077
  V place_bits(const ir::Inst& inst, ir::Reg reg, V x, u8 sel, u8 unused);  // 6086
  void write_f(const ir::Inst& inst, V f, std::optional<V> guard);  // throws WhyErr  // 6113
  void write_i(const ir::Inst& inst, V x, std::optional<V> guard);  // throws WhyErr  // 6167
  std::optional<std::pair<usize, usize>> begin_guarded(std::optional<V> guard);  // 6184
  std::vector<V> end_guarded(std::optional<std::pair<usize, usize>> at, std::span<const std::pair<V, V>> values);  // 6194
  void cross_lane(bool quad);  // throws WhyErr  // 6215
  Val thread_id(u8 c);  // 6235
  void mesh_prologue(const emit::Mesh& mesh);  // throws WhyErr  // 6310
  V mesh_thread();  // 6376
  u32 wave();  // 6394
  V lane_index();  // 6398
  V quad_pick(V x, V src);  // 6418
  V quad_read(V x, std::array<u32, 4> pick);  // 6448
  std::array<V, 3> quad_lanes(ir::Value v, V x);  // 6495
  V quad_position();  // 6542
  V quad_live(ir::Value v);  // throws WhyErr  // 6576
  V helper_reads_own(V own, V first);  // 6623
  std::pair<V, V> first_lane(V x, std::optional<V> guard);  // 6635
  V read_lane(V x, V lane);  // 6664
  V lane_reads(const ir::Inst& inst, V x, V lane);  // 6682
  V float_of(ir::Value v);  // throws WhyErr  // 6747
  std::vector<V> vgprs(const ir::Inst& inst, const gfx10::Operand& op, u8 n);  // throws WhyErr  // 6756
  std::optional<std::pair<V, std::vector<std::pair<u32, u32>>>> first_thread_init(usize b, usize i, const gfx10::Operand* addr, std::span<const gfx10::Operand> data, std::span<const std::pair<u32, u32>> elements);  // 6772
  void ds(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 6860
  V lds_exchanged_add(V p, V data);  // 7231
  V lds_float_min_max(V p, V data, bool max);  // 7258
  V lds_float_pick(V mem, V data, bool max);  // 7277
  void inst(usize b, usize i);  // throws Stop  // 7332
  void make(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 7484
  void lds_meeting();  // 7560
  bool dead(ir::Value v, std::vector<ir::Value>& seen);  // 7573
  bool uniform_test(const ir::Inst& inst);  // 7601
  bool is_mask(std::optional<ir::Value> v);  // 7656
  void sop(const ir::Inst& inst);  // throws WhyErr  // 7660
  std::pair<V, V> add_sub_carry(usize c, bool add, V a, V b, std::optional<V> cin);  // 8156
  V scc_in(const ir::Inst& inst);  // throws WhyErr  // 8179
  void smem(const ir::Inst& inst, resource::Site site);  // throws WhyErr  // 8187
  void descriptor_data(const ir::Inst& inst, resource::Site site);  // throws WhyErr  // 8422
  void code_smem(const ir::Inst& inst, const resource::Address& a);  // throws WhyErr  // 8702
  V cbuffer_dword(V h, V a, std::optional<V> bias = std::nullopt);  // 8745
  std::vector<V> format_load(V h, V off, u8 format, u32 channels);  // throws WhyErr  // 8778
  V norm_quotient(V a, u32 w);  // 8944
  V exact_norm(V a, u32 w);  // 8994
  std::pair<u32, std::optional<V>> built_offset(const resource::Source& src);  // throws WhyErr  // 9065
  std::optional<V> root_bias(usize param);  // 9089
  const UsedResource* used_kind(const resource::Source& src);  // 9111
  V size_view_handle(resource::Site site, u8 first, const resource::Source& src, std::pair<u32, u32> props, bool buffer);  // throws WhyErr  // 9154
  V handle(resource::Site site, const resource::Source& src, bool sampler, std::pair<u32, u32> props);  // throws WhyErr  // 9171
  const std::vector<bool>* whole_blocks();  // 9295
  bool split_join(const resource::Source& src);  // throws WhyErr  // 9299
  bool joined_alike(const resource::Source& src);  // 9356
  V listed(const resource::Source& src, V index, bool sampler, std::pair<u32, u32> props);  // 9383
  bool read_as_numbers(resource::Site site, const ir::Inst& inst);  // 9399
  void note_slot(const resource::Source& src);  // 9429
  std::tuple<V, V, V> in_heap(V entry);  // 9458
  bool through_tables(const resource::Source& src, bool all);  // 9474
  std::optional<std::pair<V, V>> table_constants(const resource::Source& src);  // throws WhyErr  // 9517
  V constants_row(V h, V at, u32 row);  // 9562
  V constants_dword(V h, V at, V a);  // 9582
  void note_constants(const resource::Source& src, std::optional<u32> end);  // 9606
  V select_index(ir::Value scc, std::span<const resource::Source> args, bool sampler);  // throws WhyErr  // 9619
  V descriptor_phi(usize block, std::span<const resource::Source> args, bool sampler, u32 depth);  // throws WhyErr  // 9641
  std::optional<std::pair<std::vector<V>, V>> chosen_samplers(resource::Site site, const resource::Source& src, std::pair<u32, u32> props);  // throws WhyErr  // 9682
  std::optional<V> slot_stride(const resource::Source& src);  // throws WhyErr  // 9731
  std::optional<std::pair<V, V>> integer_view(const resource::Source& src);  // throws WhyErr  // 9743
  std::optional<V> slot_word(const resource::Source& src);  // throws WhyErr  // 9760
  std::optional<V> view_shift(const resource::Source& src);  // throws WhyErr  // 9809
  V listed_shift(const resource::Source& src, V index);  // 9835
  V shift_at(V index);  // 9846
  V shifted(V off, V shift);  // 9876
  V lane_heap_index(const resource::Source& src, bool sampler);  // throws WhyErr  // 9886
  V fetched_index(resource::Site load, u8 first, bool sampler);  // throws WhyErr  // 9949
  V heap_index(resource::Site load, u8 first, bool sampler);  // throws WhyErr  // 9989
  V heap_slot(RootType root, V addr, bool sampler);  // 10033
  void valu(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 10072
  std::pair<V, std::optional<V>> dpp(const ir::Inst& inst, gfx10::Dpp dpp);  // throws WhyErr  // 10139
  void valu_op(const ir::Inst& inst, std::optional<V> guard);  // throws WhyErr  // 10276
  V src64(const ir::Inst& inst, usize k);  // throws WhyErr  // 11185
  std::pair<V, V> f64_pair(const ir::Inst& inst, usize k);  // throws WhyErr  // 11220
  V f64_to_f32_bits(V lo, V hi);  // 11272
  V join64(V lo, V hi);  // 11371
  std::pair<V, V> split64(V x);  // 11382
  V half_src(const ir::Inst& inst, usize k);  // throws WhyErr  // 11395
  V half_fsrc(const ir::Inst& inst, usize k);  // throws WhyErr  // 11425
  void write_half(const ir::Inst& inst, V x, std::optional<V> guard);  // throws WhyErr  // 11447
  bool valu16(const ir::Inst& inst, std::string_view name, std::optional<V> guard);  // throws WhyErr; true: the Rust's Some(())  // 11490
  void valu16_op(const ir::Inst& inst, std::string_view name, std::optional<V> guard, std::span<const std::string_view> float1, std::span<const std::string_view> float2, std::span<const std::string_view> float3);  // throws WhyErr  // 11551
  V cvt_norm16(const ir::Inst& inst, bool signed_);  // throws WhyErr  // 11771
  V packed_src(const ir::Inst& inst, usize k, bool high, bool float_);  // throws WhyErr  // 11841
  void packed16(const ir::Inst& inst, std::string_view op, std::optional<V> guard);  // throws WhyErr  // 11865
  V integer(const ir::Inst& inst, std::string_view name);  // throws WhyErr  // 11973
  void compare(const ir::Inst& inst, std::string_view rest);  // throws WhyErr  // 12310
  void lane(const ir::Inst& inst, std::optional<bool> value);  // 12481
  void lane_bits_for(const ir::Inst& inst, V r);  // 12486
  void interp(const ir::Inst& inst, resource::Site site);  // throws WhyErr  // 12508
  bool per_vertex(u8 row);  // 12694
  bool interpolated(u8 row);  // 12706
  V eval_channel(u8 row, u8 ch, Eval eval);  // throws WhyErr  // 12716
  V vertex_input(usize id, u8 col, u8 k);  // 12753
  V low_half(const ir::Inst& inst, u8 reg, V x);  // 12787
  void image(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 12799
  bool image_load_read_as_int(const ir::Inst& inst);  // 13614
  std::array<V, 3> cube_direction(V s, V t, V face);  // 13688
  V buffer_atomic(u32 op, V h, std::array<V, 3> coords, std::span<const V> vals);  // 13723
  void buffer(const ir::Inst& inst, usize b, usize i);  // throws WhyErr  // 13738
  void export_(usize b, usize i);  // throws WhyErr  // 14313
  void emit_indices(const io::Export& e, std::optional<V> guard);  // throws WhyErr  // 14561
  std::optional<u8> unnamed_row();  // 14616
  void exit(usize b);  // throws Stop  // 14639
  void enter_loop(usize _from, usize to, usize via);  // 14792
  V count_iteration(usize to, u8 p);  // 14802
  usize abort_block();  // 14845
  usize edge(usize from, usize to);  // 14861
  std::set<std::pair<ir::Value, usize>> live_edges();  // 14892
  void fill_phis();  // throws Stop  // 14953
  void fill_round(std::vector<std::tuple<ir::Value, usize, Why>>& zeroed, std::optional<usize>& marked);  // throws Stop  // 14986
