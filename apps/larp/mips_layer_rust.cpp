// The mip handles of the Rust GPU layer (larp/ffi/gpu_rust_mips.h) as the
// replacements' table (mips_layer.h). Compiled into every `larp`; without
// LARP_RUST_GPU there is no such layer and the table is null.
#include "mips_layer.h"

#if defined(LARP_GPU_LAYER)

#include <cstring>

#include "larp/ffi/gpu_rust.h"
#include "larp/ffi/gpu_rust_mips.h"
#include "layer_cpp.h"

namespace larp::app::mips {

namespace {

u64 hand_out(const Range& r) {
  larp_rs_mip_range_t c{};
  c.kind = r.kind == Kind::Whole ? 0 : 1;
  c.cpu_read = r.cpu_read;
  c.shifted = r.shifted;
  c.has_content = r.content.has_value();
  c.first = r.first;
  c.texinfo = r.texinfo;
  c.klass = r.klass;
  c.size = r.size;
  std::memcpy(c.desc, r.desc.data(), sizeof c.desc);
  if (r.content) c.content_path = r.content->path, c.content_index = r.content->index;
  return LARP_RS(mips_hand_out)(&c);
}

u64 hand_out_loaded(const Loaded& l) {
  larp_rs_mip_loaded_t c{};
  c.texture = l.texture;
  c.memory = l.memory;
  c.size = l.size;
  std::memcpy(c.desc, l.desc.data(), sizeof c.desc);
  c.row_prefix_len = l.row_prefix_len;
  return LARP_RS(mips_hand_out_loaded)(&c);
}

bool give(bool got, const larp_rs_mip_bytes_t& c, Bytes* out) {
  if (!got) return false;
  out->reset();
  out->at = c.at, out->len = c.len;
  out->width = c.width, out->height = c.height, out->depth = c.depth;
  out->row_bytes = c.row_bytes, out->rows = c.rows;
  out->token = c.token, out->free = &LARP_RS(mips_bytes_free);
  return true;
}

bool cpu_image(u64 handle, Bytes* out) {
  larp_rs_mip_bytes_t c{};
  return give(LARP_RS(mips_cpu_image)(handle, &c), c, out);
}

bool level_image(u64 handle, u32 level, Bytes* out) {
  larp_rs_mip_bytes_t c{};
  return give(LARP_RS(mips_level_image)(handle, level, &c), c, out);
}

bool memory_start(u64 handle, usize len, Bytes* out) {
  larp_rs_mip_bytes_t c{};
  return give(LARP_RS(mips_memory_start)(handle, len, &c), c, out);
}

bool placed_row_prefix(u64 handle, usize len, Bytes* out) {
  larp_rs_mip_bytes_t c{};
  return give(LARP_RS(mips_placed_row_prefix)(handle, len, &c), c, out);
}

#if defined(LARP_RUST_GPU_DIAGNOSTICS)
void swapped(uptr texinfo, u8 wanted) { larp_rs_texmips_swapped(texinfo, wanted); }
#endif

// Made at the first ask, when the process's layer is known.
const Layer& table() {
  static const Layer kTable = {
    .hand_out = &hand_out,
    .hand_out_loaded = &hand_out_loaded,
    .is_handle = &LARP_RS(mips_is_handle),
    .is_loaded = &LARP_RS(mips_is_loaded),
    .set_levels = &LARP_RS(mips_set_levels),
    .wants_reads = &LARP_RS(mips_wants_reads),
    .not_read = &LARP_RS(mips_not_read),
    .read_into = &LARP_RS(mips_read_into),
    .issued = &LARP_RS(mips_issued),
    .reads_pending = &LARP_RS(mips_reads_pending),
    .release = &LARP_RS(mips_release),
    .field_names = &LARP_RS(mips_field_names),
    .view = &LARP_RS(mips_view),
    .cpu_image = &cpu_image,
    .level_image = &level_image,
    .memory_start = &memory_start,
    .placed_row_prefix = &placed_row_prefix,
#if defined(LARP_RUST_GPU_DIAGNOSTICS)
    .swapped = &swapped,
#else
    .swapped = nullptr,
#endif
  };
  return kTable;
}

}  // namespace

const Layer* rust_layer() noexcept { return &table(); }

}  // namespace larp::app::mips

#else

namespace larp::app::mips {

const Layer* rust_layer() noexcept { return nullptr; }

}  // namespace larp::app::mips

#endif
