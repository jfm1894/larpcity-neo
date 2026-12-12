// One dispatch per pair. Keep the input bits unknown until execution.
#include "compute_probe.h"

int main() {
  const auto listing = read_file("minmax.asm");
  for (const char* op : {"binary.f32(i32 35,", "binary.f32(i32 36,", "legacyF16ToF32"}) {
    if (!listing.contains(op)) {
      std::printf("Missing DXIL instruction %s\n", op);
      return 1;
    }
  }
  constexpr UINT pairs[][4] = {
      {0, 0, 0, 0}, {0, 0x80000000, 0, 0x8000}, {0x80000000, 0, 0x8000, 0},
      {0x80000000, 0x80000000, 0x8000, 0x8000},
      {0x7fc02000, 0x3f800000, 0x7e01, 0x3c00}, {0x3f800000, 0x7fc02000, 0x3c00, 0x7e01}};
  const auto record = [&](ID3D12GraphicsCommandList* list) {
    for (UINT i = 0; i < std::size(pairs); ++i) {
      list->SetComputeRoot32BitConstants(0, 4, pairs[i], 0);
      list->SetComputeRoot32BitConstant(0, i, 4);
      list->Dispatch(1, 1, 1);
    }
  };
  const auto compare = [&](const UINT* r) {
    std::puts("a        b        ha   hb   max32    min32    max16>32 min16>32");
    bool match = true;
    for (const auto& [a, b, ha, hb] : pairs) {
      std::printf("%08x %08x %04x %04x %08x %08x %08x %08x\n", a, b, ha, hb, r[0], r[1], r[2], r[3]);
      const bool nan = ha == 0x7e01 || hb == 0x7e01;
      for (UINT j = 0; j < 4; ++j) {
        if (r[j] != (nan ? 0x3f800000u : (j % 2 ? a | b : a & b))) match = false;
      }
      r += 4;
    }
    std::puts(match ? "match" : "mismatch");
    return 0;  // Both outcomes are valid measurements.
  };
  return probe("minmax.dxil", sizeof(pairs), false, record, compare);
}
