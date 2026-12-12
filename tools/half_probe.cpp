#include "compute_probe.h"

#include <bit>
#include <cmath>

int main() {
  const auto listing = read_file("half_probe.asm");
  if (!listing.contains("fptrunc float") || !listing.contains("legacyF32ToF16(i32 130")) return 1;
  constexpr UINT count = 1u << 19;
  const auto record = [](ID3D12GraphicsCommandList* list) { list->Dispatch(count / 64, 1, 1); };
  const auto compare = [](const UINT* r) {
    const auto wide = [](UINT h) {
      const int e = static_cast<int>(h >> 10);
      return std::ldexp(static_cast<float>((h & 1023u) + (e ? 1024u : 0u)), e ? e - 25 : -24);
    };
    UINT bad_input = 0, bad_nearest = 0, bad_zero = 0, native_zero = 0, legacy_nearest = 0;
    for (UINT i = 0; i < count; ++i, r += 4) {
      const UINT h = i & 32767, sign = (i >> 18) << 15, k = (i >> 15) & 7;
      UINT input, nearest, zero;
      if (h >= 0x7c00) {
        input = 0x7f800001u | ((h & 1023u) << 13) | k;
        nearest = zero = h | 0x200;
      } else {
        const float a = wide(h), b = wide(h + 1);
        const UINT mid = std::bit_cast<UINT>((a + b) * 0.5f);
        const UINT values[] = {std::bit_cast<UINT>(a), std::bit_cast<UINT>(a) + 1, mid - 1, mid,
                               mid + 1, std::bit_cast<UINT>(b) - 1, 0x7f7fffff, 0x7f800000};
        input = values[k];
        nearest = k >= 6 ? 0x7c00 : h + (k > 3 || (k == 3 && (h & 1)));
        zero = k == 7 ? 0x7c00 : k == 6 ? 0x7bff : h;
        native_zero += (r[1] & 65535) != (sign | zero);
        legacy_nearest += (r[1] >> 16) != (sign | nearest);
      }
      bad_input += r[0] != (input | (sign << 16));
      bad_nearest += r[2] != (sign | nearest);
      bad_zero += r[3] != (sign | zero);
    }
    std::printf("%u inputs, mismatches: input %u, native nearest %u, legacy zero %u, "
                "native zero %u, legacy nearest %u\n", count, bad_input, bad_nearest, bad_zero,
                native_zero, legacy_nearest);
    return bad_input || bad_nearest || bad_zero ? 1 : 0;
  };
  return probe("half_probe.dxil", count * 16, true, record, compare);
}
