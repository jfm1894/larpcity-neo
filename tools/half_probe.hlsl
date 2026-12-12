// Each lane tests a half and its two rounding boundaries. The CPU
// independently constructs the same inputs from their integer fields.
RWByteAddressBuffer results : register(u0);

[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
  uint h = i & 32767;
  uint which = (i >> 15) & 7;
  uint sign = (i >> 18) << 31;
  precise float a = f16tof32(h);
  precise float b = h == 31743 ? 65536.0f : f16tof32(h + 1);
  precise float mid = (a + b) * 0.5f;
  uint v = which == 0 ? asuint(a) : which == 1 ? asuint(a) + 1 :
           which == 2 ? asuint(mid) - 1 : which == 3 ? asuint(mid) :
           which == 4 ? asuint(mid) + 1 : which == 5 ? asuint(b) - 1 :
           which == 6 ? 0x7f7fffff : 0x7f800000;
  if (h >= 31744) v = 0x7f800001u | ((h & 1023) << 13) | which;
  uint x = sign | v;
  precise float f = asfloat(x);
  precise float16_t narrow = (float16_t)f;
  uint nativeBits = asuint16(narrow);
  uint legacy = f32tof16(f);
  uint nanBits = ((x >> 16) & 32768) | ((x >> 13) & 1023) | 0x7e00;
  uint nearest = v > 0x7f800000 ? nanBits : nativeBits;
  uint towardZero = v > 0x7f800000 ? nanBits : legacy;
  results.Store4(i * 16, uint4(x, nativeBits | (legacy << 16), nearest, towardZero));
}

