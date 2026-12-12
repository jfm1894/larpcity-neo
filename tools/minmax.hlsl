cbuffer Inputs : register(b0) { uint a, b, ha, hb, row; }
RWByteAddressBuffer results : register(u0);

[numthreads(1, 1, 1)]
void main() {
  precise float x = asfloat(a), y = asfloat(b);
  precise float hx = f16tof32(ha), hy = f16tof32(hb);
  precise float4 r = float4(max(x, y), min(x, y), max(hx, hy), min(hx, hy));
  results.Store4(row * 16, asuint(r));
}
