inline float mlxserve_a4_dot16(uint2 w, thread const float* x) {
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((w.x >> (4 * j)) & 0xFu);
    b += x[8 + j] * float((w.y >> (4 * j)) & 0xFu);
  }
  return a + b;
}

inline float mlxserve_a3_dot16(const device ushort* wp, thread const float* x) {
  const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
  const uint w0 = u0 | (u1 << 16);
  const uint w1 = (u1 >> 8) | (u2 << 8);
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((w0 >> (3 * j)) & 0x7u);
    b += x[8 + j] * float((w1 >> (3 * j)) & 0x7u);
  }
  return a + b;
}

// Two halves of eight codes each (`lo` holds codes 0-7, `hi` codes 8-15), summed as the 3/4-bit dots sum them.
template <int BITS>
inline float mlxserve_aff_dot8x2(ulong lo, ulong hi, thread const float* x) {
  constexpr ulong M = (1ul << BITS) - 1ul;
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((lo >> (BITS * j)) & M);
    b += x[8 + j] * float((hi >> (BITS * j)) & M);
  }
  return a + b;
}

// One lane's 16 consecutive codes of an affine row, `chunk` 16-value chunks into the row at `p` (2 * BITS bytes each).
template <int BITS>
inline float mlxserve_aff_dot16(const device uint32_t* p, size_t chunk, thread const float* x) {
  if constexpr (BITS == 4) {
    return mlxserve_a4_dot16(((const device uint2*)p)[chunk], x);
  } else if constexpr (BITS == 3) {
    return mlxserve_a3_dot16((const device ushort*)p + chunk * 3, x);
  } else if constexpr (BITS == 8) {
    const uint4 w = ((const device uint4*)p)[chunk];
    return mlxserve_aff_dot8x2<8>(ulong(w.x) | (ulong(w.y) << 32), ulong(w.z) | (ulong(w.w) << 32), x);
  } else if constexpr (BITS == 2) {
    const uint w = p[chunk];
    return mlxserve_aff_dot8x2<2>(ulong(w & 0xFFFFu), ulong(w >> 16), x);
  } else {
    // 5/6-bit: BITS ushorts a chunk, eight codes in BITS bytes.
    const device ushort* u = (const device ushort*)p + chunk * BITS;
    ulong lo = 0, hi = 0;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(u[i]);
      const int bit = 16 * i;
      constexpr int H = 8 * BITS;
      if (bit < H) lo |= v << bit;
      if (bit + 16 > H) hi |= (bit >= H) ? (v << (bit - H)) : (v >> (H - bit));
    }
    return mlxserve_aff_dot8x2<BITS>(lo, hi, x);
  }
}

struct mlxserve_q16 {
  ulong lo;
  ulong hi;
};

template <int BITS>
inline mlxserve_q16 mlxserve_aff_load16(const device uint32_t* p, size_t chunk) {
  if constexpr (BITS == 4) {
    if ((ulong(p) & 7ul) == 0ul) {
      const uint2 w = ((const device uint2*)p)[chunk];
      return { ulong(w.x), ulong(w.y) };
    }
    return { ulong(p[chunk * 2]), ulong(p[chunk * 2 + 1]) };
  } else if constexpr (BITS == 3) {
    const device ushort* wp = (const device ushort*)p + chunk * 3;
    const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
    return { ulong(u0 | (u1 << 16)), ulong((u1 >> 8) | (u2 << 8)) };
  } else if constexpr (BITS == 8) {
    uint4 w;
    if ((ulong(p) & 15ul) == 0ul) {
      w = ((const device uint4*)p)[chunk];
    } else {
      w = uint4(p[chunk * 4], p[chunk * 4 + 1], p[chunk * 4 + 2], p[chunk * 4 + 3]);
    }
    return { ulong(w.x) | (ulong(w.y) << 32), ulong(w.z) | (ulong(w.w) << 32) };
  } else if constexpr (BITS == 2) {
    const uint w = p[chunk];
    return { ulong(w & 0xFFFFu), ulong(w >> 16) };
  } else {
    const device ushort* u = (const device ushort*)p + chunk * BITS;
    ulong lo = 0, hi = 0;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(u[i]);
      const int bit = i * 16;
      const int H = 8 * BITS;
      if (bit < H) lo |= v << bit;
      if (bit + 16 > H) hi |= (bit >= H) ? (v << (bit - H)) : (v >> (H - bit));
    }
    return { lo, hi };
  }
}

template <int BITS>
inline float mlxserve_aff_dot8x2_grouped(ulong lo, ulong hi, thread const float* x) {
  if constexpr (BITS == 8) {
    const uchar4 a0 = as_type<uchar4>(uint(lo)), a1 = as_type<uchar4>(uint(lo >> 32));
    const uchar4 b0 = as_type<uchar4>(uint(hi)), b1 = as_type<uchar4>(uint(hi >> 32));
    return ((float(a0.x) * x[0] + float(a0.y) * x[1]) + (float(a0.z) * x[2] + float(a0.w) * x[3])) +
           ((float(a1.x) * x[4] + float(a1.y) * x[5]) + (float(a1.z) * x[6] + float(a1.w) * x[7])) +
           ((float(b0.x) * x[8] + float(b0.y) * x[9]) + (float(b0.z) * x[10] + float(b0.w) * x[11])) +
           ((float(b1.x) * x[12] + float(b1.y) * x[13]) + (float(b1.z) * x[14] + float(b1.w) * x[15]));
  } else {
    return mlxserve_aff_dot8x2<BITS>(lo, hi, x);
  }
}

inline void mlxserve_load_x16(const device ushort* u, thread uint4& a, thread uint4& b) {
  if ((ulong(u) & 15ul) == 0ul) {
    const device uint4* q = (const device uint4*)u;
    a = q[0];
    b = q[1];
  } else {
    a = uint4(uint(u[0]) | (uint(u[1]) << 16), uint(u[2]) | (uint(u[3]) << 16), uint(u[4]) | (uint(u[5]) << 16), uint(u[6]) | (uint(u[7]) << 16));
    b = uint4(uint(u[8]) | (uint(u[9]) << 16), uint(u[10]) | (uint(u[11]) << 16), uint(u[12]) | (uint(u[13]) << 16), uint(u[14]) | (uint(u[15]) << 16));
  }
}
