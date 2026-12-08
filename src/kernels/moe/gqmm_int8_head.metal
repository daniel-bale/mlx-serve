// QuantizedBlockLoaderInt (MLX quantized_nax.h, MIT)
template <int K_, int N_>
struct MoeInt8Loader {
  static constant constexpr const int KG_ = K_ / 64;
  static constant constexpr const int offset = 128;

  const short bi;
  const short bj;
  const device uint8_t* src;
  const device bfloat* st;
  const device bfloat* bt;
  uint32_t raw[8];
  bfloat scale;
  bfloat bias;

  MoeInt8Loader(const device uint32_t* w, const device bfloat* st_, const device bfloat* bt_, uint expert, int col0, ushort simd_group_id, ushort simd_lane_id) thread
      : bi((simd_group_id * 32 + simd_lane_id) / 2),
        bj(((simd_group_id * 32 + simd_lane_id) % 2) * 32),
        src((const device uint8_t*)w + (int64_t(expert) * N_ + col0 + bi) * K_ + bj),
        st(st_ + (int64_t(expert) * N_ + col0 + bi) * KG_),
        bt(bt_ + (int64_t(expert) * N_ + col0 + bi) * KG_) {}

  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + k);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; i++) {
      raw[i] = p[i];
    }
    scale = st[k / 64];
    bias = bt[k / 64];
  }

  void store(threadgroup int8_t* dst, threadgroup bfloat* sb, threadgroup bfloat* fb) const thread {
    dst += bi * (64 + 16) + bj;
    uint q[8];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; i++) {
      q[i] = raw[i] ^ 0x80808080;
    }
    *(threadgroup uint4*)dst = uint4(q[0], q[2], q[4], q[6]);
    *(threadgroup uint4*)(dst + 16) = uint4(q[1], q[3], q[5], q[7]);
    if (bj == 0) {
      const short slot = (bi % 16) / 4 * 16 + bi / 16 * 4 + bi % 4;
      sb[slot] = scale;
      fb[slot] = bias;
    }
  }
};
