if (hv % GRP == 0) {
  for (int i = int(thread_index_in_threadgroup); i < TL * DK; i += NT) pk[((i / DK) * HK + hk) * DK + i % DK] = ks[i / DK][i % DK];
}
for (int i = int(thread_index_in_threadgroup); i < TL * DV; i += NT) pv[((i / DV) * HV + hv) * DV + i % DV] = vs[i / DV][i % DV];
if (thread_index_in_threadgroup < uint(TL)) {
  pg[(thread_index_in_threadgroup * HV + hv) * 2] = gb[thread_index_in_threadgroup][0];
  pg[(thread_index_in_threadgroup * HV + hv) * 2 + 1] = gb[thread_index_in_threadgroup][1];
}
