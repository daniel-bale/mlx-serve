import pathlib, statistics, time
import mlx.core as mx
R = pathlib.Path(__file__).resolve().parent.parent / "src" / "kernels" / "gdn"
rd = lambda n: (R / n).read_text()
header = rd("log1p.metal")
head, tail, epi = rd("decode_k1s_head.metal"), rd("decode_k1s_tail.metal"), rd("decode_k1s_fold_epilogue.metal")
tail = tail.replace("if (t + 1 < TL) {", "if (WSEQ && t + 1 < TL) {")
assert "WSEQ" in tail
src = "threadgroup float ys[TL][DV];\n" + head + "\n    if (lane == 0) ys[t][dv] = float(static_cast<T>(out));\n" + tail + "\n" + epi
names = ["qkv","a_in","b_in","conv_state","state_in","conv_w","A_log","dt_bias","q_scale","k_scale","z","norm_w","eps"]
fold = mx.fast.metal_kernel(name="fold", input_names=names, output_names=["gated","conv_out","state_out","state_seq","conv_in"], source=src, header=header)

rsrc = rd("decode_k1r.metal")
rep = mx.fast.metal_kernel(name="replay", input_names=["state_in","pk","pv","pg","path","n_path","conv_in","conv_rows"], output_names=["state_out","conv_out"], source=rsrc, header=header)

HK, HV, DK, DV = 16, 32, 128, 128
C = 2*HK*DK + HV*DV
NL = 30
def run(T, st_dt, wseq, layers=NL, iters=60):
    dt = mx.bfloat16
    mx.random.seed(0)
    def rnd(*s, d=dt): return (mx.random.normal(s) * 0.5).astype(d)
    L = []
    for _ in range(layers):
        L.append(dict(qkv=rnd(1,T,C), a=rnd(1,T,HV), b=rnd(1,T,HV), cs=rnd(1,3,C), st=rnd(1,HV,DV,DK,d=st_dt)*0.1,
                      cw=rnd(C*4), A=rnd(HV), dtb=rnd(HV), z=rnd(1,T,HV*DV), nw=rnd(DV)))
    qs, ks, eps = mx.array(0.088, dtype=dt), mx.array(0.3, dtype=dt), mx.array(1e-6, dtype=mx.float32)
    mx.eval([v for l in L for v in l.values()])
    def step():
        outs = []
        for l in L:
            o = fold(inputs=[l["qkv"],l["a"],l["b"],l["cs"],l["st"],l["cw"],l["A"],l["dtb"],qs,ks,l["z"],l["nw"],eps],
                     template=[("T",dt),("StT",st_dt),("GT",st_dt),("HK",HK),("HV",HV),("DK",DK),("DV",DV),("C",C),("NT",1024),("SPLIT",1),("TL",T),("SWISH",0),("WSEQ",int(wseq))],
                     grid=(HV*1024,1,1), threadgroup=(1024,1,1),
                     output_shapes=[(1,T,HV*DV),(1,3,C),(1,HV,DV,DK),(T,1,HV,DV,DK),(1,3+T,C)],
                     output_dtypes=[dt,dt,st_dt,st_dt,dt])
            outs += [o[0], o[2]]
        return outs
    for _ in range(10): mx.eval(step())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); mx.eval(step()); ts.append((time.perf_counter()-t0)*1e3)
    return statistics.median(ts), min(ts)

def run_replay(T, n_acc, st_dt, layers=NL, iters=60):
    dt = mx.bfloat16
    st = [(mx.random.normal((1,HV,DV,DK))*0.1).astype(st_dt) for _ in range(layers)]
    pk = mx.random.normal((T,HK,DK)); pv = mx.random.normal((T,HV,DV)); pg = mx.random.uniform(shape=(T,HV,2))
    ci = (mx.random.normal((1,3+T,C))).astype(dt)
    path = mx.arange(n_acc, dtype=mx.int32); n = mx.array([n_acc], dtype=mx.int32); cr = mx.array([1,2,3], dtype=mx.int32)
    mx.eval(st, pk, pv, pg, ci, path)
    def step():
        outs = []
        for s in st:
            o = rep(inputs=[s,pk,pv,pg,path,n,ci,cr], template=[("StT",st_dt),("HK",HK),("HV",HV),("DK",DK),("DV",DV),("C",C)],
                    grid=(32,DV,HV), threadgroup=(32,4,1), output_shapes=[(1,HV,DV,DK),(1,3,C)], output_dtypes=[st_dt,dt])
            outs.append(o[0])
        return outs
    for _ in range(10): mx.eval(step())
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); mx.eval(step()); ts.append((time.perf_counter()-t0)*1e3)
    return statistics.median(ts), min(ts)

if __name__ == "__main__":
    print("device", mx.default_device())
    for st_dt, nm in ((mx.float32,"f32"),(mx.bfloat16,"bf16")):
        for T in (2,4,5,8):
            a = run(T, st_dt, True); b = run(T, st_dt, False)
            rb = [run_replay(T, k, st_dt)[0] for k in (1, max(1,T//2))]
            print(f"{nm} T={T}: capture med {a[0]:.3f} min {a[1]:.3f} ms | no-capture med {b[0]:.3f} min {b[1]:.3f} ms | saved {a[0]-b[0]:.3f} | replay(30 layers) n=1 {rb[0]:.3f}, n={max(1,T//2)} {rb[1]:.3f} ms", flush=True)
