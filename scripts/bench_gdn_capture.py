import argparse, pathlib, random, statistics, time
import mlx.core as mx

ROOT = pathlib.Path(__file__).resolve().parent.parent / "src" / "kernels" / "gdn"
rd = lambda n: (ROOT / n).read_text()
HEADER, HEAD, TAIL = rd("log1p.metal"), rd("decode_k1s_head.metal"), rd("decode_k1s_tail.metal")
EPILOGUE, RECORD, REPLAY = rd("decode_k1s_fold_epilogue.metal"), rd("decode_k1s_record.metal"), rd("decode_k1r.metal")
YS = "\n    if (lane == 0) ys[t][dv] = float(static_cast<T>(out));\n"
RECORD_AT = "for (int t = 0; t < TL; ++t) {\n  float kk[4], qq[4];"
CAPTURE_FROM, CAPTURE_TO = "    if (t + 1 < TL) {", "  }\n}\nfor (int j = 0; j < R; ++j) {"
at = HEAD.index(RECORD_AT)
cf = TAIL.index(CAPTURE_FROM)
ct = TAIL.index(CAPTURE_TO, cf)
CAPTURE_SRC = "threadgroup float ys[TL][DV];\n" + HEAD + YS + TAIL + "\n" + EPILOGUE
RECORD_SRC = "threadgroup float ys[TL][DV];\n" + HEAD[:at] + RECORD + HEAD[at:] + YS + TAIL[:cf] + TAIL[ct:] + "\n" + EPILOGUE
INPUTS = ["qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps"]
capture_k = mx.fast.metal_kernel(name="fold_capture", input_names=INPUTS, output_names=["gated", "conv_out", "state_out", "state_seq", "conv_in"], source=CAPTURE_SRC, header=HEADER)
record_k = mx.fast.metal_kernel(name="fold_record", input_names=INPUTS, output_names=["gated", "conv_out", "state_out", "conv_in", "pk", "pv", "pg"], source=RECORD_SRC, header=HEADER)
replay_k = mx.fast.metal_kernel(name="replay", input_names=["state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows"], output_names=["state_out", "conv_out"], source=REPLAY, header=HEADER)

HK, HV, DK, DV = 16, 32, 128, 128
C = 2 * HK * DK + HV * DV
BF = mx.bfloat16
WIDTHS = {2: 6, 3: 463, 4: 274, 5: 296, 6: 2, 7: 46, 8: 101}


class Layers:
    def __init__(self, n, width, st_dt):
        mx.random.seed(width)
        r = lambda *s, d=BF: (mx.random.normal(s) * 0.5).astype(d)
        self.st_dt, self.width = st_dt, width
        self.fixed = [dict(qkv=r(1, width, C), a=r(1, width, HV), b=r(1, width, HV), cw=r(C * 4), A=r(HV), dtb=r(HV), z=r(1, width, HV * DV), nw=r(DV)) for _ in range(n)]
        self.init_state = [r(1, HV, DV, DK, d=st_dt) * 0.1 for _ in range(n)]
        self.init_conv = [r(1, 3, C) for _ in range(n)]
        self.qs, self.ks, self.eps = mx.array(0.088, dtype=BF), mx.array(0.3, dtype=BF), mx.array(1e-6, dtype=mx.float32)
        mx.eval([v for f in self.fixed for v in f.values()], self.init_state, self.init_conv)

    def args(self, i, state, conv):
        f = self.fixed[i]
        return [f["qkv"], f["a"], f["b"], conv, state, f["cw"], f["A"], f["dtb"], self.qs, self.ks, f["z"], f["nw"], self.eps]

    def template(self, extra=()):
        return [("T", BF), ("StT", self.st_dt), ("GT", self.st_dt), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV), ("C", C), ("NT", 1024), ("SPLIT", 1), ("TL", self.width), ("SWISH", 0), *extra]


def round_capture(L, states, convs, k):
    T = L.width
    outs, new_s, new_c = [], [], []
    for i in range(len(states)):
        o = capture_k(inputs=L.args(i, states[i], convs[i]), template=L.template([("WSEQ", 1)]), grid=(HV * 1024, 1, 1), threadgroup=(1024, 1, 1),
                      output_shapes=[(1, T, HV * DV), (1, 3, C), (1, HV, DV, DK), (T, 1, HV, DV, DK), (1, 3 + T, C)], output_dtypes=[BF, BF, L.st_dt, L.st_dt, BF])
        outs.append(o[0])
        if k == T - 1:
            new_s.append(o[2]); new_c.append(o[1])
        else:
            new_s.append(o[3][k]); new_c.append(o[4][:, 1 + k:4 + k])
    return outs, new_s, new_c


def round_record(L, states, convs, k, path, n_path, rows):
    T = L.width
    outs, new_s, new_c = [], [], []
    for i in range(len(states)):
        o = record_k(inputs=L.args(i, states[i], convs[i]), template=L.template(), grid=(HV * 1024, 1, 1), threadgroup=(1024, 1, 1),
                     output_shapes=[(1, T, HV * DV), (1, 3, C), (1, HV, DV, DK), (1, 3 + T, C), (T, HK, DK), (T, HV, DV), (T, HV, 2)],
                     output_dtypes=[BF, BF, L.st_dt, BF, mx.float32, mx.float32, mx.float32])
        outs.append(o[0])
        if k == T - 1:
            new_s.append(o[2]); new_c.append(o[1])
        else:
            r = replay_k(inputs=[states[i], o[4], o[5], o[6], path, n_path, o[3], rows],
                         template=[("StT", L.st_dt), ("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV), ("C", C)], grid=(32, DV, HV), threadgroup=(32, 4, 1),
                         output_shapes=[(1, HV, DV, DK), (1, 3, C)], output_dtypes=[L.st_dt, BF])
            new_s.append(r[0]); new_c.append(r[1])
    return outs, new_s, new_c


def run_sequence(arm, layers, seq):
    states = {w: L.init_state for w, L in layers.items()}
    convs = {w: L.init_conv for w, L in layers.items()}
    cur_s, cur_c = None, None
    t0 = time.perf_counter()
    for w, k in seq:
        L = layers[w]
        if cur_s is None:
            cur_s, cur_c = states[w], convs[w]
        if arm == "capture":
            outs, cur_s, cur_c = round_capture(L, cur_s, cur_c, k)
        else:
            path = mx.arange(k + 1, dtype=mx.int32); n_path = mx.array([k + 1], dtype=mx.int32); rows = mx.array([1 + k, 2 + k, 3 + k], dtype=mx.int32)
            outs, cur_s, cur_c = round_record(L, cur_s, cur_c, k, path, n_path, rows)
        mx.eval(outs, cur_s, cur_c)
    return (time.perf_counter() - t0) * 1e3 / len(seq)


def spread(vals):
    return f"med {statistics.median(vals):.3f} min {min(vals):.3f} max {max(vals):.3f}"


def alternate(layers, seq, reps):
    got = {"capture": [], "record": []}
    for arm in ("capture", "record"):
        run_sequence(arm, layers, seq[:8])
    for rep in range(reps):
        for arm in (("capture", "record") if rep % 2 == 0 else ("record", "capture")):
            got[arm].append(run_sequence(arm, layers, seq))
    return got


def tables(path):
    out = {}
    for line in pathlib.Path(path).read_text().splitlines()[1:]:
        name, width, kept, rounds = line.split("\t")
        if int(width) <= 8:
            out.setdefault(name, []).extend([(int(width), int(kept) - 1)] * int(rounds))
    for seq in out.values():
        random.Random(22).shuffle(seq)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", choices=["f32", "bf16"], default="f32")
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--table", help="q14-width-keep-scenarios.tsv: scenario, verify_width, kept_rows_including_anchor, rounds")
    ap.add_argument("--table-reps", type=int, default=5)
    a = ap.parse_args()
    st = mx.float32 if a.state == "f32" else BF
    print("device", mx.default_device(), "mlx", mx.__version__, "state", a.state, "layers", a.layers)
    layers = {w: Layers(a.layers, w, st) for w in WIDTHS}
    print("per-round ms over all layers, arms alternated, rep spread; accepted prefix k = rows kept - 1 (k = T-1 is a full accept)")
    for w in (3, 5, 8):
        for label, k in (("zero", 0), ("partial", (w - 1) // 2), ("full", w - 1)):
            if label == "partial" and k == 0:
                continue
            g = alternate({w: layers[w]}, [(w, k)] * 40, a.reps)
            print(f"T={w} {label:7s} k={k}: capture {spread(g['capture'])} | record+replay {spread(g['record'])} | delta(record-capture) {statistics.median(g['record']) - statistics.median(g['capture']):+.3f}")
    scenarios = {}
    if a.table:
        for name, seq in tables(a.table).items():
            scenarios[f"{name} (width/kept pairing and order reconstructed, width <= 8)"] = seq
    for name, seq in scenarios.items():
        g = alternate(layers, seq, a.table_reps)
        mean_t = sum(w for w, _ in seq) / len(seq)
        print(f"{name}: mean width {mean_t:.2f}: capture {spread(g['capture'])} | record+replay {spread(g['record'])} | delta {statistics.median(g['record']) - statistics.median(g['capture']):+.3f} ms/round")


if __name__ == "__main__":
    main()
