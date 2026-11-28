"""Generates cases/fft/faber/src/main.fab: the Faber FFT program with its per-stage kernels written out
with literal sizes (the kernel integer-range check cannot prove a run-time stride safe), for a given
log2 size.  `make(20)` is the committed source; the harness calls `make(12)` for the runner sanity run."""

PRE = '# numpy-bench case fft: a forward radix-2 Stockham FFT of 2^20 complex values (f32 re and im), written in Faber\n# (gradus has no FFT, see the README): 20 stage kernels (stage_s has the sub-transform size 2^s as a\n# literal), ping-pong buffers, the stage loop on the host, no bit reversal.  Each lane computes one\n# output element (a gather: it reads its two inputs and writes only its own element, which the\n# kernel independence check requires), and the stage kernels are generated text with the sizes\n# spelled as literals because the kernel integer-range check cannot prove a run-time stride safe.\n#\n#   main <data-dir> <reps>\n#\n# Reads <data-dir>/fft-{re,im,twr,twi}.f32 (the twiddle tables are plan data, untimed) and prints:\n#   IO,<s>  TIME,<rep>,<s>  SR,<index>,<re>  SI,<index>,<im>\n# The extents 1048576 and 524288 and LG are literals (bulk byte decode); the harness rewrites them for\n# the short runner sanity run.\nimport from "norma:fs" fs\nimport from "norma:time" time\nimport from "norma:process" process\n\nconst int NN = 1048576\nconst int LG = 20\n\n'

POST_A = 'fn secs(int t0, int t1) → string {\n    return "§"(((t1 - t0) ↦ float) / 1.0e9)\n}\n\n# 32-bit integer hash (lowbias32) in exact integer arithmetic; products are split so no\n# intermediate leaves 48 bits.\nfn mul32(int x, int c) → int {\n    let int lo ← x ∧ 65535\n    let int hi ← x ⇒ 16\n    return (lo * c + (((hi * c) ∧ 65535) ⇐ 16)) ∧ 4294967295\n}\n\nfn hash32(int x0) → int {\n    mut int x ← x0 ∧ 4294967295\n    x ← x ⊻ (x ⇒ 16)\n    x ← mul32(x, 2146121005)\n    x ← x ⊻ (x ⇒ 15)\n    x ← mul32(x, 2221713035)\n    x ← x ⊻ (x ⇒ 16)\n    return x\n}\n\nfn emit_samples(string tag, tensor<f32, [1048576]> o) → void {\n    for range 0‥8 let k {\n        print tag + "," + "§"(k) + "," + "§"(o[[k]])\n        print tag + "," + "§"(NN - 8 + k) + "," + "§"(o[[NN - 8 + k]])\n    }\n    for range 1‥64 let k {\n        print tag + "," + "§"(k * (NN / 64)) + "," + "§"(o[[k * (NN / 64)]])\n    }\n    for range 0‥64 let k {\n        let int i ← hash32(k + 12345) % NN\n        print tag + "," + "§"(i) + "," + "§"(o[[i]])\n    }\n}\n\nmain {\n    let list<string> argv ← process.argv()\n    let string dir ← argv.get(0) coalesce "."\n    let int reps ← (argv.get(1) coalesce "1") ↦ int ⊥ 1\n    let int i0 ← time.monotonic()\n    let list<b8> raw_re ← fs.read_bytes(dir + "/fft-re.f32")\n    let tensor<f32, [1048576]> xr ← raw_re ↦ tensor<f32, [1048576]> via le\n    let list<b8> raw_im ← fs.read_bytes(dir + "/fft-im.f32")\n    let tensor<f32, [1048576]> xi ← raw_im ↦ tensor<f32, [1048576]> via le\n    let list<b8> raw_twr ← fs.read_bytes(dir + "/fft-twr.f32")\n    let tensor<f32, [524288]> twr ← raw_twr ↦ tensor<f32, [524288]> via le\n    let list<b8> raw_twi ← fs.read_bytes(dir + "/fft-twi.f32")\n    let tensor<f32, [524288]> twi ← raw_twi ↦ tensor<f32, [524288]> via le\n    let int i1 ← time.monotonic()\n    print "IO," + secs(i0, i1)\n    let tensor<f32, [1048576]> dom ← tf32[1048576] {}\n    mut tensor<f32, [1048576]> ar ← tf32[1048576] {}\n    mut tensor<f32, [1048576]> ai ← tf32[1048576] {}\n    mut tensor<f32, [1048576]> br ← tf32[1048576] {}\n    mut tensor<f32, [1048576]> bi ← tf32[1048576] {}\n    mut f32 touch ← 0.0\n    for range 0‥reps let r {\n        let int t0 ← time.monotonic()\n'

POST_B = '        touch ← ar[[0]] + ai[[0]]\n        let int t1 ← time.monotonic()\n        print "TIME," + "§"(r) + "," + secs(t0, t1)\n    }\n    print "TOUCH," + "§"(touch)\n    emit_samples("SR", ar)\n    emit_samples("SI", ai)\n}\n'

KERNEL = '@ kernel\n@ public\nfn stage_{st}(tensor<f32, [1048576]> sr, tensor<f32, [1048576]> si, tensor<f32, [524288]> twr, tensor<f32, [524288]> twi, tensor<f32, [1048576]> dom, mut tensor<f32, [1048576]> dr, mut tensor<f32, [1048576]> di) → void {{\n    for from dom at [o] thread lane let z {{\n        let _ r ← o % {p2}\n        let _ k ← o % {p}\n        let _ i ← (o / {p2}) * {p} + k\n        let f32 wr ← twr[[k * {stride}]]\n        let f32 wi ← twi[[k * {stride}]]\n        let f32 br ← sr[[i + {h}]]\n        let f32 bi ← si[[i + {h}]]\n        let f32 tr ← br * wr - bi * wi\n        let f32 ti ← br * wi + bi * wr\n        let f32 ar ← sr[[i]]\n        let f32 ai ← si[[i]]\n        if r ≺ {p} {{\n            dr[[o]] ← ar + tr\n            di[[o]] ← ai + ti\n        }}\n        else {{\n            dr[[o]] ← ar - tr\n            di[[o]] ← ai - ti\n        }}\n    }}\n}}\n'


def make(lg):
    n, h = 1 << lg, 1 << (lg - 1)
    kern = []
    calls = []
    for st in range(lg):
        p = 1 << st
        kern.append(KERNEL.format(st=st, p=p, p2=2 * p, stride=h // p, n=n, h=h))
        if st % 2 == 0:
            calls.append("        stage_%d(%s, twr, twi, dom, mut br, mut bi)" % (st, "xr, xi" if st == 0 else "ar, ai"))
        else:
            calls.append("        stage_%d(br, bi, twr, twi, dom, mut ar, mut ai)" % st)
    text = PRE + "\n".join(kern) + "\n" + POST_A + "        # stage 0 reads (xr, xi) so the input is never overwritten\n" + "\n".join(calls) + "\n" + POST_B
    text = text.replace("1048576", str(n)).replace("524288", str(h)).replace("const int LG = 20", "const int LG = %d" % lg)
    return text


if __name__ == "__main__":
    import sys
    sys.stdout.write(make(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
