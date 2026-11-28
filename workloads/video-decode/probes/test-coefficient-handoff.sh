#!/bin/bash
# Exercise the public JPEG coefficient hand-off on every committed JPEG vector.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/video-decode-coefs.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/src"
cp "$here/faber.toml" "$tmp/faber.toml"
cp "$here"/src/*.fab "$tmp/src/"
cat > "$tmp/src/main.fab" <<'FAB'
import from "norma:fs" fs
import from "./jpeg" jpeg

main args args {
    if args.length() ≢ 21 then panic "expected all 21 JPEG vectors"
    for range 0‥args.length() let i {
        let list<b8> data ← fs.read_bytes(args[i])
        mut list<int> meta ← empty
        mut list<int> coefs ← empty
        let list<saturating<u8>> pixels ← jpeg.decode_core(data, true, mut meta, mut coefs)
        if pixels.length() ≢ 0 then panic "coefficient mode unexpectedly rendered pixels"
        if meta.length() ≡ 0 then panic "coefficient mode returned no metadata"
        let int width ← meta[0]
        let int height ← meta[1]
        let int components ← meta[2]
        let int hmax ← meta[3]
        let int vmax ← meta[4]
        if width ≺ 1 or height ≺ 1 then panic "wrong image dimensions"
        if components ≢ 1 and components ≢ 3 then panic "wrong component count"
        if meta.length() ≢ 6 + 4 * components then panic "wrong metadata length"
        if hmax ≺ 1 or vmax ≺ 1 then panic "wrong maximum sampling factors"
        mut int expected_hmax ← 0
        mut int expected_vmax ← 0
        mut int expected_coefs ← 0
        for range 0‥components let c {
            let int offset ← 6 + 4 * c
            let int h ← meta[offset]
            let int v ← meta[offset + 1]
            let int bw ← meta[offset + 2]
            let int bh ← meta[offset + 3]
            if h ≺ 1 or v ≺ 1 or bw ≺ 1 or bh ≺ 1 then panic "invalid component geometry"
            if h ≻ expected_hmax then expected_hmax ← h
            if v ≻ expected_vmax then expected_vmax ← v
            let int mcux ← (width + 8 * hmax - 1) / (8 * hmax)
            let int mcuy ← (height + 8 * vmax - 1) / (8 * vmax)
            if bw ≢ mcux * h or bh ≢ mcuy * v then panic "wrong component block grid"
            expected_coefs ← expected_coefs + 64 * bw * bh
        }
        if expected_hmax ≢ hmax or expected_vmax ≢ vmax then panic "wrong maximum sampling factors"
        if coefs.length() ≢ expected_coefs then panic "wrong dequantized coefficient count"
        print "coefficient hand-off ok"
    }
}
FAB
"${FABER:-target/debug/faber}" run "$tmp" -- "$here"/vectors/*.jpg
