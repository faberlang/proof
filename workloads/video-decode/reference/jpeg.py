#!/usr/bin/env python3
"""Baseline sequential Huffman JPEG decoder, written from ITU-T T.81 (standard library only).

Bit-exact with `djpeg -dct int -nosmooth` (libjpeg-turbo): the integer "islow" IDCT of
jidctint.c, plain sample replication for chroma, and the table-driven integer YCbCr to
RGB conversion of jdcolor.c. Every integer operation is written out in the order the
Faber port must follow; see README.md ("Integer pipeline") for the notes.

  jpeg.py IMAGE.jpg [OUT.pnm]     write P6 (colour) or P5 (gray); stdout when no OUT
  jpeg.py --sha256 IMAGE.jpg      print the SHA-256 of the PNM bytes
"""

import hashlib
import sys

# ---------------------------------------------------------------- tables (T.81 Fig. A.6)

# ZIGZAG[k] is the natural (row-major) index of the k-th coefficient in zigzag order.
ZIGZAG = (
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)

# jidctint.c: FIX(x) = (int)(x * 2^13 + 0.5)
CONST_BITS = 13
PASS1_BITS = 2
FIX_0_298631336 = 2446
FIX_0_390180644 = 3196
FIX_0_541196100 = 4433
FIX_0_765366865 = 6270
FIX_0_899976223 = 7373
FIX_1_175875602 = 9633
FIX_1_501321110 = 12299
FIX_1_847759065 = 15137
FIX_1_961570560 = 16069
FIX_2_053119869 = 16819
FIX_2_562915447 = 20995
FIX_3_072711026 = 25172

# jdcolor.c: FIX(x) = (int)(x * 2^16 + 0.5)
SCALEBITS = 16
ONE_HALF = 1 << (SCALEBITS - 1)
FIX_1_40200 = 91881
FIX_1_77200 = 116130
FIX_0_71414 = 46802
FIX_0_34414 = 22554

CR_R = tuple((FIX_1_40200 * (i - 128) + ONE_HALF) >> SCALEBITS for i in range(256))
CB_B = tuple((FIX_1_77200 * (i - 128) + ONE_HALF) >> SCALEBITS for i in range(256))
CR_G = tuple(-FIX_0_71414 * (i - 128) for i in range(256))
CB_G = tuple(-FIX_0_34414 * (i - 128) + ONE_HALF for i in range(256))


def _post_idct_limit():
    """The 1024-entry post-IDCT range-limit table of jdmaster.c, indexed by (x & 1023).

    For x in [-512, 511] this is clamp(x + 128, 0, 255); the wrap-around entries only
    matter for corrupt streams, but they are reproduced exactly."""
    table = bytearray(1024)
    for v in range(1024):
        if v < 128:
            table[v] = v + 128
        elif v < 512:
            table[v] = 255
        elif v < 896:
            table[v] = 0
        else:
            table[v] = v - 896
    return bytes(table)


POST_IDCT = _post_idct_limit()
# clamp(i) for i in [-256, 511], used after colour conversion: CLAMP[i + 256]
CLAMP = bytes([0] * 256 + list(range(256)) + [255] * 256)


class JpegError(Exception):
    pass


# ---------------------------------------------------------------- integer IDCT (jidctint.c)

def _idct_1d(i0, i1, i2, i3, i4, i5, i6, i7):
    """One 8-point pass, undescaled: eight outputs scaled by 2^CONST_BITS (x sqrt(8)).

    All multiplies are exact integer products; `<< CONST_BITS` on a negative value is
    multiplication by 2^13 (no wrap, no clamp)."""
    z1 = (i2 + i6) * FIX_0_541196100
    t2 = z1 + i6 * -FIX_1_847759065
    t3 = z1 + i2 * FIX_0_765366865
    t0 = (i0 + i4) << CONST_BITS
    t1 = (i0 - i4) << CONST_BITS
    t10 = t0 + t3
    t13 = t0 - t3
    t11 = t1 + t2
    t12 = t1 - t2
    # odd part
    t0, t1, t2, t3 = i7, i5, i3, i1
    z1 = t0 + t3
    z2 = t1 + t2
    z3 = t0 + t2
    z4 = t1 + t3
    z5 = (z3 + z4) * FIX_1_175875602
    t0 *= FIX_0_298631336
    t1 *= FIX_2_053119869
    t2 *= FIX_3_072711026
    t3 *= FIX_1_501321110
    z1 *= -FIX_0_899976223
    z2 *= -FIX_2_562915447
    z3 = z3 * -FIX_1_961570560 + z5
    z4 = z4 * -FIX_0_390180644 + z5
    t0 += z1 + z3
    t1 += z2 + z4
    t2 += z2 + z3
    t3 += z1 + z4
    return (t10 + t3, t11 + t2, t12 + t1, t13 + t0, t13 - t0, t12 - t1, t11 - t2, t10 - t3)


def idct_islow(block):
    """Dequantized 8x8 block (64 ints, natural order) to 64 samples 0..255 (row-major).

    Pass 1 runs over columns and keeps PASS1_BITS extra bits; pass 2 runs over rows,
    removes them with the factor sqrt(8) normalisation, adds the level shift of 128
    through the range-limit table. Every descale is `(x + (1 << (n-1))) >> n` with an
    arithmetic (flooring) right shift."""
    ws = [0] * 64
    for c in range(8):
        col = block[c::8]
        if not (col[1] | col[2] | col[3] | col[4] | col[5] | col[6] | col[7]):
            dc = col[0] << PASS1_BITS            # same as the general path, exactly
            for r in range(8):
                ws[c + 8 * r] = dc
            continue
        out = _idct_1d(*col)
        for r in range(8):
            ws[c + 8 * r] = (out[r] + (1 << (CONST_BITS - PASS1_BITS - 1))) >> (CONST_BITS - PASS1_BITS)
    res = bytearray(64)
    shift = CONST_BITS + PASS1_BITS + 3
    rnd = 1 << (shift - 1)
    for r in range(8):
        row = ws[8 * r:8 * r + 8]
        if not (row[1] | row[2] | row[3] | row[4] | row[5] | row[6] | row[7]):
            v = POST_IDCT[((row[0] + (1 << (PASS1_BITS + 2))) >> (PASS1_BITS + 3)) & 1023]
            res[8 * r:8 * r + 8] = bytes((v,)) * 8
            continue
        out = _idct_1d(*row)
        for k in range(8):
            res[8 * r + k] = POST_IDCT[((out[k] + rnd) >> shift) & 1023]
    return res


# ---------------------------------------------------------------- entropy decoding (T.81 F.2)

class BitReader:
    """Reads entropy-coded bits MSB first from `data` starting at `pos`.

    A byte 0xFF is followed by 0x00 (stuffing, dropped). Any other 0xFF xx is a marker:
    the reader stops in front of it and raises if more bits are requested."""

    def __init__(self, data, pos):
        self.data = data
        self.pos = pos
        self.cur = 0
        self.cnt = 0

    def _fill(self):
        d, p = self.data, self.pos
        if p >= len(d):
            raise JpegError("entropy data ended")
        b = d[p]
        if b == 0xFF:
            if p + 1 >= len(d) or d[p + 1] != 0:
                raise JpegError("marker inside entropy data at %d" % p)
            p += 1
        self.pos = p + 1
        self.cur = b
        self.cnt = 8

    def bit(self):
        if self.cnt == 0:
            self._fill()
        self.cnt -= 1
        return (self.cur >> self.cnt) & 1

    def bits(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | self.bit()
        return v

    def restart(self, index):
        """Drop the partial byte and consume the RSTn marker `index` (mod 8)."""
        d, p = self.data, self.pos
        self.cnt = 0
        if p >= len(d) or d[p] != 0xFF:
            raise JpegError("expected RST%d at %d" % (index & 7, p))
        while p + 1 < len(d) and d[p + 1] == 0xFF:      # fill bytes
            p += 1
        if p + 1 >= len(d) or d[p + 1] != 0xD0 + (index & 7):
            raise JpegError("expected RST%d at %d" % (index & 7, p))
        self.pos = p + 2


class HuffTable:
    """Canonical Huffman table from a DHT (T.81 Annex C): code lengths, then symbol values."""

    def __init__(self, counts, symbols):
        self.lookup = {}                      # (1 << length) | code  ->  symbol
        code = 0
        k = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                self.lookup[(1 << length) | code] = symbols[k]
                code += 1
                k += 1
            code <<= 1

    def decode(self, br):
        code = 1                              # leading 1 marks the length
        for _ in range(16):
            code = (code << 1) | br.bit()
            sym = self.lookup.get(code)
            if sym is not None:
                return sym
        raise JpegError("bad Huffman code")


def receive_extend(br, t):
    """RECEIVE(t) then EXTEND (T.81 F.2.2.1): t magnitude bits to a signed value."""
    if t == 0:
        return 0
    v = br.bits(t)
    if v < (1 << (t - 1)):
        v += (-1 << t) + 1
    return v


def decode_block(br, dc_tab, ac_tab, pred):
    """One block's coefficients in natural order (undequantized); returns (coefs, new DC pred)."""
    coefs = [0] * 64
    pred += receive_extend(br, dc_tab.decode(br))
    coefs[0] = pred
    k = 1
    while k < 64:
        rs = ac_tab.decode(br)
        r, s = rs >> 4, rs & 15
        if s == 0:
            if r == 15:                       # ZRL: sixteen zeros
                k += 16
                continue
            break                             # EOB
        k += r
        if k > 63:
            raise JpegError("AC run past the block")
        coefs[ZIGZAG[k]] = receive_extend(br, s)
        k += 1
    return coefs, pred


# ---------------------------------------------------------------- the decoder

class Component:
    def __init__(self, cid, h, v, tq):
        self.cid, self.h, self.v, self.tq = cid, h, v, tq
        self.quant = None                     # latched at the first scan, natural order
        self.blocks = None
        self.bw = self.bh = 0


class Image:
    def __init__(self, width, height, ncomp, pixels):
        self.width, self.height, self.ncomp, self.pixels = width, height, ncomp, pixels

    def to_pnm(self):
        magic = b"P6" if self.ncomp == 3 else b"P5"
        return magic + b"\n%d %d\n255\n" % (self.width, self.height) + bytes(self.pixels)


def _ceil_div(a, b):
    return -(-a // b)


def decode(data):
    """Decode a baseline sequential Huffman JPEG into an Image."""
    if data[:2] != b"\xff\xd8":
        raise JpegError("not a JPEG (no SOI)")
    pos = 2
    qt = {}
    dc_tabs, ac_tabs = {}, {}
    comps = []
    width = height = 0
    restart_interval = 0
    adobe_transform = None
    while True:
        # next marker: 0xFF, optional fill 0xFF bytes, code
        while pos < len(data) and data[pos] != 0xFF:
            pos += 1
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:                    # EOI
            break
        if marker == 0x00 or marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue                          # stuffing / TEM / stray RST / SOI: no length
        length = (data[pos] << 8) | data[pos + 1]
        seg = data[pos + 2:pos + length]
        seg_end = pos + length
        if marker == 0xC0:                    # SOF0: baseline DCT, Huffman
            if comps:
                raise JpegError("second frame")
            if seg[0] != 8:
                raise JpegError("only 8-bit precision")
            height = (seg[1] << 8) | seg[2]
            width = (seg[3] << 8) | seg[4]
            n = seg[5]
            if width == 0 or height == 0 or n not in (1, 3):
                raise JpegError("unsupported frame %dx%d, %d components" % (width, height, n))
            comps = [Component(seg[6 + 3 * i], seg[7 + 3 * i] >> 4, seg[7 + 3 * i] & 15, seg[8 + 3 * i])
                     for i in range(n)]
        elif marker in (0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            raise JpegError("unsupported SOF marker 0x%02X (baseline only)" % marker)
        elif marker == 0xC4:                  # DHT
            i = 0
            while i < len(seg):
                tc, th = seg[i] >> 4, seg[i] & 15
                counts = seg[i + 1:i + 17]
                total = sum(counts)
                table = HuffTable(counts, seg[i + 17:i + 17 + total])
                (ac_tabs if tc else dc_tabs)[th] = table
                i += 17 + total
        elif marker == 0xDB:                  # DQT
            i = 0
            while i < len(seg):
                pq, tq = seg[i] >> 4, seg[i] & 15
                i += 1
                table = [0] * 64
                for k in range(64):           # stored in zigzag order
                    if pq:
                        table[ZIGZAG[k]] = (seg[i] << 8) | seg[i + 1]
                        i += 2
                    else:
                        table[ZIGZAG[k]] = seg[i]
                        i += 1
                qt[tq] = table
        elif marker == 0xDD:                  # DRI
            restart_interval = (seg[0] << 8) | seg[1]
        elif marker == 0xEE and seg[:5] == b"Adobe" and len(seg) >= 12:
            adobe_transform = seg[11]
        elif marker == 0xDA:                  # SOS
            if not comps:
                raise JpegError("SOS before SOF")
            pos = _decode_scan(data, seg, seg_end, comps, width, height, qt, dc_tabs, ac_tabs, restart_interval)
            continue
        pos = seg_end
    if not comps or any(c.blocks is None for c in comps):
        raise JpegError("no complete image")
    return _output(comps, width, height, adobe_transform)


def _decode_scan(data, seg, seg_end, comps, width, height, qt, dc_tabs, ac_tabs, ri):
    """Decode one scan's entropy data into the components' coefficient blocks; returns the
    position just after the entropy-coded segment."""
    hmax = max(c.h for c in comps)
    vmax = max(c.v for c in comps)
    mcux = _ceil_div(width, 8 * hmax)
    mcuy = _ceil_div(height, 8 * vmax)
    for c in comps:
        if c.blocks is None:
            c.bw, c.bh = mcux * c.h, mcuy * c.v
            c.blocks = [None] * (c.bw * c.bh)
    ns = seg[0]
    scan = []
    for i in range(ns):
        cid, tabs = seg[1 + 2 * i], seg[2 + 2 * i]
        comp = next((c for c in comps if c.cid == cid), None)
        if comp is None:
            raise JpegError("scan names unknown component %d" % cid)
        if comp.quant is None:
            comp.quant = qt[comp.tq]
        scan.append((comp, dc_tabs[tabs >> 4], ac_tabs[tabs & 15]))
    ss, se, ahal = seg[1 + 2 * ns], seg[2 + 2 * ns], seg[3 + 2 * ns]
    if (ss, se, ahal) != (0, 63, 0):
        raise JpegError("not a baseline scan (Ss=%d Se=%d AhAl=%d)" % (ss, se, ahal))
    if ns == 1:
        c = scan[0][0]
        across = _ceil_div(_ceil_div(width * c.h, hmax), 8)
        down = _ceil_div(_ceil_div(height * c.v, vmax), 8)
    else:
        across, down = mcux, mcuy
    br = BitReader(data, seg_end)
    preds = [0] * ns
    for m in range(across * down):
        if ri and m and m % ri == 0:
            br.restart(m // ri - 1)
            preds = [0] * ns
        mx, my = m % across, m // across
        for si, (comp, dc_tab, ac_tab) in enumerate(scan):
            hs, vs = (1, 1) if ns == 1 else (comp.h, comp.v)
            for v in range(vs):
                for h in range(hs):
                    coefs, preds[si] = decode_block(br, dc_tab, ac_tab, preds[si])
                    comp.blocks[(my * vs + v) * comp.bw + mx * hs + h] = coefs
    return br.pos


def _output(comps, width, height, adobe_transform):
    """Dequantize + IDCT every block, upsample by replication, convert colour, crop."""
    hmax = max(c.h for c in comps)
    vmax = max(c.v for c in comps)
    planes = []
    for c in comps:
        pw = c.bw * 8
        rows = [bytearray(b"\x80" * pw) for _ in range(c.bh * 8)]
        q = c.quant
        for idx, blk in enumerate(c.blocks):
            if blk is None:
                continue
            samples = idct_islow([blk[i] * q[i] for i in range(64)])
            bx, by = (idx % c.bw) * 8, (idx // c.bw) * 8
            for r in range(8):
                rows[by + r][bx:bx + 8] = samples[8 * r:8 * r + 8]
        planes.append(rows)
    # plain upsampling: output (x, y) takes component sample (x*h // hmax, y*v // vmax)
    full = []
    for c, rows in zip(comps, planes):
        xmap = [x * c.h // hmax for x in range(width)]
        full.append([bytes(map(rows[y * c.v // vmax].__getitem__, xmap)) for y in range(height)])
    if len(comps) == 1:
        return Image(width, height, 1, b"".join(full[0]))
    is_rgb = adobe_transform == 0 or (adobe_transform is None and [c.cid for c in comps] == [82, 71, 66])
    out = bytearray()
    for yr, cbr, crr in zip(*full):
        if is_rgb:
            for i in range(width):
                out += bytes((yr[i], cbr[i], crr[i]))
            continue
        row = bytearray(3 * width)
        for i in range(width):
            y, cb, cr = yr[i], cbr[i], crr[i]
            row[3 * i] = CLAMP[y + CR_R[cr] + 256]
            row[3 * i + 1] = CLAMP[y + ((CB_G[cb] + CR_G[cr]) >> SCALEBITS) + 256]
            row[3 * i + 2] = CLAMP[y + CB_B[cb] + 256]
        out += row
    return Image(width, height, 3, bytes(out))


def main(argv):
    args = argv[1:]
    want_sha = bool(args) and args[0] == "--sha256"
    if want_sha:
        args = args[1:]
    if not args or len(args) > 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(args[0], "rb") as handle:
        pnm = decode(handle.read()).to_pnm()
    if want_sha:
        print(hashlib.sha256(pnm).hexdigest())
    elif len(args) == 2:
        with open(args[1], "wb") as handle:
            handle.write(pnm)
    else:
        sys.stdout.buffer.write(pnm)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
