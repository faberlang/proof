"""Tests for the JPEG reference. Run from this directory: python3 -m unittest test_jpeg

The proof is VectorsMatchDjpeg: every file in ../vectors decodes to exactly the PNM
bytes whose SHA-256 is in ../golden/checksums.txt (made by `djpeg -dct int -nosmooth`).
The other classes pin the integer building blocks the Faber port will mirror."""
import hashlib
import math
import os
import random
import unittest

import jpeg

HERE = os.path.dirname(os.path.abspath(__file__))
VECTORS = os.path.join(HERE, "..", "vectors")
CHECKSUMS = os.path.join(HERE, "..", "golden", "checksums.txt")


def golden():
    rows = {}
    with open(CHECKSUMS) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            digest, size, name = line.split()
            rows[name] = (digest, int(size))
    return rows


class VectorsMatchDjpeg(unittest.TestCase):
    def test_every_vector_has_a_golden_row_and_back(self):
        files = sorted(f for f in os.listdir(VECTORS) if f.endswith(".jpg"))
        self.assertEqual(files, sorted(golden()))
        self.assertGreaterEqual(len(files), 20)

    def test_vectors_are_baseline_sequential(self):
        for name in golden():
            with open(os.path.join(VECTORS, name), "rb") as handle:
                data = handle.read()
            self.assertIn(b"\xff\xc0", data, name)             # SOF0
            for other in (b"\xff\xc1", b"\xff\xc2"):            # not extended / progressive
                self.assertNotIn(other + b"\x00\x11\x08", data, name)

    def test_decode_matches_checksum(self):
        for name, (digest, size) in sorted(golden().items()):
            with self.subTest(vector=name):
                with open(os.path.join(VECTORS, name), "rb") as handle:
                    pnm = jpeg.decode(handle.read()).to_pnm()
                self.assertEqual(len(pnm), size)
                self.assertEqual(hashlib.sha256(pnm).hexdigest(), digest)


def idct_no_shortcuts(block):
    """jpeg.idct_islow without the all-zero column/row shortcuts: the general path only."""
    ws = [0] * 64
    for c in range(8):
        out = jpeg._idct_1d(*block[c::8])
        for r in range(8):
            ws[c + 8 * r] = (out[r] + 1024) >> 11
    res = []
    for r in range(8):
        out = jpeg._idct_1d(*ws[8 * r:8 * r + 8])
        res += [jpeg.POST_IDCT[((v + (1 << 17)) >> 18) & 1023] for v in out]
    return bytes(res)


def idct_float(block):
    out = []
    for y in range(8):
        for x in range(8):
            s = 0.0
            for v in range(8):
                for u in range(8):
                    cu = math.sqrt(0.5) if u == 0 else 1.0
                    cv = math.sqrt(0.5) if v == 0 else 1.0
                    s += cu * cv * block[v * 8 + u] * math.cos((2 * x + 1) * u * math.pi / 16) * math.cos((2 * y + 1) * v * math.pi / 16)
            out.append(min(255, max(0, int(math.floor(s / 4 + 128 + 0.5)))))
    return out


class Idct(unittest.TestCase):
    def test_constants_are_fix_13_and_16(self):
        for name in dir(jpeg):
            if name.startswith("FIX_") and name.count("_") == 2 and name.split("_")[1] in ("0", "1", "2", "3"):
                value = float("%s.%s" % (name.split("_")[1], name.split("_")[2]))
                shift = 16 if name in ("FIX_1_40200", "FIX_1_77200", "FIX_0_71414", "FIX_0_34414") else 13
                self.assertEqual(getattr(jpeg, name), int(value * (1 << shift) + 0.5), name)

    def test_dc_only_block_is_flat(self):
        for dc in (-1024, -8, 0, 8, 100, 1016):
            out = jpeg.idct_islow([dc] + [0] * 63)
            self.assertEqual(set(out), {min(255, max(0, 128 + (((dc << 2) + 16) >> 5)))})

    def test_shortcuts_equal_general_path(self):
        rng = random.Random(1)
        for _ in range(300):
            block = [0] * 64
            for k in rng.sample(range(64), rng.choice((1, 2, 3, 8, 20, 64))):
                block[k] = rng.randint(-1024, 1023)
            self.assertEqual(bytes(jpeg.idct_islow(block)), idct_no_shortcuts(block))

    def test_close_to_float_idct(self):
        rng = random.Random(2)
        for _ in range(20):
            block = [rng.randint(-200, 200) if rng.random() < 0.4 else 0 for _ in range(64)]
            ours, ref = jpeg.idct_islow(block), idct_float(block)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(ours, ref)), 1)

    def test_floor_not_truncate_on_negative(self):
        # a lone negative DC: -3 / 8 + 128 = 127.625 -> flooring descale gives 127 via (x + 16) >> 5
        self.assertEqual(set(jpeg.idct_islow([-3] + [0] * 63)), {128 + ((-3 * 4 + 16) >> 5)})
        self.assertEqual(set(jpeg.idct_islow([-5] + [0] * 63)), {128 + ((-5 * 4 + 16) >> 5)})

    def test_range_limit_clamps(self):
        self.assertEqual(jpeg.idct_islow([2040] + [0] * 63)[0], 255)
        self.assertEqual(jpeg.idct_islow([-2040] + [0] * 63)[0], 0)
        self.assertEqual(jpeg.POST_IDCT[(-128) & 1023], 0)
        self.assertEqual(jpeg.POST_IDCT[(-129) & 1023], 0)
        self.assertEqual(jpeg.POST_IDCT[127], 255)
        self.assertEqual(jpeg.POST_IDCT[128], 255)


class ColourTables(unittest.TestCase):
    def test_known_entries(self):
        self.assertEqual(jpeg.CR_R[128], 0)
        self.assertEqual(jpeg.CB_B[128], 0)
        self.assertEqual(jpeg.CR_G[128], 0)
        self.assertEqual(jpeg.CB_G[128], 32768)
        self.assertEqual(jpeg.CR_R[255], (91881 * 127 + 32768) >> 16)
        self.assertEqual(jpeg.CR_R[0], (91881 * -128 + 32768) >> 16)          # floor, not truncation
        self.assertEqual(jpeg.CR_R[0], -179)
        self.assertEqual(jpeg.CB_B[255], 225)

    def test_clamp_covers_the_reachable_range(self):
        lo = min(jpeg.CR_R + jpeg.CB_B)
        hi = max(jpeg.CR_R + jpeg.CB_B)
        self.assertGreaterEqual(lo, -256)
        self.assertLessEqual(hi, 255)
        g = [(jpeg.CB_G[cb] + jpeg.CR_G[cr]) >> 16 for cb in (0, 255) for cr in (0, 255)]
        self.assertGreaterEqual(min(g), -256)
        self.assertLessEqual(max(g), 255)


class Entropy(unittest.TestCase):
    def test_receive_extend(self):
        for t, raw, want in ((1, 0, -1), (1, 1, 1), (2, 0, -3), (2, 1, -2), (2, 2, 2), (3, 3, -4), (3, 4, 4), (11, 0, -2047)):
            br = jpeg.BitReader(bytes([0]), 0)
            br.cur, br.cnt = raw, t
            self.assertEqual(jpeg.receive_extend(br, t), want)

    def test_byte_stuffing(self):
        br = jpeg.BitReader(b"\xff\x00\x0f", 0)
        self.assertEqual(br.bits(8), 0xFF)
        self.assertEqual(br.bits(8), 0x0F)

    def test_marker_stops_the_reader(self):
        br = jpeg.BitReader(b"\xa5\xff\xd9", 0)
        self.assertEqual(br.bits(8), 0xA5)
        with self.assertRaises(jpeg.JpegError):
            br.bit()

    def test_restart_consumes_marker(self):
        br = jpeg.BitReader(b"\xa5\xff\xd3\x80", 0)
        br.bits(3)
        br.restart(3)
        self.assertEqual(br.bits(8), 0x80)
        br = jpeg.BitReader(b"\xa5\xff\xd1\x80", 0)
        with self.assertRaises(jpeg.JpegError):
            br.restart(2)

    def test_canonical_codes(self):
        # lengths 2,2,3: codes 00, 01, 100
        table = jpeg.HuffTable([0, 2, 1] + [0] * 13, [10, 20, 30])
        br = jpeg.BitReader(bytes([0b00011000]), 0)
        self.assertEqual([table.decode(br) for _ in range(3)], [10, 20, 30])


class Rejections(unittest.TestCase):
    def test_not_a_jpeg(self):
        with self.assertRaises(jpeg.JpegError):
            jpeg.decode(b"nope")

    def test_progressive_is_refused(self):
        with self.assertRaises(jpeg.JpegError):
            jpeg.decode(b"\xff\xd8\xff\xc2\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xd9")


if __name__ == "__main__":
    unittest.main()
