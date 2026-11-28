#!/usr/bin/env python3
"""Build and compare a real Faber temporal encoder with a frozen Rust oracle."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import struct
import subprocess
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = [("v1-empty", ""), ("v1-max", "1234567"), ("v2-min", "12345678"),
         ("v2-max", "x" * 14), ("v3-min", "x" * 15), ("v3-max", "x" * 24),
         ("v4-min", "x" * 25), ("v4-max", "x" * 34), ("v5-min", "x" * 35),
         ("v5-max", "x" * 44), ("v6-min", "x" * 45), ("v6-max", "x" * 58),
         ("utf8", "Faber: café → QR")]
SMOKE = {"v1-max", "v2-min", "v3-max", "v6-max", "utf8"}


def run(command, timeout, stdin=None, check=True):
    start = time.monotonic()
    proc = subprocess.Popen([str(x) for x in command], cwd=ROOT, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        raise RuntimeError("timeout after %ss: %s" % (timeout, command[0]))
    elapsed = time.monotonic() - start
    if check and proc.returncode:
        raise RuntimeError("%s exited %s:\n%s" % (command[0], proc.returncode, stderr.decode(errors="replace")[-5000:]))
    return stdout, stderr, proc.returncode, elapsed


def parse(data):
    words = data.split()
    if not words or words[0] != b"QRSTATIC1":
        raise ValueError("missing QRSTATIC1 header")
    values = [int(word) for word in words[1:]]
    size, width, height, count = values[:4]
    if size not in (21, 25, 29, 33, 37, 41) or (width, height, count) != (size, size, 64):
        raise ValueError("unexpected dimensions")
    required = 4 + 32 + 8 + size * size + width * height * count
    if len(values) != required:
        raise ValueError("expected %s numeric fields, got %s" % (required, len(values)))
    if any(x < 0 or x > 255 for x in values[4:36]) or any(x < 0 or x >= 2**64 for x in values[36:44]):
        raise ValueError("invalid primitive range")
    if any(x not in (0, 1) for x in values[44:44 + size * size]) or any(x < 0 or x >= 2**32 for x in values[44 + size * size:]):
        raise ValueError("invalid QR or frame word")
    return {"size": size, "width": width, "height": height, "sha256": values[4:36], "prng": values[36:44],
            "qr": values[44:44 + size * size], "frames": values[44 + size * size:]}


def compare(got, want):
    if got["size"] != want["size"]:
        raise ValueError("QR size differs")
    for stage in ("sha256", "prng", "qr", "frames"):
        for index, (actual, expected) in enumerate(zip(got[stage], want[stage])):
            if actual != expected:
                where = "frame %d cell %d" % divmod(index, got["width"] * got["height"]) if stage == "frames" else "element %d" % index
                raise ValueError("%s %s: got %s, expected %s" % (stage, where, actual, expected))


def png(path, samples, width, height, scale=6):
    """Write an RGB PNG using the standard library only."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    rows = bytearray()
    for y in range(height):
        row = bytes(value for x in range(width) for value in (samples[y * width + x],) * (3 * scale))
        for _ in range(scale):
            rows.extend(b"\0" + row)
    data = b"\x89PNG\r\n\x1a\n"
    data += chunk(b"IHDR", struct.pack(">IIBBBBB", width * scale, height * scale, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path.write_bytes(data)


def artifacts(out, name, record):
    frame_bytes = struct.pack("<%dI" % len(record["frames"]), *record["frames"])
    samples = struct.unpack("<%df" % len(record["frames"]), frame_bytes)
    if not all(math.isfinite(x) for x in samples):
        raise ValueError("non-finite frame sample")
    (out / (name + ".f32")).write_bytes(frame_bytes)
    # Four white modules around the exact Faber matrix make its preview readable.
    size = record["size"]
    qr = [255] * ((size + 8) ** 2)
    for y in range(size):
        for x in range(size):
            qr[(y + 4) * (size + 8) + x + 4] = 255 * (1 - record["qr"][y * size + x])
    png(out / (name + "-qr.png"), qr, size + 8, size + 8)
    png(out / (name + "-static.png"), [round(255 * min(1, max(0, (x + 0.64) / 1.28))) for x in samples[:size * size]], size, size)
    return frame_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, default=ROOT / "target/debug/faber")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--all", action="store_true", help="all capacity boundaries, empty payload, and UTF-8")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--timeout", type=int, default=60, help="per-case seconds, max 180")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 180:
        parser.error("timeout must be 1..180 seconds")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    faber = args.faber.resolve()
    oracle = out / "oracle"
    binary = HERE / "target/debug/qr-static"
    sources = list((HERE / "src").glob("*.fab")) + list((HERE / "reference").rglob("*.rs"))
    sources += [HERE / name for name in ("run.py", "run_test.py", "faber.toml", "reference/provenance.json")]
    source_hashes = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
    receipt = {"schema": 1, "host": platform.node(), "platform": platform.platform(),
               "compiler_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "compiler_sha256": hashlib.sha256(faber.read_bytes()).hexdigest(),
               "tracked_dirty": bool(subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=ROOT)),
               "sources": source_hashes,
               "profile": "QR-sized/64/f32/noise0.42/signal0.22/threshold6", "records": [], "accepted": False}
    start = time.monotonic()
    try:
        if not args.skip_build:
            for name, command in [("oracle", ["rustc", "--edition=2024", "-O", HERE / "reference/main.rs", "-o", oracle]),
                                  ("faber", [faber, "build", HERE, "--target", "rust", "-o", out / "generated"])]:
                stdout, stderr, code, elapsed = run(command, 120, check=False)
                (out / (name + "-build.log")).write_bytes(stdout + stderr)
                receipt[name + "_build_seconds"] = elapsed
                if code:
                    raise RuntimeError("%s build failed (exit %s); see %s" % (name, code, out / (name + "-build.log")))
        receipt["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        for name, message in CASES:
            if not args.all and name not in SMOKE:
                continue
            key = "acceptance-" + name if name != "utf8" else "clé-" + "long-key-" * 10
            record = {"case": name, "message": message, "key": key, "payload_bytes": len(message.encode())}
            receipt["records"].append(record)
            expected, _, _, _ = run([oracle, "generate", message, key], args.timeout)
            actual, stderr, _, elapsed = run([binary, message, key], args.timeout)
            (out / (name + "-stderr.txt")).write_bytes(stderr)
            got, want = parse(actual), parse(expected)
            compare(got, want)
            frame_bytes = artifacts(out, name, got)
            recovered, _, _, _ = run([oracle, "decode", message, key], args.timeout, frame_bytes)
            if recovered != message.encode() + b"\n":
                raise ValueError("decoded output differs")
            _, _, wrong_exit, _ = run([oracle, "decode", message, "wrong-" + key], args.timeout, frame_bytes, False)
            if wrong_exit == 0:
                raise ValueError("wrong key recovered original payload")
            record.update(accepted=True, qr_version=(got["size"] - 17) // 4, frame_values=len(got["frames"]),
                          frame_sha256=hashlib.sha256(frame_bytes).hexdigest(), generate_seconds=elapsed,
                          exact_frames=True, cross_decoded=True, wrong_key_rejected=True)
            print("PASS %s: v%s, %s exact f32 values, Rust recovery, %.3fs" %
                  (name, record["qr_version"], record["frame_values"], elapsed), flush=True)
        _, stderr, code, _ = run([binary, "x" * 59, "oversize"], args.timeout, check=False)
        if code == 0 or b"58" not in stderr:
            raise ValueError("oversized payload did not fail with capacity diagnostic")
        receipt["oversize_rejected"] = True
        receipt["accepted"] = True
    except (RuntimeError, ValueError, OSError) as error:
        receipt["failure"] = str(error)
        print("FAIL: " + str(error), file=sys.stderr)
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - start
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    return 0 if receipt["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
