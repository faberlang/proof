#!/usr/bin/env python3
"""Measure saved FFV1 outcomes for five individual QTV1 frame mutations."""
import argparse
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time

import video

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRAME_BYTES = video.PROFILE[0] * video.PROFILE[1]
FIXTURE_BYTES = bytes((index * 73 + 19) % 256 for index in range(241))
SENTINEL = b"frame-mutation refusal must preserve this destination\n"
CASE_SPECS = {
    "remove_one": {"operation": "remove", "indices": [20]},
    "append_one": {"operation": "append", "indices": [127], "insert_at": 128},
    "swap_adjacent": {"operation": "swap", "indices": [20, 21]},
    "replace_one": {"operation": "replace", "indices": [20, 21]},
    "constant_gray": {"operation": "gray", "indices": [20], "value": 128},
}
# Explicit measured regression expectations: frame-count changes stop in the
# adapter; each count-preserving mutation is repaired exactly by both decoders.
EXPECTED_OUTCOMES = {
    "remove_one": "adapter_frame_count_refusal",
    "append_one": "adapter_frame_count_refusal",
    "swap_adjacent": "recovered_exact",
    "replace_one": "recovered_exact",
    "constant_gray": "recovered_exact",
}


def mutate_gray(samples, width, height, name):
    """Apply a deterministic frame operation to persisted q8 grayscale samples."""
    if name not in CASE_SPECS:
        raise ValueError("unknown frame mutation: " + name)
    frame_bytes = width * height
    if frame_bytes <= 0 or len(samples) % frame_bytes:
        raise ValueError("grayscale samples are not a whole number of frames")
    frames = [samples[start:start + frame_bytes] for start in range(0, len(samples), frame_bytes)]
    spec = CASE_SPECS[name]
    operation, indices = spec["operation"], spec["indices"]
    if operation == "remove":
        index, = indices
        if index >= len(frames):
            raise ValueError("remove index is outside the carrier")
        del frames[index]
    elif operation == "append":
        source, = indices
        if source >= len(frames):
            raise ValueError("append source index is outside the carrier")
        frames.append(frames[source])
    elif operation == "swap":
        left, right = indices
        if right != left + 1 or left // 64 != right // 64 or right >= len(frames):
            raise ValueError("swap must name adjacent frames in one window")
        frames[left], frames[right] = frames[right], frames[left]
    elif operation == "replace":
        target, source = indices
        if target >= len(frames) or source >= len(frames) or target == source:
            raise ValueError("replacement indices must name distinct carrier frames")
        frames[target] = frames[source]
    else:
        index, = indices
        if index >= len(frames):
            raise ValueError("gray index is outside the carrier")
        frames[index] = bytes([spec["value"]]) * frame_bytes
    return b"".join(frames)


def outcome_problems(records, expected, positive_control=None):
    """Return regression violations; an unset or surprising result never passes."""
    problems = []
    if set(records) != set(CASE_SPECS):
        return ["receipt does not contain exactly the five frame mutations"]
    positive = (positive_control or {}).get("native", {})
    for name in CASE_SPECS:
        record = records[name]
        wanted = expected.get(name)
        if wanted is None:
            problems.append(name + ": no explicit measured regression expectation")
            continue
        for implementation in ("native",) if name in ("remove_one", "append_one") else ("native", "oracle"):
            outcome = record.get(implementation, {})
            if outcome.get("outcome") not in ("recovered_exact", "refused_child_exit",
                                                "adapter_frame_count_refusal"):
                problems.append("%s: invalid %s outcome" % (name, implementation))
                continue
            if outcome.get("outcome") == "recovered_exact":
                if (outcome.get("bytes") != positive.get("bytes") or
                        outcome.get("sha256") != positive.get("sha256") or
                        outcome.get("return_status") != 0):
                    problems.append("%s: %s exact-recovery receipt differs from positive control" %
                                    (name, implementation))
            else:
                required_stage = "carrier-validation" if outcome["outcome"] == "adapter_frame_count_refusal" else implementation + "-decode"
                required_category = "adapter_validation" if outcome["outcome"] == "adapter_frame_count_refusal" else "child_exit"
                status_ok = (outcome.get("return_status") == 0 if required_category == "adapter_validation"
                             else isinstance(outcome.get("return_status"), int) and outcome["return_status"] > 0)
                if (outcome.get("stage") != required_stage or outcome.get("category") != required_category or
                        not status_ok or not isinstance(outcome.get("argv"), list) or
                        not outcome.get("argv") or not outcome.get("log")):
                    problems.append("%s: %s refusal lacks attributable structured evidence" %
                                    (name, implementation))
        if record.get("native", {}).get("outcome") != wanted:
            problems.append("%s: native outcome %r, expected %r" %
                            (name, record.get("native", {}).get("outcome"), wanted))
        if name in ("remove_one", "append_one"):
            evidence = record.get("native", {})
            if (wanted != "adapter_frame_count_refusal" or
                    evidence.get("stage") != "carrier-validation" or
                    evidence.get("category") != "adapter_validation" or
                    "carrier frame count" not in evidence.get("detail", "")):
                problems.append(name + ": did not reach adapter frame-count refusal")
        else:
            if record.get("oracle", {}).get("outcome") != wanted:
                problems.append("%s: donor outcome %r does not match %r" %
                                (name, record.get("oracle", {}).get("outcome"), wanted))
            if not record.get("cross_decode_match"):
                problems.append(name + ": native/donor outcomes do not cross-check")
    return problems


def mark_accepted(receipt, expected):
    problems = outcome_problems(receipt.get("cases", {}), expected,
                                receipt.get("positive_control", {}))
    receipt["regression_problems"] = problems
    receipt["accepted"] = not problems
    return not problems


def frame_sha(samples):
    import hashlib
    return hashlib.sha256(samples).hexdigest()


def evidence_for(error, runner):
    if isinstance(error, video.AdapterValidationError):
        evidence = error.evidence()
        evidence["argv"] = getattr(runner, "last_argv", None)
        evidence["return_status"] = getattr(runner, "last_status", None)
        evidence["detail"] = str(error)
    elif isinstance(error, video.ChildFailure):
        evidence = error.evidence()
        evidence["detail"] = str(error)
    else:
        raise error
    evidence["log"] = evidence.get("log") or getattr(runner, "last_log", None)
    if evidence["log"]:
        log_path = runner.out / evidence["log"]
        evidence["log_text"] = log_path.read_text(errors="replace")
    return evidence


def success_record(output, original, stage, runner):
    actual = output.read_bytes()
    if actual != original:
        raise ValueError("%s recovered bytes differ from the positive control" % stage)
    return {"outcome": "recovered_exact", "bytes": len(actual),
            "sha256": frame_sha(actual), "stage": stage,
            "return_status": 0, "log": runner.last_log}


def native_attempt(carrier, key, output, binary, runner, original, allow_refusal=False):
    output.write_bytes(SENTINEL)
    try:
        video.decode(carrier, key, output, binary, runner)
    except (video.AdapterValidationError, video.ChildFailure) as error:
        evidence = evidence_for(error, runner)
        if output.read_bytes() != SENTINEL:
            raise video.RejectionMismatchError("native decoder changed sentinel destination on refusal", evidence)
        if isinstance(error, video.AdapterValidationError):
            allowed = (allow_refusal and evidence["stage"] == "carrier-validation" and
                       evidence["category"] == "adapter_validation" and
                       "carrier frame count" in evidence["detail"])
            if not allowed:
                raise video.RejectionMismatchError("unexpected native adapter refusal", evidence)
            evidence["outcome"] = "adapter_frame_count_refusal"
        else:
            allowed = (allow_refusal and evidence["stage"] == "native-decode" and
                       evidence["category"] == "child_exit" and
                       isinstance(evidence["return_status"], int) and evidence["return_status"] > 0)
            if not allowed:
                raise video.RejectionMismatchError("native failure is not an attributable decoder refusal", evidence)
            evidence["outcome"] = "refused_child_exit"
        return evidence
    return success_record(output, original, "native-decode", runner)


def oracle_attempt(wire, key, output, oracle, runner, original):
    output.write_bytes(SENTINEL)
    command = [oracle, "decode", wire, key, output]
    _, status = runner.run("oracle-decode", command, check=False)
    if status < 0:
        raise video.ChildFailure("oracle-decode", runner.last_argv, status, runner.last_log, "child_signal")
    if status > 0:
        if output.read_bytes() != SENTINEL:
            raise video.RejectionMismatchError("donor changed sentinel destination on refusal")
        evidence = {"outcome": "refused_child_exit", "stage": "oracle-decode",
                    "category": "child_exit", "argv": runner.last_argv,
                    "return_status": status, "log": runner.last_log,
                    "detail": "frozen donor refused the saved QTV1 samples"}
        evidence["log_text"] = (runner.out / runner.last_log).read_text(errors="replace")
        return evidence
    return success_record(output, original, "oracle-decode", runner)


def carrier_metadata(carrier, runner):
    output, _ = runner.run("carrier-metadata", ["ffprobe", "-v", "error", "-show_format",
                                                  "-of", "json", carrier])
    data = json.loads(output)
    tags = data.get("format", {}).get("tags", {})
    encoded = {str(key).upper(): value for key, value in tags.items()}["QTV1"]
    return bytes.fromhex(encoded)


def verify_saved_carrier(name, carrier, expected_gray, header, expected_count, runner):
    if carrier_metadata(carrier, runner) != header:
        raise ValueError(name + ": QTV1 metadata changed during frame mutation")
    extracted = runner.out / (name + "-roundtrip.qtv")
    try:
        video.demux(carrier, extracted, runner)
    except video.AdapterValidationError as error:
        if expected_count == 128:
            raise
        evidence = evidence_for(error, runner)
        gray_path = extracted.with_suffix(".gray")
        decoded = gray_path.read_bytes()
        gray_path.unlink()
        if ("carrier frame count" not in str(error) or len(decoded) != expected_count * FRAME_BYTES or
                decoded != expected_gray):
            raise ValueError(name + ": saved carrier did not preserve the expected changed frame count") from error
        evidence.update(actual_frames=len(decoded) // FRAME_BYTES,
                        expected_frames=expected_count, decoded_gray_sha256=frame_sha(decoded))
        return evidence
    if expected_count != 128:
        raise ValueError(name + ": frame-count mutation escaped adapter validation")
    roundtrip_gray = runner.out / (name + "-roundtrip.gray")
    video.quantize(extracted, roundtrip_gray)
    decoded = roundtrip_gray.read_bytes()
    roundtrip_gray.unlink()
    if decoded != expected_gray or len(decoded) != expected_count * FRAME_BYTES:
        raise ValueError(name + ": FFV1 round-trip changed grayscale frames")
    got_header, info = video.validate_wire(extracted)
    if got_header != header or info["frames"] != expected_count:
        raise ValueError(name + ": saved carrier metadata or count differs")
    return {"stage": "carrier-roundtrip", "category": "validated",
            "return_status": 0, "log": runner.last_log,
            "actual_frames": len(decoded) // FRAME_BYTES,
            "expected_frames": expected_count, "decoded_gray_sha256": frame_sha(decoded)}


def make_fixture(args, binary, oracle, runner, receipt):
    source = runner.out / "fixture.bin"
    source.write_bytes(FIXTURE_BYTES)
    carrier = runner.out / "positive-control.mkv"
    wire, info = video.encode(source, "frame-mutations-fixed-key", carrier, binary, runner)
    if info["blocks"] != 2 or info["frames"] != 128:
        raise ValueError("deterministic fixture did not produce two 64-frame windows")
    donor_wire = runner.out / "donor-encoded.qtv"
    runner.run("oracle-encode", [oracle, "encode", source, "frame-mutations-fixed-key", donor_wire])
    if wire.read_bytes() != donor_wire.read_bytes():
        raise ValueError("native and frozen donor QTV1 fixture bytes differ")
    header, _ = video.validate_wire(wire)
    decoded_wire = runner.out / "positive-control-roundtrip.qtv"
    video.demux(carrier, decoded_wire, runner)
    decoded_header, decoded_info = video.validate_wire(decoded_wire)
    gray = runner.out / "positive-control-decoded.gray"
    video.quantize(decoded_wire, gray)
    if decoded_header != header or decoded_info["frames"] != 128:
        raise ValueError("positive carrier changed its QTV1 header or frame count")
    receipt["fixture"] = {"bytes": len(FIXTURE_BYTES), "sha256": frame_sha(FIXTURE_BYTES),
                          "source": "deterministic 241-byte binary fixture",
                          "profile_windows": info["blocks"], "frames": info["frames"],
                          "header_hex": header.hex(), "native_wire_sha256": video.sha(wire),
                          "donor_wire_sha256": video.sha(donor_wire),
                          "carrier_bytes": carrier.stat().st_size,
                          "carrier_sha256": video.sha(carrier),
                          "decoded_gray_sha256": frame_sha(gray.read_bytes()),
                          "exact_native_donor_wire": True}
    receipt["positive_control"] = {
        "native": native_attempt(carrier, "frame-mutations-fixed-key", runner.out / "positive-native.bin",
                                  binary, runner, FIXTURE_BYTES),
        "oracle": oracle_attempt(decoded_wire, "frame-mutations-fixed-key",
                                 runner.out / "positive-oracle.bin", oracle, runner, FIXTURE_BYTES),
    }
    for name in ("native", "oracle"):
        if receipt["positive_control"][name]["outcome"] != "recovered_exact":
            raise ValueError("unmodified positive control failed")
    return carrier, header, gray.read_bytes(), decoded_wire


def mux_gray(gray, header, carrier, runner):
    """Losslessly envelope arbitrary-length q8 frames without rewriting QTV1 metadata."""
    runner.run("mux-mutated-gray", ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
                                    "-pixel_format", "gray", "-video_size", "%sx%s" % video.PROFILE[:2],
                                    "-framerate", "24", "-i", gray, "-an", "-c:v", "ffv1",
                                    "-level", "3", "-pix_fmt", "gray", "-metadata",
                                    "QTV1=" + header.hex(), "-f", "matroska", carrier])


def run_cases(carrier, header, gray, binary, oracle, runner, receipt):
    receipt["cases"] = {}
    for name, spec in CASE_SPECS.items():
        mutated = mutate_gray(gray, video.PROFILE[0], video.PROFILE[1], name)
        expected_count = len(mutated) // FRAME_BYTES
        nominal_count = 127 if name == "remove_one" else 129 if name == "append_one" else 128
        if expected_count != nominal_count:
            raise ValueError(name + ": mutation construction produced an incorrect frame count")
        case_gray = runner.out / (name + ".gray")
        case_gray.write_bytes(mutated)
        changed_carrier = runner.out / (name + ".mkv")
        if expected_count == 128:
            mutated_wire = runner.out / (name + ".qtv")
            video.dequantize(case_gray, mutated_wire, header)
            # Confirm persisted grayscale samples survive the QTV1 q8 conversion exactly.
            check_gray = runner.out / (name + "-q8-check.gray")
            video.quantize(mutated_wire, check_gray)
            if check_gray.read_bytes() != mutated:
                raise ValueError(name + ": QTV1 conversion changed mutated grayscale samples")
            check_gray.unlink()
            video.mux(mutated_wire, changed_carrier, runner)
            wire_hash = video.sha(mutated_wire)
        else:
            # A frame-count mutation cannot be represented as a valid QTV1 sample
            # buffer while its frame-count metadata remains unchanged. Mux the
            # mutated q8 frames directly and retain exactly the original header.
            mux_gray(case_gray, header, changed_carrier, runner)
            wire_hash = None
        validated = verify_saved_carrier(name, changed_carrier, mutated, header, expected_count, runner)
        item = {"operation": spec["operation"], "indices": spec["indices"],
                "insert_at": spec.get("insert_at"), "gray_value": spec.get("value"),
                "original_frames": 128, "mutated_frames": expected_count,
                "original_gray_sha256": frame_sha(gray), "mutated_gray_sha256": frame_sha(mutated),
                "carrier_bytes": changed_carrier.stat().st_size,
                "carrier_sha256": video.sha(changed_carrier), "wire_sha256": wire_hash,
                "carrier_validation": validated}
        item["native"] = native_attempt(changed_carrier, "frame-mutations-fixed-key",
                                        runner.out / (name + "-native.bin"), binary, runner,
                                        FIXTURE_BYTES, allow_refusal=True)
        if name not in ("remove_one", "append_one"):
            extracted = runner.out / (name + "-oracle-input.qtv")
            video.demux(changed_carrier, extracted, runner)
            extracted_header, extracted_info = video.validate_wire(extracted)
            extracted_gray = runner.out / (name + "-oracle-input.gray")
            video.quantize(extracted, extracted_gray)
            if (extracted_header != header or extracted_info["frames"] != 128 or
                    extracted_gray.read_bytes() != mutated):
                raise ValueError(name + ": donor input differs from persisted mutated carrier")
            extracted_gray.unlink()
            item["oracle"] = oracle_attempt(extracted, "frame-mutations-fixed-key",
                                            runner.out / (name + "-oracle.bin"), oracle, runner,
                                            FIXTURE_BYTES)
            item["cross_decode_match"] = item["native"]["outcome"] == item["oracle"]["outcome"]
        else:
            item["oracle"] = None
            item["cross_decode_match"] = None
        receipt["cases"][name] = item
        print("OBSERVE %s: native=%s%s" %
              (name, item["native"]["outcome"],
               " donor=" + item["oracle"]["outcome"] if item["oracle"] else ""), flush=True)


def source_hashes():
    paths = list((HERE / "src").glob("*.fab")) + list((HERE / "reference").rglob("*.rs"))
    paths += [HERE / name for name in ("video.py", "video_test.py", "frame_mutations.py",
                                       "frame_mutations_test.py", "reference/provenance.json")]
    return {str(path.relative_to(HERE)): video.sha(path) for path in sorted(paths)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "out/frame-mutations")
    parser.add_argument("--faber", type=Path, default=ROOT / "target/debug/faber")
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_dir = out / ("run-%d" % time.time_ns())
    run_dir.mkdir()
    if args.skip_build:
        previous = sorted(out.glob("run-*/qr-static-video"))
        if previous:
            shutil.copy2(previous[-1], run_dir / "qr-static-video")
    runner = video.Runner(run_dir)
    receipt = {"schema": 1, "mode": "individual-frame-mutations", "accepted": False,
               "host": platform.node(), "platform": platform.platform(),
               "compiler_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "tracked_dirty": bool(subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=ROOT)),
               "profile": {"dimensions": list(video.PROFILE[:2]), "qr_version": video.PROFILE[2],
                           "frames_per_window": 64,
                           "windows": 2, "parameters": list(video.PARAMETERS), "fps": 24,
                           "metadata_unchanged": True},
               "mutations": CASE_SPECS, "sources": source_hashes(),
               "artifacts_directory": run_dir.name,
               "adapter_sha256": video.sha(HERE / "video.py"), "cases": {}}
    start = time.monotonic()
    try:
        faber = args.faber.resolve()
        receipt["compiler_sha256"] = video.sha(faber)
        binary = video.build(args, runner)
        receipt["native_binary_sha256"] = video.sha(binary)
        oracle = args.oracle.resolve() if args.oracle else runner.out / "tiled-oracle"
        if not args.oracle:
            runner.run("oracle-build", ["rustc", "--edition=2024", "-O",
                                         HERE / "reference/tiled_main.rs", "-o", oracle], timeout=120)
        if not oracle.is_file():
            raise ValueError("selected frozen donor executable does not exist")
        receipt["oracle_binary_sha256"] = video.sha(oracle)
        carrier, header, gray, _ = make_fixture(args, binary, oracle, runner, receipt)
        run_cases(carrier, header, gray, binary, oracle, runner, receipt)
        mark_accepted(receipt, EXPECTED_OUTCOMES)
        if not receipt["accepted"]:
            receipt["failure"] = "measured outcomes differ from explicit regression expectations"
            print("FAIL: " + receipt["failure"], file=sys.stderr)
        else:
            print("PASS: all five saved-carrier outcomes match explicit expectations", flush=True)
    except Exception as error:
        receipt["failure"] = str(error)
        evidence = getattr(error, "evidence", None)
        if callable(evidence):
            receipt["failure_evidence"] = evidence()
        elif evidence is not None:
            receipt["failure_evidence"] = evidence
        elif hasattr(error, "stage") and hasattr(error, "category"):
            receipt["failure_evidence"] = {"stage": error.stage,
                                           "category": error.category,
                                           "argv": getattr(error, "argv", None),
                                           "return_status": getattr(error, "return_status", None),
                                           "log": getattr(error, "log", None)}
        print("FAIL: " + str(error), file=sys.stderr)
    finally:
        receipt["timings"] = runner.timings
        receipt["elapsed_seconds"] = time.monotonic() - start
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if receipt["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
