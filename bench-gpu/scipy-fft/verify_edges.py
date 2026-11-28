"""Small direct-DFT checks for the packed-real FFT implementation."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench-gpu/scipy-fft"))
from check import check, direct_dft, parse_faber

TRIAL = ROOT / "target/scipy-fft/verify-edges"
PACKAGE = ROOT / "bench-gpu/scipy-fft/faber"
COMPILER = ROOT / "target/debug/faber"
NATIVE = ROOT / "target/scipy-fft/package/target/release/perf-scipy-fft"


def run(command):
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                            check=True, timeout=10)
    return result.stdout


def main():
    TRIAL.mkdir(exist_ok=True)
    for n in (1, 2, 4, 8, 16, 32, 64):
        rows = [
            [((-1) ** j) * (j + 1) / 8.0 for j in range(n)],
            [((3 * j + 1) % 7 - 3) / 4.0 for j in range(n)],
            [0.5 if j % 2 else -0.25 for j in range(n)],
        ]
        expected = direct_dft(rows)
        input_path = TRIAL / f"direct-n{n}.input"
        input_path.write_text("\n".join(map(str, [len(rows), n] + [x for row in rows for x in row])) + "\n")
        commands = {
            "runner": [COMPILER, "run", PACKAGE, "--", input_path],
            "native": [NATIVE, input_path],
        }
        for backend, command in commands.items():
            output = run(list(map(str, command)))
            actual = parse_faber(output, len(rows), n)
            error = check(actual, expected, rows)
            (TRIAL / f"direct-n{n}.{backend}.csv").write_text(output)
            print(f"PASS n={n} backend={backend} max_abs_error={error:.3g}")


if __name__ == "__main__":
    main()
