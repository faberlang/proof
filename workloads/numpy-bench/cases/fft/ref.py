"""fft: a forward FFT of 2^20 complex values (f32 real and imaginary parts, each uniform in [-1, 1)).
Expected NOT to favour Faber: np.fft is pocketfft (mixed radix, cache-blocked, SIMD).  Output: the
real and imaginary parts (f32).  Reference: pocketfft on the same inputs in complex128.
Tolerance.  The elementwise repo tolerance (1e-6) cannot hold for any f32 FFT of this size (the outputs
have rms magnitude sqrt(N) * 0.816 = 836 and f32 FFT error is of order eps * log2(N) relative to that
rms, i.e. up to a few 1e-4 absolute), so TOL.atol is a documented bound: 1e-5 of the rms output
magnitude, 8.4e-3, about ten times the eps * log2(N) = 1.2e-6 relative error expected of a radix-2 f32
FFT; rtol stays 1e-6."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "fft"
FULL = dict(n=1 << 20)
SANITY = dict(n=4096)
FABER_REWRITE = {}                       # the sanity source is regenerated: see sanity_source
FABER_TAGS = {"SR": "re", "SI": "im"}
FILES = ["re", "im", "twr", "twi"]


def sanity_source(path, text):
    """The Faber source for the short runner sanity run (n = 4096): the generator at log2 size 12."""
    if "faber-clif" in path or "stage_0" not in text:
        return text.replace("1048576", "4096").replace("const int LG = 20", "const int LG = 12")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gen
    return gen.make(12)
PY_REPS = 5
TOL = dict(atol=1e-5 * 836.0, rtol=1e-6)


def inputs(n):
    """re, im: the signal.  twr, twi: the twiddle table cos(2 pi k / n), -sin(2 pi k / n) for k < n / 2
    (plan data, like pocketfft's; the Faber device variant reads it from a file, the list variants
    compute it in the program, all untimed)."""
    k = np.arange(n // 2, dtype=np.float64) * (2.0 * np.pi / n)
    return {"re": C.uniform(n, 81, 0), "im": C.uniform(n, 82, 0),
            "twr": np.cos(k).astype(np.float32), "twi": (-np.sin(k)).astype(np.float32)}


def _z(inp):
    return (inp["re"] + np.complex64(1j) * inp["im"]).astype(np.complex64)


def natural(inp):
    z = inp.get("_z")
    if z is None:
        z = inp["_z"] = _z(inp)
    y = np.fft.fft(z)
    return {"re": y.real, "im": y.imag}


def reference64(inp):
    y = np.fft.fft(inp["re"].astype(np.float64) + 1j * inp["im"].astype(np.float64))
    return {"re": y.real.copy(), "im": y.imag.copy()}
