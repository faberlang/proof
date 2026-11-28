"""fft routes: np.fft.fft on complex64 (pocketfft, the expert and the natural form), the same on
complex128 input (what a user who writes plain Python complex gets), scipy.fft (pocketfft, complex64)
and np.fft.fft with the work arrays reused where it can."""
import numpy as np
import scipy.fft as sfft

BASELINES = {"": ("numpy", "numpy")}


def prepare(inp):
    inp["_z"] = (inp["re"] + np.complex64(1j) * inp["im"]).astype(np.complex64)
    inp["_z128"] = inp["_z"].astype(np.complex128)


def variants(inp):
    z, z128 = inp["_z"], inp["_z128"]

    def f128():
        y = np.fft.fft(z128)
        return {"re": y.real, "im": y.imag}

    def sf():
        y = sfft.fft(z)
        return {"re": y.real, "im": y.imag}

    def sf_workers():
        y = sfft.fft(z, workers=-1)
        return {"re": y.real, "im": y.imag}

    return {"numpy-c128": ("", f128), "scipy-fft": ("", sf), "scipy-fft-workers": ("", sf_workers)}
