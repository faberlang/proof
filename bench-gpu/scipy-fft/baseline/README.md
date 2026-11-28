# SciPy baseline

CPython 3.12.15, NumPy 2.2.6, SciPy 1.17.0. The primary path is
`scipy.fft.fft(float64_rows, axis=-1, norm="backward", workers=1)`.
The real float64 input yields complex128 output. SciPy's production pocketfft
implementation remains enabled; BLAS configuration is recorded for provenance
but BLAS does not implement this FFT. `verify.py` records `scipy.show_config()`.

From the assigned checkout root:

```sh
uv venv --python 3.12.15 target/scipy-fft/venv
uv pip sync --python target/scipy-fft/venv/bin/python --require-hashes bench-gpu/scipy-fft/baseline/requirements.lock
```

The environment and all generated files belong under this checkout's `target/`.
The lock contains hashes for supported distribution artifacts. Regenerate only
intentionally with `uv pip compile --python-version 3.12.15 --generate-hashes`.
