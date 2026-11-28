# Provenance & Licensing (`bench-gpu/`)

All Faber scenario implementations (`*.fab`, `faber.toml`, `case.toml`, `perf.toml`) and Python/Rust/MLX/PyTorch/Numba/NumPy/SciPy baseline adapters in `bench-gpu/` were authored for the Faber project and are dual-licensed under the repository's [Apache License, Version 2.0](../LICENSE-APACHE) or [MIT License](../LICENSE-MIT).

External libraries invoked by the baseline and twin scripts (`numba`, `numpy`, `scipy`, `mlx`, `torch`, `llvmlite`) are used strictly as runtime dependencies installed in the user's Python environment (see `env/` and each scenario's `requirements.txt`), not vendored into this repository.
