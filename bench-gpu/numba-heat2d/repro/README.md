# Native widening defect (compiler unchanged)

`append-i32-to-int.fab` is an English-locale minimal reproduction. It checks,
but the Rust backend emits `Vec<i64>::push` with an `i32` tensor-read argument,
which rustc rejects with E0308. The heat2d program avoids this by explicitly
converting the element with `↦ int` before appending. This is a code-generation
defect, not a proposed language change; no compiler or language files were edited.

From the checkout root, stage the file under ignored target before running:

```sh
mkdir -p target/heat2d/repro-package/src
cp bench-gpu/numba-heat2d/faber/faber.toml target/heat2d/repro-package/faber.toml
cp bench-gpu/numba-heat2d/repro/append-i32-to-int.fab target/heat2d/repro-package/src/main.fab
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber check target/heat2d/repro-package
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber build target/heat2d/repro-package --target rust
```

The native failure was first observed in the extracted complete-solve package.
The compiler's emitted `(*p_output).push(l_a.index_get(...))` needs widening.

Verified native reproduction: exit 1 in 5.810 s, rustc E0308 (`expected i64, found i32`).
