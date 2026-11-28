# Open compiler issue: wrapping index checks but does not lower to MIR

On origin/main b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b, run:

```
target/debug/faber check bench-gpu/scipy-fft/issues/wrapping-index-repro.fab
target/debug/faber check --lower bench-gpu/scipy-fft/issues/wrapping-index-repro.fab
```

The first checks, while the second reports `invalid MIR: array index is not
numerus`. Native Rust emission accepts the index. No compiler/language change
is implemented here. Scenario workaround: convert each bounded wrapping index
with `↦ int` before using it as an array subscript. Signed width is unchanged,
so Rust optimizes the conversion away; the interpreter receives a numeric index.
Follow-up owner: MIR lowering/compiler maintainers, subject to operator review.
