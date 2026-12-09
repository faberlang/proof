# Research examples (not embedded in the manuscript)

Two verified `.fab` discovery listings produced as candidate material for
Paper 11. They are **not** part of the pinned manuscript: the published
paper (`faber 1.33.0`, 2026-12-08) embeds its own three listings from
`../examples/`, and the build's PDF round-trip gate requires every file in
`examples/` to appear verbatim in the compiled PDF. Unembedded candidates
therefore live here instead of reopening the pinned text.

Both listings were verified against the pinned `faber 1.33.0` release
binary (`faber check --deny-warnings`, `faber format --check`, and
`faber run`):

- `01_store_boundaries.fab` — saturating `<u8>` store boundaries, including
  the result difference between one combined store and two sequential
  stores. Verbatim stdout:

  ```text
  0,0,255,255
  single=255 split=205
  ```

- `02_decimal_comparison.fab` — decimal/binary (`d64`/`f64`) comparison,
  large-integer vs. rounded-float comparison, and signed division.
  Verbatim stdout:

  ```text
  binary_gt_decimal=true
  integer_gt_float=true
  q=-4 r=1
  ```
