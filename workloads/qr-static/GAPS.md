# QR-static findings

## Fixed during the MVP

| Finding | Reproduction | Fix and proof |
| --- | --- | --- |
| Imported `mut` arguments were omitted by mutation censuses, producing false WARN013 and read-only Rust locals | `probes/imported_mut.fab` + `imported_mut_lib.fab` | `aeb18ce005`; focused package regression red then green; full native MVP builds |
| Raw-bit shift blocks composed with OR in Rust tail position were not parenthesized, yielding E0308 | SHA-256 and PRNG rotate helpers in this application | `d720f2eb3b`; regression compiles and runs all four raw-bit widths; 19 bit-emission tests passed |
| Structural record string-field reads moved the field on repeated imported calls, yielding E0382 | `probes/string_field.fab` + `string_field_lib.fab` | `f06624faa4`; focused package regression red then green; native CLI key reuse works |
| Formatter lost package/import context for relative file inputs and its AST-built imported callable snapshot dropped access markers on parameter types | `faber format --check src/main.fab` in a package with a sibling `mut` function | Formatter now resolves file context before re-emission; exported parameter snapshots retain `de`/`in`/`own`/`copy` type markers. Focused CLI regression covers valid mutable calls plus continued read-only refusal. |

## Formatter import-context repair

Relative paths such as `src/main.fab` are now made absolute for formatter
package/import discovery. The AST-built file interface also preserves the
access marker carried by each parameter's type expression, so an imported
`mut` signature is not mistaken for a read-only one. This complete parameter
context is opt-in for re-emission: `format` enables it, while file-at-a-time
`convert` retains its existing imported-kernel refusal rather than changing
that separate behavior. The language surface and its marker rules are unchanged.

Focused proof:

```sh
cargo test -p faber format_test::format_cli_formats_valid_imported_mut_call
cargo test -p faber format_test::format_cli_still_refuses_read_only_imported_argument
```

The first regression covers check/default, stdout, write, and byte-idempotent
second write for a valid imported `mut` call. The mirror test still requires
`SEM057.call_marker_on_read_only` for an imported read-only parameter in
check/default/stdout/write modes and verifies refusal does not modify the file.
Both pass.

The converter's existing file-at-a-time kernel refusal is also retained:
`cargo test -p faber convert::tests::convert_reports_filewise_failure_for_multi_file_kernel_package`
continues to require `SEM057.call_marker_on_read_only`; conversion opts out of
the formatter-specific complete parameter context instead of changing that
contract.

On a temporary copy of this package, formatting `src/temporal.fab` and
`probes/imported_mut.fab` succeeded; each second `--write` pass reported zero
files formatted and preserved the first-pass bytes. `src/main.fab` no longer
reports `SEM057`, but canonical revalidation still refuses its emitted cast
chain (`print (sample ↦ b32) ↦ u32`) with
`CODEGEN006.variant_path_spelling_reanalysis_failed` summarizing
`SEM001.scribe_callee` / `SEM008.undefined_name`. That separate formatter
revalidation issue is left untouched; the refusal leaves the temporary file
unchanged. The temporary package builds successfully, and
`python3 workloads/qr-static/run.py --all` passes exact native donor parity.
No application files were mass-formatted.

## Explicit conversion spelling

Rust emission refuses a direct `wrapping<u64>` to `b64` conversion. The PRNG
uses the explicit same-width numeric bridge `value ↦ u64 ↦ b64`, preserving
the wrapping store and bit pattern. Exact PRNG and frame comparisons cover
this spelling; there is no fallback to another runtime.

## Video extension findings

- `56cc6169b9` fixes two native blockers: computed f32 operands must be
  parenthesized before a numeric cast; narrowed optional class/container
  bindings must borrow the present payload, preserving alias identity.
  Operator and alias regression groups passed 43 and 11 tests respectively.
- Per-scalar byte-to-float helpers cloned a full window for every element.
  The original saved-video decoder timed out at 180 s. Existing bulk
  byte-to-tensor conversion removes that quadratic work; it then recovered
  all 2,053 bytes in 44.90 s with exact SHA-256 equality.
- A proposed child video manifest using source='../src' is refused by the
  package parser. The driver builds src/video_main.fab directly and copies
  the generated owning-package executable. No invalid manifest is retained.
- Reusing a class fallback in multiple coalesce expressions can move it in
  emitted Rust. The diagnostic probe creates its two fallback values with
  explicit copy intent; the file decoder uses checked optional narrowing.
  This residual emitter limitation is outside the working file path.

The optimized default native build completes the full acceptance in 38.28 s,
including 19.79 s compilation; native decode 0.55 s. The bounded profile is explicit
(18,132 original bytes); increasing it needs a measured resource budget.
