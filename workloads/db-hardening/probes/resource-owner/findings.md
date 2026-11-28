# DB0 findings — resource ownership

**Source**: `5c8600b2e6` (`spike/db-hardening`), 2026-10-30.
**Probe**: `Cargo.toml` + `src/lib.rs`, self-contained Rust workspace.
**Status**: feasibility probe; no product code changed.

## Contract recommendation

Use a single-owner synchronous cursor handle. The provider thread owns the
connection, prepared statement and live row iterator. A pull command returns
an owned row, end-of-stream, or one structured failure. The consumer never sees
a borrowed SQLite row and never sends a second pull before consuming the first
response. The handle's drop path sends close, drains the close acknowledgement,
and joins the owner. Provider error and normal exhaustion use the same lexical
statement/connection teardown.

The writer uses a separate connection. Each write batch owns one transaction
and one prepared statement. Every statement executes against that prepared
value for the whole batch; an error or early return drops the transaction before
commit, rolling back the whole batch. Commit is the only publication point.

## Evidence

The probe asserts:

- first row arrives while only one row has been fetched;
- the first owned row survives the second pull;
- exhaustion, consumer drop, and an injected provider error close both lexical
  resources;
- one prepared statement handles multiple writes;
- a failed batch does not change existing output rows;
- a WAL reader cursor can remain open while a separate writer commits.

The parallel record path is not implemented by this Rust-only probe. It should
use the existing bounded CPU worker pool only after DB0's typed-row and language
surface probes settle; database handles must remain outside transform workers.

## Receipts

- `cargo fmt -- --check`: pass.
- `cargo test -- --nocapture`: pass, 5 tests, 0.35 s after the initial compile
  (the initial dependency/build pass was 3.95 s and exposed two marker-typing
  errors, which were repaired before the green run).
- `cargo clippy -- -D warnings`: pass, 0.26 s.

All commands ran in this package's own `[workspace]`; no main Radix build or
database outside private temporary fixture paths was used.

## Limits

This does not prove current Faber syntax, native leaf registration, generated
Rust bindings, MIR cursor lowering, typed `series<S>` admission, or CPU lane
execution over Faber records. It also uses a synthetic injected provider error;
a later leaf test must map real SQLite prepare/step/constraint failures to the
same lifecycle contract.

The probe's `Cursor::open` starts a worker and reports SQLite startup/prepare
failure on the first pull rather than through an explicit open handshake. The
channels use unbounded `std::sync::mpsc`, but the single-owner API sends one
command and waits for one response, so this probe has at most one outstanding
owned row. Production needs an explicit opening handshake, typed database and
admission errors, and bounded cancellation/backpressure rather than relying on
that synchronous usage discipline alone.
