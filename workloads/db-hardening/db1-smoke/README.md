# DB1 raw SQLite leaf smoke

```text
cargo build -p faber
python3 workloads/db-hardening/db1-smoke/run.py --faber target/debug/faber
```

The harness creates private temporary databases and runs the same Faber source
on the MIR runner and generated Rust. It checks exact output and the complete
persisted row, including a NULL and exact blob bytes. It also requires a primary
key violation to reach a Faber catch as Constraint with SQLite primary code 19.
Builds/runs are timed and bounded; failures exit nonzero. The JSON receipt records
source base/dirty status and compiler/executable hashes.

This uses internal db:* routes to prove the shared effect crossing. It is not
Norma's future typed database API, a typed cursor, an inventory simulation or a
parallelism benchmark. Explicit Blob tags distinguish a byte payload from numeric
parameter lists. Conversion fallbacks are test sentinels, each different from the
expected result; they cannot silently turn absent/wrongly typed fields into a pass.
