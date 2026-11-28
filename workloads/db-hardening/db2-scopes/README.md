# DB2 resource and prepared-write acceptance

Run from the repository root after `cargo build -p faber`:

```sh
python3 workloads/db-hardening/db2-scopes/run.py
```

The harness creates private temporary SQLite databases, builds and executes the
same Faber program with the runner and generated Rust, and compares exact output
and persisted rows using Python SQLite. A successful receipt requires all checks.

The program exercises retained/interleaved prepared writers, explicit commit,
uncommitted rollback, ordinary scope exit, early return, raised and caught errors,
constraint facts, break/continue, explicit RETURNING identity zero, a writer that
escapes its creating function, nested channel ownership, a separate live connection,
closed aliases, and rejection of a wrapper holding an unrelated channel.

Additional fixtures refuse a deep copy of imported Connection, refuse the native
resource getter on an unsupported backend by diagnostic identity, and execute the
public API with English and Latin readers. The locale checks run through temporary
package manifests to exercise package-MIR library linking. Standalone translated
library dispatch remains a separate CLI limitation (also reproduced with the
unchanged `norma:fs` read API); this receipt does not claim that path works. Latin field names
retain their canonical identity; types and verbs use the declared library locale
surfaces.

This proves the DB2 resource/write boundary. Typed relational admission, database
cursors, record lanes, the inventory simulation and scale/recovery remain later
units. Neither the fixture nor its receipt is a whole-goal or release gate.
