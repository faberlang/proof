# DB0 resource-owner probe

This is a Rust-only feasibility probe. It is deliberately outside the main
Cargo workspace and does not claim Faber language or generated-application
support.

The probe tests a safe ownership shape for a synchronous SQLite cursor:

```text
Cursor handle -> command channel -> one worker-owned Connection + Statement + Rows
                          -> owned row response
```

The SQLite statement borrow remains lexical inside the worker. A caller sends
one pull command at a time, receives an owned row, and can retain it after the
next pull. Dropping the cursor sends a close command and joins the worker; the
worker drops rows, statement, and connection in that order. An injected provider
error follows the same cleanup path. The test writer uses one lexical prepared
statement per transaction and relies on transaction drop for rollback before
commit.

The fixture configures `journal_mode=WAL`, `synchronous=NORMAL`, and a 250 ms
busy timeout. The reader and writer use separate connections. The WAL test keeps
the reader statement active while committing a writer batch.

Run from this directory:

```text
cargo test -- --nocapture
```

The package has its own `[workspace]`, so it does not acquire the main Radix
workspace lock or link to a sibling checkout. The tests use private temporary
databases and remove the database, WAL and SHM files on teardown.

The next implementation units must replace the probe's Rust channels with a
language/runtime resource ABI. They must retain the ownership rules and must
not turn the provider into `Vec<row>` materialization.
