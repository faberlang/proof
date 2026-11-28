# Single-row sequential-read throughput runner

`sequential_read_benchmark.py` runs only `sequential_read_1m`, one client, the
`daemon_exercising` profile: a 1 GiB read fixture, 1 MiB synchronous requests,
one warmup per arm, then five measured repetitions. It accepts hub-prepared
roots; it never mounts, unmounts, builds, or mutates a fixture. Hub supplies the
four arms in this fixed order: `direct_storage`, `passthrough_ll`, `faber`,
`passthrough_hp`. Every arm must have a separate root and a separate, identical
1 GiB `fixture.bin` whose SHA-256 is checked before and after the run.

The runner verifies the hub `pins.json`, pinned fio/baseline binary hashes,
manifest and baseline build-script identity, candidate source/build/options
hashes, exact current Faber FUSE mount, cache/offload settings, and attached
candidate request/drain evidence. A fixture, job, arm, pin, cache, or evidence
mismatch prevents a valid row. Each fio subprocess has a 150-second timeout
(less than three minutes); raw JSON and stderr are retained for success, failure,
and timeout. The run order is forward for odd measured repetitions and reverse
for even repetitions. Each run records its exact argv and timeout. The receipt
reports all five per-run rates for each arm, median, median absolute deviation,
population standard deviation, min/max, and the Faber / `passthrough_ll`
median-rate ratio.

## Hub preparation and invocation

Do not execute this on the studio machine. Hub must first prepare four isolated
arm roots, each containing the unchanged identical `fixture.bin`, with the
Faber, `passthrough_ll`, and `passthrough_hp` roots live-mounted by hub. The
`direct_storage` root is the direct backing directory. Collect a candidate
request/drain proof for the same Faber source/build/options and cache settings;
the proof files below are retained and SHA-256 pinned by the evidence JSON.
`mount_table_entry` must be the exact current `/proc/self/mountinfo` line for
the prepared Faber root. The request/drain JSON proof contents have the shapes
shown in the evidence example and must come from hub evidence, not synthetic
fixtures.

Create `arms.json` with the actual paths and SHA-256 (same fixture hash in all
four entries):

```json
{
  "schema_version": 1,
  "workload": "sequential_read_1m",
  "clients": 1,
  "cache_profile": "daemon_exercising",
  "fixture_id": "sequential_read_1m_1g_v1",
  "arms": [
    {"arm": "direct_storage", "root": "/hub/arms/direct",
     "fixture_path": "/hub/arms/direct/fixture.bin",
     "fixture_id": "sequential_read_1m_1g_v1", "fixture_size_bytes": 1073741824,
     "fixture_sha256": "<64 lowercase hex digits>"},
    {"arm": "passthrough_ll", "root": "/hub/arms/ll",
     "fixture_path": "/hub/arms/ll/fixture.bin",
     "fixture_id": "sequential_read_1m_1g_v1", "fixture_size_bytes": 1073741824,
     "fixture_sha256": "<same fixture SHA-256>"},
    {"arm": "faber", "root": "/hub/arms/faber",
     "fixture_path": "/hub/arms/faber/fixture.bin",
     "fixture_id": "sequential_read_1m_1g_v1", "fixture_size_bytes": 1073741824,
     "fixture_sha256": "<same fixture SHA-256>"},
    {"arm": "passthrough_hp", "root": "/hub/arms/hp",
     "fixture_path": "/hub/arms/hp/fixture.bin",
     "fixture_id": "sequential_read_1m_1g_v1", "fixture_size_bytes": 1073741824,
     "fixture_sha256": "<same fixture SHA-256>"}
  ]
}
```

The attached candidate evidence has this schema. `cache_settings` is the
`daemon_exercising` profile from `benchmark.json`, without its `id` field;
`offload_settings` must be exactly as shown. The evidence files are JSON and
must match the duplicated fields. Their SHA-256 values are required.

```json
{
  "schema_version": 1,
  "arm": "faber",
  "fixture_id": "sequential_read_1m_1g_v1",
  "cache_profile": "daemon_exercising",
  "cache_settings": {
    "kernel_file_data_cache": "disabled",
    "attribute_cache": "disabled",
    "entry_cache": "disabled",
    "writeback_cache": false,
    "kernel_passthrough": false
  },
  "offload_settings": {"enabled": false, "kernel_passthrough": false},
  "mounted": true,
  "mounted_root": "/hub/arms/faber",
  "mount_table_entry": "<exact current mountinfo line>",
  "candidate_identity": {
    "source_sha256": "<64 lowercase hex digits>",
    "build_sha256": "<64 lowercase hex digits>",
    "options_sha256": "<64 lowercase hex digits>"
  },
  "request_evidence": {
    "scope": "candidate_smoke", "arm": "faber",
    "fixture_id": "sequential_read_1m_1g_v1", "request_count": 123,
    "evidence_file": "/hub/evidence/faber-requests.json",
    "sha256": "<sha256 of request evidence file>"
  },
  "drain_evidence": {
    "arm": "faber", "fixture_id": "sequential_read_1m_1g_v1",
    "complete": true, "live_requests": 0, "live_handles": 0,
    "live_conversations": 0,
    "evidence_file": "/hub/evidence/faber-drain.json",
    "sha256": "<sha256 of drain evidence file>"
  }
}
```

The request proof file contains `scope`, `arm`, `fixture_id`, and
`request_count`; the drain proof file contains `arm`, `fixture_id`, `complete`,
`live_requests`, `live_handles`, and `live_conversations`. This prior candidate
smoke proves the identified daemon handles requests and drains; it is not a
per-repetition request counter. The actual throughput measurement is the fio
read from the currently mounted Faber arm. The receipt retains both proofs and
the exact five repetitions.

With hub-owned `arms.json` and `candidate-evidence.json` prepared, run this
single-row command from the repository root (the output directory should be
new and durable):

```sh
prefix=/scratch/buildenv/fuse-baseline
python3 workloads/fuse-filesystem/sequential_read_benchmark.py \
  --baseline-prefix "$prefix" \
  --pins "$prefix/bin/pins.json" \
  --arms /hub/evidence/arms.json \
  --candidate-evidence /hub/evidence/candidate-evidence.json \
  --out /hub/evidence/sequential-read-1m
```

Exit status zero and `status: valid_throughput_row` mean only that this one
throughput row's input, fixture, candidate evidence, and all 24 fio invocations
(four warmups plus twenty measured runs) passed validation. A failed/timed-out
job remains in `runs/<arm>__<warmup-or-rep_NN>/fio.json` and `fio.stderr`, and
makes the row `inconclusive`; the receipt also points to the raw failure. Do not
rerun into the same output directory. `matched_load_p99`, resource acceptance,
remaining rows, and full acceptance are always `not_run`: this slice measures
throughput only and makes no p99 or full-matrix claim.
