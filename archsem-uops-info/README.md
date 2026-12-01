# archsem-uops-info

`archsem-uops-info` is a host-only, offline importer for a caller-supplied,
pinned uops.info `instructions.xml` snapshot. It never downloads data, is never
invoked by `build.rs`, and does not place generated data in `OUT_DIR`.

Only small synthetic fixtures are checked in. Keep real snapshots in
`archsem-uops-info/local-input/` and generated derivative data in
`archsem-uops-info/local-output/`; both directories are ignored.

The importer requires an explicit CSV crosswalk with exactly the columns
`xed_iform,iced_code,mode`. `iced_code` must be the exact case-sensitive
symbolic spelling of an iced `Code`, and `mode` must be `16`, `32`, or `64`.
Every target is checked against `archsem-x86`'s exhaustive stable-form catalog;
duplicate, conflicting, unknown, and mode-incompatible rows are coverage gaps.
There is no mnemonic or fuzzy-string fallback.

```text
cargo run -p archsem-uops-info -- \
  --input archsem-uops-info/local-input/instructions.xml \
  --crosswalk archsem-uops-info/local-input/xed-iced.csv \
  --output archsem-uops-info/local-output/performance.json \
  --coverage archsem-uops-info/local-output/coverage.json \
  --dataset-version pinned-label
```

## Pulling a snapshot with the setup binary

The importer never opens a network socket, so the snapshot has to be delivered
by hand. A companion binary ships in this same crate to do that once, up
front, without adding a Rust HTTP client to the workspace:

```text
cargo run -p archsem-uops-info --bin archsem-uops-info-fetch
```

With no flags, this writes `archsem-uops-info/local-input/instructions.xml`
(git-ignored) by shelling out to a system downloader (`curl`, then `wget`, and
finally PowerShell's `Invoke-WebRequest` as a Windows fallback). The command
refuses to clobber an existing file unless `--force` is supplied and prints
the computed SHA-256 for pinning:

```text
cargo run -p archsem-uops-info --bin archsem-uops-info-fetch -- \
  --url https://www.uops.info/instructions.xml \
  --output archsem-uops-info/local-input/instructions.xml \
  --expected-sha256 <64-hex-digest> \
  --force
```

The download is staged as a `.partial` sibling; if `--expected-sha256` is
supplied and does not match, the partial file is removed rather than being
renamed over the destination. This binary is optional developer tooling and is
never invoked by `build.rs`, tests, or the offline importer itself.

## Consuming a generated snapshot

A previously written compact JSON file loads back into the same types the
importer produced, with the schema version enforced up front so a snapshot
from a materially different importer build is rejected instead of being
silently deserialized:

```rust,ignore
use archsem_uops_info::load_x86_performance_database_from_path;
use archsem_x86::performance::{performance_for_named_instruction_in, X86PerformanceQueryResult};

let load = load_x86_performance_database_from_path(
    "archsem-uops-info/local-output/performance.json".as_ref(),
)?;
match performance_for_named_instruction_in(&load.database, "SKL", &decoded) {
    X86PerformanceQueryResult::Available { measurement, .. } => { /* … */ }
    other => { /* Unknown, form error, or scenario mismatch */ }
}
```

Lower-level entry points are also available:

- `CompactDataset::from_json_slice`, `from_json_reader`, and `from_json_path`
  parse compact JSON into the deduplicated tables without adapting to the x86
  query database.
- `CoverageReport::from_json_*` mirror those loaders for the separate coverage
  file so callers can present matched, ambiguous, and unmatched joins.
- `CompactDataset::load_x86_performance_database` performs the query-database
  adaptation and reports rows intentionally skipped because a source-only
  condition (same-register pair without an operand hint, or an unmapped
  addressing split) cannot be matched honestly against a decoded instruction.

The XML is stream-parsed. Output metadata records the SHA-256 of the exact
input bytes, the XML root date (or an explicit override), dataset and generator
versions, and independently typed measured/documented/tool-derived provenance.
Absent measurements serialize as `Unknown`; MITE, MS, retire-slot, and executed
uop counts are not collapsed. Loop, unrolled, and port-derived throughput also
remain separate. Source operand-pair edges and upper-bound markers are retained
even when a compiler-facing operand-role mapping is not possible.

Repeated XML instructions with one XED iform are retained when their normalized
explicit-operand scenarios distinguish them. If different XML variants collapse
to the same form, target, source kind, and scenario while carrying different
performance payloads, only that unrepresentable group is rejected and reported
as ambiguous.

The uops.info XML page and XML header do not state explicit redistribution
terms for derived measurement tables. Until those terms are clarified, do not
commit real XML snapshots or generated derivative tables. The checked-in XML,
crosswalk, and expected coverage summary are synthetic test data only.
