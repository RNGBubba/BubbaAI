# Memory system

One SQLite file (`store/memory.sqlite3`), a content-addressed blob tree
(`store/raw/`), and a vector shard (`store/vectors/<embedder>/`). The schema is
`bubba/cognition/memory/schema.sql`; the connection and pragmas are
`bubba/cognition/memory/db.py` (WAL, `busy_timeout=30000`, `foreign_keys=ON`).

## The six stores

| Store | Table(s) | Written by | Read by |
|---|---|---|---|
| Raw | `raw_blob` + `store/raw/<ab>/<cd>/<sha256>` | `RawStore.put` | `RawStore.get`, integrity audit |
| Episodic | `memory_record` (`kind='episodic'`) | `MemoryFabric.observe` | `Retriever.search` |
| Semantic | `memory_record` (`kind='semantic'`) + `assertion` | `observe`, `add_fact` | `search`, `contradictions` |
| Procedural | `procedure` | `MemoryFabric.add_procedure` | `procedures()` |
| Associative | `graph_node`, `graph_alias`, `graph_edge` | `observe(entities=,relations=)`, consolidation | `GraphRAG`, vault mirror |
| Working | `session`, `working_item` | `observe(session_id=)` | `working()` |

## Write path

`MemoryFabric.observe()` (`api.py`) does, in one `BEGIN IMMEDIATE` transaction:

1. hash the text, write the raw blob;
2. insert or dedupe a `memory_record` and a revision row;
3. index the text in FTS5 and append a vector;
4. upsert entities/relations into the graph when the caller supplies them;
5. update the session's working set.

A duplicate observation returns early and writes nothing new.

## Read path

`Retriever.search()` fuses FTS5 and vector hits with reciprocal rank fusion
(`RRF_K`), then `build_evidence()` applies a character-based budget, renders an
`<evidence_pack>` block and **persists the pack** in `evidence_pack`.
`EvidencePack.prompt_block()` returns that rendered text.

## Consolidation

`consolidation.py` runs a pass: ingest `inbox/`, dedupe, detect contradictions,
sync assertions into graph edges, write the vault mirror, record a `pass_run`.
It is started by `bubba memory pass` or the daemon (`memory/daemon.py`).

## Vault mirror

`vault_mirror.py` writes an Obsidian vault under `vault/`: one note per record,
per entity, per session and per pass, plus `Knowledge.canvas` and `Memory.base`.
Only the fenced content region of a memory note is imported back.

## Embedding renames and the old shard

The default embedder is `hashing-1024-v3`. The index keys on the model name, so
the vectors of an older name sit in `store/vectors/<old-name>/` and are never
read again. The vector channel stays empty until a consolidation pass re-embeds
the records into the active shard: run `bubba memory pass` or let the daemon do
it. A warning at open names the stale shard and its row count (audit `N-ML-02`).

The old folder is stale and can be retired. The script is a dry run by default
and never opens the database:

```
python scripts/retire_embedder_shard.py --store store          # show what it would delete
python scripts/retire_embedder_shard.py --store store --apply  # delete the old shard
```

It refuses a path under the live `store/` unless `BUBBA_ALLOW_LIVE_STORE=1` is
set. Copy the store first (see §Backup). `vector_entry` rows for the old model
stay in the database and are ignored.

## Known limits

- The default embedder is feature hashing, not a semantic model.
- `build_evidence()` takes `persist=`; a comparison arm passes `persist=False`
  and writes no pack row (audit `GR-04`, `GR-13`). Stored packs are pruned to
  the newest `MemoryConfig.evidence_pack_retention` per record.
- The schema has a version (`PRAGMA user_version` plus `meta.schema_version`)
  and an ordered migration list in `db.py` (audit `T-14`).

## Inbox

`inbox/` is the drop folder for text the memory layer should ingest. Put a
`.md` or `.txt` file there and run `bubba memory pass`; the consolidation pass
reads every file, stores it with provenance, and moves nothing. The folder is
kept in git by `inbox/.gitkeep` and its contents are ignored (audit `R-27`).

## Backup

`python scripts/backup_memory.py --verify` copies `store/memory.sqlite3` with
the SQLite backup API and archives `store/raw` into `backups/<timestamp>/`.
The source store is opened read-only. Run it before any migration.

## Live store is read-only in tests

`store/memory.sqlite3` is the owner's data. Tests and scripts must work on a
copy. `bubba/cognition/memory/guard.py` enforces that:

- `BUBBA_STORE_GUARD=1` makes `db.connect()` refuse a read-write open of the
  live store. `tests/conftest.py` sets it for the whole test session and also
  wraps `sqlite3.connect`, so any test that reaches the live store fails loudly.
- A read-only URI (`mode=ro`) is always allowed: reading is not the risk.
- `BUBBA_ALLOW_LIVE_STORE=1` is the deliberate escape hatch for the owner's own
  app or a maintenance run. Do not set it in a test.

`tests/test_store_guard.py` proves that `bubba ask`, `bubba route` and the
retrieval read path leave a store copy byte-identical (sha256 and mtime).
