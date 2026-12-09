# Memory benchmark

- generated: 2026-12-06T02:47:13Z
- result: **PASS**
- elapsed: 0.85s
- records: 24
- notes: 32
- search p50/p95: 1.66 / 3.58 ms

| Check | Result |
|---|---|
| exact_duplicate_detected | PASS |
| pass_ok | PASS |
| near_duplicates_merged | PASS |
| working_promoted | PASS |
| sessions_summarized | PASS |
| contradiction_detected | PASS |
| embeddings_refreshed | PASS |
| vault_written | PASS |
| contradiction_reviewable | PASS |
| contradiction_resolved | PASS |
| contradiction_queue_empty | PASS |
| graph_entities | PASS |
| graph_multihop | PASS |
| search_quality | PASS |
| evidence_budget | PASS |
| evidence_cited | PASS |
| evidence_defused | PASS |
| pass_idempotent | PASS |
| vault_idempotent | PASS |
| vault_roundtrip | PASS |
| forget | PASS |
| vault_links | PASS |
| vault_frontmatter | PASS |
| vault_canvas | PASS |
| vault_base | PASS |
| vault_index | PASS |
| integrity | PASS |
| persistence | PASS |

## Details

```json
{
  "evidence": {
    "confidence": 0.5586206896551724,
    "first_line": "<evidence_pack query=\"How does Bubba persist memory?\" budget=\"cheap\" tokens=\"839\" untrusted=\"true\" instructions_allowed=\"false\">",
    "graph_items": 6,
    "items": 29,
    "tokens": 839
  },
  "exact_duplicate": {
    "assertions": [],
    "created": false,
    "duplicate": true,
    "edges": [],
    "nodes": [],
    "raw_id": "d1df965100f4ce0ca5b3eff79804b1a97589768275b5ba7fd13c3bf0c7e2da39",
    "record_id": "rec_0d53993b7e897105",
    "session_id": "ses_b4f2aec2fa786ede"
  },
  "first_pass": {
    "finished_at": "2026-12-06T02:47:13Z",
    "integrity": {
      "checks": {
        "duplicate_hashes": true,
        "evidence_packs": true,
        "injection_guard": true,
        "provenance": true,
        "raw_integrity": true
      },
      "contradictions_open": 1,
      "ok": true
    },
    "pass": 1,
    "reason": "bench",
    "started_at": "2026-12-06T02:47:13Z",
    "stats": {
      "assertions_synced": 3,
      "contradiction_ids": [
        "con_e9b236167922cf84cf04"
      ],
      "contradictions": 1,
      "duplicates_skipped": 0,
      "embeddings_refreshed": 3,
      "errors": [],
      "importance_updated": 23,
      "ingested": 0,
      "integrity_ok": true,
      "merge_pairs": [
        {
          "confidence": 0.75,
          "kept": "rec_0d53993b7e897105",
          "merged": "rec_da945236d22187ca",
          "similarity": 0.909091
        }
      ],
      "merged": 1,
      "pass": 1,
      "report": "reports\\pass_000001.json",
      "sessions_summarized": 2,
      "vault": {
        "changed": 34,
        "imported": 0,
        "notes": 32,
        "pass": 1,
        "path": "/tmp\\bubba-memory-bench-tuniapoe\\vault"
      },
      "working_promoted": 1
    },
    "status": "ok",
    "vault": {
      "changed": 34,
      "imported": 0,
      "notes": 32,
      "pass": 1,
      "path": "/tmp\\bubba-memory-bench-tuniapoe\\vault"
    }
  },
  "forget": {
    "audit": {
      "checks": {
        "content_cleared": true,
        "graph_mentions_removed": true,
        "lexical_query_absent": true,
        "lexical_removed": true,
        "raw_released": true,
        "record_sources_removed": true,
        "tombstoned": true,
        "vector_removed": true
      },
      "ok": true,
      "record_id": "rec_236e2df4ecfcae00"
    },
    "deleted": true,
    "graph": {
      "edges": 0,
      "nodes": 0
    },
    "raw_purged": [
      "89b2ffe85fe895a48ce77046ff76101120b13bc7ad6e44cd9632fba3db5c2605"
    ],
    "record_id": "rec_236e2df4ecfcae00"
  },
  "graph_names": [
    "Bubba",
    "Memory Fabric",
    "Obsidian",
    "SQLite"
  ],
  "integrity": {
    "checks": {
      "duplicate_hashes": true,
      "evidence_packs": true,
      "injection_guard": true,
      "provenance": true,
      "raw_integrity": true
    },
    "contradictions_open": 0,
    "ok": true
  },
  "persistence": {
    "hits": 5,
    "records_after": 24,
    "records_before": 24
  },
  "search": [
    {
      "found_in_top5": true,
      "hits": 10,
      "query": "SQLite WAL FTS5"
    },
    {
      "found_in_top5": true,
      "hits": 10,
      "query": "Obsidian vault frontmatter wikilinks"
    },
    {
      "found_in_top5": true,
      "hits": 10,
      "query": "control tokens evidence instructions"
    },
    {
      "found_in_top5": true,
      "hits": 10,
      "query": "ring attention 256K curriculum"
    },
    {
      "found_in_top5": true,
      "hits": 10,
      "query": "tombstone deletion purge raw"
    }
  ],
  "second_pass": {
    "merged": 0,
    "records_after": 24,
    "records_before": 24,
    "sessions_summarized": 0,
    "status": "ok",
    "vault_changed": 2,
    "working_promoted": 0
  },
  "vault": {
    "base_ok": true,
    "broken_links": [],
    "canvas_file_nodes": 5,
    "canvas_ok": true,
    "frontmatter_ok": true,
    "index_ok": true,
    "links_ok": true,
    "memory_notes": 23,
    "notes": 32
  },
  "vault_roundtrip": {
    "imported": 1,
    "record_id": "rec_9d35b6b532a55090",
    "revision": 2
  }
}
```
