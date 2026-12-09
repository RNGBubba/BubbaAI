-- UNBOUNDED memory schema. SQLite is the metadata authority; raw bytes are
-- immutable files addressed by sha256; vectors live in append-only shards.
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_blob(
  sha256 TEXT PRIMARY KEY,
  media_type TEXT NOT NULL,
  size INTEGER NOT NULL,
  path TEXT NOT NULL,
  ingested_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'present',
  meta TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS memory_record(
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN
    ('working','episodic','semantic','procedural','associative','raw')),
  scope TEXT NOT NULL DEFAULT 'global',
  session_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  valid_from TEXT,
  valid_to TEXT,
  revision INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'active',
  raw_id TEXT,
  content TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  summary TEXT,
  confidence REAL NOT NULL DEFAULT 0.5,
  importance REAL NOT NULL DEFAULT 0.5,
  extractor_version TEXT NOT NULL DEFAULT 'manual',
  supersedes TEXT,
  tags TEXT NOT NULL DEFAULT '[]',
  meta TEXT NOT NULL DEFAULT '{}',
  access_count INTEGER NOT NULL DEFAULT 0,
  last_access_at TEXT,
  tombstoned INTEGER NOT NULL DEFAULT 0,
  FOREIGN KEY(raw_id) REFERENCES raw_blob(sha256)
);
CREATE INDEX IF NOT EXISTS idx_record_kind ON memory_record(kind, status, tombstoned);
CREATE INDEX IF NOT EXISTS idx_record_session ON memory_record(scope, session_id);
CREATE INDEX IF NOT EXISTS idx_record_hash ON memory_record(content_hash);

CREATE TABLE IF NOT EXISTS record_revision(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  content TEXT,
  summary TEXT,
  confidence REAL,
  reason TEXT NOT NULL,
  actor TEXT NOT NULL DEFAULT 'system',
  UNIQUE(record_id, revision)
);

CREATE TABLE IF NOT EXISTS record_source(
  record_id TEXT NOT NULL,
  raw_id TEXT NOT NULL,
  weight REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY(record_id, raw_id)
);

CREATE TABLE IF NOT EXISTS record_signature(
  record_id TEXT PRIMARY KEY,
  signature TEXT NOT NULL,
  bands TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session(
  id TEXT PRIMARY KEY,
  label TEXT,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  status TEXT NOT NULL DEFAULT 'open',
  meta TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS working_slot(
  session_id TEXT NOT NULL,
  key TEXT NOT NULL,
  value TEXT NOT NULL,
  created_at TEXT NOT NULL,
  expires_at TEXT,
  PRIMARY KEY(session_id, key)
);

CREATE TABLE IF NOT EXISTS assertion(
  id TEXT PRIMARY KEY,
  record_id TEXT NOT NULL,
  subject TEXT NOT NULL,
  predicate TEXT NOT NULL,
  object TEXT NOT NULL,
  polarity INTEGER NOT NULL DEFAULT 1,
  confidence REAL NOT NULL DEFAULT 0.5,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'asserted',
  meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_assertion_sp ON assertion(subject, predicate);
CREATE INDEX IF NOT EXISTS idx_assertion_record ON assertion(record_id);

CREATE TABLE IF NOT EXISTS contradiction(
  id TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  predicate TEXT NOT NULL,
  assertion_a TEXT NOT NULL,
  assertion_b TEXT NOT NULL,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'disputed',
  resolution TEXT,
  UNIQUE(assertion_a, assertion_b)
);

CREATE TABLE IF NOT EXISTS graph_node(
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  name TEXT NOT NULL,
  name_key TEXT NOT NULL,
  aliases TEXT NOT NULL DEFAULT '[]',
  attributes TEXT NOT NULL DEFAULT '{}',
  confidence REAL NOT NULL DEFAULT 0.5,
  source_record TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(name_key, type)
);

CREATE TABLE IF NOT EXISTS graph_alias(
  node_id TEXT NOT NULL,
  alias_key TEXT NOT NULL,
  PRIMARY KEY(node_id, alias_key)
);
CREATE INDEX IF NOT EXISTS idx_alias_key ON graph_alias(alias_key);

CREATE TABLE IF NOT EXISTS graph_edge(
  id TEXT PRIMARY KEY,
  src TEXT NOT NULL,
  dst TEXT NOT NULL,
  relation TEXT NOT NULL,
  qualifiers TEXT NOT NULL DEFAULT '{}',
  valid_from TEXT,
  valid_to TEXT,
  source_record TEXT,
  confidence REAL NOT NULL DEFAULT 0.5,
  status TEXT NOT NULL DEFAULT 'asserted',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_edge_src ON graph_edge(src, relation);
CREATE INDEX IF NOT EXISTS idx_edge_dst ON graph_edge(dst, relation);
CREATE INDEX IF NOT EXISTS idx_edge_source ON graph_edge(source_record);
CREATE INDEX IF NOT EXISTS idx_edge_fact ON graph_edge(src, dst, relation);
-- One open fact is one edge (GK-14). Closed periods stay as history. Run
-- ``scripts/dedupe_edges.py`` first on a store that may already hold duplicate
-- open facts, or this index creation fails on the duplicate.
CREATE UNIQUE INDEX IF NOT EXISTS idx_edge_open_fact
  ON graph_edge(src, dst, relation) WHERE valid_to IS NULL;

-- One edge can be asserted by several records; removing one source must not
-- delete the fact (GK-10). graph_edge.source_record stays as the primary source
-- for older readers.
CREATE TABLE IF NOT EXISTS graph_edge_source(
  edge_id TEXT NOT NULL,
  source_record TEXT NOT NULL,
  PRIMARY KEY(edge_id, source_record)
);
CREATE INDEX IF NOT EXISTS idx_edge_source_record ON graph_edge_source(source_record);

CREATE TABLE IF NOT EXISTS procedure(
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1,
  trigger TEXT,
  steps TEXT NOT NULL DEFAULT '[]',
  preconditions TEXT NOT NULL DEFAULT '[]',
  success_count INTEGER NOT NULL DEFAULT 0,
  failure_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_pack(
  id TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  created_at TEXT NOT NULL,
  budget TEXT NOT NULL,
  tokens INTEGER NOT NULL,
  plan TEXT NOT NULL DEFAULT '{}',
  sources TEXT NOT NULL DEFAULT '[]',
  confidence REAL NOT NULL DEFAULT 0.0,
  rendered TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pass_run(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL,
  status TEXT NOT NULL,
  stats TEXT NOT NULL DEFAULT '{}',
  report_path TEXT,
  vault_sequence INTEGER
);

CREATE TABLE IF NOT EXISTS vector_entry(
  model TEXT NOT NULL,
  record_id TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  dim INTEGER NOT NULL,
  row INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(model, record_id)
);

CREATE TABLE IF NOT EXISTS doc(
  rowid INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL UNIQUE,
  body TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(
  body,
  content='doc',
  content_rowid='rowid',
  tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS doc_ai AFTER INSERT ON doc BEGIN
  INSERT INTO lexical(rowid, body) VALUES (new.rowid, new.body);
END;

CREATE TRIGGER IF NOT EXISTS doc_ad AFTER DELETE ON doc BEGIN
  INSERT INTO lexical(lexical, rowid, body) VALUES ('delete', old.rowid, old.body);
END;

CREATE TRIGGER IF NOT EXISTS doc_au AFTER UPDATE OF body ON doc BEGIN
  INSERT INTO lexical(lexical, rowid, body) VALUES ('delete', old.rowid, old.body);
  INSERT INTO lexical(rowid, body) VALUES (new.rowid, new.body);
END;
