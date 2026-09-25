-- ddfit trial store, schema version 1.
--
-- Scalars live in `trials` so a query can rank tens of thousands of points
-- without decompressing a single curve. Curves live in `curves`, read only on
-- demand. Losses are stored next to the configuration hash that produced them
-- so retuning the loss invalidates the number without invalidating the
-- simulation that number came from.

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    key          TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    signature_id TEXT,
    phase        TEXT,
    source       TEXT,
    status       TEXT NOT NULL,
    exit_code    INTEGER,
    wall_s       REAL,
    u            BLOB NOT NULL,
    p            BLOB NOT NULL,
    loss         REAL,
    loss_hash    TEXT,
    loss_terms   TEXT,
    error        TEXT
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS trials_loss   ON trials (loss);
CREATE INDEX IF NOT EXISTS trials_status ON trials (status);
CREATE INDEX IF NOT EXISTS trials_phase  ON trials (phase);

CREATE TABLE IF NOT EXISTS curves (
    key  TEXT NOT NULL,
    name TEXT NOT NULL,
    n    INTEGER NOT NULL,
    data BLOB NOT NULL,
    PRIMARY KEY (key, name)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS scalars (
    key   TEXT NOT NULL,
    name  TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (key, name)
) WITHOUT ROWID;
