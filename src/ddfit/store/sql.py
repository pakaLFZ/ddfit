"""The SQL statements and the row shapes they expect.

Separated from the store so that the schema a record maps onto can be read in
one place, without the connection handling, the writer thread and the queue
management around it. Changing a column means changing this file and
``schema.sql`` together, and nothing else.
"""

from __future__ import annotations

import json

from ddfit.store.record import TrialRecord, encode_array, encode_vector

INSERT_TRIAL = """
INSERT INTO trials
    (key, created_at, signature_id, phase, source, status, exit_code,
     wall_s, u, p, loss, loss_hash, loss_terms, error)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(key) DO UPDATE SET
    loss       = excluded.loss,
    loss_hash  = excluded.loss_hash,
    loss_terms = excluded.loss_terms
"""

INSERT_CURVE = (
    "INSERT INTO curves (key, name, n, data) VALUES (?, ?, ?, ?) "
    "ON CONFLICT(key, name) DO NOTHING"
)

INSERT_SCALAR = (
    "INSERT INTO scalars (key, name, value) VALUES (?, ?, ?) "
    "ON CONFLICT(key, name) DO NOTHING"
)


def trial_row(record: TrialRecord) -> tuple:
    """Flatten a record into the `trials` column order."""
    return (
        record.key,
        record.created_at,
        record.signature_id,
        record.phase,
        record.source,
        record.status,
        record.exit_code,
        float(record.wall_s),
        encode_vector(record.u),
        encode_vector(record.physical),
        None if record.loss is None else float(record.loss),
        record.loss_hash,
        json.dumps(record.loss_terms) if record.loss_terms else None,
        record.error,
    )


def curve_rows(batch: list[TrialRecord]) -> list[tuple]:
    """Flatten every record's curves into `curves` rows."""
    return [
        (record.key, name, int(values.size), encode_array(values))
        for record in batch
        for name, values in record.curves.items()
    ]


def scalar_rows(batch: list[TrialRecord]) -> list[tuple]:
    """Flatten every record's solar-cell parameters into `scalars` rows."""
    return [
        (record.key, name, float(value))
        for record in batch
        for name, value in record.scalars.items()
    ]
