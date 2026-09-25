"""The unit stored per simulation, and the codecs for its array payloads.

A record splits deliberately into two parts. The scalars — parameters, status,
loss — are small, always needed, and belong in indexed columns. The curves are
large, rarely needed, and belong in compressed blobs that are never read unless
something asks for them. That split is what lets a degeneracy analysis sort
tens of thousands of trials without touching a single simulated curve.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

ARRAY_DTYPE = np.float64
COMPRESS_LEVEL = 6


@dataclass
class TrialRecord:
    """One evaluated point in the search space.

    Attributes
    ----------
    key
        Content hash of the solver arguments; the primary key.
    u
        Normalised coordinates, one per active parameter.
    physical
        Physical values in the same order as ``u``.
    status
        ``ok``, ``failed``, ``timeout`` or ``invalid``.
    loss
        Scalar objective under the loss configuration named by ``loss_hash``.
        None when it has not been computed yet.
    loss_terms
        Individual loss terms before weighting, keyed by term name. Storing the
        vector rather than only the sum is what lets a later analysis tell a
        weighting artefact from a real degeneracy.
    loss_hash
        Hash of the loss configuration that produced ``loss``; a mismatch means
        the cached value must be recomputed from ``curves``.
    curves
        Simulated output columns.
    scalars
        Solar-cell parameters such as Jsc, Voc and FF.
    """

    key: str
    u: np.ndarray
    physical: np.ndarray
    status: str
    exit_code: int | None = None
    wall_s: float = 0.0
    loss: float | None = None
    loss_terms: dict[str, float] = field(default_factory=dict)
    loss_hash: str | None = None
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    scalars: dict[str, float] = field(default_factory=dict)
    phase: str = ""
    source: str = ""
    signature_id: str = ""
    error: str | None = None
    created_at: str = ""

    def __post_init__(self) -> None:
        self.u = np.asarray(self.u, dtype=ARRAY_DTYPE).ravel()
        self.physical = np.asarray(self.physical, dtype=ARRAY_DTYPE).ravel()
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    @property
    def ok(self) -> bool:
        """True when the solver produced usable curves."""
        return self.status == "ok"


def encode_array(values: np.ndarray) -> bytes:
    """Compress a numeric array for storage.

    Parameters
    ----------
    values
        Any numeric array; converted to float64 before compression.

    Returns
    -------
    bytes
        Deflate-compressed little-endian float64 buffer.
    """
    buffer = np.ascontiguousarray(values, dtype=ARRAY_DTYPE)
    return zlib.compress(buffer.tobytes(), COMPRESS_LEVEL)


def decode_array(blob: bytes) -> np.ndarray:
    """Restore an array written by :func:`encode_array`.

    Parameters
    ----------
    blob
        Compressed buffer from the store.

    Returns
    -------
    numpy.ndarray
        One-dimensional float64 array.
    """
    return np.frombuffer(zlib.decompress(blob), dtype=ARRAY_DTYPE)


def encode_vector(values: np.ndarray) -> bytes:
    """Store a short parameter vector uncompressed.

    Compression costs more than it saves on a dozen floats, and these are read
    on every query, so they stay as a raw buffer.

    Parameters
    ----------
    values
        Parameter vector.

    Returns
    -------
    bytes
    """
    return np.ascontiguousarray(values, dtype=ARRAY_DTYPE).tobytes()


def decode_vector(blob: bytes) -> np.ndarray:
    """Restore a vector written by :func:`encode_vector`.

    Parameters
    ----------
    blob
        Raw float64 buffer.

    Returns
    -------
    numpy.ndarray
    """
    return np.frombuffer(blob, dtype=ARRAY_DTYPE)


def stack_vectors(blobs: list[bytes], width: int) -> np.ndarray:
    """Decode many parameter vectors into one matrix.

    Parameters
    ----------
    blobs
        Raw float64 buffers, all of the same length.
    width
        Expected number of values per vector.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(blobs), width)``. Rows of the wrong length are
        filled with NaN so a schema change cannot crash a query.
    """
    if not blobs:
        return np.empty((0, width), dtype=ARRAY_DTYPE)

    out = np.full((len(blobs), width), np.nan, dtype=ARRAY_DTYPE)
    for row, blob in enumerate(blobs):
        values = decode_vector(blob)
        if values.size == width:
            out[row] = values
    return out
