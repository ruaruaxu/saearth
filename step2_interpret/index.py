"""Activation index: every row (location-year) with its embedding and sparse code.

Inputs share one row order: a rows table (location_id, year, longitude, latitude), the
embeddings (.npy, float32) and the step-1 codes (.npz with CSR indptr/indices/values).
The index adds a column-wise view of the codes, so one dimension's active rows are a
slice, and the two fixed random orders used to draw samples:

- location rank: ``default_rng(42).permutation(n_locations)`` over location_ids sorted as strings;
- row rank: ``default_rng(42).permutation(n_rows)``.

Coordinates serve only imagery and the geographic map; the agent never sees them.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

GRID_DEGREES = 5


def grid_cells(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """5-degree cell id of each point, row-major from (-90, -180)."""
    lon_bin = np.floor((np.clip(longitude, -180.0, 180.0 - 1e-12) + 180.0) / GRID_DEGREES).astype(np.int64)
    lat_bin = np.floor((np.clip(latitude, -90.0, 90.0 - 1e-12) + 90.0) / GRID_DEGREES).astype(np.int64)
    return lat_bin * (360 // GRID_DEGREES) + lon_bin


class ActivationIndex:
    def __init__(self, rows: Path, embeddings: Path, codes: Path):
        rows = Path(rows)
        table = pd.read_parquet(rows) if rows.suffix == ".parquet" else pd.read_csv(rows)
        self.n = len(table)
        self.location_code, self.location_names = pd.factorize(table.location_id.astype(str), sort=True)
        self.year = table.year.to_numpy().astype(np.int64)
        self.longitude = table.longitude.to_numpy(dtype=np.float64)
        self.latitude = table.latitude.to_numpy(dtype=np.float64)
        self.embeddings = np.load(embeddings, mmap_mode="r")
        self.years = sorted(np.unique(self.year).tolist())

        csr = np.load(codes)
        indices = csr["indices"].astype(np.int64)
        matrix = sparse.csr_matrix((csr["values"], indices, csr["indptr"]), shape=(self.n, int(indices.max()) + 1))
        self.columns = matrix.tocsc()

        self.location_rank = np.random.default_rng(42).permutation(len(self.location_names))[self.location_code]
        self.row_rank = np.random.default_rng(42).permutation(self.n)
        self.by_location = np.lexsort((self.row_rank, self.location_rank))  # rows by (location rank, row rank)
        self.by_rank = np.argsort(self.row_rank)                            # rows by row rank
        self.location_starts = np.sort(np.unique(self.location_code[self.by_location], return_index=True)[1])

        # Geographic grid over all rows: rows and distinct locations per cell.
        self.cell = grid_cells(self.longitude, self.latitude)
        n_cells = (360 // GRID_DEGREES) * (180 // GRID_DEGREES)
        self.cell_rows = np.bincount(self.cell, minlength=n_cells)
        pairs = np.unique(np.stack([self.cell, self.location_code]), axis=1)
        self.cell_locations = np.bincount(pairs[0], minlength=n_cells)

    def dimension(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Active rows of dimension ``d`` and their activations."""
        if d >= self.columns.shape[1]:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        start, stop = self.columns.indptr[d], self.columns.indptr[d + 1]
        return self.columns.indices[start:stop].astype(np.int64), self.columns.data[start:stop].astype(np.float64)

    def first_per_location(self, rows: np.ndarray) -> np.ndarray:
        """Keep each location's first row, preserving order."""
        return rows[np.sort(np.unique(self.location_code[rows], return_index=True)[1])]

    def location_id(self, row: int) -> str:
        return str(self.location_names[self.location_code[row]])
