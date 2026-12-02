"""Fidelity assays and discovery tables of one dimension.

Positives are the dimension's top third: active rows whose average-rank quantile among
all active rows is at least 2/3. A dimension is interpretable (supported) when its top
third covers at least 150 distinct locations.

Assays. Active candidates walk the top third by (location rank, row rank), one row per
location, 160 in all. Zero candidates walk the first 20,000 locations the same way,
taking each location's first inactive row, skipping the active candidates' locations,
160 in all. Walking each list in order and skipping images that are not fully valid,
the first 50 usable rows per group form the validation assay (feedback to the agent)
and the next 50 the test assay (scored once at the end). Both assays together cover 200
distinct locations.

Discovery. The agent queries three tables, from which every location of either assay is
excluded in all years: all active rows; random inactive rows (in row-rank order, a fixed
permutation with seed 42; 2,600 per year); and the inactive rows closest in embedding space
to the strongly activating rows of the validation assay, by their largest cosine
similarity, which is the dot product of the unit-length embeddings (2,600 per year).
"""

import numpy as np
import pandas as pd

TOP_BIN = 2 / 3
MIN_TOP_LOCATIONS = 150
CANDIDATES = 160
ASSAY = 50
ZERO_LOCATIONS = 20_000
ZERO_ROWS_PER_YEAR = 2600


def candidates(index, d: int) -> dict | None:
    """Assay candidates of dimension ``d``, or None when the dimension lacks support."""
    rows, values = index.dimension(d)
    quantile = pd.Series(values).rank(method="average", pct=True).to_numpy()
    top = rows[quantile >= TOP_BIN]
    top_locations = len(np.unique(index.location_code[top]))
    summary = dict(active_rows=len(rows), active_locations=len(np.unique(index.location_code[rows])),
                   top_third_locations=top_locations)
    if top_locations < MIN_TOP_LOCATIONS:
        return dict(summary, supported=False)
    top = top[np.lexsort((index.row_rank[top], index.location_rank[top]))]
    active = index.first_per_location(top)[:CANDIDATES]
    is_active = np.zeros(index.n, dtype=bool)
    is_active[rows] = True
    starts = index.location_starts
    prefix = index.by_location[:starts[ZERO_LOCATIONS] if len(starts) > ZERO_LOCATIONS else index.n]
    zero = prefix[~is_active[prefix] & ~np.isin(index.location_code[prefix], index.location_code[active])]
    zero = index.first_per_location(zero)[:CANDIDATES]
    return dict(summary, supported=True, rows=rows, values=values, quantile=quantile, is_active=is_active,
                active_candidates=active, zero_candidates=zero)


def first_usable(index, rows: np.ndarray, images, count: int) -> list[int] | None:
    """The first ``count`` rows, in order, whose image is fully valid; None if there are fewer."""
    taken = []
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        images.fetch(sample_items(index, chunk))
        taken += [int(r) for r in chunk if images.usable(index.location_id(r), index.year[r])]
        if len(taken) >= count:
            return taken[:count]
    return None


def admit(index, prepared: dict, images) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Validation and test assays (50 active + 50 zero each), or None without enough usable images."""
    active = first_usable(index, prepared["active_candidates"], images, 2 * ASSAY)
    zero = first_usable(index, prepared["zero_candidates"], images, 2 * ASSAY)
    if active is None or zero is None:
        return None
    value_of = dict(zip(prepared["rows"].tolist(), prepared["values"].tolist()))

    def assay(a, z):
        rows = np.array(a + z)
        return pd.DataFrame(dict(row=rows, location=index.location_code[rows], year=index.year[rows],
                                 activation=[value_of.get(int(r), 0.0) for r in rows], label=[1] * len(a) + [0] * len(z)))

    return assay(active[:ASSAY], zero[:ASSAY]), assay(active[ASSAY:], zero[ASSAY:])


def cap_per_year(index, rows: np.ndarray) -> np.ndarray:
    years = index.year[rows]
    return rows[pd.Series(years).groupby(years).cumcount().to_numpy() < ZERO_ROWS_PER_YEAR]


def discovery_tables(index, prepared: dict, validation: pd.DataFrame, zero_prefix_rows: int | None = None) -> dict:
    """The three tables behind ``query_samples``; assay locations are excluded at query time."""
    rows, is_active = prepared["rows"], prepared["is_active"]

    def frame(r, **columns):
        return pd.DataFrame(dict(row=r, location=index.location_code[r], year=index.year[r],
                                 row_rank=index.row_rank[r], **columns))

    active = frame(rows, activation=prepared["values"], quantile=prepared["quantile"])
    by_rank = index.by_rank[:zero_prefix_rows]
    random_zero = cap_per_year(index, by_rank[~is_active[by_rank]])
    references = np.asarray(index.embeddings[validation.row[validation.label == 1].to_numpy()], dtype=np.float32)
    zero = np.flatnonzero(~is_active)
    score = np.empty(len(zero), dtype=np.float32)
    for start in range(0, len(zero), 262_144):
        block = np.asarray(index.embeddings[zero[start:start + 262_144]], dtype=np.float32)
        score[start:start + 262_144] = (block @ references.T).max(axis=1)
    order = np.lexsort((index.row_rank[zero], -score))
    zero, score = zero[order], score[order]
    keep = pd.Series(index.year[zero]).groupby(index.year[zero]).cumcount().to_numpy() < ZERO_ROWS_PER_YEAR
    return {"active": active,
            "random_zero": frame(random_zero, activation=np.zeros(len(random_zero))),
            "similar_zero": frame(zero[keep], activation=np.zeros(int(keep.sum())), similar_zero_score=score[keep].astype(float))}


def sample_items(index, rows) -> list[tuple]:
    """(location_id, year, longitude, latitude) of each row, the image cache key plus position."""
    return [(index.location_id(r), int(index.year[r]), float(index.longitude[r]), float(index.latitude[r])) for r in rows]
