"""Concepts of one place and year: read its AlphaEarth embedding from Earth Engine and encode it.

    python examples/encode_location.py --lon -121.76 --lat 38.54 --year 2023 --ee-project <your-project>

Run from the repository root after ``earthengine authenticate``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from step1_decompose import encode, load_sae  # noqa: E402

BANDS = [f"A{i:02d}" for i in range(64)]


def alphaearth_embedding(ee, lon: float, lat: float, year: int) -> np.ndarray:
    """The 64-d AlphaEarth embedding of the 10 m pixel containing the point."""
    point = ee.Geometry.Point([lon, lat])
    image = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(point)
             .filterDate(f"{year}-01-01", f"{year + 1}-01-01").first())
    values = image.select(BANDS).reduceRegion(ee.Reducer.first(), point, scale=10,
                                              crs=image.select("A00").projection()).getInfo()
    return np.array([values[b] for b in BANDS], dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--year", type=int, required=True, help="2017 or later")
    p.add_argument("--ee-project", required=True)
    a = p.parse_args()

    import ee
    ee.Initialize(project=a.ee_project)
    x = alphaearth_embedding(ee, a.lon, a.lat, a.year)[None]
    code = encode(load_sae(ROOT / "models/alphaearth/sae.npz"), x)[0]
    concepts = pd.read_csv(ROOT / "interpretations/alphaearth_sae.csv").set_index("dimension")
    for d in np.argsort(-code)[: int((code > 0).sum())]:
        known = d in concepts.index
        label = concepts.label[d] if known else "(not interpreted)"
        print(f"dimension {d:4d}  activation {code[d]:.3f}  {label}")
        if known:
            print(f"    {concepts.interpretation[d]}  (test F1 {concepts.test_f1[d]:.2f})")


if __name__ == "__main__":
    main()
