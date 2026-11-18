"""Annual Sentinel-2 RGB image of one location-year, fetched from Earth Engine and cached.

Composite: ``COPERNICUS/S2_SR_HARMONIZED`` scenes over a 1,280 m square around the point
in the given year; per quarter the 3 least cloudy scenes (CLOUDY_PIXEL_PERCENTAGE), then
the per-pixel median of B2, B3, B4. The square is sampled on a 128 x 128 grid in
EPSG:4326 (about 10 m). Masked pixels become -inf. An image is usable only when every
pixel is valid in all three bands. Each image is cached as a float32 GeoTIFF, an RGB PNG
(B4, B3, B2; ``clip(x / 3000, 0, 1) ** (1 / 1.15)``) and its raster statistics.
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SELECT_BANDS = ["B2", "B3", "B4", "B8"]
BANDS = ["B2", "B3", "B4"]
# Two public-catalog scenes that fail to load in Earth Engine.
EXCLUDED_SCENES = ("20190417T065631_20190417T070736_T38NRL", "20190419T105621_20190419T105622_T41XML")
SCENES_PER_QUARTER = 3
HALF_SIDE_M = 640
SIZE = 128
MASKED = -9999.0
BATCH = 8  # images per Earth Engine request; larger requests can exceed the user memory limit
HIGH_VOLUME_URL = "https://earthengine-highvolume.googleapis.com"


def bounds(lon: float, lat: float) -> tuple[float, float, float, float]:
    lat_delta = HALF_SIDE_M / 111_320.0
    lon_delta = HALF_SIDE_M / (111_320.0 * max(abs(math.cos(math.radians(lat))), 0.10))
    return lon - lon_delta, lat - lat_delta, lon + lon_delta, lat + lat_delta


def grid_transform(lon: float, lat: float) -> list[float]:
    xmin, ymin, xmax, ymax = bounds(lon, lat)
    return [(xmax - xmin) / SIZE, 0.0, xmin, 0.0, -(ymax - ymin) / SIZE, ymax]


def composite(ee, lon: float, lat: float, year: int):
    box = list(bounds(lon, lat))
    region = ee.Geometry.Rectangle(box, geodesic=False)
    render_region = ee.Geometry.Rectangle(box, proj="EPSG:4326", geodesic=False)
    base = (ee.ImageCollection(COLLECTION).filterBounds(region)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01").select(SELECT_BANDS))
    for scene in EXCLUDED_SCENES:
        base = base.filter(ee.Filter.neq("system:index", scene))
    selected = ee.ImageCollection([])
    for start, end in [("01-01", "04-01"), ("04-01", "07-01"), ("07-01", "10-01"), ("10-01", None)]:
        stop = f"{year}-{end}" if end else f"{year + 1}-01-01"
        selected = selected.merge(base.filterDate(f"{year}-{start}", stop)
                                  .sort("CLOUDY_PIXEL_PERCENTAGE").limit(SCENES_PER_QUARTER))
    selected = selected.select(BANDS).map(lambda image: image.clip(region))
    empty = ee.Image.constant([0] * len(BANDS)).rename(BANDS).updateMask(ee.Image.constant(0)).toFloat()
    safe = ee.ImageCollection(ee.Algorithms.If(selected.size().gt(0), selected, ee.ImageCollection([empty])))
    return safe.median().select(BANDS).toFloat().clip(render_region).select(BANDS)


def stretch(data: np.ndarray) -> np.ndarray:
    """(3, H, W) B2, B3, B4 reflectance to an (H, W, 3) uint8 RGB image."""
    rgb = np.stack([data[2], data[1], data[0]], axis=-1).astype(np.float32)
    rgb = np.where(np.isfinite(rgb), rgb, 0.0)
    scaled = np.power(np.clip(rgb / 3000.0, 0.0, 1.0), 1.0 / 1.15)
    return np.rint(scaled * 255.0).clip(0, 255).astype(np.uint8)


def raster_statistics(path: Path) -> dict:
    """Image-derived statistics shown to the agent and the judge."""
    import rasterio

    with rasterio.open(path) as dataset:
        raw = dataset.read(masked=True)
        dtypes = list(dataset.dtypes)
        crs = str(dataset.crs) if dataset.crs else ""
        transform = tuple(float(value) for value in dataset.transform)
    data = np.asarray(raw.filled(np.nan), dtype=np.float32)
    finite = np.isfinite(data)
    bands = {}
    for i, band in enumerate(BANDS):
        values = data[i][finite[i]]
        bands[band] = {"mean": float(values.mean()), "standard_deviation": float(values.std()),
                       "q10": float(np.quantile(values, 0.10)), "median": float(np.median(values)),
                       "q90": float(np.quantile(values, 0.90))}
    gray = np.nanmean(data, axis=0)
    return {"driver": "GTiff", "shape": [3, SIZE, SIZE], "dtypes": dtypes, "crs": crs, "transform": list(transform),
            "valid_pixel_fraction": float(finite.all(axis=0).mean()), "bands": bands,
            "mean_absolute_horizontal_gradient": float(np.nanmean(np.abs(np.diff(gray, axis=1)))),
            "mean_absolute_vertical_gradient": float(np.nanmean(np.abs(np.diff(gray, axis=0)))),
            "analysis_is_read_only": True}


class ImageCache:
    """Images keyed by (location_id, year) under ``root/<year>/<location_id>.{tif,png,json}``."""

    def __init__(self, root: Path, ee_project: str, workers: int = 4):
        self.root = Path(root)
        self.ee_project = ee_project
        self.workers = workers
        self.ee = None

    def path(self, location_id: str, year: int, suffix: str) -> Path:
        return self.root / str(int(year)) / f"{location_id}{suffix}"

    def statistics(self, location_id: str, year: int) -> dict:
        return json.loads(self.path(location_id, year, ".json").read_text())

    def usable(self, location_id: str, year: int) -> bool:
        return self.statistics(location_id, year)["valid_pixel_fraction"] == 1

    def png(self, location_id: str, year: int) -> Path:
        return self.path(location_id, year, ".png")

    def fetch(self, items) -> None:
        """Make sure every (location_id, year, lon, lat) is cached, downloading in batches."""
        todo = list({(str(l), int(y)): (str(l), int(y), float(x), float(t)) for l, y, x, t in items
                     if not self.path(l, y, ".json").is_file()}.values())
        if not todo:
            return
        if self.ee is None:
            import ee
            ee.Initialize(project=self.ee_project, opt_url=HIGH_VOLUME_URL)
            ee.data.setDeadline(300_000)
            self.ee = ee
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(self._download, batches))

    def _download(self, batch) -> None:
        ee = self.ee
        target = ee.Projection("EPSG:4326", [1.0, 0.0, 0.0, 0.0, -1.0, float(SIZE)])
        grid = {"dimensions": {"width": SIZE, "height": SIZE}, "crsCode": "EPSG:4326",
                "affineTransform": {"scaleX": 1.0, "shearX": 0.0, "translateX": 0.0,
                                    "shearY": 0.0, "scaleY": -1.0, "translateY": float(SIZE)}}
        for attempt in range(1, 4):
            try:
                images = []
                for i, (_, year, lon, lat) in enumerate(batch):
                    source = ee.Projection("EPSG:4326", grid_transform(lon, lat))
                    images.append(composite(ee, lon, lat, year).reproject(source).changeProj(source, target)
                                  .unmask(MASKED, False).rename([f"r{i:02d}_{b}" for b in BANDS]).toFloat())
                pixels = ee.data.computePixels({"expression": ee.Image.cat(*images), "fileFormat": "NUMPY_NDARRAY", "grid": grid})
                break
            except ee.EEException as error:
                # Scene-dense places can exceed Earth Engine's per-request memory; fetch the halves separately.
                if "memory limit" in str(error) and len(batch) > 1:
                    half = len(batch) // 2
                    self._download(batch[:half])
                    self._download(batch[half:])
                    return
                if attempt == 3:
                    raise
                time.sleep(5.0 * 2 ** (attempt - 1))
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5.0 * 2 ** (attempt - 1))
        for i, (location_id, year, lon, lat) in enumerate(batch):
            data = np.stack([np.asarray(pixels[f"r{i:02d}_{b}"], dtype=np.float32) for b in BANDS])
            data[data == np.float32(MASKED)] = -np.inf
            self._store(location_id, year, lon, lat, data)

    def _store(self, location_id, year, lon, lat, data) -> None:
        import rasterio
        from affine import Affine
        from PIL import Image

        tif = self.path(location_id, year, ".tif")
        tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(tif, "w", driver="GTiff", width=SIZE, height=SIZE, count=3, dtype="float32",
                           crs="EPSG:4326", transform=Affine(*grid_transform(lon, lat)), nodata=-np.inf,
                           compress="deflate", predictor=3) as dataset:
            dataset.write(data)
        valid = float(np.isfinite(data).all(axis=0).mean())
        if valid == 1:
            Image.fromarray(stretch(data), mode="RGB").save(self.png(location_id, year), format="PNG")
            stats = raster_statistics(tif)
        else:
            stats = {"valid_pixel_fraction": valid}
        self.path(location_id, year, ".json").write_text(json.dumps(stats, sort_keys=True))
