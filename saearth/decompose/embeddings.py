"""Input conventions for the two Earth embeddings.

AlphaEarth: 64-d annual embeddings. The Earth Engine collection
``GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`` serves them as floats, ready to use. The
cloud-optimized GeoTIFF release stores signed 8-bit values; ``dequantize_alphaearth``
converts them to the same floats.

TESSERA: 128-d annual embeddings, scaled to unit length before encoding.
"""

import numpy as np


def dequantize_alphaearth(raw: np.ndarray) -> np.ndarray:
    """Signed int8 AlphaEarth values (GeoTIFF release) to float embeddings."""
    values = raw.astype(np.float64)
    return (np.sign(values) * np.square(np.abs(values) / 127.5)).astype(np.float32)


def unit_length(embeddings: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 norm (TESSERA inputs)."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
