"""SAEarth: sparse, interpretable Earth embeddings.

Step 1, ``saearth.decompose``: a sparse autoencoder turns each Earth embedding into a
sparse code over 2,048 dimensions. Step 2, ``saearth.interpret``: an LLM agent describes
each dimension from satellite imagery and is scored on held-out locations.

The released models and interpretations can be used directly:

    import saearth
    sae = saearth.load_sae("alphaearth")              # or "tessera"; saearth.load_kmeans(...) for k-means
    codes = saearth.encode(sae, embeddings)            # [n, 2048], about 4 nonzero per row
    concepts = saearth.load_concepts("alphaearth")     # label, interpretation, test F1, ...
"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent  # the released models and tables ship inside the package
EMBEDDINGS = ("alphaearth", "tessera")


def _resource(name_or_path, filename: str) -> Path:
    if str(name_or_path) in EMBEDDINGS:
        return PACKAGE / "models" / str(name_or_path) / filename
    return Path(name_or_path)


def load_sae(name_or_path, device: str = "cpu"):
    """A released SAE ("alphaearth" or "tessera") or an ``sae.npz`` you trained."""
    from .decompose.sae import load_sae as load
    return load(_resource(name_or_path, "sae.npz"), device)


def encode(model, embeddings, batch_size: int = 65_536):
    """Dense ``[n, M]`` sparse codes of ``[n, d]`` unit-length embeddings (scale TESSERA rows with ``unit_length``).

    ``model`` is an SAE from ``load_sae`` or k-means centers from ``load_kmeans`` (one active cluster per row,
    activation = cosine to its center).
    """
    import numpy as np
    if isinstance(model, np.ndarray):
        from .decompose.kmeans import assign
        labels, activation = assign(embeddings, model)
        codes = np.zeros((len(labels), len(model)), dtype=np.float32)
        codes[np.arange(len(labels)), labels] = activation
        return codes
    from .decompose.sae import encode as run
    return run(model, embeddings, batch_size)


def unit_length(embeddings):
    """Scale each row to unit length (TESSERA inputs)."""
    from .decompose.embeddings import unit_length as scale
    return scale(embeddings)


def dequantize_alphaearth(raw):
    """Signed int8 AlphaEarth GeoTIFF values to the float embeddings."""
    from .decompose.embeddings import dequantize_alphaearth as dequantize
    return dequantize(raw)


def load_kmeans(name_or_path):
    """Centers of a released k-means model ("alphaearth" or "tessera") or a ``kmeans.npz`` path."""
    from .decompose.kmeans import load_kmeans as load
    return load(_resource(name_or_path, "kmeans.npz"))


def load_concepts(embedding: str):
    """The interpreted SAE dimensions of "alphaearth" or "tessera" as a DataFrame indexed by dimension."""
    import pandas as pd
    return pd.read_csv(PACKAGE / "interpretations" / f"{embedding}_sae.csv").set_index("dimension")
