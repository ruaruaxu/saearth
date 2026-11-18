"""Step 1 of SAEarth: decompose dense Earth embeddings into sparse representations."""

from .embeddings import dequantize_alphaearth, unit_length
from .kmeans import assign, fit_kmeans, kmeans_codes, load_kmeans
from .sae import ARCHITECTURES, SparseAutoencoder, encode, load_sae


def __getattr__(name):
    # Imported on first use, so ``python -m saearth.decompose.train`` and ``.encode`` run without a runpy warning.
    if name in ("train_sae", "train_kmeans"):
        from . import train
        return getattr(train, name)
    if name == "encode_sparse":
        from .encode import encode_sparse
        return encode_sparse
    raise AttributeError(name)
