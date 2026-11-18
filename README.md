# SAEarth

**Interpreting Earth embeddings with sparse representations and LLM agents.**

SAEarth turns a dense Earth embedding into a sparse representation whose dimensions
are described in natural language and validated on held-out locations. It works in
two steps:

1. **Decompose.** A Matryoshka BatchTopK sparse autoencoder (SAE) maps each 64-d
   AlphaEarth or 128-d TESSERA embedding to 2,048 sparse dimensions, about 4 of which
   are active per location-year.
2. **Interpret.** An LLM agent queries and views annual Sentinel-2 images of strongly
   active, weakly active and inactive location-years, writes a description of each
   dimension, and refines it with fidelity feedback. A judge then scores the final
   description once on held-out locations the agent never saw (test F1).

This repository releases the trained models, the interpretation of every interpreted
dimension, and the code for both steps.

Browse all concepts in the **[Concept Explorer](https://saearth.wenruixu.com)**.

## What is released

| | AlphaEarth | TESSERA |
|---|---|---|
| SAE (M = 2,048, K = 4) | `models/alphaearth/sae.npz` | `models/tessera/sae.npz` |
| k-means (2,048 clusters) | `models/alphaearth/kmeans.npz` | `models/tessera/kmeans.npz` |
| Interpreted SAE dimensions | 1,790 (`interpretations/alphaearth_sae.csv`) | 1,719 (`interpretations/tessera_sae.csv`) |
| Median held-out test F1 | 0.839 | 0.817 |
| Faithful (test F1 ≥ 0.69) | 96.4% | 92.7% |

`interpretations/alphaearth_dims.csv` also describes the 64 original AlphaEarth
dimensions with the same agent and test, for comparison.

A dimension is interpreted when the top third of its activations covers at least 150
distinct locations. The interpreted dimensions carry 99.9% of the activation mass.

### Interpretation tables

| Column | Meaning |
|---|---|
| `dimension` | SAE dimension (0–2,047) |
| `level` | Matryoshka level: L1 = 0–127, L2 = 128–383, L3 = 384–895, L4 = 896–2,047 (coarse to fine) |
| `theme` | One of eight themes shared by both embeddings (e.g. Agricultural fields, Built-up settlements) |
| `label` | Short label |
| `interpretation` | Full description written by the agent |
| `test_f1` | Fidelity on held-out locations: F1 of the judge's image-by-image predictions of whether the dimension is in the top third of its activations (50 locations) or inactive (50 locations) |
| `faithful` | `test_f1 >= 0.69` |
| `activation_share` | Share of all activation mass carried by the dimension |

## Quick start

```bash
pip install -r requirements.txt
```

Encode embeddings and read the concepts of each location-year:

```python
import numpy as np, pandas as pd
from step1_decompose import load_sae, encode

sae = load_sae("models/alphaearth/sae.npz")
concepts = pd.read_csv("interpretations/alphaearth_sae.csv").set_index("dimension")

x = np.load("my_alphaearth_embeddings.npy")      # [n, 64] float32
codes = encode(sae, x)                           # [n, 2048], about 4 nonzero per row
for d in np.flatnonzero(codes[0]):
    if d in concepts.index:
        print(d, round(float(codes[0, d]), 3), concepts.label[d])
```

`examples/encode_location.py` does the same for any longitude, latitude and year,
reading the AlphaEarth embedding from Earth Engine.

## Step 1: Decompose (`step1_decompose/`)

**Inputs.** AlphaEarth embeddings as served by the Earth Engine collection
`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, or dequantized from the GeoTIFF release with
`dequantize_alphaearth`. TESSERA v1.1 embeddings scaled to unit length with
`unit_length`.

**Encode** with a released model:

```bash
python -m step1_decompose.encode --model models/alphaearth/sae.npz --embeddings x.npy --output codes.npz
python -m step1_decompose.encode --model models/alphaearth/kmeans.npz --embeddings x.npy --output clusters.npz
```

The SAE code of a row is independent of the other rows (a single frozen activation
threshold). k-means assigns each row to its nearest center, with the cosine to that
center as its activation.

**Train** an SAE on your own embeddings (defaults reproduce the released models:
M = 2,048, K = 4, prefixes 128/384/896/2,048, 100,000 steps of batch 4,096, seed 42):

```bash
python -m step1_decompose.train_sae --train train.npy --validation validation.npy --output runs/my_sae
```

## Step 2: Interpret (`step2_interpret/`)

```bash
export OPENAI_API_KEY=...
earthengine authenticate
python -m step2_interpret.interpret --rows rows.parquet --embeddings x.npy --codes codes.npz \
    --dimensions 454 12 --output out/ --ee-project <your-earth-engine-project>
```

`rows.parquet` lists each location-year (`location_id`, `year`, `longitude`,
`latitude`) in the same order as the embeddings and codes. For each dimension:

1. **Three disjoint sets of locations.** A validation set (50 top-third, 50 inactive)
   gives the agent feedback, a test set (50 + 50) is scored once at the end, and the
   remaining locations are open for the agent to explore. Each location contributes
   one year.
2. **Agent.** The agent sees only images (annual Sentinel-2 RGB composites, 1.28 km
   across at 10 m) and their years, never coordinates. It can query samples from an
   activation quantile range, random inactive samples, or inactive samples whose
   embeddings are closest to strongly active ones; view up to 50 images per call;
   score a candidate description on the validation set; and finish. The description
   with the best validation F1 is kept.
3. **Test.** The judge sees one test image at a time and predicts whether the
   description matches. The F1 of these predictions is the reported test F1.
4. **Label.** A short label is written from the description and a map of where the
   dimension is active.

Results go to `out/<dimension>/result.json` with the agent's full action log in
`transcript.jsonl`. Images are fetched from Earth Engine and cached in `out/images/`.
The released interpretations were produced with `gpt-6-luna` as agent, judge and
label model (the default of `--model`).

## Citation

```bibtex
@article{xu2026saearth,
  title  = {SAEarth: Interpreting Earth Embeddings with Sparse Representations and LLM Agents},
  author = {Xu, Wenrui and Agostini, Gabriel and Blumenstock, Joshua and Liang, Lu and Pierson, Emma},
  year   = {2026}
}
```

## License

Code: MIT. Models and interpretations: CC BY 4.0 for AlphaEarth and CC BY-SA 4.0 for
TESSERA (see `LICENSE`). Derived from AlphaEarth Foundations embeddings (Google, CC BY
4.0), TESSERA embeddings, and Copernicus Sentinel-2 data.
