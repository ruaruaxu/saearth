"""Interpret sparse dimensions: assays, agent, held-out fidelity and label.

    python -m saearth.interpret.interpret --rows rows.parquet --embeddings emb.npy --codes codes.npz \\
        --dimensions 454 12 --output out/ --ee-project <earth-engine-project> [--model gpt-6-luna]

For each dimension, ``out/<dim>/result.json`` holds the interpretation, label,
validation and test F1, stop reason and action count, ``transcript.jsonl`` the agent's
actions and tool results, and ``geographic_profile.png`` the map given to the label
model. Dimensions with an existing result.json are skipped, so a run can be resumed.
Images are cached under ``out/images``. Requires ``OPENAI_API_KEY`` and Earth Engine
access for the given project.
"""

import argparse
import json
from pathlib import Path

from . import agent, assays
from .imagery import ImageCache
from .index import ActivationIndex
from .label import geographic_map, write_label
from .llm import LLM


def interpret(d: int, index, images, llm, output: Path, zero_prefix_rows, concurrency) -> dict:
    folder = output / str(d)
    folder.mkdir(parents=True, exist_ok=True)
    prepared = assays.candidates(index, d)
    summary = {k: prepared[k] for k in ("active_rows", "active_locations", "top_third_locations")}
    if not prepared["supported"]:
        return dict(dimension=d, status="unsupported", **summary)
    admitted = assays.admit(index, prepared, images)
    if admitted is None:
        return dict(dimension=d, status="insufficient_usable_images", **summary)
    validation, test = admitted
    tables = assays.discovery_tables(index, prepared, validation, zero_prefix_rows)
    with (folder / "transcript.jsonl").open("w", encoding="utf-8") as transcript:
        outcome = agent.run(llm, index, images, d, summary, tables, validation, test, transcript, concurrency)
    label = None
    if outcome["status"] == "complete" and geographic_map(index, d, folder / "geographic_profile.png"):
        label = write_label(llm, outcome["interpretation"], folder / "geographic_profile.png")
    return dict(dimension=d, label=label, **outcome, **summary)


def interpret_dimensions(rows, embeddings, codes, dimensions, output, ee_project: str, model: str = "gpt-6-luna",
                         zero_prefix_rows: int | None = None, judge_concurrency: int = 4, ee_workers: int = 4) -> list[dict]:
    """Interpret each dimension in ``dimensions``; returns the results (also written to ``output/<dim>/result.json``)."""
    output = Path(output)
    index = ActivationIndex(rows, embeddings, codes)
    images = ImageCache(output / "images", ee_project, ee_workers)
    llm = LLM(model)
    results = []
    for d in dimensions:
        path = output / str(d) / "result.json"
        if path.is_file():
            results.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        result = interpret(int(d), index, images, llm, output, zero_prefix_rows, judge_concurrency)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: result.get(k) for k in ("dimension", "status", "validation_f1", "test_f1", "label")}), flush=True)
        results.append(result)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=Path, required=True, help="parquet or csv: location_id, year, longitude, latitude")
    p.add_argument("--embeddings", type=Path, required=True, help=".npy float32, same row order")
    p.add_argument("--codes", type=Path, required=True, help="step-1 codes .npz (CSR indptr/indices/values)")
    p.add_argument("--dimensions", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ee-project", required=True, help="your Earth Engine cloud project")
    p.add_argument("--model", default="gpt-6-luna", help="agent, LLM annotator and label model")
    p.add_argument("--zero-prefix-rows", type=int, default=None,
                   help="draw random inactive rows from this many rows in row-rank order (default: all rows)")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.add_argument("--ee-workers", type=int, default=4)
    a = p.parse_args()
    interpret_dimensions(a.rows, a.embeddings, a.codes, a.dimensions, a.output, a.ee_project, a.model,
                         a.zero_prefix_rows, a.judge_concurrency, a.ee_workers)


if __name__ == "__main__":
    main()
