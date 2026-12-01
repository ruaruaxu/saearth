"""Fidelity: does an interpretation pick out the active samples of an assay?

An LLM annotator sees one assay image at a time (RGB plus raster statistics, no location)
and answers whether the complete interpretation is visibly present. With the top-third
actives as the positive class and the annotator's "match" as the prediction, fidelity is
the F1 score over the 100 samples (0 when undefined).
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .llm import png_data_url
from .prompts import JUDGE_SCHEMA, JUDGE_SCHEMA_NAME, JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEXT, validate_match


def f1_metrics(truth, prediction) -> dict:
    truth, prediction = np.asarray(truth, dtype=np.int8), np.asarray(prediction, dtype=np.int8)
    tp = int(((truth == 1) & (prediction == 1)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    tn = int(((truth == 0) & (prediction == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"optimized_fixed_assay_fidelity_f1": float(f1), "precision": float(precision), "recall": float(recall),
            "accuracy": float((tp + tn) / len(truth)), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": int(len(truth))}


def judge(llm, interpretation: str, assay, index, images, concurrency: int = 4) -> tuple[dict, list[bool]]:
    """Score ``interpretation`` on ``assay`` (rows with labels); return metrics and per-sample matches."""

    def one(row) -> bool:
        location_id, year = index.location_id(row), int(index.year[row])
        text = JUDGE_USER_TEXT.format(interpretation=interpretation,
                                      statistics=json.dumps(images.statistics(location_id, year), sort_keys=True))
        messages = [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "text", "text": text},
                                                 {"type": "image_url", "image_url": {"url": png_data_url(images.png(location_id, year))}}]}]
        parsed, _, _ = llm.request_json(messages, JUDGE_SCHEMA, validate_match, schema_name=JUDGE_SCHEMA_NAME,
                                        temperature=0.0, max_tokens=384)
        return parsed["match"]

    with ThreadPoolExecutor(concurrency) as pool:
        matches = list(pool.map(one, assay.row.tolist()))
    return f1_metrics(assay.label.tolist(), matches), matches
