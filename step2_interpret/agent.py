"""The interpretation agent: an image-only loop that writes and refines one description.

Each turn the model receives the system prompt, its complete text action log with a
small working state, and only the output of its latest action (earlier images are not
resent). It answers with one JSON action:

- query_samples: a page of sample_refs (year, activation) from the discovery tables;
  repeating a selector returns the next page.
- view_samples: RGB images and optionally raster statistics of received sample_refs.
- interpretation_fidelity: score a complete interpretation on the validation assay
  (one unit of a budget of 10). Only a strictly higher F1 replaces the best; F1 = 1
  stops, as do three consecutive non-improving blocks. An identical interpretation
  replays its earlier score and still spends a unit.
- finish: stop after at least one scored interpretation.

At most 50 actions. The best interpretation is then scored once on the test assay.
"""

import json
import math
import re
from dataclasses import dataclass, field

import pandas as pd

from .judge import judge
from .llm import png_data_url
from .prompts import (ACTIONS, AGENT_SYSTEM_PROMPT, MAX_BUDGETED_ACTIONS, MAX_LOCATIONS_PER_REQUEST,
                      MAX_TOTAL_AGENT_ACTIONS, ORDERS, SOURCES, VIEW_IDS, agent_action_schema, clean_interpretation)

PATIENCE = 3
AGENT_TEMPERATURE = 0.6
AGENT_MAX_TOKENS = 4096


@dataclass
class HillClimb:
    candidates: list = field(default_factory=list)
    best_iteration: int = 0
    best_f1: float = -math.inf
    non_improving_streak: int = 0

    def record(self, interpretation: str, metrics: dict) -> dict:
        f1 = float(metrics["optimized_fixed_assay_fidelity_f1"])
        iteration = len(self.candidates) + 1
        improved = f1 > self.best_f1
        if improved:
            self.best_f1, self.best_iteration, self.non_improving_streak = f1, iteration, 0
        else:
            self.non_improving_streak += 1
        row = {"iteration": iteration, "interpretation": interpretation, "metrics": dict(metrics),
               "strict_improvement": improved, "best_iteration_after_score": self.best_iteration,
               "best_f1_after_score": self.best_f1, "non_improving_streak_after_score": self.non_improving_streak}
        self.candidates.append(row)
        return row

    @property
    def stopped(self) -> bool:
        return self.best_f1 == 1.0 or self.non_improving_streak >= PATIENCE

    @property
    def stop_reason(self) -> str:
        return "perfect_f1" if self.best_f1 == 1.0 else "three_consecutive_non_improving_iterations"

    @property
    def best(self) -> dict:
        return self.candidates[self.best_iteration - 1]


def normalize_selector(value, years) -> dict:
    if not isinstance(value, dict):
        raise ValueError("selector must be an object")
    source = value.get("source")
    if source not in SOURCES:
        raise ValueError(f"selector source must be one of {SOURCES}")
    allowed = {"source", "limit", "years"} | ({"lo", "hi", "order"} if source == "activation_range" else set())
    if set(value) - allowed:
        raise ValueError(f"{source} does not accept {sorted(set(value) - allowed)}")
    limit = value.get("limit")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LOCATIONS_PER_REQUEST:
        raise ValueError(f"limit must be an integer from 1 to {MAX_LOCATIONS_PER_REQUEST}")
    selector = {"source": source, "limit": limit}
    if "years" in value:
        chosen = sorted({int(y) for y in value["years"]})
        if not chosen or set(chosen) - set(years):
            raise ValueError(f"years must be drawn from {sorted(years)}")
        selector["years"] = chosen
    if source == "activation_range":
        lo, hi = float(value.get("lo", 0.0)), float(value.get("hi", 1.0))
        if not 0.0 <= lo < hi <= 1.0:
            raise ValueError("activation_range requires 0 <= lo < hi <= 1")
        order = value.get("order", "random")
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        selector.update(lo=lo, hi=hi, order=order)
    return selector


def validate_action(value, refs, years) -> dict:
    if not isinstance(value, dict) or value.get("action") not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    action = value["action"]
    allowed = {"action", "reasoning_summary"} | {"query_samples": {"selector"}, "view_samples": {"sample_refs", "view_ids"},
                                                 "interpretation_fidelity": {"interpretation"}, "finish": set()}[action]
    if set(value) - allowed:
        raise ValueError(f"{action} does not accept {sorted(set(value) - allowed)}")
    summary = value.get("reasoning_summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 2000:
        raise ValueError("reasoning_summary must be a non-empty string of at most 2000 characters")
    result = {"action": action, "reasoning_summary": re.sub(r"\s+", " ", summary).strip()}
    if action == "query_samples":
        result["selector"] = normalize_selector(value.get("selector"), years)
    elif action == "view_samples":
        chosen = value.get("sample_refs")
        if not isinstance(chosen, list) or not 1 <= len(chosen) <= MAX_LOCATIONS_PER_REQUEST:
            raise ValueError(f"sample_refs must list 1 to {MAX_LOCATIONS_PER_REQUEST} refs")
        unknown = [ref for ref in chosen if ref not in refs]
        if unknown or len(set(chosen)) != len(chosen):
            raise ValueError(f"sample_refs must be distinct refs returned by query_samples; unknown: {unknown[:5]}")
        views = value.get("view_ids") or ["rgb"]
        if set(views) - set(VIEW_IDS):
            raise ValueError(f"view_ids must be drawn from {VIEW_IDS}")
        result.update(sample_refs=list(chosen), view_ids=list(dict.fromkeys(views)))
    elif action == "interpretation_fidelity":
        clean_interpretation(value.get("interpretation"))
        result["interpretation"] = value["interpretation"]
    return result


def query(tables: dict, selector: dict, offset: int, excluded: set) -> pd.DataFrame:
    """One page of a discovery table for a normalized selector."""
    source = selector["source"]
    frame = tables["active" if source == "activation_range" else source]
    keep = ~frame.location.isin(excluded)
    if "years" in selector:
        keep &= frame.year.isin(selector["years"])
    if source == "activation_range":
        keep &= (frame["quantile"] >= selector["lo"]) & ((frame["quantile"] < selector["hi"]) | (selector["hi"] == 1.0))
    frame = frame[keep]
    if source == "activation_range" and selector["order"] != "random":
        frame = frame.sort_values(["activation", "row_rank"], ascending=[selector["order"] == "asc", True], kind="mergesort")
    elif source == "similar_zero":
        frame = frame.sort_values(["similar_zero_score", "row_rank"], ascending=[False, True], kind="mergesort")
    else:
        frame = frame.sort_values("row_rank", kind="mergesort")
    return frame.iloc[offset:offset + selector["limit"]]


def sample_metadata(row: dict, ref: str, source: str) -> dict:
    """Agent-visible fields only: no coordinates, split or location identity."""
    item = {"sample_ref": ref, "year": int(row["year"])}
    if source == "activation_range":
        item.update(activation=round(float(row["activation"]), 6), activation_quantile=round(float(row["quantile"]), 4))
    elif source == "similar_zero":
        item.update(activation=0.0, similarity_to_active=round(float(row["similar_zero_score"]), 4))
    else:
        item["activation"] = 0.0
    return item


def run(llm, index, images, d: int, summary: dict, tables: dict, validation, test, transcript, concurrency: int = 4) -> dict:
    """Run the agent on dimension ``d``; ``transcript`` is an open file for the JSONL action log."""
    excluded = set(validation.location) | set(test.location)
    samples, uid_ref, cursors, log, replays = {}, {}, {}, [], {}
    hill, used, n_actions, finished = HillClimb(), 0, 0, False
    overview = {"event": "agent_initialized", "neuron": f"feature_{d}", "active_samples": summary["active_rows"],
                "active_places": summary["active_locations"], "years": index.years,
                "budget": {"used": 0, "remaining": MAX_BUDGETED_ACTIONS, "max": MAX_BUDGETED_ACTIONS},
                "available_actions": list(ACTIONS)}
    output, shown = json.dumps(overview, sort_keys=True), []

    def write(event: dict):
        transcript.write(json.dumps(event, ensure_ascii=False) + "\n")
        transcript.flush()

    def ref_of(row: dict) -> str:
        uid = int(row["row"])
        if uid not in uid_ref:
            uid_ref[uid] = f"S{len(uid_ref) + 1:04d}"
            samples[uid_ref[uid]] = row
        return uid_ref[uid]

    while not hill.stopped and not finished and used < MAX_BUDGETED_ACTIONS and n_actions < MAX_TOTAL_AGENT_ACTIONS:
        state = {"budget": {"used": used, "remaining": MAX_BUDGETED_ACTIONS - used},
                 "actions": {"used": n_actions, "max": MAX_TOTAL_AGENT_ACTIONS},
                 "best_f1": None if hill.best_f1 == -math.inf else hill.best_f1,
                 "non_improving_streak": hill.non_improving_streak}
        content = [{"type": "text", "text": output}]
        for ref in shown:
            row = samples[ref]
            content += [{"type": "text", "text": json.dumps({"sample_ref": ref})},
                        {"type": "image_url", "image_url": {"url": png_data_url(images.png(index.location_id(row["row"]), row["year"]))}}]
        messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Action log and state:\n" + json.dumps({"working_state": state, "action_log": log}, sort_keys=True)},
                        {"type": "text", "text": "Output of your latest action:"}, *content]}]
        refs = set(samples)
        parsed, raw, usage = llm.request_json(messages, agent_action_schema(), lambda v: validate_action(v, refs, index.years),
                                              strict=False, temperature=AGENT_TEMPERATURE, max_tokens=AGENT_MAX_TOKENS)
        action = validate_action(parsed, refs, index.years)
        n_actions += 1
        write({"event": "agent_action", "step": n_actions, "action": action, "raw_model_response": raw, "token_usage": usage})
        shown = []
        if action["action"] == "query_samples":
            selector = action["selector"]
            key = json.dumps({k: v for k, v in selector.items() if k != "limit"}, sort_keys=True)
            offset = cursors.get(key, 0)
            page = query(tables, selector, offset, excluded).to_dict(orient="records")
            cursors[key] = offset + len(page)
            page_refs = [ref_of(row) for row in page]
            output = json.dumps({"selector": selector, "page_offset": offset, "returned": len(page),
                                 "samples": [sample_metadata(row, ref, selector["source"]) for row, ref in zip(page, page_refs)]},
                                sort_keys=True)
            outcome = {"returned_sample_refs": page_refs, "exhausted": len(page) < selector["limit"]}
        elif action["action"] == "view_samples":
            rows = [samples[ref] for ref in action["sample_refs"]]
            images.fetch([(index.location_id(r["row"]), r["year"], index.longitude[r["row"]], index.latitude[r["row"]]) for r in rows])
            ready = [ref for ref, r in zip(action["sample_refs"], rows) if images.usable(index.location_id(r["row"]), r["year"])]
            unavailable = [ref for ref in action["sample_refs"] if ref not in ready]
            items = []
            for ref in ready:
                row = samples[ref]
                item = {"sample_ref": ref, "year": int(row["year"]), "activation": float(row["activation"])}
                if "raster_stats" in action["view_ids"]:
                    item["raster_statistics"] = images.statistics(index.location_id(row["row"]), row["year"])
                items.append(item)
            output = json.dumps({"view_ids": action["view_ids"], "samples": items, "unavailable_sample_refs": unavailable}, sort_keys=True)
            shown = ready if "rgb" in action["view_ids"] else []
            outcome = {"shown_sample_refs": ready, "unavailable_sample_refs": unavailable}
        elif action["action"] == "interpretation_fidelity":
            interpretation = clean_interpretation(action["interpretation"])
            iteration = len(hill.candidates) + 1
            if interpretation in replays:
                metrics, mode, source = dict(replays[interpretation][0]), "replay", replays[interpretation][1]
            else:
                metrics, _ = judge(llm, interpretation, validation, index, images, concurrency)
                replays[interpretation] = (metrics, f"IF-{iteration:03d}")
                mode, source = "vlm", None
            metrics = dict(metrics, iteration=iteration, score_block_id=f"IF-{iteration:03d}", fixed_assay_top_active=50,
                           fixed_assay_random_zero=50, fidelity_evaluation_mode=mode, replayed_from_score_block_id=source)
            recorded = hill.record(interpretation, metrics)
            used += 1
            output = json.dumps({"score_result": recorded, "prediction_count": len(validation)}, sort_keys=True)
            outcome = {k: metrics[k] for k in ["score_block_id", "optimized_fixed_assay_fidelity_f1", "tp", "fp", "tn", "fn"]}
            outcome.update(best_iteration=hill.best_iteration, improved=hill.best_iteration == iteration)
        else:
            if not hill.candidates:
                outcome = {"status": "invalid_request", "error": "Complete at least one fidelity block before finish"}
            else:
                finished = True
                outcome = {"status": "complete", "best_iteration": hill.best_iteration}
            output = json.dumps(outcome, sort_keys=True)
        entry = {"step": n_actions, "action": action["action"], "reasoning_summary": action["reasoning_summary"]}
        entry.update({k: action[k] for k in ("selector", "sample_refs", "view_ids", "interpretation") if k in action})
        entry["outcome"] = outcome
        log.append(entry)
        write({"event": "tool_result", "step": n_actions, "action": action["action"], "outcome": outcome, "result": output})

    if not hill.candidates:
        return {"status": "stopped_without_score", "stop_reason": "no_scored_interpretation", "n_actions": n_actions}
    stop_reason = ("agent_finished" if finished else hill.stop_reason if hill.stopped
                   else "fidelity_budget_exhausted" if used >= MAX_BUDGETED_ACTIONS else "action_limit")
    best = hill.best
    test_metrics, _ = judge(llm, best["interpretation"], test, index, images, concurrency)
    write({"event": "test_assay", "interpretation": best["interpretation"], "metrics": test_metrics})
    return {"status": "complete", "interpretation": best["interpretation"],
            "validation_f1": best["metrics"]["optimized_fixed_assay_fidelity_f1"],
            "initial_validation_f1": hill.candidates[0]["metrics"]["optimized_fixed_assay_fidelity_f1"],
            "test_f1": test_metrics["optimized_fixed_assay_fidelity_f1"],
            "test_confusion": {k: test_metrics[k] for k in ("tp", "fp", "tn", "fn")},
            "best_iteration": hill.best_iteration, "scored_blocks": len(hill.candidates),
            "stop_reason": stop_reason, "n_actions": n_actions, "samples_queried": len(samples)}
