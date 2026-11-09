"""Retrospective event matching with one warning per refractory period."""
import pandas as pd

from .core import manifest, load_signals, load_labels


def event_scores(pred, manifest_path, threshold, timing, cooldown_s=60, cache=None):
    records = {r["record_id"]: r for r in manifest(manifest_path)["records"]}
    total_events = caught = unmatched = 0
    lead_times = []
    monitored_s = 0.0
    for rid, group in pred.groupby("record_id"):
        r = records[rid]
        if cache is not None and rid in cache:
            events, coverage = cache[rid]
        else:
            d = load_signals(r["signals"])
            events, coverage = load_labels(r, d["duration"])
            if cache is not None: cache[rid] = events, coverage
        valid = group[group.osa_target.notna()].sort_values("cutoff_s")
        if valid.empty:
            continue
        # Monitored time is the union of scored forecast intervals. This denominator
        # includes negatives and is never derived from event-free selection.
        spans = sorted((float(t + timing["gap"]), float(t + timing["gap"] + timing["horizon"]))
                       for t in valid.cutoff_s)
        start = end = None
        for a, b in spans:
            if start is None:
                start, end = a, b
            elif a <= end:
                end = max(end, b)
            else:
                monitored_s += end - start
                start, end = a, b
        monitored_s += end - start
        onset = [float(t) for t in events.loc[events.kind == "osa", "start_s"]
                 if any(a <= t < b for a, b in spans)]
        total_events += len(onset)
        alerts = []
        for t in valid.loc[valid.osa_probability >= threshold, "cutoff_s"]:
            t = float(t)
            if not alerts or t - alerts[-1] >= cooldown_s:
                alerts.append(t)
        used = set()
        for t in alerts:
            matches = [(i, e) for i, e in enumerate(onset)
                       if i not in used and t + timing["gap"] <= e < t + timing["gap"] + timing["horizon"]]
            if matches:
                i, e = min(matches, key=lambda pair: pair[1])
                used.add(i)
                caught += 1
                lead_times.append(e - t)
            else:
                unmatched += 1
    return {"events": total_events, "events_warned": caught,
            "event_sensitivity": caught / total_events if total_events else None,
            "false_alerts": unmatched,
            "false_alerts_per_hour": unmatched / (monitored_s / 3600) if monitored_s else None,
            "monitored_hours": monitored_s / 3600,
            "median_lead_seconds": float(pd.Series(lead_times).median()) if lead_times else None,
            "rule": f"one alert per {cooldown_s}s; each alert matches at most one scored onset in its forecast interval",
            "limitation": "Retrospective matched events on scored intervals; no prospective clinical validation."}


def threshold_for_budget(validation, manifest_path, timing, max_false_per_hour=1.0):
    """Choose only on validation people; optimize caught events under fixed budget."""
    import numpy as np
    scores = validation.dropna(subset=["osa_target"])
    if scores.empty:
        raise ValueError("No scored validation windows for alert threshold.")
    # Fixed-size validation-only grid bounds the full-cohort event search.\n    candidates = np.unique(np.r_[0.0,\n        np.quantile(scores.osa_probability.to_numpy(), np.linspace(0, 1, 65)),\n        1.0])
    cache = {}
    feasible = []
    for threshold in candidates:
        result = event_scores(scores, manifest_path, threshold, timing, cache=cache)
        if result["false_alerts_per_hour"] is not None and result["false_alerts_per_hour"] <= max_false_per_hour:
            feasible.append((result["events_warned"],-result["false_alerts"],float(threshold)))
    if not feasible:
        raise ValueError("Validation has no eligible scored monitoring time.")
    return max(feasible)[2]
