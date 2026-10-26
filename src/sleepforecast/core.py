"""Explicit timing, strict data contract, and past-only feature extraction."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import signal


@dataclass(frozen=True)
class Timing:
    history: int = 300
    gap: int = 30
    horizon: int = 30
    stride: int = 30

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError("Timing values must be positive integer seconds.")
        if self.history < 60:
            raise ValueError("History must be at least 60 seconds.")


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest(path, labeled=True):
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec.get("schema_version") != 1 or not spec.get("records"):
        raise ValueError("Expected schema_version=1 and nonempty records.")
    if type(spec.get("synthetic", False)) is not bool:
        raise ValueError("synthetic must be a JSON boolean.")
    seen, subjects = set(), {}
    for r in spec["records"]:
        for key in ["record_id", "subject_id", "signals"]:
            if not isinstance(r.get(key), str) or not r[key]:
                raise ValueError(f"Missing/non-string {key}.")
        if r["record_id"] in seen:
            raise ValueError("Duplicate record_id.")
        seen.add(r["record_id"])
        if labeled:
            if r.get("split") not in {"train", "validation", "test"}:
                raise ValueError("Each labeled record needs an explicit split.")
            sid = r["subject_id"]
            if sid in subjects and subjects[sid] != r["split"]:
                raise ValueError("Participant leakage: same subject in multiple splits.")
            subjects[sid] = r["split"]
            if not r.get("events"):
                raise ValueError("Training requires scored event intervals.")
        for key in ["signals", "events"]:
            if r.get(key):
                r[key] = str((path.parent / r[key]).resolve())
    return spec


def load_signals(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in ["eeg", "ecg", "eeg_fs", "ecg_fs"]}
    for channel in ["eeg", "ecg"]:
        x = d[channel]
        fs = float(d[channel + "_fs"])
        if not np.isfinite(fs) or fs < 80 or x.ndim != 1 or len(x) < fs:
            raise ValueError("Need 1D native-rate channels, each sampled at >=80 Hz.")
        d[channel + "_fs"] = fs
    durations = [len(d[c]) / d[c + "_fs"] for c in ["eeg", "ecg"]]
    if abs(durations[0] - durations[1]) > max(1/d["eeg_fs"], 1/d["ecg_fs"]):
        raise ValueError("EEG/ECG durations differ; synchronize before importing.")
    d["duration"] = min(durations)
    return d


def interval(x, fs, start, end):
    # Half-open interval. No samples at or after the forecast cutoff are used.
    return x[int(np.ceil(start * fs)):int(np.ceil(end * fs))]


def rr_stats(rr, good=None):
    rr = np.asarray(rr)
    good = (rr >= .3) & (rr <= 2) if good is None else good & (rr >= .3) & (rr <= 2)
    pairs = good[:-1] & good[1:]
    rmssd = np.sqrt(np.mean(np.diff(rr)[pairs] ** 2)) * 1000 if pairs.sum() >= 5 else np.nan
    return rmssd, good


def ecg_summary(x, fs):
    # Filter only the supplied history. Causal filtering, no full-record fit.
    q = signal.sosfilt(signal.butter(3, [5, 20], fs=fs, btype="bandpass", output="sos"), x)
    energy = signal.lfilter(np.ones(max(1, int(.08*fs))) / max(1, int(.08*fs)), [1], q*q)
    level = max(np.quantile(energy, .90)*.35, np.median(energy)*4, 1e-20)
    peaks, _ = signal.find_peaks(energy, height=level, distance=int(.3*fs), prominence=level*.4)
    # Discard startup transient and unconfirmed end peaks.
    peaks = peaks[(peaks/fs >= 2) & (peaks/fs < len(x)/fs - .3)]
    rr = np.diff(peaks)/fs
    rmssd, good = rr_stats(rr)
    if good.sum() < 10:
        raise ValueError("Insufficient usable ECG beats in history.")
    if 1-good.mean() > .25 or not np.isfinite(rmssd):
        raise ValueError("Unreliable ECG RR intervals in history.")
    hr = 60/rr[good]
    return {"hr": float(np.median(hr)), "rr_rmssd": float(rmssd),
            "rr_sd": float(np.std(rr[good])*1000), "hr_range": float(np.ptp(hr)),
            "invalid_rr_fraction": float(1-good.mean())}


def eeg_summary(x, fs):
    x = signal.sosfilt(signal.butter(3, [.5, 35], fs=fs, btype="bandpass", output="sos"), x)
    f, p = signal.welch(x[int(2*fs):], fs=fs, nperseg=int(4*fs))
    powers = []
    for a, b in [(.5, 4), (4, 8), (8, 13), (13, 30)]:
        use = (f >= a) & (f < b)
        powers.append(np.trapezoid(p[use], f[use]))
    total = max(sum(powers), 1e-30)
    out = {n: float(v/total) for n, v in zip(["delta", "theta", "alpha", "beta"], powers)}
    # A small floor makes a near-zero delta denominator explicit and finite.
    # The raw component powers remain available to test whether the ratio adds value.
    out["alpha_delta_ratio"] = float(out["alpha"] / max(out["delta"], 1e-6))
    return out


def features(d, t, cfg):
    if t < cfg.history or t > d["duration"]:
        raise ValueError("Forecast cutoff outside available history.")
    out = {}
    for c, func in [("eeg", eeg_summary), ("ecg", ecg_summary)]:
        fs = d[c+"_fs"]
        x = interval(d[c], fs, t-cfg.history, t)
        if not np.isfinite(x).all() or np.std(x) < 1e-12:
            raise ValueError(f"Missing or flat {c} history.")
        full = func(x, fs)
        first, last = func(x[:int(30*fs)], fs), func(x[-int(30*fs):], fs)
        for k, v in full.items():
            out[f"{c}_{k}"] = v
            out[f"{c}_{k}_change"] = last[k]-first[k]
    return out


def load_labels(r, duration):
    events = pd.read_csv(r["events"])
    if not {"start_s", "end_s", "kind"} <= set(events):
        raise ValueError("Events need start_s,end_s,kind columns (kind='osa').")
    if not events["kind"].isin(["osa", "central_apnea", "hypopnea", "other"]).all():
        raise ValueError("Normalize event kinds to osa/central_apnea/hypopnea/other; unknown kinds are rejected.")
    a = events[["start_s", "end_s"]].to_numpy(float)
    if len(a) and (not np.isfinite(a).all() or (a[:,0] < 0).any() or
                   (a[:,1] <= a[:,0]).any() or (a[:,1] > duration).any()):
        raise ValueError("Invalid event intervals.")
    coverage = np.asarray(r.get("osa_scored_intervals", []), dtype=float).reshape(-1, 2)
    if not len(coverage) or not np.isfinite(coverage).all() or (coverage[:,0] < 0).any() or (coverage[:,1] > duration).any() or (coverage[:,1] <= coverage[:,0]).any():
        raise ValueError("Explicit valid osa_scored_intervals required; missing labels are not negatives.")
    coverage = coverage[np.argsort(coverage[:,0])]
    if len(coverage)>1 and (coverage[1:,0] < coverage[:-1,1]).any():
        raise ValueError("Scored intervals must not overlap.")
    return events, coverage


def targets(events, coverage, t, cfg):
    lo, hi = t+cfg.gap, t+cfg.gap+cfg.horizon
    covered = any(a <= t and b >= hi for a,b in coverage)
    osa = events[events.kind == "osa"]
    y = int(((osa.start_s >= lo) & (osa.start_s < hi)).any()) if covered else np.nan
    active = int(((osa.start_s < t) & (osa.end_s > t)).any()) if covered else np.nan
    return {"osa_target": y, "osa_active_at_cutoff": active}


def build(path, cfg, labeled=True):
    spec = manifest(path, labeled)
    rows, audit = [], []
    hashes = {}
    for r in spec["records"]:
        digest = fingerprint(r["signals"])
        if digest in hashes and hashes[digest] != r.get("split"):
            raise ValueError("Identical signal files appear in different splits.")
        hashes[digest] = r.get("split")
        d = load_signals(r["signals"])
        labels = load_labels(r, d["duration"]) if labeled else None
        tail = cfg.gap + cfg.horizon if labeled else 0
        skipped = 0
        reasons = {}
        before = len(rows)
        for t in range(cfg.history, int(d["duration"]-tail)+1, cfg.stride):
            try:
                f = features(d, t, cfg)
            except ValueError as e:
                skipped += 1
                reason = str(e)
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            row = dict(subject_id=r["subject_id"], record_id=r["record_id"],
                       split=r.get("split", "inference"), cutoff_s=t, **f)
            if labeled:
                row.update(targets(*labels, t, cfg))
            rows.append(row)
        audit.append({"record_id": r["record_id"], "rows": len(rows)-before,
                      "rejected_signal_windows": skipped,
                      "rejection_reasons": reasons,
                      "sha256": {k: (digest if k == "signals" else fingerprint(r[k])) for k in ["signals", "events"] if r.get(k)}})
    if not rows:
        raise ValueError("No usable windows: check duration, timing, sampling and signal quality.")
    return pd.DataFrame(rows), {"schema_version":1, "timing":asdict(cfg),
        "synthetic": bool(spec.get("synthetic", False)), "records":audit,
        "manifest_sha256":fingerprint(path)}
