"""Small fixed-capacity models; all tuning/calibration is kept off test people."""
from pathlib import Path
import json
import platform
from itertools import combinations
from math import factorial

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix)
from threadpoolctl import threadpool_limits


def probability(bundle, x):
    raw = np.clip(bundle["classifier"].predict_proba(x)[:,1], 1e-6, 1-1e-6)
    return bundle["calibrator"].predict_proba(np.log(raw/(1-raw)).reshape(-1,1))[:,1]


def grouped_attribution(bundle, row):
    """Exact four-group Shapley accounting on calibrated risk vs training medians.

    Hybrid profiles are model probes, not plausible patients or causal effects.
    """
    cols = bundle["features"]
    groups = {
        "EEG alpha/delta": [k for k in cols if k.startswith("eeg_") and ("alpha" in k or "delta" in k)],
        "Other EEG": [k for k in cols if k.startswith("eeg_") and not ("alpha" in k or "delta" in k)],
        "ECG heartbeat timing": [k for k in cols if k.startswith("ecg_") and ("rr_" in k or "hr" in k)],
        "ECG quality": [k for k in cols if k.startswith("ecg_") and not ("rr_" in k or "hr" in k)],
    }
    groups = {k:v for k,v in groups.items() if v}
    names = list(groups)
    base = bundle["reference"].copy()
    values = {}
    for size in range(len(names)+1):
        for subset in combinations(names,size):
            x = base.copy()
            for name in subset:
                for col in groups[name]: x[col] = float(row[col])
            values[frozenset(subset)] = float(probability(bundle,pd.DataFrame([x],columns=cols))[0])
    n = len(names)
    contributions = {}
    for name in names:
        rest = [k for k in names if k != name]
        contributions[name] = sum(
            factorial(len(subset))*factorial(n-len(subset)-1)/factorial(n) *
            (values[frozenset((*subset,name))]-values[frozenset(subset)])
            for size in range(n) for subset in combinations(rest,size))
    return {"reference_probability": values[frozenset()],
            "contributions": contributions,
            "method": "Group Shapley model probe relative to training-median feature profile; correlated hybrid profiles may be unrealistic; not causal."}


def classification(y, p, threshold):
    if not len(y):
        return {"n":0}
    tn,fp,fn,tp = confusion_matrix(y, p>=threshold, labels=[0,1]).ravel()
    both = len(np.unique(y)) == 2
    return {"n":int(len(y)), "prevalence":float(np.mean(y)),
            "average_precision":float(average_precision_score(y,p)) if both else None,
            "auroc":float(roc_auc_score(y,p)) if both else None,
            "brier":float(brier_score_loss(y,p)), "threshold":float(threshold),
            "sensitivity":float(tp/(tp+fn)) if tp+fn else None,
            "precision":float(tp/(tp+fp)) if tp+fp else None,
            "specificity":float(tn/(tn+fp)) if tn+fp else None,
            "confusion_matrix_tn_fp_fn_tp":[int(v) for v in [tn,fp,fn,tp]]}


def cluster_interval(df, score, repetitions=200):
    # Resample people, never individual overlapping windows.
    ids = df.subject_id.unique()
    if len(ids)<3:
        return {"interval":None, "reason":"fewer than 3 test participants"}
    groups = {s:df[df.subject_id==s] for s in ids}
    rng = np.random.default_rng(31)
    values=[]
    for _ in range(repetitions):
        sample = pd.concat([groups[s] for s in rng.choice(ids,len(ids),replace=True)])
        v = score(sample)
        if v is not None and np.isfinite(v): values.append(v)
    return {"interval":np.quantile(values,[.025,.975]).tolist() if values else None,
            "valid_replicates":len(values), "unit":"participant", "exploratory":True}


def evaluate(df, prevalence, threshold):
    osa = df.dropna(subset=["osa_target"])
    result = {"osa":classification(osa.osa_target,osa.osa_probability,threshold),
              "osa_prevalence_baseline":classification(osa.osa_target,np.full(len(osa),prevalence),threshold),
              "osa_event_free_at_cutoff":classification(
                  osa.loc[osa.osa_active_at_cutoff==0,"osa_target"],
                  osa.loc[osa.osa_active_at_cutoff==0,"osa_probability"],threshold)}
    result["osa"]["ap_95pct_cluster_interval"] = cluster_interval(osa,lambda d:
        average_precision_score(d.osa_target,d.osa_probability) if d.osa_target.nunique()==2 else None)
    return result


def train(frame, metadata, out, manifest_path=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory.")
    for sid, g in frame.groupby("subject_id"):
        if g.split.nunique()!=1:
            raise ValueError(f"Participant leakage for {sid}.")
    parts={s:frame[frame.split==s].copy() for s in ["train","validation","test"]}
    for s,d in parts.items():
        if d.subject_id.nunique()<2:
            raise ValueError(f"Need at least two usable participants in {s}; more are needed for credible research.")
        if s!="test" and d.osa_target.dropna().nunique()!=2:
            raise ValueError(f"{s} needs both apnea-onset classes; do not manufacture labels.")
        if s=="test" and not d.osa_target.notna().any():
            raise ValueError("Test participants need observed OSA targets.")
    names=[c for c in frame if c.startswith(("eeg_","ecg_"))]
    variants={"combined":names, "ecg_only":[n for n in names if n.startswith("ecg_")],
              "without_changes":[n for n in names if not n.endswith("_change")],
              "without_ad_ratio":[n for n in names if "alpha_delta_ratio" not in n]}
    out.mkdir(parents=True,exist_ok=True)
    report={"status":"SYNTHETIC SOFTWARE CHECK ONLY" if metadata["synthetic"] else "HELD-OUT RESEARCH EVALUATION",
            "timing":metadata["timing"], "splits":{s:sorted(d.subject_id.unique().tolist()) for s,d in parts.items()},
            "notes":["No real-data accuracy claim from synthetic results.",
                     "Event-level retrospective matching is reported separately from window metrics.",
                     "Probability calibration and threshold use validation participants only.",
                     "Onset risk includes recurrent events and windows with ongoing apnea.",
                     "Fixed capacity; no exhaustive optimization or test-set model selection."],
            "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__},
            "variants":{}}
    params=dict(max_iter=80,max_leaf_nodes=7,learning_rate=.05,l2_regularization=2,
                min_samples_leaf=10,early_stopping=False,random_state=31)
    predictions={}
    with threadpool_limits(limits=2):
        for name,cols in variants.items():
            tr,va,te=parts["train"],parts["validation"],parts["test"]
            ct,cv=tr.dropna(subset=["osa_target"]),va.dropna(subset=["osa_target"])
            classifier=HistGradientBoostingClassifier(**params).fit(ct[cols],ct.osa_target.astype(int))
            raw=np.clip(classifier.predict_proba(cv[cols])[:,1],1e-6,1-1e-6)
            calibrator=LogisticRegression(C=1,max_iter=500).fit(np.log(raw/(1-raw)).reshape(-1,1),cv.osa_target.astype(int))
            bundle={"schema_version":1,"features":cols,"classifier":classifier,
                    "calibrator":calibrator,"timing":metadata["timing"],"synthetic":metadata["synthetic"],
                    "reference":ct[cols].median().fillna(0).to_dict(),
                    "sklearn_version":sklearn.__version__,"variant":name}
            p=probability(bundle,cv[cols])
            # Highest threshold giving >=80% sensitivity on validation windows.
            candidates=np.unique(np.r_[0,p])
            positive=p[cv.osa_target.to_numpy()==1]
            threshold=float(max(t for t in candidates if np.mean(positive>=t)>=.8))
            bundle["threshold"]=threshold
            pred=te.copy()
            pred["osa_probability"]=probability(bundle,te[cols])
            if manifest_path is not None and name in {"combined","ecg_only"}:
                from .alarms import threshold_for_budget, event_scores
                validation_predictions = cv.copy()
                validation_predictions["osa_probability"] = p
                fair_threshold = threshold_for_budget(validation_predictions, manifest_path,
                                                       metadata["timing"], max_false_per_hour=1.0)
                bundle["matched_budget_threshold"] = fair_threshold
                fair = event_scores(pred,manifest_path,fair_threshold,metadata["timing"])
                matched_budget = {
                    "target_validation_false_alerts_per_hour":1.0,
                    "threshold":fair_threshold,"test_event_warnings":fair,
                    "note":"Budget selected on validation subjects; tiny datasets have coarse alert counts and the held-out rate may differ."}
            predictions[name]=pred
            report["variants"][name]=evaluate(pred,float(ct.osa_target.mean()),threshold)
            if name in {"combined","ecg_only"} and manifest_path is not None:
                report["variants"][name]["matched_budget"] = matched_budget
            report["variants"][name]["feature_count"]=len(cols)
            report["variants"][name]["validation_threshold_sensitivity_target"]=.8
            if manifest_path is not None:
                from .alarms import event_scores
                report["variants"][name]["event_warnings"] = event_scores(
                    pred, manifest_path, threshold, metadata["timing"])
            joblib.dump(bundle,out/f"{name}.joblib")
            pred.to_csv(out/f"{name}_test_predictions.csv",index=False)
            print(f"Finished {name}: one small classifier",flush=True)
    # Paired differences give the direction and uncertainty of EEG/change contribution.
    report["paired_comparisons"]={}
    for name in ["ecg_only","without_changes","without_ad_ratio"]:
        a=predictions["combined"].copy()
        a["comparison_p"]=predictions[name].osa_probability
        o=a.dropna(subset=["osa_target"])
        ap=lambda d: float(average_precision_score(d.osa_target,d.osa_probability)-average_precision_score(d.osa_target,d.comparison_p)) if d.osa_target.nunique()==2 else None
        report["paired_comparisons"][f"combined_minus_{name}"]={"ap_difference":ap(o),"ap_interval":cluster_interval(o,ap)}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"provenance.json").write_text(json.dumps(metadata,indent=2,allow_nan=False))
    return report


def predict(frame,bundle):
    if bundle.get("schema_version")!=1 or bundle.get("sklearn_version")!=sklearn.__version__:
        raise ValueError("Unsupported artifact or sklearn version mismatch; use training environment.")
    cols=bundle["features"]
    with threadpool_limits(limits=2):
        out=frame[["subject_id","record_id","cutoff_s"]].copy()
        out["osa_probability"]=probability(bundle,frame[cols])
        out["osa_alert"]=out.osa_probability>=bundle["threshold"]
    c=bundle["timing"]
    out["osa_interval_start_s"]=out.cutoff_s+c["gap"]
    out["osa_interval_end_s"]=out.cutoff_s+c["gap"]+c["horizon"]
    out["synthetic_model"]=bundle["synthetic"]
    return out
