"""Portable, offline, read-only viewer for held-out forecast examples."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .core import manifest, load_signals, interval


FEATURES = ["ecg_hr", "ecg_rr_rmssd", "ecg_rr_sd", "eeg_alpha", "eeg_delta",
            "eeg_alpha_delta_ratio"]


def trace(x, fs, start, end, buckets=500):
    """Bound size while preserving sharp ECG beats via extrema in each bucket."""
    y = interval(x, fs, start, end)
    points = []
    for indices in np.array_split(np.arange(len(y)), min(buckets, len(y))):
        if not len(indices):
            continue
        for k in sorted([int(indices[np.argmin(y[indices])]), int(indices[np.argmax(y[indices])])]):
            points.append([round(start + k/fs, 3), float(y[k])])
    return points


def create_viewer(frame, path, out):
    """Show test predictions and known labels; never use labels to calculate risk."""
    out = Path(out)
    pred = pd.read_csv(out / "combined_test_predictions.csv")
    cutoff = json.loads((out / "report.json").read_text())["variants"]["combined"]["osa"]["threshold"]
    selected = pred[pred.osa_target.notna()].copy().head(240)
    records = {r["record_id"]: r for r in manifest(path)["records"]}
    rows = []
    for record_id, group in selected.groupby("record_id", sort=False):
        r = records[record_id]
        d = load_signals(r["signals"])
        events = pd.read_csv(r["events"])
        osa = events[events.kind == "osa"]
        for _, row in group.iterrows():
            t = float(row.cutoff_s)
            start = max(0, t-90)
            fields = {k: float(row[k]) for k in FEATURES}
            fields.update({k+"_change": float(row[k+"_change"]) for k in FEATURES})
            rows.append({"subject": str(row.subject_id), "record": record_id,
                         "cutoff": t, "prob": float(row.osa_probability),
                         "target": int(row.osa_target), "active": int(row.osa_active_at_cutoff),
                         "features": fields,
                         "eeg": trace(d["eeg"], d["eeg_fs"], start, t),
                         "ecg": trace(d["ecg"], d["ecg_fs"], start, t),
                         "events": [[float(e.start_s), float(e.end_s)] for e in osa.itertuples()
                                    if e.start_s < t+60 and e.end_s > start]})
    data = {"rows": rows, "threshold": cutoff,
            "synthetic": bool(json.loads((out/"provenance.json").read_text())["synthetic"]),
            "total": int(len(pred)), "shown": len(rows)}
    # Avoid script-tag breakouts even if a record ID contains HTML.
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    html = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSA onset forecast | visual review</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;background:#0c1422;color:#eaf1fc;margin:0}
main{max-width:1060px;margin:auto;padding:26px}h1{margin-bottom:3px}h2{font-size:1.1rem}
.note,.card{background:#172438;border:1px solid #364c68;border-radius:12px;padding:16px;margin:14px 0}
.warning{border-color:#f6bd60;background:#45331c} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.metric{background:#21334a;padding:12px;border-radius:8px}b{display:block;font-size:1.15rem}
select{font:inherit;background:#f1f5fa;color:#172438;padding:9px;max-width:100%;border-radius:6px}
svg{width:100%;height:150px;background:#0e1c30;border-radius:8px}small{color:#bdcde2}
.legend{display:flex;gap:20px;flex-wrap:wrap}.legend span:before{content:' ';display:inline-block;width:12px;height:12px;margin-right:6px;background:#69d0ef}.legend .event:before{background:#f6bd60}.legend .future:before{background:#9b8eff}
</style><main><h1>OSA onset forecast</h1>
<p>Each selection is a prediction at the cutoff. The model sees only the preceding five minutes; these graphs show its last 90 seconds. The purple interval is the future 30–60-second target. Orange events are independent annotations shown for review.</p>
<div id="status" class="note"></div><label for="pick">Choose a held-out prediction</label><br><select id="pick"></select>
<div class="card"><div id="headline" class="grid"></div><p id="interpret"></p></div>
<div class="legend"><span>Recorded signal</span><span class="future">Forecast interval</span><span class="event">Annotated OSA</span></div>
<section class="card"><h2>EEG, last 90 seconds before warning</h2><svg id="eeg" role="img" aria-label="EEG trace and event markers"></svg></section>
<section class="card"><h2>ECG, last 90 seconds before warning</h2><svg id="ecg" role="img" aria-label="ECG trace and event markers"></svg></section>
<section class="card"><h2>Measured candidate features</h2><p>“Change” = last 30 seconds minus first 30 seconds of the five-minute history. These values are model inputs, <strong>not</strong> SHAP contributions or proof of cause.</p><div id="features" class="grid"></div></section>
<p><small>Offline research viewer. This is a review sample of held-out prediction windows, not an event-level performance estimate. The signal excerpts stop at the cutoff; future annotation markers are for retrospective evaluation only.</small></p>
</main><script>const data=PAYLOAD;
const pick=document.getElementById('pick');const $=id=>document.getElementById(id);
const fmt=(v,d=3)=>Number.isFinite(v)?Number(v).toFixed(d):'unavailable';
function chart(id,pts,r){const svg=$(id),W=1000,H=150,pad=25;svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
const start=r.cutoff-90,end=r.cutoff+60,x=t=>pad+(t-start)/(end-start)*(W-2*pad);
const vals=pts.map(p=>p[1]);let lo=Math.min(...vals),hi=Math.max(...vals);if(hi<=lo){lo-=1;hi+=1}
const y=v=>H-24-(v-lo)/(hi-lo)*(H-42);let s=`<rect x="${x(r.cutoff+30)}" y="0" width="${x(end)-x(r.cutoff+30)}" height="${H}" fill="#9b8eff" opacity=".22"/>`;
for(const [a,b] of r.events){const L=Math.max(a,start),R=Math.min(b,end);if(R>L)s+=`<rect x="${x(L)}" y="0" width="${x(R)-x(L)}" height="${H}" fill="#f6bd60" opacity=".28"/>`;
if(a>=start&&a<end)s+=`<line x1="${x(a)}" x2="${x(a)}" y1="0" y2="${H}" stroke="#f6bd60" stroke-width="2"/>`}
s+=`<line x1="${x(r.cutoff)}" x2="${x(r.cutoff)}" y1="0" y2="${H}" stroke="white" stroke-dasharray="5 4"/>`;
if(pts.length)s+=`<polyline points="${pts.map(p=>`${x(p[0])},${y(p[1])}`).join(' ')}" fill="none" stroke="#69d0ef" stroke-width="1.4"/>`;
for(const [v,label] of [[start,'−90s'],[r.cutoff,'cutoff'],[r.cutoff+30,'+30s'],[end,'+60s']])s+=`<text x="${x(v)}" y="${H-4}" text-anchor="middle" fill="#eaf1fc" font-size="13">${label}</text>`;svg.innerHTML=s}
function show(i){const r=data.rows[i];if(!r)return;const alert=r.prob>=data.threshold;
$('headline').innerHTML=`<div class="metric">Patient / cutoff<b>${r.subject.replaceAll('<','&lt;')} / ${fmt(r.cutoff,0)}s</b></div><div class="metric">Forecast risk<b>${fmt(r.prob*100,1)}%</b></div><div class="metric">Alert threshold<b>${fmt(data.threshold*100,1)}%</b></div><div class="metric">Later OSA onset in interval<b>${r.target?'Yes':'No'}</b></div>`;
$('interpret').textContent=`${alert?'Alert':'No alert'} at ${r.cutoff}s for an OSA onset during ${r.cutoff+30}–${r.cutoff+60}s. ${r.active?'An OSA event was already active at cutoff; interpret recurrent-onset forecasts separately.':''}`;
chart('eeg',r.eeg,r);chart('ecg',r.ecg,r);
const names={ecg_hr:'Heart rate (beats/min)',ecg_rr_rmssd:'RR-based RMSSD (ms)',ecg_rr_sd:'RR SD (ms)',eeg_alpha:'Relative alpha power',eeg_delta:'Relative delta power',eeg_alpha_delta_ratio:'Alpha/delta ratio'};
$('features').innerHTML=Object.entries(names).map(([k,label])=>`<div class="metric">${label}<b>${fmt(r.features[k])}</b><small>Change: ${fmt(r.features[k+'_change'])}</small></div>`).join('')}
$('status').textContent=data.synthetic?'SYNTHETIC SOFTWARE DEMO — these are fabricated signals and event labels. No patient performance or physiological finding is established.':'REAL DATA — retrospective research review; not a clinical warning device.';
if(data.synthetic)$('status').classList.add('warning');
data.rows.forEach((r,i)=>{let option=document.createElement('option');option.value=i;option.textContent=`${r.subject} · ${r.cutoff}s · ${fmt(r.prob*100,1)}% risk · ${r.target?'event':'no event'}`;pick.append(option)});
pick.addEventListener('change',()=>show(Number(pick.value)));show(0);
</script></html>'''.replace("PAYLOAD", payload)
    (out / "viewer.html").write_text(html, encoding="utf-8")
