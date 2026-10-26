"""Portable offline signal explorer for held-out forecasts."""
from pathlib import Path
import base64
import json

import numpy as np
import pandas as pd
import joblib

from .core import manifest, load_signals
from .model import grouped_attribution


FEATURES = ["ecg_hr", "ecg_rr_rmssd", "ecg_rr_sd", "eeg_alpha", "eeg_delta",
            "eeg_alpha_delta_ratio"]


def create_viewer(frame, path, out):
    """Embed raw test signals so the entire recording can be browsed offline."""
    out = Path(out)
    pred = pd.read_csv(out / "combined_test_predictions.csv")
    bundle = joblib.load(out / "combined.joblib")  # Load only the model created in this run.
    ecg = pd.read_csv(out / "ecg_only_test_predictions.csv")
    keys = ["subject_id", "record_id", "cutoff_s"]
    pred = pred.merge(ecg[keys + ["osa_probability"]].rename(columns={"osa_probability":"ecg_probability"}),
                      on=keys, how="left", validate="one_to_one")
    if pred.ecg_probability.isna().any():
        raise ValueError("ECG-only predictions do not match combined predictions.")
    report = json.loads((out / "report.json").read_text())
    provenance = json.loads((out / "provenance.json").read_text())
    threshold = report["variants"]["combined"].get("matched_budget",{}).get("threshold",report["variants"]["combined"]["osa"]["threshold"])
    ecg_threshold = report["variants"]["ecg_only"].get("matched_budget",{}).get("threshold",report["variants"]["ecg_only"]["osa"]["threshold"])
    spec = manifest(path)
    files = {r["record_id"]: r for r in spec["records"]}
    recordings = []
    # The CSV and report include all test recordings. Limit embedded raw signals
    # so the standalone HTML can still open on larger real data collections.
    for record_id, group in list(pred.groupby("record_id", sort=False))[:3]:
        r = files[record_id]
        d = load_signals(r["signals"])
        events = pd.read_csv(r["events"])
        osa = events[events.kind == "osa"]
        windows = []
        for row in group.itertuples():
            features = {k: float(getattr(row, k)) for k in FEATURES}
            features.update({k + "_change": float(getattr(row, k + "_change")) for k in FEATURES})
            probe = grouped_attribution(bundle, row._asdict())
            windows.append({"t": int(row.cutoff_s), "p": float(row.osa_probability),
                            "ecg_p": float(row.ecg_probability),
                            "probe": probe,
                            "target": int(row.osa_target) if pd.notna(row.osa_target) else None,
                            "active": int(row.osa_active_at_cutoff) if pd.notna(row.osa_active_at_cutoff) else None,
                            "f": features})
        channels = {}
        for key in ["eeg", "ecg"]:
            samples = np.asarray(d[key], dtype="<f4")
            channels[key] = {"fs": d[key + "_fs"], "data": base64.b64encode(samples.tobytes()).decode("ascii")}
        recordings.append({"id": record_id, "subject": str(r["subject_id"]),
                           "duration": d["duration"], "channels": channels,
                           "events": [[float(e.start_s), float(e.end_s)] for e in osa.itertuples()],
                           "windows": windows})
    data = {"records": recordings, "record_count": int(pred.record_id.nunique()),
            "threshold": threshold, "ecg_threshold": ecg_threshold,
            "event_summary": {name: report["variants"][name].get("matched_budget",{}).get("test_event_warnings",report["variants"][name].get("event_warnings"))
                              for name in ["combined", "ecg_only"]},
            "synthetic": bool(spec.get("synthetic")),
            "quality_audit": provenance.get("records", []),
            "history": report["timing"]["history"], "gap": report["timing"]["gap"],
            "horizon": report["timing"]["horizon"]}
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    html = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSA forecast | signal explorer</title><style>
body{font:15px/1.45 system-ui,sans-serif;background:#0b1423;color:#eaf1fc;margin:0}main{max-width:1200px;margin:auto;padding:20px}
h1{margin:0}h2{font-size:1.08rem}.card,.note{background:#17253b;border:1px solid #38506e;border-radius:10px;padding:15px;margin:12px 0}
.warning{border-color:#f6bd60;background:#43321d}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:9px}
.metric{background:#21354f;border-radius:7px;padding:10px}.metric b{display:block;font-size:1.13rem}
button,select{font:inherit;padding:7px 10px;border-radius:6px;background:#edf3fc;color:#11213b;border:0;cursor:pointer;margin:3px}
button:focus,select:focus,input:focus{outline:3px solid #f6bd60}button[aria-pressed=true]{background:#f6bd60}
input[type=range]{width:100%}canvas{width:100%;height:170px;display:block;background:#0d1c30;border-radius:6px;cursor:crosshair}
#overview{height:115px}.legend{display:flex;flex-wrap:wrap;gap:16px}.legend i{display:inline-block;width:13px;height:13px;margin-right:6px}
small{color:#bacbe2}.row{display:flex;align-items:center;flex-wrap:wrap;gap:6px}.row label{margin-left:10px}
</style><main><h1>OSA forecast: explore a recording</h1>
<p>Move through EEG and ECG together. Blue markers are combined-model warnings and green markers are ECG-only warnings at the prediction time; orange markers are independently scored OSA onsets. The shaded purple interval is 30–60 seconds after the selected warning.</p>
<p class="row"><a href="#event-results">Event results</a><a href="#signal-quality">Rejected windows</a><a href="#risk-explanation">Risk explanations</a><a href="#data-guide">EDF import and protocol</a></p>
<div id="status" class="note"></div><div class="card row"><label for="record">Patient recording</label><select id="record"></select>
<button id="prev">← 30 seconds</button><button id="next">30 seconds →</button>
<label for="zoom">Visible time</label><select id="zoom"><option value="15">15 seconds</option><option value="30">30 seconds</option><option value="90" selected>90 seconds</option><option value="300">5 minutes</option><option value="900">15 minutes</option></select>
<button id="marker" aria-pressed="false">Add my marker</button><button id="export">Download my markers</button></div>
<div class="card" id="event-results"><h2>Event warnings across all test recordings</h2><p>These numbers summarize the entire held-out test split, not just the recording selected below. An event counts as warned about when an alert falls 30–60 seconds before its annotated onset. Repeated alerts within 60 seconds are counted once.</p><div id="summary" class="grid"></div><p><small>Both thresholds were selected on validation recordings using the same target: at most 1 false alert per scored hour. Actual test false-alert rates may differ. Tiny datasets make this estimate very coarse. Synthetic demo results are not patient evidence.</small></p></div>
<div class="card" id="signal-quality"><h2>Signal window audit</h2><p>Each attempted five-minute input window may be rejected for unusable signal data. Counts below include all split recordings; a zero means this synthetic demo produced no rejected windows. Detailed reasons are also saved in models/provenance.json.</p><div id="audit" class="grid"></div></div>
<div class="card"><label for="scroll">Scroll through the recording</label><input id="scroll" type="range" min="0" max="1000" value="0"><div id="range"></div>
<h2>Whole recording: click a warning or OSA onset to jump there</h2><canvas id="overview" aria-label="Full recording with warning and event markers"></canvas></div>
<div class="legend"><span><i style="background:#63ccec"></i>Signal</span><span><i style="background:#58a6ff"></i>EEG + ECG warning</span><span><i style="background:#71d3a0"></i>ECG-only warning</span><span><i style="background:#f6bd60"></i>Scored OSA onset</span><span><i style="background:#9d89ef"></i>Future forecast interval</span><span><i style="background:#f07196"></i>Your review marker</span></div>
<div class="card"><h2>EEG signal <small>(wheel or drag left/right to move)</small></h2><canvas id="eeg" aria-label="Scrollable EEG waveform"></canvas></div>
<div class="card"><h2>ECG signal <small>(wheel or drag left/right to move)</small></h2><canvas id="ecg" aria-label="Scrollable ECG waveform"></canvas></div>
<div class="card"><h2>Selected forecast</h2><div id="selection" class="grid"></div><p id="meaning"></p>
<label for="forecast">Choose prediction</label><select id="forecast"></select></div>
<div class="card" id="risk-explanation"><h2>Why the combined model's risk changed</h2><p>Select a forecast above to see EEG alpha/delta, other EEG, ECG heartbeat timing, and ECG quality contributions. Positive percentages raised this model's risk relative to a training reference profile; negative percentages lowered it. These are model probes, not physiological causes. Correlated measurements and unrealistic combinations can change the accounting.</p><div id="explanations" class="grid"></div></div>
<div class="card"><h2>Candidate feature history</h2><label for="feature">Feature</label><select id="feature"></select><canvas id="trend" aria-label="Feature values across prediction times"></canvas>
<p><small>Feature values use the five minutes before each prediction. RR-based RMSSD is an estimate from detected peaks. A feature's trend and a model prediction do not prove physiological cause.</small></p><div id="features" class="grid"></div></div>
<p><small>Blue warning markers are forecast cutoffs, not detected OSA onsets. Orange onset markers come from labels used only for retrospective evaluation. Your pink markers are personal review notes; they do not change predictions. Use Download my markers to keep them.</small></p>
<div class="card" id="data-guide"><h2>Real data importer and study protocol</h2><p>EDF import is a command in the project, not a button in this synthetic viewer. In your project terminal, install the optional reader with <code>.\.venv\Scripts\python.exe -m pip install pyedflib</code>, then list channel names using <code>.\.venv\Scripts\python.exe -m sleepforecast import-edf --edf private_data\night.rec</code>. Choose both channel names and an output NPZ as described in <strong>docs/FORECAST_DATA.md</strong>. Respiratory onset labels must be supplied separately.</p><p>The written evaluation rules are in <strong>docs/STUDY_PROTOCOL.md</strong> in the project folder. The event counts and alert matching rules above are its software implementation. This synthetic viewer cannot establish clinical forecasting accuracy.</p></div>
</main><script>const DATA=PAYLOAD;
const el=id=>document.getElementById(id),format=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
const names={ecg_hr:'Heart rate (beats/min)',ecg_rr_rmssd:'RR-based RMSSD (ms)',ecg_rr_sd:'RR SD (ms)',eeg_alpha:'Relative alpha power',eeg_delta:'Relative delta power',eeg_alpha_delta_ratio:'Alpha/delta ratio'};
for(const [key,title] of [['combined','EEG + ECG'],['ecg_only','ECG only']]){let s=DATA.event_summary[key],card=document.createElement('div');card.className='metric';let heading=document.createElement('b');heading.textContent=title;card.append(heading);for(const line of [`Events warned about: ${s?.events_warned??'—'} of ${s?.events??'—'}`,`False alerts: ${s?.false_alerts??'—'} (${s?.false_alerts_per_hour==null?'—':format(s.false_alerts_per_hour,2)} per scored hour)`,`Median warning lead: ${s?.median_lead_seconds==null?'—':format(s.median_lead_seconds,1)+' seconds'}`]){let p=document.createElement('p');p.textContent=line;card.append(p)}el('summary').append(card)}
for(const r of DATA.quality_audit){let card=document.createElement('div');card.className='metric';let reasons=Object.entries(r.rejection_reasons||{}).map(([why,n])=>`${why}: ${n}`).join('; ');card.textContent=`${r.record_id}: ${r.rows} accepted, ${r.rejected_signal_windows} rejected. ${reasons||'No rejection reasons.'}`;el('audit').append(card)}
let index=0,selected=0,center=300,width=90,adding=false,markers={};
const rec=()=>DATA.records[index];
function samples(channel){let binary=atob(channel.data),buf=new ArrayBuffer(binary.length),bytes=new Uint8Array(buf);for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);return new Float32Array(buf)}
DATA.records.forEach(r=>{r.channels.eeg.values=samples(r.channels.eeg);r.channels.ecg.values=samples(r.channels.ecg);markers[r.id]=[]});
function canvas(id){let c=el(id),ratio=window.devicePixelRatio||1,w=Math.max(400,Math.round(c.clientWidth*ratio)),h=Math.round(c.clientHeight*ratio);if(c.width!==w||c.height!==h){c.width=w;c.height=h}return [c.getContext('2d'),w,h]}
const left=()=>Math.max(0,Math.min(center-width/2,rec().duration-width));
function visible(t){return (t-left())/width}
function drawMarks(ctx,w,h,l=left(),span=width){const r=rec(),x=t=>(t-l)/span*w;
ctx.fillStyle='rgba(157,137,239,.19)';let s=r.windows[selected];if(s){let a=s.t+DATA.gap,b=a+DATA.horizon;ctx.fillRect(x(a),0,x(b)-x(a),h)}
ctx.strokeStyle='#f6bd60';ctx.lineWidth=2;for(const [a] of r.events){if(a>=l&&a<=l+span){ctx.beginPath();ctx.moveTo(x(a),0);ctx.lineTo(x(a),h);ctx.stroke()}}
ctx.strokeStyle='#58a6ff';for(let row of r.windows){if(row.p>=DATA.threshold&&row.t>=l&&row.t<=l+span){ctx.beginPath();ctx.moveTo(x(row.t),0);ctx.lineTo(x(row.t),h);ctx.stroke()}}
ctx.strokeStyle='#71d3a0';for(let row of r.windows){if(row.ecg_p>=DATA.ecg_threshold&&row.t>=l&&row.t<=l+span){ctx.beginPath();ctx.moveTo(x(row.t)+3,0);ctx.lineTo(x(row.t)+3,h);ctx.stroke()}}
ctx.strokeStyle='#f07196';for(let t of markers[r.id]){if(t>=l&&t<=l+span){ctx.beginPath();ctx.moveTo(x(t),0);ctx.lineTo(x(t),h);ctx.stroke()}}
if(s){ctx.strokeStyle='white';ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(x(s.t),0);ctx.lineTo(x(s.t),h);ctx.stroke();ctx.setLineDash([])}}
function label(ctx,w,h,l,span){ctx.fillStyle='#eaf1fc';ctx.font=`${Math.max(13,Math.round(h*.085))}px system-ui`;ctx.fillText(`${format(l,0)}s`,10,h-9);ctx.fillText(`${format(l+span,0)}s`,w-65,h-9)}
function waveform(id,key){let [ctx,w,h]=canvas(id),r=rec(),ch=r.channels[key],v=ch.values,fs=ch.fs,l=left();ctx.clearRect(0,0,w,h);drawMarks(ctx,w,h);let a=Math.max(0,Math.floor(l*fs)),b=Math.min(v.length,Math.ceil((l+width)*fs));let min=Infinity,max=-Infinity;
for(let i=a;i<b;i++){if(v[i]<min)min=v[i];if(v[i]>max)max=v[i]}if(!(max>min)){min=-1;max=1}
let margin=(max-min)*.12,minY=min-margin,maxY=max+margin;ctx.strokeStyle='#68d0ed';ctx.lineWidth=Math.max(1,window.devicePixelRatio||1);ctx.beginPath();
for(let x=0;x<w;x++){let i0=Math.max(a,Math.floor((l+x/w*width)*fs)),i1=Math.min(b,Math.max(i0+1,Math.ceil((l+(x+1)/w*width)*fs)));let low=Infinity,high=-Infinity;
for(let i=i0;i<i1;i++){low=Math.min(low,v[i]);high=Math.max(high,v[i])}if(Number.isFinite(low)){let y1=(1-(low-minY)/(maxY-minY))*(h-30)+5,y2=(1-(high-minY)/(maxY-minY))*(h-30)+5;ctx.moveTo(x,y1);ctx.lineTo(x,y2)}}ctx.stroke();label(ctx,w,h,l,width)}
function overview(){let [ctx,w,h]=canvas('overview'),r=rec(),span=r.duration;ctx.clearRect(0,0,w,h);ctx.fillStyle='rgba(99,204,236,.1)';ctx.fillRect(0,0,w,h);
ctx.fillStyle='rgba(157,137,239,.28)';ctx.fillRect(left()/span*w,0,width/span*w,h);
for(let row of r.windows){let x=row.t/span*w;ctx.fillStyle=row.p>=DATA.threshold?'#58a6ff':'#7a8495';ctx.fillRect(x,17,Math.max(2,w/span*DATA.horizon),Math.max(3,row.p*(h-42)))}
ctx.strokeStyle='#f6bd60';ctx.lineWidth=2;for(let [t] of r.events){let x=t/span*w;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}
ctx.strokeStyle='#f07196';for(let t of markers[r.id]){let x=t/span*w;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}label(ctx,w,h,0,span)}
function trend(){let [ctx,w,h]=canvas('trend'),r=rec(),key=el('feature').value,values=r.windows.map(x=>x.f[key]).filter(Number.isFinite);ctx.clearRect(0,0,w,h);if(!values.length)return;
let low=Math.min(...values),high=Math.max(...values);if(high===low)high=low+1;ctx.strokeStyle='#e2b77d';ctx.lineWidth=2;ctx.beginPath();r.windows.forEach((p,i)=>{let x=p.t/r.duration*w,y=(1-(p.f[key]-low)/(high-low))*(h-34)+8;if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.stroke();drawMarks(ctx,w,h,0,r.duration);ctx.fillStyle='#fff';ctx.fillText(`${format(low,2)} to ${format(high,2)}`,10,18);label(ctx,w,h,0,r.duration)}
function draw(){let r=rec();width=Number(el('zoom').value);center=Math.max(width/2,Math.min(r.duration-width/2,center));el('scroll').value=Math.round((center-width/2)/Math.max(1,r.duration-width)*1000);
el('range').textContent=`Showing ${format(left(),0)}–${format(left()+width,0)} seconds of ${format(r.duration,0)} seconds. Drag the slider, wheel over a signal, or click the full recording.`;
waveform('eeg','eeg');waveform('ecg','ecg');overview();trend();showSelection()}
function showSelection(){let r=rec(),p=r.windows[selected];if(!p)return;el('forecast').value=selected;
let items=[['Prediction time',`${p.t}s`],['EEG + ECG risk',`${format(p.p*100,1)}%`],['ECG-only risk',`${format(p.ecg_p*100,1)}%`],['Combined warning',p.p>=DATA.threshold?'Yes':'No'],['ECG-only warning',p.ecg_p>=DATA.ecg_threshold?'Yes':'No'],['Forecast interval',`${p.t+DATA.gap}–${p.t+DATA.gap+DATA.horizon}s`],['Scored onset in interval',p.target?'Yes':'No']];
el('selection').replaceChildren(...items.map(([name,value])=>{let d=document.createElement('div');d.className='metric';d.textContent=name;let b=document.createElement('b');b.textContent=value;d.append(b);return d}));
el('meaning').textContent=`The model used only signal data before ${p.t}s. ${p.active?'An OSA event was active at the prediction time; this is a recurrent onset example.':''}`;
el('features').replaceChildren(...Object.entries(names).map(([k,name])=>{let d=document.createElement('div');d.className='metric';d.textContent=name;let b=document.createElement('b');b.textContent=format(p.f[k],3);d.append(b);let small=document.createElement('small');small.textContent='Change: '+format(p.f[k+'_change'],3);d.append(small);return d}));
el('explanations').replaceChildren(...[['Training reference risk',p.probe.reference_probability],...Object.entries(p.probe.contributions)].map(([name,v])=>{let d=document.createElement('div');d.className='metric';d.textContent=name;let b=document.createElement('b');b.textContent=(name==='Training reference risk'?'':v>=0?'+':'')+format(v*100,1)+' percentage points';d.append(b);return d}))}
function choose(i,jump=true){selected=i;if(jump)center=rec().windows[i].t+15;draw()}
function record(i){index=i;selected=rec().windows.findIndex(p=>p.target&&p.p>=DATA.threshold);if(selected<0)selected=rec().windows.findIndex(p=>p.target);if(selected<0)selected=0;center=(rec().windows[selected]?.t||width/2)+15;el('forecast').replaceChildren(...rec().windows.map((p,j)=>{let o=document.createElement('option');o.value=j;o.textContent=`${p.t}s · ${format(p.p*100,1)}% risk · ${p.target?'OSA onset':'no onset'}`;return o}));draw()}
DATA.records.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.subject+' / '+r.id;el('record').append(o)});
Object.entries(names).forEach(([key,name])=>{let o=document.createElement('option');o.value=key;o.textContent=name;el('feature').append(o)});el('feature').value='eeg_alpha_delta_ratio';
el('status').textContent=(DATA.synthetic?'SYNTHETIC DEMO: all signals and OSA labels were fabricated. This only demonstrates the software; it is not patient evidence.':'Retrospective research viewer: forecasts require independent patient validation before clinical use.')+` Showing ${DATA.records.length} of ${DATA.record_count} test recordings; the CSV and report cover all test recordings.`;if(DATA.synthetic)el('status').classList.add('warning');
el('record').onchange=()=>record(Number(el('record').value));el('forecast').onchange=()=>choose(Number(el('forecast').value));el('feature').onchange=draw;
el('zoom').onchange=draw;el('prev').onclick=()=>{center-=30;draw()};el('next').onclick=()=>{center+=30;draw()};
el('scroll').oninput=()=>{center=width/2+Number(el('scroll').value)/1000*Math.max(0,rec().duration-width);draw()};
el('marker').onclick=()=>{adding=!adding;el('marker').setAttribute('aria-pressed',adding);el('marker').textContent=adding?'Click EEG or ECG to place marker':'Add my marker'};
for(let id of ['eeg','ecg']){let c=el(id),drag=null;c.onwheel=e=>{e.preventDefault();center+=Math.sign(e.deltaY)*Math.max(1,width*.12);draw()};
c.onpointerdown=e=>{drag={x:e.clientX,center};c.setPointerCapture(e.pointerId)};
c.onpointerup=e=>{if(!drag)return;let dx=e.clientX-drag.x;if(Math.abs(dx)>4){center=drag.center-dx/c.clientWidth*width;draw()}else if(adding){let t=left()+e.offsetX/c.clientWidth*width;markers[rec().id].push(Math.round(t*10)/10);adding=false;el('marker').setAttribute('aria-pressed','false');el('marker').textContent='Add my marker';draw()}drag=null};}
el('overview').onclick=e=>{let t=e.offsetX/el('overview').clientWidth*rec().duration;let candidates=[...rec().windows.map((p,i)=>({t:p.t,i})),...rec().events.map(([t])=>({t,i:null}))];let best=candidates.reduce((a,b)=>Math.abs(b.t-t)<Math.abs(a.t-t)?b:a);center=best.t;if(best.i!==null)selected=best.i;draw()};
el('export').onclick=()=>{let rows=Object.entries(markers).flatMap(([record,times])=>times.map(t=>({record_id:record,time_s:t})));let csv='record_id,time_s\n'+rows.map(r=>JSON.stringify(r.record_id)+','+r.time_s).join('\n');let blob=new Blob([csv],{type:'text/csv'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='my_review_markers.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
window.onresize=draw;record(0);
</script></html>'''.replace('PAYLOAD', payload)
    (out / "viewer.html").write_text(html, encoding="utf-8")
