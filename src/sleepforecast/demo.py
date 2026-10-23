"""Deterministic artificial waveforms for software verification, not evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def generate(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    records=[]
    fs,duration=100,1500
    t=np.arange(fs*duration)/fs
    for i in range(12):
        onsets=np.arange(390,1400,180)+rng.integers(-25,26,size=6)
        prec=np.zeros_like(t)
        for onset in onsets:
            prec+=((t>=onset-90)&(t<onset)).astype(float)
        eeg=(20*np.sin(2*np.pi*6*t)+(8+18*prec)*np.sin(2*np.pi*10*t)+rng.normal(0,4,len(t))) * 1e-6
        bt=[]
        now=.5
        while now<duration-.5:
            bt.append(now)
            v=prec[min(int(now*fs),len(t)-1)]
            now+=max(.5,.9-.1*v+.04*np.sin(now*1.7)+rng.normal(0,.012))
        ecg=rng.normal(0,1e-5,len(t))
        for b in bt:
            j=int(b*fs)
            lo,hi=max(0,j-8),min(len(t),j+9)
            ecg[lo:hi]+=.001*np.exp(-((np.arange(lo,hi)-j)/2)**2)
        stem=f"synthetic_{i:02d}"
        np.savez_compressed(root/f"{stem}.npz",eeg=eeg.astype("float32"),ecg=ecg.astype("float32"),eeg_fs=fs,ecg_fs=fs)
        pd.DataFrame({"start_s":onsets,"end_s":onsets+20,"kind":"osa"}).to_csv(root/f"{stem}_events.csv",index=False)
        records.append({"record_id":stem,"subject_id":stem,"split":"train" if i<6 else "validation" if i<9 else "test",
            "signals":f"{stem}.npz","events":f"{stem}_events.csv",
            "osa_scored_intervals":[[0,duration]]})
    path=root/"manifest.json"
    path.write_text(json.dumps({"schema_version":1,"synthetic":True,"records":records},indent=2))
    return path
