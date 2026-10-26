"""Run with python -m sleepforecast or the sleepforecast console command."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .core import Timing, build
from .model import train, predict


def main():
    parser=argparse.ArgumentParser(description="Past-only EEG/ECG apnea-onset forecasting research")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("demo",help="Generate and train synthetic software check; not medical evidence")
    p.add_argument("--out",type=Path,default=Path("forecast_runs/demo"))
    p=sub.add_parser("train",help="Train and evaluate on explicit participant splits")
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    for k,v in asdict(Timing()).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=v)
    p=sub.add_parser("predict",help="Forecast from recordings without labels; trusted model files only")
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("import-csv",help="Convert uniformly sampled synchronized CSV channels to NPZ")
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--time-column",default="time_s")
    p.add_argument("--eeg-column",default="eeg")
    p.add_argument("--ecg-column",default="ecg")
    p.add_argument("--eeg-to-volts",type=float,default=1)
    p.add_argument("--ecg-to-volts",type=float,default=1)
    p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("import-edf",help="List/select two synchronized channels from one EDF/REC recording")
    p.add_argument("--edf",type=Path,required=True)
    p.add_argument("--eeg-channel")
    p.add_argument("--ecg-channel")
    p.add_argument("--out",type=Path)
    a=parser.parse_args()
    try:
        if a.command=="import-edf":
            from .edf import import_edf
            if (a.eeg_channel or a.ecg_channel or a.out) and not (a.eeg_channel and a.ecg_channel and a.out):
                raise ValueError("Supply --eeg-channel, --ecg-channel, and --out together, or omit all to list channel names.")
            labels=import_edf(a.edf,a.out,a.eeg_channel,a.ecg_channel)
            print("Available channels:",labels)
            if a.out: print(f"Saved {a.out}; supply separate scored OSA onset labels and verify synchronization.")
            return
        if a.command=="import-csv":
            d=pd.read_csv(a.csv)
            times=d[a.time_column].to_numpy(float)
            if len(times)<3 or not np.isfinite(times).all():
                raise ValueError("Invalid timestamps.")
            dt=np.diff(times)
            if abs(times[0])>1e-6 or (dt<=0).any() or not np.allclose(dt,np.median(dt),rtol=1e-4,atol=1e-8):
                raise ValueError("Need uniform timestamps starting at zero; align gaps/offsets explicitly.")
            fs=1/np.median(dt)
            if fs<80 or a.eeg_to_volts<=0 or a.ecg_to_volts<=0 or not np.isfinite([a.eeg_to_volts,a.ecg_to_volts]).all():
                raise ValueError("Sampling must be >=80 Hz and unit conversions positive and finite.")
            if a.out.suffix!=".npz" or a.out.exists():
                raise ValueError("Choose a new .npz output file.")
            a.out.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(a.out,eeg=d[a.eeg_column].to_numpy(float)*a.eeg_to_volts,
                                ecg=d[a.ecg_column].to_numpy(float)*a.ecg_to_volts,eeg_fs=fs,ecg_fs=fs)
            print(f"Saved {a.out}; confirm channel identity and synchronization before training.")
            return
        if a.command=="predict":
            if a.out.exists():
                raise ValueError("Prediction output exists; choose a new filename.")
            # joblib is pickle-based: load only your own trusted model artifacts.
            bundle=joblib.load(a.model)
            frame,meta=build(a.manifest,Timing(**bundle["timing"]),labeled=False)
            if bundle["synthetic"] and not meta["synthetic"]:
                raise ValueError("Synthetic demo models cannot be used on real recordings. Train on real labeled data first.")
            result=predict(frame,bundle)
            a.out.parent.mkdir(parents=True,exist_ok=True)
            result.to_csv(a.out,index=False)
            a.out.with_suffix(".audit.json").write_text(json.dumps(meta,indent=2))
            print(f"Saved {len(result)} forecasts to {a.out}")
            return
        if a.command=="demo":
            from .demo import generate
            if a.out.exists():
                raise ValueError("Demo directory already exists; choose a new --out directory.")
            path=generate(a.out/"synthetic_data")
            cfg=Timing()
            out=a.out/"models"
        else:
            path=a.manifest
            cfg=Timing(**{k:getattr(a,k) for k in asdict(Timing())})
            out=a.out
        print("Extracting past-only features and separate future targets...",flush=True)
        frame,meta=build(path,cfg)
        report=train(frame,meta,out,manifest_path=path)
        from .visual import create_viewer
        create_viewer(frame, path, out)
        print(f"{report['status']}: {len(frame)} windows. Results: {out / 'report.json'}")
        print(f"Open this visual report in a browser: {out / 'viewer.html'}")
    except (ValueError,KeyError,FileNotFoundError) as e:
        parser.error(str(e))


if __name__=="__main__":
    main()
