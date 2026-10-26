"""Explicit single-file EDF channel selection; respiratory labels stay separate."""
from pathlib import Path
import numpy as np


def import_edf(path, out, eeg_name=None, ecg_name=None):
    try:
        import pyedflib
    except ImportError as e:
        raise ValueError("EDF import needs: python -m pip install pyedflib") from e
    path = Path(path)
    out = Path(out) if out is not None else None
    if not path.is_file():
        raise FileNotFoundError(path)
    with pyedflib.EdfReader(str(path)) as f:
        labels = list(f.getSignalLabels())
        if eeg_name is None or ecg_name is None:
            return labels
        if labels.count(eeg_name) != 1 or labels.count(ecg_name) != 1 or eeg_name == ecg_name:
            raise ValueError(f"Specify two distinct exact channel labels; available: {labels}")
        channels = {}
        for name, key in [(eeg_name,"eeg"),(ecg_name,"ecg")]:
            i = labels.index(name)
            unit = f.getPhysicalDimension(i).strip().lower().replace("µ","u").replace("μ","u")
            scales = {"v":1.0,"mv":1e-3,"uv":1e-6}
            if unit not in scales:
                raise ValueError(f"Unrecognized {name} physical unit {unit!r}; convert manually and document the units.")
            channels[key] = np.asarray(f.readSignal(i),dtype=np.float32)*scales[unit]
            channels[key+"_fs"] = float(f.getSampleFrequency(i))
    if out.suffix.lower() != ".npz" or out.exists():
        raise ValueError("Choose a new .npz output file.")
    durations = [len(channels[k])/channels[k+"_fs"] for k in ["eeg","ecg"]]
    if abs(durations[0]-durations[1]) > max(1/channels["eeg_fs"],1/channels["ecg_fs"]):
        raise ValueError("EDF channels have different durations or offsets; verify and align before import.")
    if min(channels["eeg_fs"],channels["ecg_fs"]) < 80:
        raise ValueError("Selected channels must have native sample rates >=80 Hz.")
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**channels)
    return labels
