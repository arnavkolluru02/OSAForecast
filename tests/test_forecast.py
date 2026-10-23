"""Checks for the failure modes that invalidate forecasting claims."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from sleepforecast.core import Timing, features, manifest, targets


class ForecastTests(unittest.TestCase):
    def test_future_mutation_cannot_change_features(self):
        fs=100
        t=np.arange(700*fs)/fs
        ecg=np.zeros(len(t))
        for b in np.arange(.5,700,.9):
            ecg+=np.exp(-((t-b)/.015)**2)*.001
        d={"eeg":np.sin(t*2*np.pi*10)*1e-5,"ecg":ecg,"eeg_fs":fs,"ecg_fs":fs,"duration":700}
        before=features(d,300,Timing())
        d["eeg"][300*fs:]=np.nan
        d["ecg"][300*fs:]=1e6
        self.assertEqual(before,features(d,300,Timing()))

    def test_half_open_forecast_and_missing_coverage(self):
        events=pd.DataFrame({"start_s":[330,360],"end_s":[340,370],"kind":["osa","osa"]})
        self.assertEqual(targets(events,[[0,900]],300,Timing())["osa_target"],1)
        self.assertEqual(targets(events.iloc[1:],[[0,900]],300,Timing())["osa_target"],0)
        self.assertTrue(np.isnan(targets(events,[[0,350]],300,Timing())["osa_target"]))

    def test_participant_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"m.json"
            rows=[{"record_id":str(i),"subject_id":"same","split":s,"signals":"a.npz","events":"e.csv","beats":"b.csv"}
                  for i,s in enumerate(["train","test"])]
            p.write_text(json.dumps({"schema_version":1,"records":rows}))
            with self.assertRaisesRegex(ValueError,"Participant leakage"):
                manifest(p)

    def test_short_or_negative_timing_rejected(self):
        with self.assertRaises(ValueError): Timing(gap=0)
        with self.assertRaises(ValueError): Timing(history=30)


if __name__=="__main__": unittest.main()
