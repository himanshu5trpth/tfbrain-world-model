"""Makes data/fan.npz from the wind tunnel recordings of the Causal Chambers (Gamella, Peters, Buehlmann, arXiv 2404.11341, CC BY 4.0), dataset wt_intake_impulse_v1.
   python fan_data.py folder_with_the_csv_files
Only cleaning: single-sample tachometer glitches (> 100 rpm from the median of 5 neighbours) take that median."""
import sys, os, numpy as np, pandas as pd
from scipy.signal import medfilt
OBS = ["current_in", "current_out", "p_upwind", "p_downwind", "p_intake", "mic", "signal_1", "signal_2", "hatch", "load_in"]
# name: (recording, first row, rows). Second fan off or full: training, testing and (later rows) development. Second fan at half: never seen in training.
FILES = dict(slow=("load_out_0.01_osr_downwind_4", 0, 60000), fast=("load_out_1_osr_downwind_4", 0, 60000), dev_slow=("load_out_0.01_osr_downwind_4", 150000, 30000), dev_fast=("load_out_1_osr_downwind_4", 150000, 30000), half=("load_out_0.5_osr_downwind_4", 0, 60000))
if __name__ == "__main__":
    out = {}
    for k, (f, i, n) in FILES.items():
        d = pd.read_csv(os.path.join(sys.argv[1], f + ".csv")).iloc[i:i + n]; a = d.pressure_ambient; rpm = []
        for c in ("rpm_in", "rpm_out"): v = d[c].values; m = medfilt(v, 5); rpm.append(np.where(np.abs(v - m) > 100, m, v) / 1000)
        out[k + "_o"] = np.c_[d.current_in, d.current_out, d.pressure_upwind - a, d.pressure_downwind - a, d.pressure_intake - a, d.mic, d.signal_1, d.signal_2, d.hatch, d.load_in].astype("float32"); out[k + "_y"] = np.stack(rpm, 1).astype("float32"); out[k + "_u"] = d.load_in.values.astype("float32")
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"); os.makedirs(p, exist_ok=True); np.savez_compressed(os.path.join(p, "fan.npz"), **out); print({k: v.shape for k, v in out.items()})
