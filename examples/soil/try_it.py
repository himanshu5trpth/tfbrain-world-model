"""Try TFBrain on real data.   python examples/soil/try_it.py      (about 3 minutes on a CPU)
Data: soil.csv, one year of hourly readings from a climate station in the Nevada desert (NOAA, public domain).
Task: read the soil temperature at 5 and 10 cm depth from other sensors, find a rule for the next hour, and forecast 24 hours for a given sunshine.
For your own data: change FILE, SENSORS, STATES and ACTION. One row = one time step, the action in a row is the one that led to that row."""
import os, sys, time
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from tfbrain_wm import full

FILE = os.path.join(HERE, "soil.csv")
SENSORS = ["air", "surface", "humidity", "moisture_5", "soil_20", "soil_50", "sun"]      # what the model sees, 8 hours at a time
STATES = ["soil_5", "soil_10"]                                                            # what it must name, from 300 labelled hours
ACTION, SCALE = "sun", 1000                                                               # W/m2 -> kW/m2
PAST, AHEAD, LABELS, SEED = 8, 24, 300, 0

d = pd.read_csv(FILE, parse_dates=["time"]); X, Y = d[SENSORS].values.astype("float32"), d[STATES].values.astype("float32"); u = (d[ACTION].values / SCALE).astype("float32"); L = PAST + AHEAD
test = (d.time.dt.day >= 22).values; filled = d.notna().all(axis=1).values      # day 1 to 21 of every month: training. Day 22 to the end: test
def windows(part): return np.array([i for i in range(L, len(d) - L, 3) if part[i:i + L].all() and filled[i + PAST - 24:i + L].all()])
mean, spread = np.nanmean(X[~test], 0), np.nanstd(X[~test], 0); X = (X - mean) / spread
cut = lambda A, W, a, b: torch.tensor(np.stack([A[i + a:i + b] for i in W]))

class Frames:
    """the recorded numbers are the sensors"""
    shape = (PAST, len(SENSORS))
    def __call__(self, S, g=None): return S

def main():
    torch.manual_seed(SEED); W, V = windows(~test), windows(test); print(f"{len(W)} training windows, {len(V)} test windows")
    S, U, y = cut(X, W, 0, L), cut(u, W, PAST, L), cut(Y, W, 0, L); g = torch.Generator().manual_seed(SEED); e, t = torch.randint(len(W), (LABELS,), generator=g), torch.randint(AHEAD, (LABELS,), generator=g); t0 = time.time()
    m = full.fit(Frames(), S, U, torch.ones(U.shape, dtype=torch.bool), STATES, SEED, labels=(e, t, y[e, t + PAST - 1]), steps=1500, rows=4000, batch=128, pop=48, gens=20, search_at=(.4, .7), action=ACTION)
    print(f"trained in {time.time() - t0:.0f} s\n\nThe rule for one hour (temperatures in C, sun in kW/m2):\n{m.equation()}\n")
    z = m.encode(cut(X, V, 0, PAST)); U, true = cut(u, V, PAST, L), cut(Y, V, PAST, L); P = []
    for k in range(AHEAD): z = m.predict(z, U[:, k]); P.append(z)
    error = lambda p: "".join(f"{float(q):10.2f}" for q in (p - true).pow(2).mean((0, 1)).sqrt())
    print("Forecast of the next 24 hours, typical error in C" + "\n" + " " * 34 + "".join(f"{s:>10}" for s in STATES))
    print("TFBrain                           " + error(torch.stack(P, 1))); print("nothing changes                   " + error(cut(Y, V, PAST - 1, PAST).expand_as(true))); print("same hour of the day before       " + error(cut(Y, V, PAST - 24, L - 24)))
if __name__ == "__main__": main()
