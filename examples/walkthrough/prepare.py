from pathlib import Path
import numpy as np
import pandas as pd
import yaml

t = np.arange(400) * .1
u = np.sin(2*t + 2)
y = np.where(u > 0, np.sin(t), np.cos(t))
df = pd.DataFrame(dict(
    time=pd.date_range("2025-01-01", periods=len(t), freq="h"),
    sensor=y + .05*u, command=u, temperature=y))
df.to_csv("pump/data.csv", index=False)
p = Path("pump/config.yaml")
c = yaml.safe_load(p.read_text())
c.update(steps=12, batch=16, rows=300, pop=16,
         gens=3, horizon=8, tree="split")
p.write_text(yaml.safe_dump(c))
