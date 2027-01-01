import json
from pathlib import Path
import numpy as np
import pandas as pd
import tfbrain as tf

m = tf.load("portable/travel.tfb")
h = pd.read_csv("soil/history.csv")
a = pd.read_csv("soil/sunshine.csv")
forecast, trace = m.forecast(h, a, trace=True)
print(forecast.iloc[8])
print(trace[8])
print(m.equation())
print(m.rule())
print(str(m.training_history)[:240])

z = m.encode(h)
print(z)
print(m.step(z, a.sun.iloc[0]))
pred = m.predict(h, a)
values = pred.iloc[:, 1:].to_numpy()
np.testing.assert_allclose(m.predict_from_state(z, a.sun), values, atol=1e-5)
for file in ["day.csv", "moved.csv", "soil/expected.csv"]:
    other = pd.read_csv(file).iloc[:, 1:].to_numpy()
    np.testing.assert_allclose(other, values, rtol=1e-5, atol=1e-6)
    print(file, "max absolute difference", abs(other-values).max())

row = dict(id="case", history=h.to_dict("records"),
           actions=a.to_dict("records"))
Path("cases.jsonl").write_text(json.dumps(row) + "\n")
