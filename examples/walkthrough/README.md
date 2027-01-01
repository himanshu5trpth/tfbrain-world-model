# Reproduce the TFBrain video

These are the Python files from the recorded run. The interface was recreated for privacy. The soil example uses NOAA observations and the Pump example uses synthetic data. See the [soil data credit](../soil/README.md).

## Installation

Use a fresh Python 3.10+ environment. The recording used Python 3.13 on Windows. From the repository root, run the following in PowerShell. Work in a new directory so the research source tree cannot shadow the installed package. Choose a fresh directory for each repeat.

```powershell
New-Item -ItemType Directory demo-take
Copy-Item examples/walkthrough/*.py demo-take/
Set-Location demo-take
python -m pip install tfbrain==1.0.0
tfb --version
tfb doctor
```

The original package name is tfbrain-wm. Either package provides tfb. The scripts here import tfbrain, so install the short name.

## Soil forecast

```powershell
tfb demo soil --out soil
tfb predict soil/soil.tfb --input soil/history.csv --actions soil/sunshine.csv --log full --run-id day01 --show all --out day.csv
tfb explain runs/day01 --step 9 --state soil_10
tfb replay runs/day01 --model soil/soil.tfb
```

The recorded forecast at 10 cm after nine hours was 6.865946 °C. The sunlight schedule is supplied. Replay checks the saved calculation.

## Evaluation

```powershell
tfb evaluate runs/day01 --truth soil/measured.csv
tfb report runs/day01 --out run.pdf
tfb report runs/day01 --out run.html
```

The measured value at that hour was 9.70 °C. Use measured.csv for accuracy and expected.csv for software checks.

## Portable model

```powershell
New-Item -ItemType Directory portable
Copy-Item soil/soil.tfb portable/travel.tfb
tfb predict portable/travel.tfb --input soil/history.csv --actions soil/sunshine.csv --log off --out moved.csv
tfb replay runs/day01 --model portable/travel.tfb
tfb export portable/travel.tfb --out export
```

## Python and batch predictions

After the soil and portable steps, [forecast.py](forecast.py) checks the predictions and creates cases.jsonl. [api_run.py](api_run.py) records an independent Python run.

```powershell
python forecast.py
python api_run.py
tfb predict soil/soil.tfb --batch cases.jsonl --out batch.jsonl
```

## Dashboard

After running forecast.py, paste the single object from cases.jsonl into the dashboard and select Forecast locally. Stop the dashboard with Ctrl+C before starting the API.

```powershell
Get-Content cases.jsonl -Raw | Set-Clipboard
tfb dashboard soil/soil.tfb --port 8765
```

```powershell
tfb serve soil/soil.tfb --port 8766
```

In another terminal in the same directory run

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8766/predict -ContentType application/json -Body (Get-Content cases.jsonl -Raw)
```

## Fitted trees

[prepare.py](prepare.py) writes a synthetic CSV and edits the new Pump configuration. The short training budget demonstrates the software. [modes.py](modes.py) fits the separate Leaf example and other modes. Results may vary with the environment.

```powershell
tfb init pump
python prepare.py
tfb validate-data pump/config.yaml
tfb train pump/config.yaml --dry-run
tfb train pump/config.yaml --name Pump --out models
tfb tree models/Pump/model.tfb
tfb equation models/Pump/model.tfb
python modes.py
tfb export leaf.tfb --out leaf-view
```

Open models/Pump/tree/diagram.pdf for the smooth gates and leaf-view/tree/diagram.pdf for the branching tree. The soil model has one global rule.
