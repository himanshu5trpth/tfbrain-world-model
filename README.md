<p align="center"><img src="icons/brand/v2-wordmark-transparent.png" alt="TFBrain" width="390"></p>

# TFBrain · A world model that shows its equation

![license Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-00796B) ![package 1.0.0](https://img.shields.io/badge/package-1.0.0-29649A) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-69548D) ![runtime CPU](https://img.shields.io/badge/runtime-CPU-26734D)

Which term turns a moving cart around? TFBrain estimates named states from eight sensor frames. A learned equation advances those states and shows how each term contributes to the forecast.

[![Install TFBrain, explain a forecast, train a model and replay the result](media/tfbrain-flagship.gif)](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough)

*Actual TFBrain inputs and outputs. Interface recreated for privacy. [Reproduce this demo](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough).*

**Soil data credit.** Thanks to NOAA National Centers for Environmental Information for the [2024 hourly observations from Mercury 3 SSW, Nevada](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/2024/CRNH0203-2024-NV_Mercury_3_SSW.txt). [Diamond et al. (2013)](https://doi.org/10.1175/BAMS-D-12-00170.1) describe the U.S. Climate Reference Network. [Bell et al. (2013)](https://doi.org/10.1175/JHM-D-12-0146.1) describe its soil measurements.

**Actual TFBrain run.** At hour 9, the deeper layer contributes −0.683°C. The shallow layer and sunlight add 0.519°C together. The predicted temperature falls from 7.029°C to 6.866°C.

[Explore 19 figures](FIGURES.md) · [Check all 51 study groups](docs/EXPERIMENTS.md) · [See the saved Bumper rule](results/pipe/main/100_bumper_redo2/)

## Try the packaged model

From outside this research checkout, run the following in a clean environment.

```bash
pip install tfbrain
tfb demo soil --out soil
tfb predict soil/soil.tfb --input soil/history.csv --actions soil/sunshine.csv --log full --run-id day01 --out day.csv
tfb explain runs/day01 --step 9 --state soil_10
```

## How do I run the CPU example?

From the repository root with Python 3.10 or later, run the following commands. The source example fits a model in memory. The terminal walkthrough above uses the portable package.

```bash
python -m pip install -r requirements.txt
python examples/soil/try_it.py
```

## What can you check in a learned equation?

These results come from 11 simulated worlds with 10 seeds each. The soil demo above is a separate application.

- **Does the forecast hold up?** Under sustained extreme commands, the equation beat the internal neural transition on **all 10 seeds in 8 of 11 worlds**. Across all eleven, geometric mean error was **37.64% lower**. Pendulum, SIR and Thermostat favored the neural update on average.
- **Does the command have the right strength?** In **97 of 100 eligible fits**, the learned command coefficient was within 5% of its known value. The candidate library included these terms. The model still had to estimate their strength.
- **Can the equation guide a decision?** In Lotka, **all 10 seeds** favored the equation on both forecast schedules and planning return. In eight fits, solving the equation directly also located the balancing prey level within 1% of the reference.

![Ordinary and held command error ratios for eleven systems](media/M1-schedules.png)

Read each row from the vertical line at 1. Points to the left favor the equation. In Bumper, holding the command reduced the equation-to-neural error ratio from about 0.60 to 0.32. Both models made larger errors under held commands, but the neural error grew faster.

## Which term reverses the cart?

A spring pushes a cart that hits a stiff bumper at position 0.5. From 64 mixed sensors and 300 labelled rows, TFBrain found (seed 100, [saved Bumper fit](results/pipe/main/100_bumper_redo2/)):

```
change of x = 0.100*v
change of v = -0.100*x - 0.020*v + 0.149*u + [x > 0.50]*(0.296 - 0.588*x)
```

The [worked example](figure-data/bumper/) uses a chosen state and command. The displayed threshold abbreviates a soft gate. The [architecture](figure-data/architecture/) shows how this rule was selected.

The true rule is `0.1*v` and `-0.1*x - 0.02*v + 0.15*u + [x > 0.5]*(0.3 - 0.6*x)`, where `u` is the command.

## What does a readable update look like?

![A hidden neural update and an explicit Bumper equation for the same forecasting task](media/01-reveal.png)

## What changes when a command stays at an extreme?

See the [figure index](figure-data/) and [study register](results/) for the source of each comparison.

A controller can apply a short push or hold it for several steps. Those two schedules test different behavior. Across eleven simulated worlds, the equation has lower mean error than the internal neural transition in five worlds under ordinary commands and eight under sustained extreme commands. The geometric mean error ratio falls from 0.908 to 0.624. The latter corresponds to a **37.64% reduction** across equally weighted worlds. It does not mean that every forecast improves.

At step 1 under held commands, the ratio is 0.898. By step 10 it is 0.589 and at step 50 it is 0.632. The larger difference appears after the model has repeatedly applied its own update. This is why checking a single step would miss much of the result. Dropping any two worlds leaves a reduction between 27.16% and 45.70%. Pendulum, SIR and Thermostat still favor the neural transition under held commands.

### When does a readable equation help?

- **Check a command.** The command coefficient falls within 5% of its reference in 97 of 100 eligible fits. For the other physical coefficients, 219 of 240 terms appear with the correct sign and 151 meet the magnitude criterion. A rule can tell you the direction of a change while overstating its size. The library contains the eligible command terms by design.
- **Choose a rule.** On the same trained readers, the narrow Split candidate has a geometric error ratio of 0.970 against automatic selection. The selector kept 49 global rules, 50 Split rules and 11 Leaf rules. It can retain a simpler equation at a small cost in forecast error. On the timed jobs, fitting the equation took 179.5 seconds on average against 109.5 for the neural control. These are training times.
- **Choose a history.** Increasing training coverage from 30 to 1,500 episodes helped all eleven worlds in the five-seed comparison. Eight frames with past commands helped seven. In Thermostat the shorter input won. Adding past commands to the Transformer lowered the internal selection score by 15.6% in the ten development worlds. Past inputs can help distinguish a change caused by a recent command from motion already under way.
- **Check a hidden influence.** With a shared driver named, the equation made one false call in 15 cases and the neural control made seven. Both made 15 when it was missing. A separate suppression test left a linear probe score of 0.056 but a nonlinear score of 0.720 for relevant tilt. A signal can survive even if a simple probe cannot recover it.
- **Ask about a time between samples.** At a spacing of eight steps, mean error was 0.1566 with a line, 0.1488 with a fuzzy blend and 0.0718 by stepping the reconstructed rule. Fuzzy access lets the reader select a time. Direct stepping is preferable here when the fine update is available. The separate four-step test gave about 54% lower geometric error than small-step SINDy with one seed per world.
- **Decide what to do.** In Lotka all ten seeds favored the equation on both forecast schedules and planning. Returns reached 99.66% versus 99.15% of the reference gap. The consistent difference leaves little room for improvement in practice. Locating a changed term also did not reliably restore forecast quality.

![Command and other coefficient recovery at three tolerances](media/M3-recovery.png)

Lotka illustrates the difference between finding a term and estimating its size. Across 40 non-command reference terms, all 40 had the correct sign and 39 were within 5% of the reference value. Across the five systems checked, 151 of 240 met that same tolerance.

### What happens outside simulation?

On shifted recordings, the best external model changed with the machine. Transformer led the external group for the wind tunnel, LSTM for EMPS and GRU for Silverbox. The equation beat the internal neural transition on Silverbox, 0.073 versus 0.133, while GRU reached 0.047. Each comparison has five seeds. The minimum two-sided exact paired permutation value is 0.0625.

Adding recordings cut equation error from 0.681 to 0.084 in the wind tunnel and from 0.107 to 0.038 in EMPS. On Silverbox the added swings reached only 0.16, below the existing training maximum of 0.22 and the test maximum of 0.30. Error rose from 0.073 to 0.101. Before collecting more data, check whether the new observations cover the operating range you need.

![Error before and after adding recordings for the wind tunnel, EMPS and Silverbox](media/M4-machines.png)

### How large was the study?

The main simulated comparison covers 110 paired fits and 165,000 training episodes, giving **4,125,000 candidate transitions before filtering**. The archive contains 3,148 summaries across 51 study groups, including development work and aggregates. The completed PC schedule accounts for 1,066 jobs with no failures. These counts overlap.

In the separate combined-condition study, the equation beat both fixed external comparators in 3 of 32 Lorenz settings, 20 in Lotka, 24 in Rössler and 22 in SIR. Each condition has one matched seed. Equal window counts alone cannot prove that the models saw identical histories. These results describe sensitivity to the test conditions.

## Watch the workflow

### Train on synthetic Pump data and inspect the saved gates and branching tree

[![Train on synthetic Pump data and inspect the saved gates and branching tree](media/pump-tree-demo.gif)](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#fitted-trees)

*Actual TFBrain inputs and outputs. Interface recreated for privacy. [Reproduce this demo](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#fitted-trees).*

### Check forecasts from Python

[![Check forecasts from Python](media/18-python-integration.gif)](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#python-and-batch-predictions)

*Actual TFBrain inputs and outputs. Interface recreated for privacy. [Reproduce this demo](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#python-and-batch-predictions).*

### Run the dashboard and local API

[![Run the dashboard and local API](media/19-dashboard-http-api.gif)](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#dashboard)

*Actual TFBrain inputs and outputs. Interface recreated for privacy. [Reproduce this demo](https://github.com/himanshu5trpth/tfbrain-world-model/tree/main/examples/walkthrough#dashboard).*

## Where are the study files?

| Folder | What is inside |
|---|---|
| `tfbrain_wm/` | The method. `full.py` is the version used in the paper: encoder, tree, L1, genetic algorithm, fuzzy gates. `worlds.py` has the simulated worlds, `planner.py` the planner. `tfbrain.py` is an earlier, simpler version |
| `experiments/` | One script per study, and `stack.py`, which runs all of them |
| `results/` | Saved summaries for the study groups. See `results/README.md` |
| `figure-data/` | The numbers behind each graph in the paper, as CSV |
| `examples/soil/` | A small public-domain dataset and a script to try TFBrain on it |
| `data/` | Recorded machine data and sources. See `data/README.md` |
| `icons/` | The code that draws our SVG icons, and the icons |

## How do I prepare the machine data?

Python 3.10 or newer. Install [PyTorch](https://pytorch.org) for your GPU first, then:

```
pip install -r requirements.txt
python experiments/why_data.py
```

The second command downloads EMPS and Silverbox and builds `data/machines.npz`. Only the studies on recorded machines and the full run need it.

## How do I check the installation?

This runs on a CPU in a few minutes. It trains far too briefly to give meaningful numbers and only shows that everything works.

```
python experiments/check_anytime.py
python experiments/check_final.py
python experiments/pipeline.py compare --quick --out results_quick/try world=lotka seed=100 mode=early actions=true
```

## How do I reproduce a result?

One run of the main comparison (needs a GPU, a few minutes):

```
python experiments/pipeline.py compare --out my_run world=bumper seed=100
```

All experiments:

```
python experiments/stack.py
```

`stack.py` reads `experiments/stack.json` and skips every job that already has a result. The saved results are in `results/`, so rename that folder first if you want to run everything again. The runs add up to about 120 hours, and three run at a time on one NVIDIA RTX 5090. You can stop with Ctrl+C and continue with the same command.

| Script | Study |
|---|---|
| `pipeline.py compare` | Main comparison with a neural transition, planning, less data, shorter history |
| `pipeline.py real`, `real_rivals.py` | Three recorded machines, with Transformer, LSTM and GRU |
| `pipeline.py combo`, `last.py` | Combinations of difficult conditions |
| `pipeline.py repair` | The world changes. Find the term that changed |
| `causes.py` | Intervention effects and a missing driver |
| `removal.py` | Removing information from the encoder |
| `anytime.py` | Times between two observations |
| `earlier.py` | Number of labels and motion history, with the earlier version |

## Which license applies?

Copyright 2026 Himanshu Tripathi. The code is released under the [Apache License 2.0](LICENSE). The two datasets keep their own terms: the wind tunnel data are CC BY 4.0 and the soil data are in the public domain. See [NOTICE](NOTICE).

## Where does TFBrain work best?

Choose a system with a few named states, a known command and enough labelled observations to anchor those states. The strongest reason to choose TFBrain is that you can check a forecast term by term. Compare errors on the operating range you expect before deploying it.

### Can I inspect the whole Transformer?

You can inspect the update from estimated states to a forecast. The Transformer still learns how to estimate those states from the sensors. A readable equation alone cannot establish that a term causes a physical response.

### Does replay measure accuracy?

Replay checks whether the calculation repeats. Evaluation compares a prediction with measurements. For the soil example, repeating the previous day gives lower error at both depths, but requires past measurements at the two target depths. TFBrain estimates them from seven other channels.

### Can I ask for hour nine?

Yes. The package accepts nine hourly steps or `--at 9h` with hourly inputs. The study of queries between samples is separate. The current terminal interface requires whole steps.

## Explore TFBrain

[PyPI · install TFBrain](https://pypi.org/project/tfbrain/) · [Hugging Face · soil model](https://huggingface.co/himanshu5trpth/tfbrain-soil)
