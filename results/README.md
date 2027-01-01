# Results

One folder per job. `metrics.json` holds the settings (`args`) and all numbers. Folder names follow the experiment register in the appendix of the paper.

## Used in the paper

| Folder | Study |
|---|---|
| `pipe/main` (folders ending in `_redo2`) | Main comparison, planning, recovered terms, rule substitutions, run time |
| `pipe/causes` | Intervention effects and the missing driver |
| `pipe/removal` | Removal of information (tilt) |
| `pipe/anytime` (`_redo1` where it exists), `pipe/anytime_saved` | Times between observations |
| `pipe/real` (folders ending in `_redo1`), `pipe/real_tune`, `pipe/real_rivals`, `pipe/real_table` | Recorded machines. Summary: `pipe/REAL_RIVALS.md` |
| `pipe/few_data`, `pipe/single_frame` | Less training data, shorter history |
| `pipe/combo`, `last/combos` | Combinations of difficult conditions |
| `pipe/repair` | Finding a changed term |
| `pipe/dev*`, `pipe/choose*`, `pipe/design.json` | Development runs and the settings chosen from them |
| `confirm/C_forecast` | Eight symbolic and latent comparisons for the earlier single-frame model. These start from a complete observation. The separate sequence entries listed below are excluded. |
| `confirm/M_method`, `scout/D_encoder` | Earlier version: number of labels, access to motion history |

- `pipe/component`: command coefficient checks for the rule variants.

## Kept as a record only

See the [figure index](../figure-data/) for exact subsets. The earlier diagnostics above are exceptions to the exclusions below.

- `scout`, `confirm`, `after`, `why` and `final/repair`: other studies of the earlier version.
- `pipe/tune`, `pipe/rivals`, `pipe/old_rivals`, `final/rivals`, `fit_map`, `scout/C_forecast` and `confirm/C_forecast`: exclude the Transformer, LSTM, GRU and MLP sequence entries where present. These paths received repeated initial frames in the simulated tests. The exclusion does not cover the eight comparisons above.
- `pipe/main` and `pipe/real` folders without the endings above: runs before the final settings.
- `last/gaps`, `final/real`: not reported.
