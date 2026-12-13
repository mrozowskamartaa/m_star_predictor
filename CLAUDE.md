# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

NN parameterization of the ePBL mechanical-mixing term **M**, trained on GOTM single-column runs. See README.md for the design rationale.

## Environment and commands

Run everything in the conda env `L96M2lines` (torch, xarray, pandas); the base env lacks them.

```bash
conda activate L96M2lines
python -m pytest tests/ -q                                    # full suite, CPU-only, mock data
python -m pytest tests/test_plots.py -q                       # one file
python -m pytest tests/test_plots.py::test_rmse_heatmap_column_and_global_scale -q   # one test
```

There is no build step or linter config. Training and analysis are driven from the notebooks: `make_datasets.ipynb` builds the datasets, `train_predictor.ipynb` trains runs and `analyze.ipynb` analyses them.

- `physics.py` (physical constants, f, u*, B, N0, velocity work terms, inertial-period means) is imported by `data.py` and `plots.py`.
- The raw GOTM datasets live outside the repo in `../m_star_dataset`, so `DatasetMaker.build()` on real data and full training cannot run here. The tests build their own mock raw files and datasets.
- New runs go under `predictors/`. `m_star_predictors/` and `m_star_autoregressive_predictors/` are pre-refactor runs, readable only with the code at an older commit.

## Architecture

There are three stages, each consuming the output of the previous one:

1. **`data.py`: raw files to a netCDF dataset to tensors.**
   - `DatasetMaker` subclasses (transient, profile-transient, mean) read raw files described by `VarSpec(suffix, key, out)` into an `xr.Dataset` on `(case, time[, depth])`.
   - Boundary-layer files carry a `bl_method` dimension and are split into `<name>_<method>` variables, e.g. `u_bl_tke`, `u_bl_rh18`.
   - `FeatureSelector` turns a dataset into `(case, time, feature)` tensors. It flattens them to `(sample, feature)` in parallel mode.
2. **`model.py` and `experiment.py`: networks and saved runs.**
   - `model.py` has the networks. `_step` is the single forward pass shared by `ParallelPredictor` (teacher forcing) and `AutoregressivePredictor` (rollout).
   - `experiment.PredictorConfig` fully describes one run and is saved as `config.json` next to `weights.pt`.
   - `restore(run_dir)` re-runs the network on the train and val datasets and returns a `Prediction`.
   - `training.py` is the notebook's training path as code: `RunSpec` (features, mode, architecture, optimisation, `early_stopping` / `lr_scheduler` kwargs) and `train_run(spec, run_dir, ...)`, which trains, keeps the early-stopping weights in `weights.pt` (final ones in `weights_last.pt`) and saves the config.
   - `experiment_ensemble.py`: `Ensemble` trains one `train_run` per member under `<root>/<name>/m000, m001, ...` with `ensemble.json` as the manifest. Datasets, mode, tendency flags, `time_range`, `n_epochs` and `early_stopping` are fixed per ensemble. `grid` / `zipped` build member override lists; `run()` resumes by skipping finished members.
   - Ids: `run_id` is the directory name, `short_id` the figure label (`cfg.label` falls back to `run_id`), `long_id` a descriptive string. `Registry.table()` lists runs and ensembles; `Registry.runs_table()` lists every network, members included as `<ensemble>/m003`.
3. **`plots.py`: analysis.** Every function takes one or more `Prediction` objects, so NN runs, `persistence_prediction`, `epbl_prediction` (the algebraic baseline from `epbl_basic.py`) and restored mean predictors all plot the same way.

`metrics.py` holds the shared primitives (normalisation, transforms, RMSE). Its functions accept both numpy arrays and torch tensors.

### Conventions that span modules

- **Column order.** The first `n_ar` feature columns are the autoregressive state channels and the forcings follow. `_step` and `rollout` rely on this order.
- **Lags are derived, not stored.** `FeatureSpec(name, lag)` with `lag=+1` gives x_{i-1} and `lag=-1` gives x_{i+1}. The target uses the next-step convention (`lag=-1`).
- **`FeatureSelector._window`** trims the start and end of the series according to the lags and `time_range`.
- **`Prediction.time_offset`** is the dataset time index of element 0 of the truth/pred series. `restore()` computes it from the config (`series_time_offset`) and persistence sets it to 1. Anything that aligns to the dataset clock, such as inertial-period windows or time axes, must use it.
- **Tendency.**
  - `predict_tendency` is a residual skip inside `_step`, and the run is scored in state space.
  - `target_tendency` makes dM the training target and rebuilds the state by cumulative sum (`integrate_tendency`), so drift stays visible.
  - The two flags are mutually exclusive.
  - `Split.series("tendency")` is the time difference of the state series. Element j is credited to step j+1.
- **Case identity.** Case index i is the i-th key of the case JSON (`training_set_cases.json`). Keys can skip numbers (`case_1, case_8, ...`), so never build names as `f"case_{i+1}"`; use `plots.case_names()` and select by position (`isel`).
- **Time grids.** Datasets are either on a constant `dt`, or f-scaled with a fixed number of steps per inertial period and a per-case `dt`.
  - `plots.physical_ip_windows` handles the constant-`dt` grid.
  - `plots.scaled_ip_windows` handles the f-scaled grid.
- **Argument types.** `rmse_table` and `rmse_heatmap` take `quantities` as a tuple, e.g. `('state',)`. A bare `('state')` is a string and is intentionally not accepted.

### Plot styling

The ensemble and table plots share the module-level ink and grid colours and the helpers `style_axes`, `add_colorbar` and `value_scale`. Magnitudes use a single-hue sequential colour map (default `Blues`). Polarity uses a diverging map that is symmetric about zero.
