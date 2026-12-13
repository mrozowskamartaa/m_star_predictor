"""Experiment config, registry, and the Prediction object (TASK 2 + 3).

* ``PredictorConfig`` fully describes one reproducible run (data + feature spec +
  architecture + training + normalization stats + results). A single config
  covers both modes -- ``mode``/``predict_tendency``/``n_ar``/``k`` are just
  fields, so there is no separate autoregressive config.
* ``Registry`` lists/loads runs under a root directory for cross-run comparison.
* ``Prediction`` is the object every analysis/plot function consumes. It carries
  state truth+pred per split and exposes a tendency view (diff along time), so a
  neural predictor, a persistence baseline and ePBL are all the same type.
* Restoring a *mean* predictor (or any other NN baseline) is just ``restore()``
  on that run -- it is not a special case.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, asdict, field, fields
from typing import List, Optional, Tuple

import numpy as np
import xarray as xr
import torch
from torch import nn

from metrics import normalize, real_units, invert_transform, compute_rmse
from model import FCNN, LinearRegression, _step, rollout, build_activation
from data import FeatureSelector, FeatureSpec

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "weights.pt"            # the selected (best) weights
LAST_WEIGHTS_FILE = "weights_last.pt"  # final weights, when early stopping picked others
ENSEMBLE_FILE = "ensemble.json"        # marks an ensemble directory (experiment_ensemble)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def _spec_dicts(specs):
    return [dict(name=s.name, lag=s.lag, transform=s.transform, constant=s.constant) for s in specs]


def _specs(dicts):
    return [FeatureSpec(**d) for d in dicts]


@dataclass
class PredictorConfig:
    """One run. Ids:

    * ``run_id``  - the run's directory name when it was trained (informational;
      Registry and restore use the actual directory).
    * ``short_id`` - label for figures; falls back to run_id (see ``label``).
    * ``long_id``  - descriptive id built from the full config.
    * ``ensemble_id`` / ``member_index`` - set for ensemble members.

    ``n_epochs`` is the maximum number of epochs; ``stopped_epoch`` is where
    training ended and ``best_epoch`` the epoch whose weights are in weights.pt.
    All fields after ``target_tendency`` are optional, so configs written before
    they existed still load.
    """
    run_id: str
    mode: str                       # "parallel" | "autoregressive"
    dataset_path: str
    val_dataset_path: str
    ar_features: List[dict]         # each: {name, lag, transform}
    forcings: List[dict]
    target: List[dict]
    feature_names: List[str]        # final, expanded, post zero-std drop
    time_range: Tuple[int, int]
    network: str                    # "fcnn" | "linear"
    n_neurons_list: List[int]
    activation: str                 # "relu" | "tanh"
    n_ar: int
    predict_tendency: bool
    k: int
    learning_rate: float
    weight_decay: float
    loss: str
    n_epochs: int
    random_state: int
    train_batch_size: int
    test_batch_size: int
    feature_mean: List[float]
    feature_std: List[float]
    target_mean: List[float]
    target_std: List[float]
    train_loss_trajectory: List[float]
    test_loss_trajectory: List[float]
    n_time: int
    n_time_val: int
    n_cases: int
    n_cases_val: int
    val_rmse: float
    notes: str = ""
    target_tendency: bool = False   # train on dM, reconstruct state by cumulative sum
    # ids
    short_id: Optional[str] = None
    long_id: Optional[str] = None
    ensemble_id: Optional[str] = None
    member_index: Optional[int] = None
    # early stopping / lr schedule
    early_stopping: Optional[dict] = None    # EarlyStopping kwargs
    lr_scheduler: Optional[dict] = None      # ReduceLROnPlateau kwargs
    lr_trajectory: Optional[List[float]] = None
    best_epoch: Optional[int] = None
    stopped_epoch: Optional[int] = None
    stop_reason: Optional[str] = None        # max_epochs | plateau | increase | nonfinite
    code_version: Optional[str] = None       # git commit the run was trained with

    def __post_init__(self):
        # JSON has no tuples: a loaded config carries time_range as a list
        if self.time_range is not None:
            self.time_range = tuple(self.time_range)
        if self.target_tendency and self.predict_tendency:
            raise ValueError(
                "target_tendency (dM target, integrated afterwards) and "
                "predict_tendency (residual skip in _step) are mutually exclusive; "
                "set predict_tendency=False for a dM target."
            )

    # -- convenience -------------------------------------------------------- #
    @property
    def label(self):
        return self.short_id or self.run_id

    @property
    def target_transform(self):
        return self.target[0].get("transform")

    @property
    def selector_mode(self):
        return "sequence" if self.mode == "autoregressive" else "parallel"

    def to_selector(self, mode=None):
        return FeatureSelector(
            ar_features=_specs(self.ar_features),
            forcings=_specs(self.forcings),
            target=_specs(self.target),
            mode=mode or self.selector_mode,
            drop_zero_std=False,     # columns already fixed at train time
            target_tendency=self.target_tendency,
            time_range=self.time_range
        )

    def build_network(self):
        act = build_activation(self.activation)
        n_in = len(self.feature_names)
        n_out = len(self.target)
        if self.network == "fcnn":
            return FCNN(n_in, self.n_neurons_list, act, output_size=n_out)
        if self.network == "linear":
            return LinearRegression(n_in, n_out)
        raise ValueError(f"Unknown network {self.network!r}.")

    # -- IO ----------------------------------------------------------------- #
    def save(self, run_dir):
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, CONFIG_FILE), "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, run_dir):
        with open(os.path.join(run_dir, CONFIG_FILE)) as f:
            d = json.load(f)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            warnings.warn(f"{run_dir}: ignoring unknown config fields {unknown} "
                          f"(written by newer code?).")
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
class Registry:
    """Lists and loads runs under a root directory (e.g. predictors/).

    A sub-directory holding config.json is a standalone run; one holding
    ensemble.json is an ensemble whose members live in its sub-directories
    (m000, m001, ...). Run ids are paths relative to the root, so a member is
    "<ensemble>/m003".

    * ``table()``      - one row per standalone run or ensemble (short).
    * ``runs_table()`` - one row per network, members included (long).
    """

    SCALAR_FIELDS = ("short_id", "mode", "network", "n_neurons_list", "activation", "loss",
                     "predict_tendency", "target_tendency", "n_ar", "k", "learning_rate",
                     "weight_decay", "n_epochs", "best_epoch", "stop_reason", "val_rmse")

    def __init__(self, root):
        self.root = root

    def _dirs_with(self, filename, parent=""):
        base = os.path.join(self.root, parent)
        return sorted(d for d in os.listdir(base)
                      if os.path.exists(os.path.join(base, d, filename)))

    def ensemble_ids(self):
        return self._dirs_with(ENSEMBLE_FILE)

    def member_ids(self, ensemble_id):
        return [f"{ensemble_id}/{d}" for d in self._dirs_with(CONFIG_FILE, ensemble_id)]

    def run_ids(self, include_members=False):
        ids = self._dirs_with(CONFIG_FILE)
        if include_members:
            for e in self.ensemble_ids():
                ids += self.member_ids(e)
        return ids

    def path(self, run_id):
        return os.path.join(self.root, run_id)

    def load(self, run_id):
        return PredictorConfig.load(self.path(run_id))

    def manifest(self, ensemble_id):
        with open(os.path.join(self.path(ensemble_id), ENSEMBLE_FILE)) as f:
            return json.load(f)

    def _run_row(self, run_id, c):
        return ({"run_id": run_id} | {f: getattr(c, f, None) for f in self.SCALAR_FIELDS}
                | {"features": ",".join(c.feature_names)})

    def table(self):
        """One row per standalone run (kind "run") or ensemble (kind "ensemble").

        An ensemble row shows its size, how many members finished, the swept
        axes, and its best member by val_rmse.
        """
        import pandas as pd
        rows = [{"kind": "run"} | self._run_row(rid, self.load(rid)) for rid in self.run_ids()]
        for e in self.ensemble_ids():
            m = self.manifest(e)
            configs = [(mid, self.load(mid)) for mid in self.member_ids(e)]
            done = [(mid, c) for mid, c in configs if c.val_rmse is not None]
            best = min(done, key=lambda mc: mc[1].val_rmse, default=(None, None))
            base = m.get("base", {})
            rows.append(dict(
                kind="ensemble", run_id=e, short_id=m.get("short_id"),
                mode=base.get("mode"), predict_tendency=base.get("predict_tendency"),
                target_tendency=base.get("target_tendency"),
                n_members=len(m.get("members", [])), n_done=len(configs),
                axes=",".join(m.get("axes", [])),
                best_member=best[1].label if best[1] else None,
                val_rmse=best[1].val_rmse if best[1] else None,
            ))
        return pd.DataFrame(rows).sort_values("run_id", ignore_index=True) if rows else pd.DataFrame()

    def runs_table(self):
        """One row per network: standalone runs and every finished ensemble member."""
        import pandas as pd
        rows = []
        for rid in self.run_ids(include_members=True):
            c = self.load(rid)
            rows.append({"run_id": rid, "ensemble_id": c.ensemble_id, "long_id": c.long_id}
                        | self._run_row(rid, c))
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Prediction object
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    truth: torch.Tensor            # (n_cases, n_time) state, real units
    pred: torch.Tensor             # (n_cases, n_time)
    n_time: int
    n_cases: int
    features: Optional[torch.Tensor] = None       # (n_cases, n_time, n_feat), real units
    feature_names: Optional[List[str]] = None
    case_meta: Optional[dict] = None

    def series(self, quantity="state"):
        """Return (truth, pred) as (n_cases, n_time[-1]) for the requested quantity."""
        if quantity == "state":
            return self.truth, self.pred
        if quantity == "tendency":
            return self.truth[:, 1:] - self.truth[:, :-1], self.pred[:, 1:] - self.pred[:, :-1]
        raise ValueError("quantity must be 'state' or 'tendency'.")

    def flat(self, quantity="state"):
        t, p = self.series(quantity)
        return p.reshape(-1), t.reshape(-1)

    def rmse(self, quantity="state"):
        t, p = self.flat(quantity)
        return compute_rmse(t, p).item()

    def rmse_per_case(self, quantity="state"):
        t, p = self.series(quantity)
        return ((p - t) ** 2).mean(dim=1).sqrt()


@dataclass
class Prediction:
    label: str
    train: Optional[Split] = None
    val: Optional[Split] = None
    feature_names: Optional[List[str]] = None
    mode: str = "parallel"
    config: Optional[PredictorConfig] = None
    # dataset time index of element 0 of the split series (lags / time_range trim
    # the start), so windows and time axes line up with the raw dataset
    time_offset: int = 0

    def split(self, name="val"):
        return getattr(self, name)


# --------------------------------------------------------------------------- #
# Restore a trained predictor
# --------------------------------------------------------------------------- #
def integrate_tendency(dM, m0):
    """Free-running state reconstruction: M[t] = m0 + sum_{j<t} dM[j].

    dM: (n_cases, n_time, n_tar) predicted increments; m0: (n_cases, 1, n_tar)
    initial state. Returns states (n_cases, n_time + 1, n_tar) -- errors in dM
    accumulate, so drift is visible.
    """
    zero = torch.zeros_like(dM[:, :1, :])
    return m0 + torch.cat([zero, torch.cumsum(dM, dim=1)], dim=1)


def align_columns(res, feature_names):
    """Reorder/subset res.X to the given feature names (in place).

    Columns dropped at train time for zero variance are not dropped again when
    another dataset is selected (drop_zero_std=False), so select them by name.
    """
    if res.feature_names == list(feature_names):
        return res
    missing = [n for n in feature_names if n not in res.feature_names]
    if missing:
        raise ValueError(f"Feature columns {missing} not found in the dataset selection.")
    idx = [res.feature_names.index(n) for n in feature_names]
    res.X = res.X[..., idx]
    res.feature_names = list(feature_names)
    return res


def _predict_split(cfg, ds, net, device):
    """Run the network on a dataset (an xr.Dataset or a path to one)."""
    if isinstance(ds, (str, os.PathLike)):
        ds = xr.open_dataset(ds)
    res = align_columns(cfg.to_selector().select(ds), cfg.feature_names)
    fmean = torch.tensor(cfg.feature_mean)
    fstd = torch.tensor(cfg.feature_std)
    tmean = torch.tensor(cfg.target_mean)
    tstd = torch.tensor(cfg.target_std)

    Xn = normalize(res.X, fmean, fstd)
    with torch.no_grad():
        if cfg.mode == "autoregressive":
            out = rollout(net, Xn.to(device), cfg.n_ar, cfg.predict_tendency).cpu()
        else:
            out = _step(net, Xn.to(device), cfg.n_ar, cfg.predict_tendency).cpu()

    nc = res.n_cases
    if cfg.target_tendency:
        # network predicts dM (real units); integrate from the true initial state
        dM = real_units(out, tmean, tstd).reshape(nc, res.n_time, -1)
        state = res.y_state                                   # (nc, L, n_tar), real state
        pred = integrate_tendency(dM, state[:, :1, :])
        return Split(truth=state[..., 0], pred=pred[..., 0],
                     n_time=state.shape[1], n_cases=nc)

    pred = invert_transform(real_units(out, tmean, tstd), cfg.target_transform)
    truth = invert_transform(res.y, cfg.target_transform)

    nt = res.n_time
    return Split(truth=truth.reshape(nc, nt), pred=pred.reshape(nc, nt),
                 n_time=nt, n_cases=nc,
                 features=res.X.reshape(nc, nt, -1), feature_names=res.feature_names)


# TODO: add mean pred flag or add restore_mean to handle when saved dataset used for training
#       is different than the one we want to run the prediction on 

def series_time_offset(cfg) -> int:
    """Dataset time index of the first element of the restored truth/pred series.

    The selector keeps window [lo, hi); the target at lag L holds y[t - L], and a
    tendency target's state trajectory starts one step earlier (at lag L + 1).
    """
    n_full = 10 ** 9                       # any length past every bound; only lo is used
    lo, _ = cfg.to_selector()._window(n_full)
    lag = cfg.target[0].get("lag", 0) or 0
    return lo - lag - (1 if cfg.target_tendency else 0)


def restore(run_dir, override_val_path=None, device="cpu", splits=("train", "val"),
            label=None) -> Prediction:
    """Re-run a saved network on its datasets.

    splits : which of "train" / "val" to compute (each is a full forward pass).
    label  : figure label; defaults to the config's short_id, else its run_id.
    """
    cfg = PredictorConfig.load(run_dir)
    if override_val_path:
        cfg.val_dataset_path = override_val_path
    unknown = set(splits) - {"train", "val"}
    if unknown:
        raise ValueError(f"Unknown splits {sorted(unknown)}; use 'train' and/or 'val'.")
    net = cfg.build_network()
    net.load_state_dict(torch.load(os.path.join(run_dir, WEIGHTS_FILE),
                                   map_location=device))
    net.to(device).eval()
    paths = {"train": cfg.dataset_path, "val": cfg.val_dataset_path}
    out = {k: _predict_split(cfg, paths[k], net, device) for k in splits}
    return Prediction(
        label=label or cfg.label,
        train=out.get("train"),
        val=out.get("val"),
        feature_names=cfg.feature_names, mode=cfg.mode, config=cfg,
        time_offset=series_time_offset(cfg),
    )


# --------------------------------------------------------------------------- #
# Non-NN baselines (mean / other NN baselines are just restore() on their run)
# --------------------------------------------------------------------------- #
def _reshape_like(ds, values):
    nc, nt = ds.sizes["case"], ds.sizes["time"]
    return torch.tensor(np.asarray(values).reshape(nc, nt)).float()


def persistence_prediction(ds, target="M", label="persistence") -> Prediction:
    """Prediction that just repeats the previous value: pred[t] = truth[t-1]."""
    M = torch.tensor(ds[target].values).float()
    truth = M[:, 1:]
    pred = M[:, :-1]
    split = Split(truth=truth, pred=pred, n_time=truth.shape[1], n_cases=truth.shape[0])
    return Prediction(label=label, val=split, time_offset=1)


def epbl_prediction(ds, neutral_mode="Nb", H="bl_tke", label="ePBL") -> Prediction:
    """Algebraic ePBL M from stored columns (see epbl_basic.calculate_M)."""
    from epbl_basic import calculate_M

    def col(name):
        da = ds[name]
        if "time" not in da.dims:                      # broadcast per-case constant
            da = da.expand_dims(time=ds.sizes["time"]).transpose("case", "time")
        return da.transpose("case", "time").values.reshape(-1)

    # TODO: wb has to be sourced from feature_retreiver with the right sign for fucks sake

    M_alg = calculate_M(H=col(H), f=col("f"), u_star=col("u_star"),
                        B=col("B"), wb=-col("wb"), neutral_mode=neutral_mode)
    split = Split(truth=_reshape_like(ds, ds["M"].transpose("case", "time").values),
                  pred=_reshape_like(ds, M_alg),
                  n_time=ds.sizes["time"], n_cases=ds.sizes["case"])
    return Prediction(label=label, val=split)
