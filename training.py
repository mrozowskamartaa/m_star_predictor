"""Train one predictor end to end: the code path of train_predictor.ipynb as a function.

``RunSpec`` holds everything that defines a training run (features, mode,
architecture, optimisation, early stopping). ``train_run`` selects features,
normalises with train statistics, trains, keeps the early-stopping weights,
scores the validation set and saves ``config.json`` + ``weights.pt`` -- the run
is then readable with ``experiment.restore`` like any other.

    spec = RunSpec(forcings=["u_star", "f", "bl_tke"], target=FeatureSpec("M"),
                   n_neurons_list=[32, 32, 32], learning_rate=1e-3, n_epochs=3000,
                   early_stopping=dict(patience=200, window=25, min_epochs=300))
    cfg = train_run(spec, "predictors/pl.tke", train_path, val_path)

The ensemble module (experiment_ensemble.py) calls ``train_run`` once per member.
"""
from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass, field, fields, asdict, replace
from typing import Any, List, Optional

import numpy as np
import torch
import torch.utils.data as Data
from torch import optim

from data import DatasetMaker, FeatureSelector, FeatureSpec, compute_norm_stats
from experiment import (PredictorConfig, WEIGHTS_FILE, LAST_WEIGHTS_FILE, CONFIG_FILE,
                        _spec_dicts, _predict_split, align_columns)
from metrics import normalize
from model import (ACTIVATIONS, ParallelPredictor, AutoregressivePredictor, EarlyStopping,
                   build_loss)

MODES = ("parallel", "autoregressive")
NETWORKS = ("fcnn", "linear")


def _as_spec(s):
    if isinstance(s, FeatureSpec):
        return s
    if isinstance(s, dict):
        return FeatureSpec(**s)
    if isinstance(s, str):
        return FeatureSpec(s)
    raise TypeError(f"Cannot make a FeatureSpec from {s!r}.")


def _as_specs(x):
    if x is None:
        return []
    if isinstance(x, (FeatureSpec, dict, str)):
        x = [x]
    return [_as_spec(s) for s in x]


@dataclass
class RunSpec:
    """Everything that defines one training run (not the datasets or the ids).

    Feature lists accept FeatureSpec, a variable name, or a spec dict.
    Batches: give ``train_batch_size`` / ``test_batch_size`` directly, or leave
    them None to split the data into ``n_train_batches`` / ``n_test_batches``
    (samples in parallel mode, cases in autoregressive mode).
    """
    # features
    ar_features: List[Any] = field(default_factory=list)
    forcings: List[Any] = field(default_factory=list)
    target: Any = None
    time_range: Optional[tuple] = None
    # mode
    mode: str = "parallel"                 # "parallel" | "autoregressive"
    predict_tendency: bool = False
    target_tendency: bool = False
    k: int = 4                             # autoregressive training window
    # architecture
    network: str = "fcnn"                  # "fcnn" | "linear"
    n_neurons_list: List[int] = field(default_factory=lambda: [32, 32, 32])
    activation: str = "tanh"
    # optimisation
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    loss: str = "mse_loss"                 # a torch.nn.functional loss name
    n_epochs: int = 1000                   # maximum; early stopping may end sooner
    early_stopping: Optional[dict] = None  # EarlyStopping kwargs, None = off
    lr_scheduler: Optional[dict] = None    # ReduceLROnPlateau kwargs, None = off
    random_state: int = 123
    # loading
    train_batch_size: Optional[int] = None
    test_batch_size: Optional[int] = None
    n_train_batches: int = 8
    n_test_batches: int = 8
    num_workers: int = 8
    notes: str = ""

    def __post_init__(self):
        self.ar_features = _as_specs(self.ar_features)
        self.forcings = _as_specs(self.forcings)
        self.target = _as_specs(self.target)
        self.n_neurons_list = list(self.n_neurons_list)
        if self.time_range is not None:
            self.time_range = tuple(self.time_range)

    def validate(self):
        """Raise ValueError for a spec that cannot train; checks nothing data-dependent
        beyond the feature counts."""
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}.")
        if not self.target:
            raise ValueError("No target given.")
        if not (self.ar_features or self.forcings):
            raise ValueError("No input features given.")
        if self.predict_tendency and self.target_tendency:
            raise ValueError("predict_tendency and target_tendency are mutually exclusive.")
        if self.predict_tendency and len(self.ar_features) != len(self.target):
            raise ValueError("predict_tendency adds the network output to the state "
                             "columns, so it needs one ar_feature per target.")
        if self.mode == "autoregressive" and not self.ar_features:
            raise ValueError("autoregressive mode feeds back the ar_features; give at least one.")
        if self.network not in NETWORKS:
            raise ValueError(f"network must be one of {NETWORKS}, not {self.network!r}.")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}.")
        if self.network == "fcnn" and not self.n_neurons_list:
            raise ValueError("fcnn needs at least one hidden layer in n_neurons_list.")
        if self.k < 1:
            raise ValueError("k must be >= 1.")
        build_loss(self.loss)
        if self.early_stopping is not None:
            EarlyStopping(**self.early_stopping)
        if self.lr_scheduler is not None:
            dummy = optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
            optim.lr_scheduler.ReduceLROnPlateau(dummy, **self.lr_scheduler)
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def updated(self, **overrides):
        return replace(self, **overrides)


# --------------------------------------------------------------------------- #
# Ids
# --------------------------------------------------------------------------- #
def mode_tag(spec):
    tag = {"parallel": "par", "autoregressive": "ar"}[spec.mode]
    if spec.predict_tendency:
        tag += "+res"
    if spec.target_tendency:
        tag += "+dM"
    return tag


def long_id(spec):
    """Descriptive id from the whole spec, e.g.
    'par | fcnn 32x32x32 tanh | lr0.001 wd0.0005 mse_loss | ar[] f[u_star,f] -> M'."""
    arch = (f"fcnn {'x'.join(map(str, spec.n_neurons_list))} {spec.activation}"
            if spec.network == "fcnn" else spec.network)
    opt = f"lr{spec.learning_rate:g} wd{spec.weight_decay:g} {spec.loss}"
    if spec.mode == "autoregressive":
        opt += f" k{spec.k}"
    feats = (f"ar[{','.join(s.label for s in spec.ar_features)}] "
             f"f[{','.join(s.label for s in spec.forcings)}] -> "
             f"{','.join(s.label for s in spec.target)}")
    return " | ".join([mode_tag(spec), arch, opt, feats])


def git_version():
    """Short commit hash of this repo, '+dirty' if tracked files changed; None outside git."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=here).returncode != 0
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _select(spec, train_ds, val_ds, cache):
    """Feature tensors for train and val. The val selection keeps every column and is
    then cut to the train columns, so both always have the same features."""
    sel_mode = "sequence" if spec.mode == "autoregressive" else "parallel"
    key = (tuple(spec.ar_features), tuple(spec.forcings), tuple(spec.target), sel_mode,
           spec.target_tendency, spec.time_range, id(train_ds), id(val_ds))
    if cache is not None and key in cache:
        return cache[key]
    kw = dict(mode=sel_mode, target_tendency=spec.target_tendency, time_range=spec.time_range)
    train_sel = FeatureSelector(spec.ar_features, spec.forcings, spec.target, **kw).select(train_ds)
    val_sel = FeatureSelector(spec.ar_features, spec.forcings, spec.target,
                              drop_zero_std=False, **kw).select(val_ds)
    align_columns(val_sel, train_sel.feature_names)
    if cache is not None:
        cache[key] = (train_sel, val_sel)
    return train_sel, val_sel


def train_run(spec: RunSpec, run_dir, dataset_path, val_dataset_path, *,
              train_ds=None, val_ds=None, short_id=None, long_id_=None,
              ensemble_id=None, member_index=None, device=None, cache=None,
              overwrite=False) -> PredictorConfig:
    """Train one network and save it to run_dir. Returns the saved config.

    train_ds / val_ds : already-loaded datasets (else loaded from the paths, which
                        are stored in the config either way).
    cache             : a dict shared across calls to reuse feature selections.
    overwrite         : allow replacing an existing run in run_dir.
    """
    spec.validate()
    if os.path.exists(os.path.join(run_dir, CONFIG_FILE)) and not overwrite:
        raise FileExistsError(f"{run_dir} already holds a run; pass overwrite=True.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    np.random.seed(spec.random_state)
    torch.manual_seed(spec.random_state)

    train_ds = train_ds if train_ds is not None else DatasetMaker.load(dataset_path)
    val_ds = val_ds if val_ds is not None else DatasetMaker.load(val_dataset_path)
    train_sel, val_sel = _select(spec, train_ds, val_ds, cache)

    # normalisation stats from TRAIN only; reused for val
    fmean, fstd = compute_norm_stats(train_sel.X.numpy())
    fmean, fstd = torch.tensor(fmean).float(), torch.tensor(fstd).float()
    y_flat = train_sel.y.reshape(-1, train_sel.y.shape[-1])
    tmean, tstd = y_flat.mean(0), y_flat.std(0)
    X_train, X_val = normalize(train_sel.X, fmean, fstd), normalize(val_sel.X, fmean, fstd)
    y_train, y_val = normalize(train_sel.y, tmean, tstd), normalize(val_sel.y, tmean, tstd)

    train_bs = spec.train_batch_size or math.ceil(len(X_train) / spec.n_train_batches)
    test_bs = spec.test_batch_size or math.ceil(len(X_val) / spec.n_test_batches)
    loader_kw = dict(num_workers=spec.num_workers, pin_memory=device.type == "cuda")
    train_loader = Data.DataLoader(Data.TensorDataset(X_train, y_train),
                                   batch_size=train_bs, shuffle=True, **loader_kw)
    test_loader = Data.DataLoader(Data.TensorDataset(X_val, y_val),
                                  batch_size=test_bs, shuffle=False, **loader_kw)

    cfg = PredictorConfig(
        run_id=os.path.basename(os.path.normpath(run_dir)), mode=spec.mode,
        dataset_path=str(dataset_path), val_dataset_path=str(val_dataset_path),
        ar_features=_spec_dicts(spec.ar_features), forcings=_spec_dicts(spec.forcings),
        target=_spec_dicts(spec.target), feature_names=list(train_sel.feature_names),
        time_range=spec.time_range, network=spec.network,
        n_neurons_list=list(spec.n_neurons_list), activation=spec.activation,
        n_ar=train_sel.n_ar, predict_tendency=spec.predict_tendency,
        target_tendency=spec.target_tendency, k=spec.k,
        learning_rate=spec.learning_rate, weight_decay=spec.weight_decay, loss=spec.loss,
        n_epochs=spec.n_epochs, random_state=spec.random_state,
        train_batch_size=train_bs, test_batch_size=test_bs,
        feature_mean=fmean.tolist(), feature_std=fstd.tolist(),
        target_mean=tmean.tolist(), target_std=tstd.tolist(),
        train_loss_trajectory=[], test_loss_trajectory=[],
        n_time=train_sel.n_time, n_time_val=val_sel.n_time,
        n_cases=train_sel.n_cases, n_cases_val=val_sel.n_cases, val_rmse=float("nan"),
        notes=spec.notes, short_id=short_id, long_id=long_id_ or long_id(spec),
        ensemble_id=ensemble_id, member_index=member_index,
        early_stopping=spec.early_stopping, lr_scheduler=spec.lr_scheduler,
        code_version=git_version(),
    )

    net = cfg.build_network()
    optimizer = optim.Adam(net.parameters(), lr=spec.learning_rate,
                           weight_decay=spec.weight_decay)
    common = dict(n_ar=train_sel.n_ar, predict_tendency=spec.predict_tendency)
    if spec.mode == "autoregressive":
        predictor = AutoregressivePredictor(net, build_loss(spec.loss), optimizer, device,
                                            k=spec.k, **common)
    else:
        predictor = ParallelPredictor(net, build_loss(spec.loss), optimizer, device, **common)
    stopper = EarlyStopping(**spec.early_stopping) if spec.early_stopping is not None else None
    scheduler = (optim.lr_scheduler.ReduceLROnPlateau(optimizer, **spec.lr_scheduler)
                 if spec.lr_scheduler is not None else None)

    epoch, train_losses, test_losses = 0, [], []
    for epoch, train_losses, test_losses in predictor.fit(
            train_loader, test_loader, spec.n_epochs,
            early_stopping=stopper, lr_scheduler=scheduler):
        pass

    cfg.train_loss_trajectory = list(train_losses)
    cfg.test_loss_trajectory = list(test_losses)
    cfg.lr_trajectory = list(predictor.lr_trajectory)
    cfg.stopped_epoch = epoch
    if stopper is not None and stopper.best_state is not None:
        cfg.best_epoch = stopper.best_epoch
    else:
        cfg.best_epoch = epoch
    cfg.stop_reason = (stopper.stop_reason if stopper is not None else None) or "max_epochs"

    os.makedirs(run_dir, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(run_dir, WEIGHTS_FILE))
    last = os.path.join(run_dir, LAST_WEIGHTS_FILE)
    if predictor.final_state is not None:
        torch.save(predictor.final_state, last)
    elif os.path.exists(last):
        os.remove(last)

    net.eval()
    cfg.val_rmse = _predict_split(cfg, val_ds, net, device).rmse("state")
    cfg.save(run_dir)
    print(f"saved {run_dir}  (val rmse {cfg.val_rmse:.4g}, best epoch {cfg.best_epoch}, "
          f"{cfg.stop_reason})")
    return cfg
