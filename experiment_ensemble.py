"""Ensembles of training runs that share datasets and mode but vary hyperparameters.

An ensemble is a directory ``<root>/<name>/`` holding ``ensemble.json`` (the base
RunSpec, one override dict per member, and each member's status) and one opaque
sub-directory per member (``m000``, ``m001``, ...), each an ordinary run that
``experiment.restore`` reads.

    from data import FeatureSpec
    from training import RunSpec
    from experiment_ensemble import Ensemble, grid

    base = RunSpec(forcings=["u_star", "f", "bl_tke"], target=FeatureSpec("M"),
                   n_epochs=3000, early_stopping=dict(patience=200, min_epochs=300))
    members = grid(n_neurons_list=[[32, 32], [64, 64, 64]],
                   learning_rate=[1e-3, 1e-4],
                   forcings={"tke": ["u_star", "f", "bl_tke"],
                             "rh18": ["u_star", "f", "bl_rh18"]})
    ens = Ensemble("predictors", "size_lr_feat", base, members, train_path, val_path)
    ens.run()                       # resumes: finished members are skipped
    ens.table()
    preds = ens.predictions()       # list of Prediction for plots.*

Fixed for the whole ensemble (so every loss is in the same units): the datasets,
``mode``, ``predict_tendency``, ``target_tendency``, ``time_range``, ``n_epochs``
and ``early_stopping``. Everything else in RunSpec can be overridden per member.
A dict axis value names its options ({"tke": [...]}); the names are used in the
members' short ids instead of the full feature lists.
"""
from __future__ import annotations

import itertools
import json
import os
import time
import warnings
from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

from experiment import CONFIG_FILE, ENSEMBLE_FILE, PredictorConfig, restore
from training import RunSpec, _as_specs, git_version, long_id, train_run

FIXED_FIELDS = ("mode", "predict_tendency", "target_tendency", "time_range", "n_epochs",
                "early_stopping")
_RUNSPEC_FIELDS = {f.name for f in fields(RunSpec)}
_FEATURE_FIELDS = ("ar_features", "forcings", "target")
# prefixes used when building a member's short id from its overrides
_ABBREV = {"n_neurons_list": "n", "learning_rate": "lr", "weight_decay": "wd",
           "random_state": "seed", "k": "k", "forcings": "F:", "ar_features": "AR:",
           "target": "y:", "activation": "", "loss": "", "network": "",
           "lr_scheduler": "sched", "train_batch_size": "bs", "test_batch_size": "tbs"}


# --------------------------------------------------------------------------- #
# Building member lists
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Named:
    """An override value with a short name for ids (e.g. a feature set)."""
    name: str
    value: Any


def _axis(key, values):
    if isinstance(values, dict):
        return [Named(str(n), v) for n, v in values.items()]
    if isinstance(values, (list, tuple)):
        return list(values)
    raise TypeError(f"Axis {key!r}: give a list of values or a dict of named values.")


def grid(**axes):
    """Every combination of the axis values (Cartesian product)."""
    keys = list(axes)
    values = [_axis(k, axes[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def zipped(**axes):
    """Axis values paired element-wise; all axes must have the same length."""
    keys = list(axes)
    values = [_axis(k, axes[k]) for k in keys]
    if len({len(v) for v in values}) > 1:
        raise ValueError("zipped() axes must all have the same length.")
    return [dict(zip(keys, combo)) for combo in zip(*values)]


def _unwrap(v):
    return v.value if isinstance(v, Named) else v


def _canonical(key, value):
    """Feature lists in one form (FeatureSpecs), however they were given."""
    if key not in _FEATURE_FIELDS:
        return value
    if isinstance(value, Named):
        return Named(value.name, _as_specs(value.value))
    return _as_specs(value)


def _fmt(v):
    if isinstance(v, Named):
        return v.name
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, int) for x in v):
        return "x".join(map(str, v))
    if isinstance(v, (list, tuple)):
        return ",".join(_fmt(x) for x in v)
    if isinstance(v, dict):
        return ",".join(f"{k}={_fmt(x)}" for k, x in v.items())
    if hasattr(v, "label"):
        return v.label
    return str(v)


def member_short_id(overrides):
    """Short id from a member's overrides only (the base is shared by all members)."""
    if overrides.get("short_id"):
        return str(overrides["short_id"])
    parts = [f"{_ABBREV.get(k, k + '=')}{_fmt(v)}" for k, v in overrides.items()
             if k != "short_id"]
    return " ".join(parts) or "base"


def _to_plain(v):
    """Plain JSON-able form (FeatureSpecs and other dataclasses become dicts)."""
    if hasattr(v, "__dataclass_fields__"):
        return {f: _to_plain(getattr(v, f)) for f in v.__dataclass_fields__}
    if isinstance(v, (list, tuple)):
        return [_to_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _to_plain(x) for k, x in v.items()}
    return v


# --------------------------------------------------------------------------- #
# Ensemble
# --------------------------------------------------------------------------- #
class Ensemble:
    """A set of runs sharing datasets and mode; see the module docstring."""

    def __init__(self, root, name, base: RunSpec, members, dataset_path, val_dataset_path,
                 short_id=None, description=""):
        if not members:
            raise ValueError("An ensemble needs at least one member.")
        self.root = root
        self.name = name
        self.base = base
        self.members = [{k: _canonical(k, v) for k, v in m.items()} for m in members]
        self.dataset_path = str(dataset_path)
        self.val_dataset_path = str(val_dataset_path)
        self.short_id = short_id
        self.description = description
        self._status = {}           # member dir -> dict(status, wall_time)

    # -- layout ------------------------------------------------------------- #
    @property
    def dir(self):
        return os.path.join(self.root, self.name)

    @staticmethod
    def member_name(i):
        return f"m{i:03d}"

    def member_dir(self, i):
        return os.path.join(self.dir, self.member_name(i))

    @property
    def axes(self):
        seen = []
        for m in self.members:
            seen += [k for k in m if k != "short_id" and k not in seen]
        return seen

    # -- specs -------------------------------------------------------------- #
    def member_spec(self, i) -> RunSpec:
        ov = {k: _unwrap(v) for k, v in self.members[i].items() if k != "short_id"}
        return self.base.updated(**ov)

    def member_short_id(self, i):
        return member_short_id(self.members[i])

    def validate(self):
        """Check every member before anything trains."""
        if self.base.mode == "parallel" and any("k" in m for m in self.members):
            raise ValueError("k only affects autoregressive training; it cannot vary in "
                             "a parallel ensemble.")
        for i, m in enumerate(self.members):
            unknown = set(m) - _RUNSPEC_FIELDS - {"short_id"}
            if unknown:
                raise ValueError(f"member {i}: unknown fields {sorted(unknown)}.")
            fixed = set(m) & set(FIXED_FIELDS)
            if fixed:
                raise ValueError(f"member {i}: {sorted(fixed)} are fixed for the whole "
                                 f"ensemble; set them on the base RunSpec.")
            try:
                self.member_spec(i).validate()
            except ValueError as e:
                raise ValueError(f"member {i} ({self.member_short_id(i)}): {e}") from None
        ids = [self.member_short_id(i) for i in range(len(self.members))]
        dupes = sorted({s for s in ids if ids.count(s) > 1})
        if dupes:
            warnings.warn(f"Members share short ids {dupes}; give them 'short_id' overrides.")
        if any("target" in m for m in self.members):
            warnings.warn("The target varies across members, so their losses and val_rmse "
                          "may not be in the same units.")
        return self

    # -- manifest ----------------------------------------------------------- #
    def _definition(self):
        """The part of the manifest that defines the ensemble (compared on resume)."""
        return _to_plain(dict(
            dataset_path=self.dataset_path, val_dataset_path=self.val_dataset_path,
            base=self.base.to_dict(),
            members=[dict(overrides={k: _unwrap(v) for k, v in m.items()},
                          labels={k: v.name for k, v in m.items() if isinstance(v, Named)})
                     for m in self.members],
        ))

    def _manifest(self):
        d = self._definition()
        for i, m in enumerate(d["members"]):
            name = self.member_name(i)
            m.update(dir=name, short_id=self.member_short_id(i),
                     **self._status.get(name, dict(status="pending")))
        return dict(name=self.name, short_id=self.short_id, description=self.description,
                    axes=self.axes, code_version=git_version(),
                    created=getattr(self, "_created", None) or datetime.now().isoformat(
                        timespec="seconds"),
                    **d)

    def _write_manifest(self):
        os.makedirs(self.dir, exist_ok=True)
        path = os.path.join(self.dir, ENSEMBLE_FILE)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._manifest(), f, indent=1)
        os.replace(tmp, path)

    def create(self):
        """Validate and write ensemble.json. If the directory already holds an
        ensemble it must have the same definition (so resuming cannot mix specs)."""
        self.validate()
        path = os.path.join(self.dir, ENSEMBLE_FILE)
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            new = json.loads(json.dumps(self._definition()))
            old_def = {k: old.get(k) for k in ("dataset_path", "val_dataset_path", "base")}
            old_def["members"] = [dict(overrides=m["overrides"], labels=m.get("labels", {}))
                                  for m in old.get("members", [])]
            if old_def != new:
                raise ValueError(f"{self.dir} already holds a different ensemble; choose "
                                 f"another name or delete it.")
            self._created = old.get("created")
            for m in old["members"]:
                self._status.setdefault(m["dir"], {k: m[k] for k in ("status", "wall_time")
                                                   if k in m})
        self._write_manifest()
        return self

    @classmethod
    def load(cls, path):
        """Re-open an ensemble directory (e.g. to resume, tabulate or restore)."""
        with open(os.path.join(path, ENSEMBLE_FILE)) as f:
            m = json.load(f)
        members = []
        for entry in m["members"]:
            ov = dict(entry["overrides"])
            for k, n in entry.get("labels", {}).items():
                ov[k] = Named(n, ov[k])
            members.append(ov)
        root, name = os.path.split(os.path.normpath(path))
        ens = cls(root, name, RunSpec.from_dict(m["base"]), members, m["dataset_path"],
                  m["val_dataset_path"], short_id=m.get("short_id"),
                  description=m.get("description", ""))
        ens._created = m.get("created")
        ens._status = {e["dir"]: {k: e[k] for k in ("status", "wall_time") if k in e}
                       for e in m["members"]}
        return ens

    # -- training ----------------------------------------------------------- #
    def is_done(self, i):
        return os.path.exists(os.path.join(self.member_dir(i), CONFIG_FILE))

    def run(self, device=None, skip_done=True, stop_on_error=False,
            train_ds=None, val_ds=None):
        """Train every member in turn. Finished members are skipped (skip_done), so an
        interrupted ensemble resumes where it stopped. A failing member is recorded
        in ensemble.json and the rest still train, unless stop_on_error."""
        from data import DatasetMaker
        self.create()
        train_ds = train_ds if train_ds is not None else DatasetMaker.load(self.dataset_path)
        val_ds = val_ds if val_ds is not None else DatasetMaker.load(self.val_dataset_path)
        cache = {}
        n = len(self.members)
        for i in range(n):
            name = self.member_name(i)
            if skip_done and self.is_done(i):
                self._status[name] = dict(self._status.get(name, {}), status="done")
                continue
            spec = self.member_spec(i)
            print(f"[{self.name}] member {i + 1}/{n} {name}: {self.member_short_id(i)}")
            start = time.time()
            try:
                train_run(spec, self.member_dir(i), self.dataset_path, self.val_dataset_path,
                          train_ds=train_ds, val_ds=val_ds,
                          short_id=self.member_short_id(i), long_id_=long_id(spec),
                          ensemble_id=self.name, member_index=i, device=device,
                          cache=cache, overwrite=True)
                status = "done"
            except Exception as e:                          # noqa: BLE001 -- recorded
                status = f"failed: {type(e).__name__}: {e}"
                if stop_on_error:
                    self._status[name] = dict(status=status,
                                              wall_time=round(time.time() - start, 1))
                    self._write_manifest()
                    raise
                warnings.warn(f"member {name} failed: {e}")
            self._status[name] = dict(status=status, wall_time=round(time.time() - start, 1))
            self._write_manifest()
        return self

    # -- analysis ----------------------------------------------------------- #
    def configs(self):
        """{member index: PredictorConfig} for the finished members."""
        return {i: PredictorConfig.load(self.member_dir(i))
                for i in range(len(self.members)) if self.is_done(i)}

    def table(self):
        """One row per member: swept values, status, and training results."""
        import pandas as pd
        configs = self.configs()
        rows = []
        for i, m in enumerate(self.members):
            name = self.member_name(i)
            row = dict(member=name, short_id=self.member_short_id(i),
                       status=self._status.get(name, {}).get(
                           "status", "done" if i in configs else "pending"))
            row |= {k: _fmt(m[k]) if k in m else None for k in self.axes}
            c = configs.get(i)
            if c is not None:
                row |= dict(val_rmse=c.val_rmse, best_epoch=c.best_epoch,
                            stopped_epoch=c.stopped_epoch, stop_reason=c.stop_reason,
                            min_test_loss=min(c.test_loss_trajectory, default=None),
                            final_train_loss=(c.train_loss_trajectory or [None])[-1],
                            final_test_loss=(c.test_loss_trajectory or [None])[-1])
            rows.append(row)
        return pd.DataFrame(rows)

    def predictions(self, splits=("val",), members=None, prefix=False, device="cpu"):
        """Restore finished members as Prediction objects for the plots module.

        members : indices to restore (default: all finished ones).
        prefix  : label as '<ensemble short id>/<member short id>', to keep labels
                  unique when several ensembles are plotted together.
        """
        idx = range(len(self.members)) if members is None else members
        tag = self.short_id or self.name
        out = []
        for i in idx:
            if not self.is_done(i):
                continue
            pred = restore(self.member_dir(i), splits=splits, device=device)
            if prefix:
                pred.label = f"{tag}/{pred.label}"
            out.append(pred)
        return out
