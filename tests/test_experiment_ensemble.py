import json
import os
import shutil

import numpy as np
import pytest

from data import FeatureSpec
from experiment import Registry, ENSEMBLE_FILE
from experiment_ensemble import Ensemble, Named, grid, zipped, member_short_id
from training import RunSpec, train_run
import plots

from test_training import _mock_ds, _spec


@pytest.fixture
def paths(tmp_path):
    train, val = tmp_path / "train.nc", tmp_path / "val.nc"
    _mock_ds(seed=0).to_netcdf(train)
    _mock_ds(seed=1).to_netcdf(val)
    return str(train), str(val)


FEATS = {"both": ["forcing", "f"], "forcing": ["forcing"]}


def _ens(root, paths, members=None, name="ens"):
    members = members or grid(n_neurons_list=[[4], [8, 8]], forcings=FEATS)
    base = _spec(n_epochs=4, early_stopping=dict(patience=2, window=1, min_epochs=0))
    return Ensemble(str(root), name, base, members, *paths, short_id="E")


def test_grid_zipped_and_short_ids():
    g = grid(learning_rate=[1e-3, 1e-4], forcings=FEATS)
    assert len(g) == 4
    assert g[0]["forcings"] == Named("both", ["forcing", "f"])
    assert member_short_id(g[0]) == "lr0.001 F:both"
    assert member_short_id({"n_neurons_list": [64, 64], "activation": "relu"}) == "n64x64 relu"
    assert member_short_id({"short_id": "mine", "k": 3}) == "mine"
    assert len(zipped(learning_rate=[1e-3, 1e-4], weight_decay=[0, 1e-4])) == 2
    with pytest.raises(ValueError):
        zipped(learning_rate=[1e-3], weight_decay=[0, 1])


def test_validation_rejects_fixed_and_unknown_fields(tmp_path, paths):
    for bad in ([{"mode": "autoregressive"}], [{"n_epochs": 3}], [{"lerning_rate": 1}],
                [{"k": 3}],                                       # k in a parallel ensemble
                [{"activation": "swish"}]):
        with pytest.raises(ValueError):
            _ens(tmp_path, paths, bad).validate()


def test_ensemble_runs_resumes_and_tabulates(tmp_path, paths):
    root = tmp_path / "predictors"
    ens = _ens(root, paths).run(device="cpu")
    for i in range(4):
        assert ens.is_done(i)
    manifest = json.loads((root / "ens" / ENSEMBLE_FILE).read_text())
    assert [m["status"] for m in manifest["members"]] == ["done"] * 4
    assert manifest["axes"] == ["n_neurons_list", "forcings"]

    t = ens.table()
    assert list(t["short_id"]) == ["n4 F:both", "n4 F:forcing", "n8x8 F:both",
                                   "n8x8 F:forcing"]
    assert t["val_rmse"].notna().all()

    # delete one member: re-running retrains only that one
    mtime = os.path.getmtime(ens.member_dir(0) + "/config.json")
    shutil.rmtree(ens.member_dir(2))
    reopened = Ensemble.load(str(root / "ens"))
    assert reopened.member_short_id(1) == "n4 F:forcing"
    reopened.run(device="cpu")
    assert reopened.is_done(2)
    assert os.path.getmtime(ens.member_dir(0) + "/config.json") == mtime

    # a different definition under the same name is refused
    with pytest.raises(ValueError, match="different ensemble"):
        _ens(root, paths, grid(learning_rate=[1e-2])).run(device="cpu")

    preds = reopened.predictions()
    assert [p.label for p in preds] == list(t["short_id"])
    assert preds[0].train is None and preds[0].val is not None
    assert reopened.predictions(members=[0], prefix=True)[0].label == "E/n4 F:both"
    plots.rmse_table(preds, quantities=("state",))


def test_failed_member_is_recorded(tmp_path, paths):
    members = [{"forcings": ["forcing"]}, {"forcings": ["no_such_var"]}]
    ens = _ens(tmp_path, paths, members)
    with pytest.warns(UserWarning, match="failed"):
        ens.run(device="cpu")
    status = [m["status"] for m in json.loads(
        (tmp_path / "ens" / ENSEMBLE_FILE).read_text())["members"]]
    assert status[0] == "done" and status[1].startswith("failed")


def test_registry_two_views(tmp_path, paths):
    root = tmp_path / "predictors"
    _ens(root, paths, grid(learning_rate=[1e-2, 1e-3])).run(device="cpu")
    train_run(_spec(n_epochs=2), str(root / "single"), *paths)

    reg = Registry(str(root))
    assert reg.run_ids() == ["single"]
    assert reg.run_ids(include_members=True) == ["single", "ens/m000", "ens/m001"]
    assert reg.load("ens/m001").ensemble_id == "ens"

    short = reg.table()
    assert list(short["run_id"]) == ["ens", "single"]
    row = short.set_index("run_id").loc["ens"]
    assert row["kind"] == "ensemble" and row["n_members"] == 2 and row["n_done"] == 2
    assert row["axes"] == "learning_rate" and row["best_member"] in ("lr0.01", "lr0.001")

    long = reg.runs_table()
    assert list(long["run_id"]) == ["single", "ens/m000", "ens/m001"]
    assert list(long["short_id"])[1:] == ["lr0.01", "lr0.001"]
    assert long["long_id"].notna().all()


def test_rmse_table_rejects_duplicate_labels(tmp_path, paths):
    root = tmp_path / "p"
    a = _ens(root, paths, grid(learning_rate=[1e-2]), name="a").run(device="cpu")
    b = _ens(root, paths, grid(learning_rate=[1e-2]), name="b")
    b.short_id = "F"
    b.run(device="cpu")
    with pytest.raises(ValueError, match="Duplicate"):
        plots.rmse_table(a.predictions() + b.predictions(), quantities=("state",))
    plots.rmse_table(a.predictions(prefix=True) + b.predictions(prefix=True),
                     quantities=("state",))
