import json
import warnings

import numpy as np
import pytest
import torch

from data import assemble_dataset, FeatureSpec
from experiment import PredictorConfig, Registry, restore, CONFIG_FILE
from training import RunSpec, train_run, long_id


def _mock_ds(n_cases=4, n_time=12, seed=0):
    rng = np.random.default_rng(seed)
    forcing = rng.normal(size=(n_cases, n_time)) * 0.1
    M = np.cumsum(forcing, axis=1) + rng.normal(size=(n_cases, n_time)) * 0.01
    flat = np.ones((n_cases, n_time))                     # zero variance -> dropped
    fconst = np.linspace(1e-4, 2e-4, n_cases)
    return assemble_dataset(scalars=dict(M=M, forcing=forcing, f=fconst, flat=flat),
                            attrs=dict(dataset_name="mock", kind="transient"))


@pytest.fixture
def paths(tmp_path):
    train, val = tmp_path / "train.nc", tmp_path / "val.nc"
    _mock_ds(seed=0).to_netcdf(train)
    _mock_ds(seed=1).to_netcdf(val)
    return str(train), str(val)


def _spec(**over):
    d = dict(ar_features=[FeatureSpec("M", lag=1)], forcings=["forcing", "f"],
             target=FeatureSpec("M"), n_neurons_list=[8], learning_rate=1e-2,
             n_epochs=15, num_workers=0, random_state=0)
    d.update(over)
    return RunSpec(**d)


def test_runspec_normalises_and_validates():
    s = _spec(forcings="forcing", target={"name": "M", "lag": -1})
    assert s.forcings == [FeatureSpec("forcing")]
    assert s.target == [FeatureSpec("M", lag=-1)]
    for bad in (dict(mode="rollout"), dict(loss="nope"), dict(activation="swish"),
                dict(predict_tendency=True, target_tendency=True),
                dict(early_stopping=dict(patience=0)),
                dict(lr_scheduler=dict(not_an_arg=1)),
                dict(mode="autoregressive", ar_features=[])):
        with pytest.raises((ValueError, TypeError)):
            _spec(**bad).validate()
    assert RunSpec.from_dict(json.loads(json.dumps(s.to_dict()))) == s


def test_train_run_saves_restorable_run(paths, tmp_path):
    run_dir = tmp_path / "runs" / "pl"
    cfg = train_run(_spec(early_stopping=dict(patience=3, window=2, min_epochs=0)),
                    str(run_dir), *paths, short_id="tiny")
    assert (run_dir / CONFIG_FILE).exists() and (run_dir / "weights.pt").exists()
    assert cfg.run_id == "pl" and cfg.label == "tiny"
    assert cfg.long_id == long_id(_spec())
    assert cfg.stop_reason in ("max_epochs", "plateau", "increase")
    assert cfg.stopped_epoch == len(cfg.test_loss_trajectory) == len(cfg.lr_trajectory)
    assert cfg.n_epochs == 15
    # weights.pt holds the raw test-loss minimum
    assert cfg.best_epoch == int(np.argmin(cfg.test_loss_trajectory)) + 1

    pred = restore(str(run_dir))
    assert pred.label == "tiny"
    assert pred.val.rmse("state") == pytest.approx(cfg.val_rmse, rel=1e-5)
    with pytest.raises(FileExistsError):
        train_run(_spec(), str(run_dir), *paths)


def test_train_run_handles_dropped_columns_and_constant(paths, tmp_path):
    # 'flat' has zero variance in train and is dropped; restore must drop it too.
    # constant= must survive the config round trip.
    spec = _spec(forcings=["forcing", "flat", FeatureSpec("forcing", lag=1, constant=2)])
    cfg = train_run(spec, str(tmp_path / "run"), *paths)
    assert "flat" not in cfg.feature_names
    assert cfg.forcings[2]["constant"] == 2
    pred = restore(str(tmp_path / "run"), splits=("val",))
    assert pred.train is None
    assert pred.val.rmse("state") == pytest.approx(cfg.val_rmse, rel=1e-5)


def test_train_run_autoregressive_with_tail(paths, tmp_path):
    spec = _spec(mode="autoregressive", target=FeatureSpec("M", lag=-1),
                 ar_features=[FeatureSpec("M")], predict_tendency=True, k=5,
                 lr_scheduler=dict(factor=0.5, patience=1))
    cfg = train_run(spec, str(tmp_path / "ar"), *paths)
    assert np.isfinite(cfg.val_rmse) and cfg.n_time % 5 != 0
    assert restore(str(tmp_path / "ar")).val.rmse() == pytest.approx(cfg.val_rmse, rel=1e-5)


def test_old_config_without_new_fields_loads(tmp_path):
    d = dict(
        run_id="old", mode="parallel", dataset_path="", val_dataset_path="",
        ar_features=[], forcings=[dict(name="forcing", lag=0, transform=None)],
        target=[dict(name="M", lag=0, transform=None)], feature_names=["forcing"],
        time_range=[None, None], network="fcnn", n_neurons_list=[8], activation="tanh",
        n_ar=0, predict_tendency=False, k=4, learning_rate=1e-3, weight_decay=0.0,
        loss="mse_loss", n_epochs=5, random_state=0, train_batch_size=8,
        test_batch_size=8, feature_mean=[0.0], feature_std=[1.0], target_mean=[0.0],
        target_std=[1.0], train_loss_trajectory=[1.0], test_loss_trajectory=[1.0],
        n_time=9, n_time_val=9, n_cases=4, n_cases_val=4, val_rmse=0.1, notes="",
        target_tendency=False)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / CONFIG_FILE).write_text(json.dumps(d))
    c = PredictorConfig.load(str(tmp_path / "old"))
    assert c.label == "old" and c.short_id is None and c.best_epoch is None

    d["from_the_future"] = 1
    (tmp_path / "old" / CONFIG_FILE).write_text(json.dumps(d))
    with pytest.warns(UserWarning, match="from_the_future"):
        PredictorConfig.load(str(tmp_path / "old"))
    assert list(Registry(str(tmp_path)).table()["run_id"]) == ["old"]
