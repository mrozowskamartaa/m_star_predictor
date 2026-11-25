import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # headless: plots must build without a display
import matplotlib.pyplot as plt
import pytest

import plots
from experiment import Split, Prediction


def _mock_prediction(label, n_cases=3, n_time=8, n_feat=2, feature_names=None):
    truth = torch.randn(n_cases, n_time)
    pred = truth + torch.randn(n_cases, n_time) * 0.1
    feats = torch.randn(n_cases, n_time, n_feat)
    names = feature_names or [f"feat{j}" for j in range(n_feat)]
    split = Split(truth=truth, pred=pred, n_time=n_time, n_cases=n_cases,
                  features=feats, feature_names=names)
    return Prediction(label=label, val=split, feature_names=names)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_scatter_state_and_tendency():
    a, b = _mock_prediction("A"), _mock_prediction("B")
    plots.scatter(a, b, quantity="state")
    plots.scatter(a, b, quantity="tendency", lim=(-3, 3))


def test_case_timeseries_with_features():
    a = _mock_prediction("A", feature_names=["u_star", "bl_tke"])
    b = _mock_prediction("B", feature_names=["u_star", "bl_tke"])
    figs = plots.case_timeseries([a, b], cases=[0, 1], features=["u_star"])
    assert len(figs) == 2


def test_case_timeseries_tendency():
    a = _mock_prediction("A")
    figs = plots.case_timeseries(a, cases=[0], quantity="tendency")
    assert len(figs) == 1


def test_rmse_table():
    a, b = _mock_prediction("A"), _mock_prediction("B")
    df = plots.rmse_table(a, b)
    assert set(df["label"]) == {"A", "B"}
    assert "state" in df.columns and "tendency" in df.columns


def test_hovmoller_profile():
    names = [f"NN_{d:.2f}" for d in np.linspace(0, 1, 5)] + ["u_star"]
    pred = _mock_prediction("prof", n_feat=6, feature_names=names)
    ax = plots.hovmoller(pred, case=0, feature="NN", log=False)
    assert ax is not None


def test_hovmoller_missing_feature_raises():
    pred = _mock_prediction("A", feature_names=["u_star", "bl_tke"])
    with pytest.raises(ValueError, match="No profile columns"):
        plots.hovmoller(pred, case=0, feature="NN")


# --------------------------------------------------------------------------- #
# RMSE table / methods / inertial windows / heat map
# --------------------------------------------------------------------------- #
def test_rmse_table_accepts_tuple_of_preds():
    a, b = _mock_prediction("A"), _mock_prediction("B")
    df = plots.rmse_table((a, b))
    assert list(df["label"]) == ["A", "B"]


def test_rmse_methods_agree_on_known_errors():
    truth = np.zeros((2, 4))
    pred = np.array([[1.0, 1, 1, 1], [3, 3, 3, 3]])
    assert plots.rmse_global(truth, pred) == pytest.approx(np.sqrt(5))
    assert plots.rmse_case_mean(truth, pred) == pytest.approx(2.0)
    assert plots.rmse_case_max(truth, pred) == pytest.approx(3.0)
    mask = np.array([[True, True, False, False]] * 2)
    assert plots.rmse_global(truth, pred, mask) == pytest.approx(np.sqrt(5))


def test_scaled_ip_windows_split_on_dataset_clock():
    win = plots.scaled_ip_windows(steps_per_ip=4, n_ip=3)
    m = win(n_cases=2, n_time=10, offset=1)
    assert m["first_ip"][0].tolist() == [True] * 3 + [False] * 7
    assert (m["after_first_ip"] == ~m["first_ip"]).all()
    with pytest.raises(ValueError):
        win(n_cases=2, n_time=12, offset=1)


def test_physical_ip_windows_per_case_period():
    meta = {"case_1": {"lat": 30.0}, "case_8": {"lat": 90.0}}
    m = plots.physical_ip_windows(meta, dt={"case_1": 3600.0, "case_8": 3600.0})(2, 40, 0)
    # T = 2 pi / f: ~24 h at 30 deg, ~12 h at the pole
    assert m["first_ip"].sum(axis=1).tolist() == [24, 12]


def test_rmse_table_windows_and_methods_columns():
    a = _mock_prediction("A", n_time=8)
    df = plots.rmse_table(a, quantities=("state",), methods=("global", "case_max"),
                          windows=plots.scaled_ip_windows(steps_per_ip=4, n_ip=2))
    assert "state | first_ip | case_max" in df.columns
    assert "state | after_first_ip | global" in df.columns
    assert "state | full | global" in df.columns


def test_rmse_heatmap_column_and_global_scale():
    preds = tuple(_mock_prediction(l) for l in "ABC")
    ax, df = plots.rmse_heatmap(preds)
    assert list(df.index) == ["A", "B", "C"]
    plots.rmse_heatmap(*preds, scale="global", log=True, sort_by="state")


def test_case_timeseries_named_cases_and_time_axis():
    meta = {"case_1": {"lat": 30}, "case_8": {"lat": 45}, "case_13": {"lat": 60}}
    a = _mock_prediction("A", n_time=8)
    a.time_offset = 2
    time = np.arange(20) * 0.5
    figs = plots.case_timeseries(a, cases=["case_8"], case_meta=meta, time=time)
    x = figs[0].axes[-1].lines[0].get_xdata()
    assert x[0] == 1.0 and len(x) == 8
    figs = plots.case_timeseries(a, cases=[2], case_meta=meta, dt=1800, quantity="tendency")
    assert "case 13" in figs[0]._suptitle.get_text()
    assert figs[0].axes[-1].lines[0].get_xdata()[0] == pytest.approx(1.5)


def test_scaling_coordinates_gapped_case_names():
    import xarray as xr
    meta = {"case_1": {"lat": 30.0, "tx": 0.1, "heat_flux": -50.0},
            "case_8": {"lat": 60.0, "tx": 0.2, "heat_flux": 0.0}}
    bl = xr.DataArray(np.full((2, 200), 20.0), dims=("case", "time"))
    x, y = plots.scaling_coordinates(meta, bl, dt={"case_1": 1800.0, "case_8": 900.0})
    assert np.all(np.isfinite(x)) and x[1] > x[0]       # f grows with latitude
    with pytest.raises(ValueError, match="case_dict has 1"):
        plots.scaling_coordinates({"case_1": meta["case_1"]}, bl, dt=1800.0)
