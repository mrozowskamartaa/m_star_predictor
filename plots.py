"""Analysis / visualization (TASK 3).

Every function consumes one or more ``Prediction`` objects, so a neural
predictor, ePBL and persistence all plot through the same calls. ``quantity``
selects the state (M) or tendency (dM, the diff along time) view; ``split``
selects train or val.
"""
import numpy as np
import matplotlib.pyplot as plt

from matplotlib import colormaps
from matplotlib.colors import Normalize
from scipy.stats import binned_statistic_2d

from physics import (
    buoyancy_flux,
    calculate_f,
    compute_u_star,
    mean_over_last_inertial_periods
)


def _as_list(preds):
    return list(preds) if isinstance(preds, (list, tuple)) else [preds]


def _np(x):
    return x.detach().numpy() if hasattr(x, "detach") else np.asarray(x)


# --------------------------------------------------------------------------- #
# Truth-vs-prediction scatter (state or tendency)
# --------------------------------------------------------------------------- #
def scatter(*preds, split="val", quantity="state", ax=None, lim=None,
            s=2, alpha=0.3, one_to_one=True):
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    for pr in preds:
        p, t = pr.split(split).flat(quantity)
        ax.scatter(_np(p), _np(t), s=s, alpha=alpha, label=pr.label)
    if one_to_one and lim is not None:
        ax.plot(lim, lim, "r--", lw=1)
    if lim is not None:
        ax.set_xlim(lim); ax.set_ylim(lim)
    sub = "dM" if quantity == "tendency" else "M"
    ax.set_xlabel(f"${sub}_{{pred}}$"); ax.set_ylabel(f"${sub}_{{true}}$")
    ax.legend()
    return ax


# --------------------------------------------------------------------------- #
# Loss trajectories
# --------------------------------------------------------------------------- #
def loss_trajectory(*preds, ax=None):
    if ax is None:
        _, ax = plt.subplots()
    for pr in preds:
        c = pr.config
        if c is None:
            continue
        ax.plot(c.train_loss_trajectory, label=f"{pr.label} train")
        ax.plot(c.test_loss_trajectory, ls="--", label=f"{pr.label} test")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
    return ax


# --------------------------------------------------------------------------- #
# Case lookup helpers
# --------------------------------------------------------------------------- #
def _flatten_preds(preds):
    """Accept f(a, b), f([a, b]) and f((a, b)) alike."""
    out = []
    for p in preds:
        if isinstance(p, (list, tuple)):
            out.extend(_flatten_preds(p))
        else:
            out.append(p)
    return out


def case_names(case_meta) -> list:
    """Case names in dataset order: case index i is the i-th key of the case JSON.

    The dataset makers stack cases in the JSON's key order, so this holds whether the
    keys run case_1, case_2, ... or skip, e.g. case_1, case_8, case_13.
    """
    return list(case_meta)


def _case_index(case, case_meta) -> int:
    """Positional case index from an int index or a case name such as 'case_8'."""
    if isinstance(case, str):
        if case_meta is None:
            raise ValueError(f"case_meta is needed to look up case {case!r} by name.")
        return case_names(case_meta).index(case)
    return int(case)


def _per_case_value(values, i, case_meta=None):
    """Value for case index i from a scalar, a per-case sequence or a {case_name: v} dict."""
    if isinstance(values, dict):
        if case_meta is None:
            raise ValueError("case_meta is needed to read a {case_name: value} mapping.")
        return values[case_names(case_meta)[i]]
    if np.ndim(values) == 0:
        return values
    return np.asarray(values)[i]


# --------------------------------------------------------------------------- #
# RMSE methods
# --------------------------------------------------------------------------- #
# Each takes (truth, pred, mask) as (n_cases, n_time) numpy arrays; mask is a
# boolean array of the elements to score, or None for all of them.
def _err2_sums(truth, pred, mask):
    err2 = (pred - truth) ** 2
    if mask is None:
        mask = np.ones(err2.shape, dtype=bool)
    return np.where(mask, err2, 0.0), mask


def _case_rmse(truth, pred, mask):
    err2, mask = _err2_sums(truth, pred, mask)
    n = mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.sqrt(err2.sum(axis=1) / n), np.nan)


def rmse_global(truth, pred, mask=None):
    """Pooled over every scored element: long or strongly-varying cases weigh more."""
    err2, mask = _err2_sums(truth, pred, mask)
    n = mask.sum()
    return float(np.sqrt(err2.sum() / n)) if n else np.nan


def rmse_case_mean(truth, pred, mask=None):
    """RMSE per case, then averaged: every case counts the same."""
    return float(np.nanmean(_case_rmse(truth, pred, mask)))


def rmse_case_median(truth, pred, mask=None):
    """Median of per-case RMSE: robust to a few cases the model gets badly wrong."""
    return float(np.nanmedian(_case_rmse(truth, pred, mask)))


def rmse_case_max(truth, pred, mask=None):
    """Worst single case."""
    return float(np.nanmax(_case_rmse(truth, pred, mask)))


def nrmse(truth, pred, mask=None):
    """Pooled RMSE over the std of the truth in the same elements (1 ~ predicting the mean)."""
    t = truth if mask is None else truth[mask]
    std = float(np.std(t))
    return rmse_global(truth, pred, mask) / std if std > 0 else np.nan


RMSE_METHODS = {
    "global": rmse_global,
    "case_mean": rmse_case_mean,
    "case_median": rmse_case_median,
    "case_max": rmse_case_max,
    "nrmse": nrmse,
}


def _resolve_method(method):
    if callable(method):
        return getattr(method, "__name__", "custom"), method
    try:
        return method, RMSE_METHODS[method]
    except KeyError:
        raise ValueError(f"Unknown RMSE method {method!r}; "
                         f"expected one of {list(RMSE_METHODS)} or a callable.") from None


# --------------------------------------------------------------------------- #
# Inertial-period windows
# --------------------------------------------------------------------------- #
# A window builder is called as windows(n_cases, n_time, offset) and returns
# {window_name: bool mask (n_cases, n_time)}. `offset` is the dataset time index
# of the series' first element (Prediction.time_offset), so the split is made on
# the dataset's clock even when lags or time_range trimmed the start.
FIRST_IP = "first_ip"
AFTER_FIRST_IP = "after_first_ip"


def _ip_masks(first_ip_steps, n_time, offset):
    """first_ip_steps: (n_cases,) number of dataset steps in each case's first period."""
    t = offset + np.arange(n_time)
    first = t[None, :] < np.asarray(first_ip_steps)[:, None]
    return {FIRST_IP: first, AFTER_FIRST_IP: ~first}


def scaled_ip_windows(steps_per_ip: int, n_ip: float):
    """First inertial period vs. the rest, for datasets whose time axis is scaled by f.

    On the f-scaled grid every case has the same number of output steps per inertial
    period, so the split is a fixed step count. `n_ip` is the number of inertial
    periods the dataset holds; it is used to check the series fits the dataset.
    """
    total = int(round(steps_per_ip * n_ip))

    def windows(n_cases, n_time, offset=0):
        if offset + n_time > total:
            raise ValueError(
                f"series covers dataset steps {offset}..{offset + n_time - 1}, past the "
                f"{total} steps of {n_ip} inertial periods x {steps_per_ip} steps.")
        return _ip_masks(np.full(n_cases, steps_per_ip), n_time, offset)

    return windows


def inertial_period(latitude):
    """Inertial period 2 pi / |f| in seconds."""
    return 2 * np.pi / np.abs(calculate_f(latitude=np.asarray(latitude, dtype=float)))


def physical_ip_windows(case_meta=None, dt=1800.0, latitudes=None):
    """First inertial period vs. the rest, with the period computed for each case.

    For datasets on a constant time step: the first period of case i is
    round(2 pi / |f_i| / dt_i) steps. Latitudes come from `case_meta` (the case JSON,
    in dataset order) unless given directly as a per-case sequence. `dt` is the output
    interval in seconds: a scalar, a per-case sequence or a {case_name: dt} mapping.
    """
    if latitudes is None:
        if case_meta is None:
            raise ValueError("Pass case_meta or latitudes.")
        latitudes = [c["lat"] for c in case_meta.values()]
    latitudes = np.asarray(latitudes, dtype=float)

    def windows(n_cases, n_time, offset=0):
        if len(latitudes) != n_cases:
            raise ValueError(f"{len(latitudes)} latitudes for {n_cases} cases; is case_meta "
                             f"the one for this split's dataset?")
        dts = np.array([_per_case_value(dt, i, case_meta) for i in range(n_cases)], dtype=float)
        steps = np.rint(inertial_period(latitudes) / dts).astype(int)
        return _ip_masks(steps, n_time, offset)

    return windows


# --------------------------------------------------------------------------- #
# RMSE summary table
# --------------------------------------------------------------------------- #
def rmse_table(*preds, split="val", quantities=("state", "tendency"), methods=("global",),
               windows=None):
    """One row per run, one column per (quantity, window, method).

    preds may be given individually or as a list/tuple. `methods` are names from
    RMSE_METHODS or callables (truth, pred, mask) -> float. `windows` is a builder
    from scaled_ip_windows / physical_ip_windows; with it every quantity is scored on
    the full series and on each window. Column names join the parts that vary, e.g.
    "state", "state | first_ip" or "state | first_ip | case_mean".
    """
    import pandas as pd

    preds = _flatten_preds(preds)
    labels = [pr.label for pr in preds]
    dupes = sorted({l for l in labels if labels.count(l) > 1})
    if dupes:
        raise ValueError(f"Duplicate prediction labels {dupes}: set Prediction.label, or use "
                         f"Ensemble.predictions(prefix=True) when mixing ensembles.")
    methods = [methods] if isinstance(methods, str) or callable(methods) else list(methods)
    methods = [_resolve_method(m) for m in methods]
    show_method = [name for name, _ in methods] != ["global"]

    rows = []
    for pr in preds:
        s = pr.split(split)
        if s is None:
            raise ValueError(f"{pr.label!r} has no {split!r} split.")
        state, _ = s.series("state")
        masks = {"full": None}
        if windows is not None:
            masks.update(windows(state.shape[0], state.shape[1], pr.time_offset))

        row = {"label": pr.label}
        for q in quantities:
            truth, pred = (_np(a) for a in s.series(q))
            for w, mask in masks.items():
                # dM_j = M_{j+1} - M_j is credited to the step it arrives at
                if mask is not None and q == "tendency":
                    mask = mask[:, 1:]
                for name, fn in methods:
                    parts = [q] + ([w] if windows is not None else []) + ([name] if show_method else [])
                    row[" | ".join(parts)] = fn(truth, pred, mask)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# RMSE table heat map
# --------------------------------------------------------------------------- #
def rmse_heatmap(*preds, split="val", quantities=("state", "tendency"), methods=("global",),
                 windows=None, table=None, scale="column", log=False, cmap="Blues",
                 annotate=True, fmt=".3g", mark_best=True, sort_by=None, ax=None):
    """Table heat map: runs listed down the side, one cell per RMSE column, coloured by RMSE.

    Takes the same arguments as rmse_table, or a ready `table` from it. `scale`:
      * "column" - each column on its own min..max. Columns mix quantities (M, dM) and
        windows whose RMSEs differ by orders of magnitude, so a shared scale would leave
        all but one column flat; here colour ranks the runs within each column and the
        printed numbers carry the magnitudes.
      * "global" - one shared scale with a colorbar in RMSE units.
    `log` colours by log10(RMSE). `mark_best` bolds the lowest value in each column.
    `sort_by` names a column to order the runs by. Returns (ax, table indexed by label).
    """
    from matplotlib.colors import LogNorm

    if table is None:
        table = rmse_table(*preds, split=split, quantities=quantities, methods=methods,
                           windows=windows)
    df = table.set_index("label") if "label" in table.columns else table
    if sort_by is not None:
        df = df.sort_values(sort_by)
    values = df.to_numpy(dtype=float)
    n_rows, n_cols = values.shape

    if scale == "column":
        v = np.log10(np.where(values > 0, values, np.nan)) if log else values
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        colour = np.where(hi > lo, (v - lo) / span, 0.5)
        norm = Normalize(vmin=0, vmax=1)
    elif scale == "global":
        colour = values
        finite = values[np.isfinite(values) & ((values > 0) if log else True)]
        norm = (LogNorm(vmin=finite.min(), vmax=finite.max()) if log
                else Normalize(vmin=finite.min(), vmax=finite.max()))
    else:
        raise ValueError("scale must be 'column' or 'global'.")

    if ax is None:
        label_w = 0.075 * max(len(str(l)) for l in df.index)
        _, ax = plt.subplots(figsize=(1.0 + label_w + 1.1 * n_cols, 1.4 + 0.32 * n_rows),
                             constrained_layout=True)

    shading = colormaps[cmap].copy()
    shading.set_bad(EMPTY)
    mesh = ax.pcolormesh(np.ma.masked_invalid(colour), cmap=shading, norm=norm,
                         edgecolors="white", linewidth=2)

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(df.columns, rotation=30, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(df.index)
    ax.set_xlim(0, n_cols); ax.set_ylim(n_rows, 0)
    ax.tick_params(length=0, colors=INK, labelsize=9)
    for side in ax.spines.values():
        side.set_visible(False)

    if annotate:
        best = np.nanargmin(np.where(np.isfinite(values), values, np.inf), axis=0)
        for i in range(n_rows):
            for j in range(n_cols):
                if not np.isfinite(values[i, j]):
                    continue
                r, g, b, _ = shading(norm(colour[i, j]))
                ink = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else INK
                ax.text(j + 0.5, i + 0.5, f"{values[i, j]:{fmt}}", ha="center", va="center",
                        fontsize=8, color=ink,
                        fontweight="bold" if mark_best and best[j] == i else "normal")

    # under the table: rotated column labels on top would push a side bar far right
    bar = ax.figure.colorbar(mesh, ax=ax, orientation="horizontal", location="bottom",
                             shrink=min(0.4, 3 / n_cols), aspect=25, pad=0.03)
    bar.outline.set_linewidth(0)
    bar.ax.tick_params(length=3, width=0.6, colors=INK, labelsize=8)
    if scale == "column":
        bar.set_ticks([0, 1])
        bar.set_ticklabels(["lowest", "highest"])
        bar.set_label("RMSE, ranked within column", color=INK, fontsize=9)
    else:
        bar.set_label("RMSE", color=INK, fontsize=9)
    return ax, df


# --------------------------------------------------------------------------- #
# Per-case timeseries (M truth/pred, optionally with feature panels)
# --------------------------------------------------------------------------- #
TIME_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}


def _time_axis(n, offset, i, time=None, dt=None, time_unit="h", case_meta=None):
    """x values for a series of length n starting at dataset step `offset`, for case i."""
    steps = offset + np.arange(n)
    if time is not None:
        t = np.asarray(time)
        return (t[i] if t.ndim == 2 else t)[steps], "Time"
    if dt is not None:
        d = float(_per_case_value(dt, i, case_meta))
        return steps * d / TIME_UNITS[time_unit], f"Time [{time_unit}]"
    return steps, "Time step"


def case_timeseries(preds, cases, split="val", quantity="state", features=None,
                    case_meta=None, figsize=(10, 3), time=None, dt=None, time_unit="h"):
    """One figure per case: truth and every pred, with optional feature panels above.

    `cases` holds positional case indices, or case names ('case_8') when `case_meta`
    is given. Case i maps to the i-th key of `case_meta`, so case JSONs whose keys
    skip numbers (case_1, case_8, ...) work.

    Time axis (each pred is placed by its own time_offset, so runs with different
    lags line up on the dataset's clock):
      * default - dataset time step index;
      * `time` - the dataset's time coordinate, e.g. ds.time.values (1-D, shared by
        all cases) or a (case, time) array when every case has its own clock;
      * `dt` - output interval in seconds (scalar, per-case sequence or
        {case_name: dt}); the axis is then time in `time_unit` ('s', 'min', 'h', 'd').
    Feature panels share the first pred's axis: they are the inputs behind each
    prediction step.
    """
    preds = _as_list(preds)
    features = features or []
    ref_pred = preds[0]
    ref = ref_pred.split(split)          # feature panels + truth come from the first pred
    names = case_names(case_meta) if case_meta is not None else None
    figs = []
    for case in cases:
        i = _case_index(case, case_meta)
        n_panels = 1 + len(features)
        fig, axes = plt.subplots(n_panels, 1, figsize=(figsize[0], figsize[1] * n_panels),
                                 sharex=True, tight_layout=True, squeeze=False)
        axes = axes[:, 0]
        if case_meta is not None:
            name = names[i]
            c = case_meta[name]
            fig.suptitle(f"{name.replace('_', ' ')}: temp_grad {c.get('temp_grad')}, "
                         f"tx {c.get('tx')}, lat {c.get('lat')}, hf {c.get('heat_flux')}")

        def axis(pr, n, shift=0):
            return _time_axis(n, pr.time_offset + shift, i, time=time, dt=dt,
                              time_unit=time_unit, case_meta=case_meta)

        for ax, fname in zip(axes, features):
            j = ref.feature_names.index(fname)
            f = _np(ref.features[i, :, j])
            ax.plot(axis(ref_pred, len(f))[0], f, color="black")
            ax.set_ylabel(fname)

        # a tendency dM_j = M_{j+1} - M_j is plotted at the step it arrives at
        shift = 1 if quantity == "tendency" else 0
        m_ax = axes[-1]
        for pr in preds:
            _, p = pr.split(split).series(quantity)
            p = _np(p[i])
            m_ax.plot(axis(pr, len(p), shift)[0], p, label=f"{pr.label} $M_{{pred}}$")
        truth, _ = ref.series(quantity)
        truth = _np(truth[i])
        x, xlabel = axis(ref_pred, len(truth), shift)
        m_ax.plot(x, truth, color="black", label="$M_{true}$")
        m_ax.set_xlabel(xlabel)
        m_ax.set_ylabel("dM" if quantity == "tendency" else "M")
        m_ax.legend()
        figs.append(fig)
    return figs


# --------------------------------------------------------------------------- #
# Profile hovmoller (for full-profile datasets)
# --------------------------------------------------------------------------- #
def hovmoller(pred, case, feature, split="val", ax=None, cmap="plasma", log=True):
    from matplotlib.colors import LogNorm
    s = pred.split(split)
    prefix = feature + "_"
    cols = [(k, n) for k, n in enumerate(s.feature_names) if n.startswith(prefix)]
    if not cols:
        raise ValueError(f"No profile columns for feature {feature!r}.")
    depth = np.array([float(n[len(prefix):]) for _, n in cols])
    order = np.argsort(depth)
    idx = [cols[o][0] for o in order]
    field = _np(s.features[case])[:, idx].T          # (depth, time)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    norm = LogNorm() if log else None
    mesh = ax.pcolormesh(np.arange(field.shape[1]), depth[order], field,
                         norm=norm, cmap=cmap)
    ax.invert_yaxis()
    ax.set_xlabel("Time step [30 min]"); ax.set_ylabel(feature)
    plt.colorbar(mesh, ax=ax)
    return ax


# --------------------------------------------------------------------------- #
# Per-case plotting
# --------------------------------------------------------------------------- #


GRID = "#e8e8e8"
AXIS = "#bdbdbd"
INK = "#4a4a4a"
EMPTY = "#f2f2f2"

X_LABEL = r"$\overline{H}\,f\,/\,u_*$"
Y_LABEL = r"$B$   [m$^2$ s$^{-3}$]"


def scaling_coordinates(
        case_dict: dict,
        bl_depth,
        dt,
        n_periods: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """RH18 scaling coordinates per case: mean H f / u_star, and surface buoyancy flux.

    `bl_depth` is a (case, time) DataArray, so select a single bl_method before passing it.
    Mean H comes from the last whole inertial period(s), the only window that cancels the
    inertial oscillation at every latitude - neither a fixed day count nor the tail of a
    centred rolling mean does, and both put a latitude dependent artifact on the x axis.

    `dt` is the output interval in seconds: a scalar on the constant grid, or a mapping from
    case name to dt on the f_u_star grid, where dt is set per case from the inertial period.
    Cases whose run is shorter than the averaging window come back as NaN and are dropped by
    both views.
    """
    # case i of the dataset is the i-th key of the case JSON, so keys that skip
    # numbers (case_1, case_8, ...) still line up
    cases = case_names(case_dict)
    n_cases = bl_depth.sizes['case']
    if len(cases) != n_cases:
        raise ValueError(f"case_dict has {len(cases)} cases but bl_depth has {n_cases}; "
                         f"pass the case JSON belonging to this dataset.")

    x, y = np.empty(n_cases), np.empty(n_cases)

    for i, case in enumerate(cases):
        specs = case_dict[case]
        mean_h = mean_over_last_inertial_periods(
            bl_depth.isel(case=i).values,
            dt=_per_case_value(dt, i, case_dict),
            latitude=specs['lat'],
            n_periods=n_periods
        )
        x[i] = mean_h * calculate_f(latitude=specs['lat']) / compute_u_star(tau=specs['tx'])
        y[i] = buoyancy_flux(heat_flux=specs['heat_flux'])

    return x, y


def value_scale(
        values: np.ndarray,
        diverging: bool = False,
        cmap: str = None
) -> tuple[str, Normalize]:
    """One hue light to dark for magnitudes, warm against cool about zero for polarity.

    The diverging range is forced symmetric so the neutral midpoint lands exactly on zero;
    an asymmetric range would put the "no bias" colour somewhere that is not no bias.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]

    if finite.size == 0:
        return (cmap or "Blues"), Normalize(vmin=0, vmax=1)

    if diverging:
        limit = np.max(np.abs(finite)) or 1.0
        return (cmap or "coolwarm"), Normalize(vmin=-limit, vmax=limit)

    return (cmap or "Blues"), Normalize(vmin=finite.min(), vmax=finite.max())


def discrete_bin_edges(values: np.ndarray) -> np.ndarray:
    """Edges midway between the distinct values, for an axis that is already categorical."""
    unique = np.unique(np.asarray(values)[np.isfinite(values)])

    if unique.size == 1:
        return np.array([unique[0] - 0.5, unique[0] + 0.5])

    midpoints = (unique[:-1] + unique[1:]) / 2

    return np.concatenate([
        [2 * unique[0] - midpoints[0]], midpoints, [2 * unique[-1] - midpoints[-1]]
    ])


def style_axes(ax, grid: bool = True) -> None:
    ax.spines[['top', 'right']].set_visible(False)

    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(AXIS)

    ax.tick_params(length=3, width=0.6, colors=INK, labelsize=9)

    if grid:
        ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)


def add_colorbar(mesh, ax, label: str):
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.02)
    bar.set_label(label, color=INK, fontsize=9)
    bar.outline.set_linewidth(0)
    bar.ax.tick_params(length=3, width=0.6, colors=INK, labelsize=9)
    return bar


def scatter_cases(
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
        label: str = "",
        diverging: bool = False,
        cmap: str = None,
        log_x: bool = True,
        jitter: float = 0.25,
        ax=None,
        val_range=(None, None)
):
    """One mark per case, coloured by `values`. Nothing is averaged away.

    `y` is categorical - one row per heat flux - so marks pile up along each row; `jitter`
    spreads them across a fraction of the row spacing to make local density legible. Look
    at this before reaching for the binned view: at a few thousand cases it is still
    readable, and it cannot hide structure the way a cell mean can.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.asarray(values, dtype=float)

    name, norm = value_scale(values=values, diverging=diverging, cmap=cmap)

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)

    if jitter > 0:
        unique = np.unique(y[np.isfinite(y)])
        spacing = np.min(np.diff(unique)) if unique.size > 1 else 1.0
        offsets = np.random.default_rng(0).uniform(-0.5, 0.5, size=y.size)
        y = y + offsets * jitter * spacing

    vmin, vmax = val_range

    if vmin and vmax:
        norm = None

    marks = ax.scatter(
        x, y,
        c=values, cmap=name, norm=norm,
        s=18, alpha=0.85, linewidths=0.3, edgecolors="white",
        vmin=vmin, vmax=vmax
    )

    if log_x:
        ax.set_xscale("log")

    style_axes(ax)
    ax.set_xlabel(X_LABEL, color=INK)
    ax.set_ylabel(Y_LABEL, color=INK)
    add_colorbar(mesh=marks, ax=ax, label=label)

    return ax


def binned_cases(
        x: np.ndarray,
        y: np.ndarray,
        values: np.ndarray,
        label: str = "",
        n_x_bins: int = 20,
        y_edges: np.ndarray = None,
        statistic: str = "mean",
        min_count: int = 3,
        diverging: bool = False,
        cmap: str = None,
        log_x: bool = True
):
    """Aggregate cases into cells, with the count and within-cell spread beside the statistic.

    The spread panel is the one that earns its place: mean(H) f / u_star collapses temp_grad,
    tx and lat onto a single axis, so every cell merges physically different setups. Tight
    spread means those two parameters really do control the response and the collapse is
    fair; wide spread means something outside them is driving it and the cell mean is hiding
    that. Cells holding fewer than `min_count` cases are left blank rather than drawn from
    too little.

    Returns the figure and the binned arrays, so the numbers stay readable without the
    colour scale.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.asarray(values, dtype=float)

    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)

    if log_x:
        # a log axis has no room for a case whose mean h came out at zero, and geomspace
        # refuses a zero endpoint outright rather than quietly rescaling
        dropped = int(np.sum(keep & ~(x > 0)))
        if dropped:
            print(f"binned_cases: dropped {dropped} case(s) with non-positive x")
        keep &= x > 0

    x, y, values = x[keep], y[keep], values[keep]

    if x.size == 0:
        raise ValueError("no cases left to bin; every point was non-finite or off the axis")

    if y_edges is None:
        y_edges = discrete_bin_edges(values=y)

    x_edges = (
        np.geomspace(x.min(), x.max(), n_x_bins + 1) if log_x
        else np.linspace(x.min(), x.max(), n_x_bins + 1)
    )
    bins = [x_edges, y_edges]

    stat = binned_statistic_2d(x, y, values, statistic=statistic, bins=bins).statistic
    count = binned_statistic_2d(x, y, values, statistic="count", bins=bins).statistic
    spread = binned_statistic_2d(x, y, values, statistic="std", bins=bins).statistic

    thin = count < min_count
    stat = np.where(thin, np.nan, stat)
    spread = np.where(thin, np.nan, spread)
    count = np.where(count == 0, np.nan, count)

    panels = [
        (stat, f"{statistic} {label}".strip(), diverging, cmap),
        (count, "cases per cell", False, "Greys"),
        (spread, f"spread within cell", False, None)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

    for ax, (data, title, is_diverging, panel_cmap) in zip(axes, panels):
        name, norm = value_scale(values=data, diverging=is_diverging, cmap=panel_cmap)
        shading = colormaps[name].copy()
        shading.set_bad(EMPTY)

        mesh = ax.pcolormesh(x_edges, y_edges, data.T, cmap=shading, norm=norm)

        if log_x:
            ax.set_xscale("log")

        style_axes(ax, grid=False)
        ax.set_xlabel(X_LABEL, color=INK)
        ax.set_title(title, color=INK, fontsize=10, pad=8)
        add_colorbar(mesh=mesh, ax=ax, label="")

    axes[0].set_ylabel(Y_LABEL, color=INK)

    return fig, {
        "statistic": stat,
        "count": count,
        "spread": spread,
        "x_edges": x_edges,
        "y_edges": y_edges
    }
