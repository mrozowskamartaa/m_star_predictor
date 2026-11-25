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
# RMSE summary table
# --------------------------------------------------------------------------- #
def rmse_table(*preds, split="val", quantities=("state", "tendency")):
    import pandas as pd
    rows = [{"label": pr.label,
             **{q: pr.split(split).rmse(q) for q in quantities}} for pr in preds]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Per-case timeseries (M truth/pred, optionally with feature panels)
# --------------------------------------------------------------------------- #
def case_timeseries(preds, cases, split="val", quantity="state", features=None,
                    case_meta=None, figsize=(10, 3)):
    preds = _as_list(preds)
    features = features or []
    ref = preds[0].split(split)          # feature panels + truth come from the first pred
    figs = []
    for i in cases:
        n_panels = 1 + len(features)
        fig, axes = plt.subplots(n_panels, 1, figsize=(figsize[0], figsize[1] * n_panels),
                                 sharex=True, tight_layout=True, squeeze=False)
        axes = axes[:, 0]
        if case_meta is not None:
            c = case_meta[f"case_{i + 1}"]
            fig.suptitle(f"case {i+1}: temp_grad {c.get('temp_grad')}, tx {c.get('tx')}, "
                         f"lat {c.get('lat')}, hf {c.get('heat_flux')}")
        for ax, fname in zip(axes, features):
            j = ref.feature_names.index(fname)
            ax.plot(_np(ref.features[i, :, j]), color="black")
            ax.set_ylabel(fname)
        m_ax = axes[-1]
        for pr in preds:
            _, p = pr.split(split).series(quantity)
            m_ax.plot(_np(p[i]), label=f"{pr.label} $M_{{pred}}$")
        truth, _ = preds[0].split(split).series(quantity)
        m_ax.plot(_np(truth[i]), color="black", label="$M_{true}$")
        m_ax.set_xlabel("Time step [30 min]")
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
    cases = [f"case_{case+1}" for case in bl_depth.coords['case'].values]

    x, y = np.empty(len(cases)), np.empty(len(cases))

    for i, case in enumerate(cases):
        specs = case_dict[case]
        mean_h = mean_over_last_inertial_periods(
            bl_depth.sel(case=i).values,
            dt=dt[i] if hasattr(dt, "__getitem__") else dt,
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
