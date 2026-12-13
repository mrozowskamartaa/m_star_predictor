import numpy as np
from typing import Union


OMEGA = 2 * np.pi / 24 / 60 / 60
RHO0, G, ALPHA, CP = 1027.0, 9.81, 2e-4, 4e3


def calculate_f(latitude: float) -> float:
    return 2 * OMEGA * np.sin(np.pi * np.asarray(latitude) / 180)


def calculate_T(latitude: float) -> float:
    return 2 * np.pi / calculate_f(latitude)


def compute_u_star(
        tau: float,
        rho: float = RHO0
    ) -> float:
    return (np.asarray(tau) / rho) ** 0.5


def N0(
        temp_grad: float,
        alpha: float = ALPHA,
        g: float = G
) -> float:
    return g * alpha * temp_grad
    


def buoyancy_flux(
        heat_flux: Union[np.ndarray, float], 
        rho: float = RHO0, 
        g: float = G, 
        alpha: float = ALPHA, 
        cp: float = CP
    ) -> Union[np.ndarray, float]:
    return g * alpha * np.asarray(heat_flux) / (rho * cp)


def velocity_work_terms(
        u: np.ndarray,
        v: np.ndarray,
        tau: np.ndarray,
        prefix: str,
        signed_veer: bool = False,
    ) -> dict:
    """Stress-work terms for one velocity pair, named ``{prefix}_{quantity}``.

    See "Naming conventions" in the module docstring. ``tau`` is x-directed, so
    the veer angle is measured from the +x axis. Note ``work_along_tau`` is
    exactly ``|tau * u|``: the older formulation reached it via
    ``|work * cos(veer)|``, in which ``tau`` cancelled, leaving only a 0/0
    hazard where ``tau == 0``.
    """
    u, v, tau = np.asarray(u), np.asarray(v), np.asarray(tau)
    speed = np.sqrt(u ** 2 + v ** 2)
    veer = (np.arctan2(v, u) if signed_veer
            else np.arccos(np.divide(u, speed, out=np.zeros_like(speed), where=speed > 0)))
    return {
        f"{prefix}_work": tau * speed,
        f"{prefix}_veer": np.nan_to_num(veer),
        f"{prefix}_work_along_tau": np.abs(tau * u),
    }


def mean_over_last_inertial_periods(
        series: np.ndarray,
        dt: float,
        latitude: float,
        n_periods: float = 1.0
) -> float:
    n_samples = max(int(round(n_periods * calculate_T(latitude) / dt)), 1)

    if n_samples > len(series):
        return np.nan

    return np.nanmean(series[-n_samples:])