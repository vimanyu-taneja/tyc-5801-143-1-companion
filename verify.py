"""Fit the two detector groups and test the AF2–9 prediction on AF1."""
import argparse
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
SAMPLE_PITCH_MAS = 58.925
WINDOW_MAS = 18 * SAMPLE_PITCH_MAS
FREQUENCIES = np.arange(7)
PHASE_PAIRS = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
J, K = np.array(PHASE_PAIRS).T
FEATURES = [f"log{k}" for k in FREQUENCIES[1:]] + [f"ph{j}{k}" for j, k in PHASE_PAIRS]

# AF2–9 prediction recorded before checking AF1, in mas east, mas north and flux ratio.
EAST, NORTH, RATIO = -80, -64, 0.185
SEPARATION = np.hypot(EAST, NORTH)
POSITION_ANGLE = np.degrees(np.arctan2(EAST, NORTH)) % 360
PREDICTION = SEPARATION, POSITION_ANGLE, RATIO


class Visits(NamedTuple):
    angle: np.ndarray
    values: np.ndarray
    scale: np.ndarray
    days: np.ndarray
    ids: set


def visits(detector):
    def read(filename):
        rows = np.genfromtxt(ROOT / "data" / filename, delimiter=",", names=True, dtype=None,
                             encoding="utf-8")
        return rows[rows["detector"] == detector]

    rows = np.sort(read("visits.csv"), order="relative_days")
    (weights,) = read("scales.csv")
    scale = np.array([weights[key] for key in FEATURES])
    values = np.column_stack([rows[key] for key in FEATURES])
    ids = set(rows["transit_id"])
    angle, days = np.deg2rad(rows["scan_deg"]), rows["relative_days"]
    finite = np.isfinite(np.r_[angle, days, scale, values.ravel()]).all()
    if not finite or len(ids) != len(rows) or np.any(scale <= 0):
        raise ValueError(f"Invalid measurements for {detector}")
    return Visits(angle, values, scale, days, ids)


def model(angle, params):
    """Fourier amplitudes and closure phases of a projected pair of point sources."""
    separation, pa, ratio = params
    offset = separation * np.cos(angle - np.deg2rad(pa))
    phase = 2 * np.pi * np.outer(offset, FREQUENCIES) / WINDOW_MAS
    z = (1 + ratio * np.exp(-1j * phase)) / (1 + ratio)
    amplitude = np.log(abs(z[:, 1:]))
    closure = np.angle(z[:, J] * z[:, K] * z[:, J + K].conj())
    return np.column_stack([amplitude, closure])


def loss(residual):
    return np.mean(np.sqrt(1 + residual**2) - 1)


def fit(data):
    def residual(params):
        delta = data.values - model(data.angle, params)
        return ((delta - np.median(delta, axis=0)) / data.scale).ravel()

    separations = [50, 85, 120, 165, 210, 270, 360]
    angles = range(0, 360, 20)
    ratios = [0.045, 0.20, 0.55]
    grid = product(separations, angles, ratios)
    start = min(grid, key=lambda params: loss(residual(params)))
    bounds = ([0.1, -360, 1e-6], [542, 720, 1 - 1e-6])
    result = least_squares(residual, start, loss="soft_l1", bounds=bounds, xtol=2e-7)
    if not result.success:
        raise RuntimeError(result.message)
    separation, pa, ratio = result.x
    return separation, pa % 360, ratio


def angular_trend(angle, values, test):
    """Fit even harmonics for amplitudes and odd harmonics for phases."""
    prediction = np.empty_like(values[test])
    for columns, orders in [(slice(0, 6), [2]), (slice(6, None), [1, 3])]:
        waves = [f(h * angle) for h in orders for f in (np.cos, np.sin)]
        design = np.column_stack([np.ones_like(angle), *waves])
        x, y = design[~test], values[~test, columns]
        penalty = 0.01 * np.eye(x.shape[1])
        penalty[0, 0] = 0
        weights = np.ones(len(y))
        for _ in range(5):
            weighted = x.T * weights
            beta = np.linalg.solve(weighted @ x + penalty, weighted @ y)
            weights = 1 / np.sqrt(1 + np.mean((x @ beta - y)**2, axis=1))
        prediction[:, columns] = design[test] @ beta
    return prediction


def check_prediction(data):
    blocks = np.cumsum(np.diff(data.days, prepend=-np.inf) >= 1)
    values = data.values / data.scale
    pair = model(data.angle, PREDICTION) / data.scale
    reverse = model(data.angle + np.pi, PREDICTION) / data.scale
    residuals = {"Constant": values, "Fixed pair": values - pair, "Reversed pair": values - reverse}
    errors = {name: np.empty_like(values) for name in residuals}
    errors["Angular trend"] = np.empty_like(values)
    for block in np.unique(blocks):
        test = blocks == block
        for name, residual in residuals.items():
            offset = np.median(residual[~test], axis=0)
            errors[name][test] = residual[test] - offset
        trend = angular_trend(data.angle, values, test)
        errors["Angular trend"][test] = values[test] - trend

    baseline = loss(errors.pop("Constant"))
    print(f"AF1 loss reduction vs constant profile, {blocks[-1]} date blocks")
    for name, error in errors.items():
        print(f"  {name}: {1 - loss(error) / baseline:+.2%}")


def plot(data):
    import matplotlib.pyplot as plt

    angle = np.rad2deg(data.angle) % 360
    folded = np.sort(angle % 180)
    gap = np.argmax(np.diff(folded))
    left, right = folded[gap:gap + 2]
    column = FEATURES.index("ph23")
    measured = 1000 * data.values[:, column] * np.where(angle < 180, 1, -1)

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.17, top=0.96)
    ax.axhline(0, color="0.8", lw=0.6)
    ax.scatter(angle % 180, measured, s=22, color="0.1", edgecolor="white",
               linewidth=0.45, zorder=3, label="AF1 measurements")
    for start, end, style in [(0, left, "-"), (left, right, "--"), (right, 180, "-")]:
        x = np.linspace(start, end, 180)
        y = 1000 * model(np.deg2rad(x), PREDICTION)[:, column]
        label = "AF2–9 prediction" if start == 0 else None
        ax.plot(x, y, style, color="#1b5b92", lw=1.35, label=label)
    ax.set(xlim=(0, 180), xticks=np.arange(0, 181, 30), ylim=(-110, 350),
           xlabel="Folded scan angle (deg)", ylabel=r"Signed asymmetry $\phi_{23}$ (mrad)")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(frameon=False, fontsize=11)
    fig.savefig(ROOT / "scan.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Regenerate scan.png with Matplotlib")
    args = parser.parse_args()
    later, first = visits("AF2-9"), visits("AF1")
    for name, data in [("AF2-9", later), ("AF1", first)]:
        separation, pa, ratio = fit(data)
        print(f"{name} ({len(data.ids)} visits): {separation:.2f} mas, "
              f"{pa:.2f} deg east of north, flux ratio {ratio:.4f}")
    print("Shared transits:", len(later.ids & first.ids))
    check_prediction(first)
    if args.plot:
        plot(first)


if __name__ == "__main__":
    main()
