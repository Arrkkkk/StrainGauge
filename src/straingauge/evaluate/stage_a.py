"""Stage-A calibration of a trained posterior on fresh injections (diagnostic)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from ..sim.dataset import STAGE_A_KEYS
from .calibration import (
    credible_levels,
    out_of_prior_fraction,
    pp_summary,
    rank_statistics,
    simultaneous_band,
    stratified_summary,
)


@torch.no_grad()
def posterior_samples(
    model: torch.nn.Module,
    data: np.ndarray,
    sky: np.ndarray,
    n_samples: int,
    *,
    batch: int = 50,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Posterior samples [N, n_samples, P] (float64, physical units)."""
    model.eval()
    out = []
    for i in range(0, len(data), batch):
        d = torch.tensor(data[i : i + batch], device=device)
        s = torch.tensor(sky[i : i + batch], device=device)
        out.append(model.sample(n_samples, d, s).cpu().numpy())
    return np.concatenate(out)


def calibration_report(
    samples: np.ndarray,
    injections: Mapping[str, np.ndarray],
    *,
    snr_edges: Sequence[float],
    component_mass: tuple[float, float],
    alpha: float = 0.01,
    seed: int = 0,
    names: Sequence[str] = STAGE_A_KEYS,
) -> dict[str, Any]:
    """P-P summary, SNR-stratified summary and out-of-prior fraction.

    Returns the report and also ``levels`` [N, P], ``ranks`` [N, P] and the ``band``
    (arrays, for plotting).
    """
    theta = injections["theta"]
    levels = credible_levels(samples, theta)
    band = simultaneous_band(len(levels), alpha, rng=np.random.default_rng(seed))
    return {
        "pp": pp_summary(levels, names, band),
        "by_snr": stratified_summary(levels, injections["snr"], snr_edges, names),
        "out_of_prior": out_of_prior_fraction(samples, component_mass),
        "n_samples": int(samples.shape[1]),
        "snr_percentiles": dict(
            zip(
                ("p1", "p10", "p50", "p90", "p99"),
                np.percentile(injections["snr"], [1, 10, 50, 90, 99]).round(2).tolist(),
                strict=True,
            )
        ),
        "levels": levels,
        "ranks": rank_statistics(samples, theta),
        "band": band,
    }


def plot_pp(
    reports: Mapping[str, Mapping[str, Any]], names: Sequence[str] = STAGE_A_KEYS
):  # pragma: no cover - plotting
    """ECDF-difference P-P plot with the simultaneous band, one curve per parameter,
    one panel per test set. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(reports), figsize=(5 * len(reports), 4), squeeze=False)
    for ax, (label, rep) in zip(axes[0], reports.items(), strict=True):
        band = rep["band"]
        z = band["z"]
        ax.fill_between(z, band["lower"] - z, band["upper"] - z, color="0.85", lw=0)
        for j, name in enumerate(names):
            e = np.mean(rep["levels"][:, j][:, None] <= z[None, :], axis=0)
            ax.plot(z, e - z, lw=1.2, label=name)
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_xlabel("credible level")
        ax.set_ylabel("ECDF - level")
        n = rep["pp"]["n"]
        ax.set_title(f"{label} (n = {n}, {100 * (1 - band['alpha']):.0f}% simultaneous band)")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
