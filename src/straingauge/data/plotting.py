"""Plotting helpers for strain data."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure
    from gwpy.timeseries import TimeSeries


def plot_qtransform(
    strain: TimeSeries,
    t_center: float,
    *,
    half_width: float = 0.5,
    qrange: tuple[float, float] = (4.0, 64.0),
    frange: tuple[float, float] = (20.0, 512.0),
    vmax: float = 25.0,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure:
    """Plot the normalised-energy Q-transform of strain around a time.

    The data are whitened internally by gwpy before the Q-transform. Supply at
    least several seconds of padding around ``t_center``.

    Parameters
    ----------
    strain : gwpy.timeseries.TimeSeries
        Strain.
    t_center : float
        GPS time to centre on, s.
    half_width : float
        Half-width of the displayed interval, s.
    qrange, frange : tuple of float
        Q range and frequency range (Hz).
    vmax : float
        Upper colour limit of normalised energy.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure is made if omitted.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    qt = strain.q_transform(
        outseg=(t_center - half_width, t_center + half_width),
        qrange=qrange,
        frange=frange,
        whiten=True,
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure
    t = qt.times.value - t_center
    f = qt.frequencies.value
    mesh = ax.pcolormesh(t, f, qt.value.T, vmin=0, vmax=vmax, shading="auto")
    ax.set_yscale("log")
    ax.set_xlabel(f"Time from {t_center:.3f} GPS [s]")
    ax.set_ylabel("Frequency [Hz]")
    name = getattr(strain, "channel", None) or getattr(strain, "name", "")
    ax.set_title(f"Q-transform {name}")
    fig.colorbar(mesh, ax=ax, label="Normalised energy")
    return fig
