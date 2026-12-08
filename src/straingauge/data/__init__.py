"""Strain download and caching, PSD estimation, windowing, whitening and matched filtering."""

from .filter import (
    chirp_mass_template_bank,
    component_masses,
    matched_filter,
    network_snr,
    search_event,
    whiten_detector_segment,
)
from .io import event_gps, fetch_strain, load_config, off_source_window
from .plotting import plot_qtransform
from .psd import estimate_psd, interpolate_psd, tukey_power_correction
from .segments import band_mask, extract_segment, rfft_frequencies, to_frequency_domain
from .whiten import (
    inner_product,
    normality_statistics,
    optimal_snr,
    whiten,
    whitened_components,
    whitening_diagnostics,
)

__all__ = [
    "band_mask",
    "chirp_mass_template_bank",
    "component_masses",
    "estimate_psd",
    "event_gps",
    "extract_segment",
    "fetch_strain",
    "inner_product",
    "interpolate_psd",
    "load_config",
    "matched_filter",
    "network_snr",
    "normality_statistics",
    "off_source_window",
    "optimal_snr",
    "plot_qtransform",
    "rfft_frequencies",
    "search_event",
    "to_frequency_domain",
    "tukey_power_correction",
    "whiten",
    "whiten_detector_segment",
    "whitened_components",
    "whitening_diagnostics",
]
