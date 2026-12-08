"""On-the-fly stage-A training data on the device (BLUEPRINT.md sections 7, 8 and 10).

Bank rows are decompressed in torch, projected with fresh extrinsic parameters,
whitened with the fixed reference PSDs and summed with noise drawn directly in the
whitened domain (:func:`straingauge.sim.noise.whitened_noise`).
"""

from __future__ import annotations

import torch


def decompress_torch(
    coeffs: torch.Tensor, norms: torch.Tensor, vh: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Torch version of :meth:`straingauge.sim.waveforms.SVDBasis.decompress`.

    Parameters
    ----------
    coeffs : complex tensor [B, r]
        SVD coefficients of the unit-norm whitened waveforms.
    norms : real tensor [B]
        Whitened norms.
    vh : complex tensor [r_max, F]
        Basis rows; the first ``r`` are used.
    weights : real tensor [F]
        Whitening weights of the basis, ``1 / sqrt(S / (4 df))``.

    Returns
    -------
    complex tensor [B, F]
        Waveforms (1/Hz) at the bank's reference distance.
    """
    r = coeffs.shape[-1]
    return (coeffs @ vh[:r]) * (norms[..., None] / weights)
