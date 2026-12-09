"""EXPLORATORY (post hoc, not pre-registered): signal lost by the stage-A input layer.

Usage::

    python scripts/analyse_input_projection.py --weights data/models/stage_a_weights.pt \\
        --bank data/kaggle_bank --phase4a data/phase4a \\
        --out docs/results/phase4b --blueprint docs/BLUEPRINT.md

The data reach the flow only through the first, linear embedding layer (weights
``[D, 2r, 2F]`` acting on the real and imaginary parts of each detector's whitened
frame). ``P`` is the orthogonal projector onto the row space of those weights, per
detector, in the real space of length ``2F``; the flow can at best learn
``p(theta | P d)``. This script measures, from the trained weights:

(a) the optimal-SNR ratio ``|P h| / |h|`` of the true signal and the missing SNR
    ``sqrt(|h|^2 - |P h|^2)``: for the 20 Phase 4b injections, and for the 5,000 Phase 4a
    injections (replayed from their shard seeds; the stored SNRs in ``--phase4a`` are
    checked against the replay);
(b) Fisher matrices ``F`` and ``F_P`` (derivatives projected by ``P``) at the true
    parameters of the 20 Phase 4b injections, and the predicted std ratio
    ``sqrt(C_P,ii / C_ii)`` for the stage-A parameters (C: inverse of the Fisher matrix
    plus a weak Gaussian prior);
(c) ``|P(i h)| / |P h|`` (does ``P`` commute with a phase rotation);
(d) a split of the rows by predicted widening (cut chosen after seeing the table, with a
    sensitivity check);
(e) Spearman correlations between missing SNR, IS efficiency and the flow-vs-reference
    agreement count.

Fisher parametrisation (9): ``M_c, q, chi_eff, d_L, cos iota, u = chi1z - chi2z, psi,
delta_tc, phi_c`` with ``chi1z = chi_eff + q u / (1 + q)``, ``chi2z = chi_eff - u / (1 + q)``.
Central differences (steps ``STEP``), checked against half steps. A weak Gaussian prior
with the uniform-prior std (range / sqrt 12) of every parameter is added to ``F`` and
``F_P`` alike on any row where some unregularised Fisher std exceeds it.

Parts that need absent inputs (the git-ignored weights, the bank, ``data/phase4a``) are
skipped with a message.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

LABEL = "EXPLORATORY (post hoc, not pre-registered)"
STAGE = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
SHORT = {
    "chirp_mass": "M_c",
    "mass_ratio": "q",
    "chi_eff": "χ_eff",
    "luminosity_distance": "d_L",
    "cos_inclination": "cos ι",
}
NAMES9 = (
    "chirp_mass",
    "mass_ratio",
    "chi_eff",
    "luminosity_distance",
    "cos_inclination",
    "chi_diff",
    "polarization",
    "delta_tc",
    "phase",
)
STEP = np.array([0.01, 1e-3, 1e-3, 1.0, 1e-3, 1e-3, 1e-3, 2e-6, 1e-3])
SNR_BINS = (5.0, 8.0, 12.0, 18.0, 25.0, 40.0)
MISSING_THRESHOLDS = (0.5, 1.0, 2.0, 3.0)
QUANTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
SPLIT_PARAMS = ("chirp_mass", "mass_ratio", "chi_eff")
SPLIT_CUT = 1.03  # chosen after seeing the per-row table
SPLIT_SENSITIVITY = (1.02, 1.05)
WIDE = 1.25  # upper end of the pre-registered std-ratio range
SHIFT_LARGE = 0.5
BEGIN = "<!-- BEGIN GENERATED: phase4b input projection (scripts/analyse_input_projection.py) -->"
END = "<!-- END GENERATED: phase4b input projection -->"
# Okabe-Ito
COLOURS = {"loses": "#D55E00", "keeps": "#0072B2"}


# ---------------------------------------------------------------- pure helpers


def row_space_bases(weight: np.ndarray) -> list[np.ndarray]:
    """Orthonormal bases ``Q_d`` [2F, k] of the row spaces of ``weight`` [D, k, 2F]."""
    return [np.linalg.qr(np.asarray(w, dtype=float).T)[0] for w in weight]


def real_split(v: np.ndarray) -> np.ndarray:
    """Complex [..., D, F] -> real [..., D, 2F] (real parts, then imaginary parts)."""
    return np.concatenate([v.real, v.imag], axis=-1)


def projected_norm2(v: np.ndarray, bases: Sequence[np.ndarray]) -> np.ndarray:
    """``|P v|^2`` summed over detectors, for complex ``v`` [..., D, F]."""
    x = real_split(v)
    return sum(np.sum((x[..., d, :] @ q) ** 2, axis=-1) for d, q in enumerate(bases))


def snr_before_after(h: np.ndarray, bases: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Optimal SNR of ``h`` [N, D, F] before and after ``P``, ratio and missing SNR."""
    b2 = np.sum(np.abs(h) ** 2, axis=(-2, -1))
    a2 = projected_norm2(h, bases)
    return {
        "before": np.sqrt(b2),
        "after": np.sqrt(a2),
        "ratio": np.sqrt(a2 / b2),
        "missing": np.sqrt(np.maximum(b2 - a2, 0.0)),
    }


def fisher(dh: np.ndarray, bases: Sequence[np.ndarray] | None = None) -> np.ndarray:
    """Fisher matrix ``Re sum conj(dh_i) dh_j`` from derivatives ``dh`` [P, D, F]
    (whitened, summed over detectors); with ``bases``, of the projected derivatives."""
    x = real_split(dh)  # [P, D, 2F]
    if bases is not None:
        x = np.concatenate([x[:, d, :] @ q for d, q in enumerate(bases)], axis=-1)
    v = x.reshape(len(x), -1)
    return v @ v.T


def central_derivatives(
    f: Callable[[np.ndarray], np.ndarray],
    p: np.ndarray,
    steps: np.ndarray,
    feasible: Callable[[np.ndarray], bool] = lambda p: True,
) -> tuple[np.ndarray, list[int]]:
    """Derivatives of ``f`` at ``p``: central differences, or second-order one-sided ones
    where ``p +- step`` is infeasible. Returns ``[P, ...]`` and the one-sided indices."""
    out, one = [], []
    for j, h in enumerate(steps):
        e = np.zeros(len(p))
        e[j] = h
        if feasible(p + e) and feasible(p - e):
            out.append((f(p + e) - f(p - e)) / (2 * h))
        else:
            s = 1.0 if feasible(p + 2 * e) else -1.0
            f0, f1, f2 = (f(p + s * k * e) for k in (0, 1, 2))
            out.append(s * (-3 * f0 + 4 * f1 - f2) / (2 * h))
            one.append(j)
    return np.array(out), one


def normalised_condition(m: np.ndarray) -> float:
    d = 1.0 / np.sqrt(np.diag(m))
    return float(np.linalg.cond(m * d[:, None] * d[None, :]))


def regularised_covariances(
    f: np.ndarray, f_p: np.ndarray, prior_std: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Covariances from ``F`` and ``F_P``; the Gaussian prior ``prior_std`` is added to
    both when some unregularised std of ``F`` exceeds it (indices returned)."""
    with np.errstate(invalid="ignore"):
        c0 = np.linalg.inv(f)
        s0 = np.sqrt(np.diag(c0))
    need = [j for j in range(len(f)) if not np.isfinite(s0[j]) or s0[j] > prior_std[j]]
    reg = np.diag(prior_std**-2.0) if need else np.zeros_like(f)
    return np.linalg.inv(f + reg), np.linalg.inv(f_p + reg), need


def predicted_ratio(c: np.ndarray, c_p: np.ndarray, k: int = 5) -> np.ndarray:
    return np.sqrt(np.diag(c_p)[:k] / np.diag(c)[:k])


def spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return {"rho": None, "p_value": None, "n": len(x)}
    r = stats.spearmanr(x, y)
    return {"rho": float(r.statistic), "p_value": float(r.pvalue), "n": len(x)}


def missing_fractions(missing: np.ndarray) -> dict[str, float]:
    return {f"{t:g}": float(np.mean(missing > t)) for t in MISSING_THRESHOLDS}


def split_rows(rows: Sequence[Mapping[str, Any]], cut: float) -> dict[str, Any]:
    """Group rows by predicted widening above ``cut`` in any of ``SPLIT_PARAMS``."""
    out = {}
    for name, sel in (("loses", True), ("keeps", False)):
        g = [r for r in rows if (max(r["predicted"][p] for p in SPLIT_PARAMS) > cut) == sel]
        rec: dict[str, Any] = {"n_rows": len(g), "rows": [r["row"] for r in g]}
        for p in STAGE:
            pr = [r["predicted"][p] for r in g]
            ms = [r["measured"][p]["std_ratio"] for r in g]
            rec[p] = {
                "median_predicted": float(np.median(pr)) if g else None,
                "median_measured": float(np.median(ms)) if g else None,
                "pairs_measured_above_wide": int(sum(m > WIDE for m in ms)),
            }
        rec["pairs_measured_above_wide"] = int(
            sum(rec[p]["pairs_measured_above_wide"] for p in STAGE)
        )
        rec["rows_shift_above"] = int(
            sum(
                any(
                    abs(r["measured"][p]["median_shift"]) > SHIFT_LARGE
                    for p in ("chirp_mass", "chi_eff")
                )
                for r in g
            )
        )
        out[name] = rec
    return out


# ---------------------------------------------------------------- physics (needs data)


def _uniform_std(sim_cfg: Mapping[str, Any]) -> np.ndarray:
    p = sim_cfg["priors"]
    chi = max(abs(float(v)) for v in p["chi"])
    span = [
        np.ptp(p["chirp_mass"]),
        np.ptp(p["mass_ratio"]),
        2 * chi,
        np.ptp(p["luminosity_distance"]),
        2.0,
        4 * chi,
        np.pi,
        np.ptp(p["delta_tc"]),
        2 * np.pi,
    ]
    return np.asarray(span, float) / np.sqrt(12.0)


def _model(rel, sky, band, sigma):
    import torch

    from straingauge.sim.dataset import project_whitened
    from straingauge.sim.projection import DetectorNetwork
    from straingauge.sim.waveforms import band_waveform

    w = rel["sim_cfg"]["waveform"]
    net = DetectorNetwork(tuple(rel["detectors"]), rel["t_trigger"])

    def signal(p):
        mc, q, ce, dl, ci, u, psi, dtc, ph = p
        c1, c2 = ce + q * u / (1 + q), ce - u / (1 + q)
        h0 = band_waveform(np.array([mc, q, c1, c2]), w, band)[None]
        ext = {
            k: torch.tensor([v], dtype=torch.float64)
            for k, v in {
                "luminosity_distance": dl,
                "inclination": np.arccos(ci),
                "ra": sky[0],
                "dec": sky[1],
                "polarization": psi,
                "phase": ph,
                "delta_tc": dtc,
            }.items()
        }
        return project_whitened(
            torch.tensor(h0),
            torch.tensor(1.0 / sigma),
            torch.tensor(band),
            ext,
            net,
            rel["t_trigger"],
            reference_distance=w["reference_distance"],
        )[0].numpy()

    return signal


def analyse(
    weights, bank, phase4a, report_path, *, simulator_config=None, reference_psd=None
) -> dict[str, Any]:
    from straingauge.evaluate.injections import replay_shard
    from straingauge.evaluate.release import load_release

    t0 = time.monotonic()
    report = json.loads(Path(report_path).read_text())
    rel = load_release(
        weights, bank, simulator_config=simulator_config, reference_psd=reference_psd
    )
    sim = rel["sim_cfg"]
    bases = row_space_bases(rel["payload"]["embedding_basis"].double().numpy())
    sel = json.loads((Path(report_path).parent / "selection.json").read_text())["settings"]
    seed, size, n = sel["phase4a_seed"], sel["shard_size"], sel["phase4a_n"]
    first = rel["test_rows"][0]
    chi = max(abs(float(v)) for v in sim["priors"]["chi"])
    prior_std = _uniform_std(sim)
    lims = [
        tuple(sim["priors"]["chirp_mass"]),
        tuple(sim["priors"]["mass_ratio"]),
        (-chi, chi),
        tuple(sim["priors"]["luminosity_distance"]),
        (-1.0, 1.0),
    ]

    def feasible(p):
        mc, q, ce, dl, ci, u = p[:6]
        c1, c2 = ce + q * u / (1 + q), ce - u / (1 + q)
        return 0 < q <= 1 and abs(ci) <= 1 and abs(c1) <= chi and abs(c2) <= chi and dl > 0

    recs = {r["row"]: r for r in report["injections"]}
    shards = sorted({(r - first) // size for r in recs})
    all_k = range(-(-n // size)) if phase4a is not None else shards
    a4: dict[str, list] = {k: [] for k in ("before", "after", "ratio", "missing", "mc", "row")}
    rows, stab, cond, onesided, rotation = [], [], [], {}, {}
    snr_check = []
    for k in all_k:
        sig = replay_shard(
            sim,
            rel["psd_freqs"],
            rel["psd"],
            rel["detectors"],
            rel["t_trigger"],
            bank,
            seed=seed,
            shard=k,
            shard_size=size,
            n=n,
            first_row=first,
        )
        hw = sig["hw"].numpy()
        m = snr_before_after(hw, bases)
        for key in ("before", "after", "ratio", "missing"):
            a4[key].append(m[key])
        a4["mc"].append(sig["theta"][:, 0])
        a4["row"].append(sig["rows"])
        if phase4a is not None:
            stored = np.load(Path(phase4a) / f"shard_{k:04d}.npz")
            assert np.array_equal(stored["rows"], sig["rows"])
            snr_check.append(float(np.max(np.abs(stored["snr"] / m["before"] - 1))))
        if k not in shards:
            continue
        for row in sorted(recs):
            if (row - first) // size != k:
                continue
            i = row - int(sig["rows"][0])
            ex, intr = sig["extrinsic"], sig["intrinsic"]
            p = np.array(
                [
                    intr[i, 0],
                    intr[i, 1],
                    sig["theta"][i, 2],
                    ex["luminosity_distance"][i],
                    np.cos(ex["inclination"][i]),
                    intr[i, 2] - intr[i, 3],
                    ex["polarization"][i],
                    ex["delta_tc"][i],
                    ex["phase"][i],
                ]
            )
            signal = _model(rel, sig["sky"][i], sig["band"], sig["sigma"])
            h = signal(p)
            if not np.allclose(h, hw[i], rtol=1e-6, atol=1e-9):
                raise AssertionError(f"row {row}: Fisher signal does not match the replay")
            rotation[str(row)] = float(
                np.sqrt(projected_norm2(1j * h, bases) / projected_norm2(h, bases))
            )
            d1, one = central_derivatives(signal, p, STEP, feasible)
            d2, _ = central_derivatives(signal, p, STEP / 2, feasible)
            f, f_p, f2 = fisher(d1), fisher(d1, bases), fisher(d2)
            stab.append(np.abs(np.diag(f2) / np.diag(f) - 1))
            if one:
                onesided[str(row)] = [NAMES9[j] for j in one]
            c, c_p, need = regularised_covariances(f, f_p, prior_std)
            pred = predicted_ratio(c, c_p)
            sd = np.sqrt(np.diag(c)[:5])
            near = [STAGE[j] for j in range(5) if min(p[j] - lims[j][0], lims[j][1] - p[j]) < sd[j]]
            cond.append(
                {
                    "row": row,
                    "cond_F": float(np.linalg.cond(f)),
                    "cond_F_P": float(np.linalg.cond(f_p)),
                    "normalised_cond_F": normalised_condition(f),
                    "normalised_cond_F_P": normalised_condition(f_p),
                    "prior_needed_for": [NAMES9[j] for j in need],
                }
            )
            r = recs[row]
            last = r["attempts"][-1]
            rows.append(
                {
                    "row": row,
                    "snr": r["snr"],
                    "snr_before": float(m["before"][i]),
                    "snr_after": float(m["after"][i]),
                    "ratio": float(m["ratio"][i]),
                    "missing_snr": float(m["missing"][i]),
                    "agreement_count": int(
                        sum(v["agrees"] for v in r["flow_vs_reference"].values())
                    ),
                    "is_efficiency": float(r["ess"] / last["proposals"]),
                    "predicted": dict(zip(STAGE, map(float, pred), strict=True)),
                    "measured": {
                        q: {
                            "std_ratio": r["flow_vs_reference"][q]["std_ratio"],
                            "median_shift": r["flow_vs_reference"][q]["median_shift"],
                        }
                        for q in STAGE
                    },
                    "info_flags": (["snr_below_8"] if r["snr"] < 8 else [])
                    + [f"truth_within_1sd_of_bound:{q}" for q in near],
                }
            )
    rows.sort(key=lambda r: r["snr"])
    out: dict[str, Any] = {
        "label": LABEL,
        "projection": "orthogonal projector onto the row space of the trained first-layer "
        "weights, per detector, real space of length 2F",
        "phase4b_rows": rows,
        "fisher": {
            "parametrisation": list(NAMES9),
            "chi_diff": "chi1z - chi2z",
            "steps": dict(zip(NAMES9, STEP.tolist(), strict=True)),
            "step_check_max_rel_change_diag": dict(
                zip(NAMES9, np.max(stab, 0).tolist(), strict=True)
            ),
            "one_sided_derivatives": onesided,
            "weak_prior_std": dict(zip(NAMES9, prior_std.tolist(), strict=True)),
            "weak_prior_rule": "added to F and F_P alike when any unregularised Fisher std "
            "exceeds the uniform-prior std",
            "conditioning": cond,
            "n_rows_with_prior": sum(bool(c["prior_needed_for"]) for c in cond),
        },
        "phase_rotation_ratio": {
            "definition": "|P(i h)| / |P h|; i h is phi_c + pi/4 in the exp(2 i phi_c) convention",
            "per_row": rotation,
            "min": min(rotation.values()),
            "median": float(np.median(list(rotation.values()))),
            "max": max(rotation.values()),
        },
        "split": {
            "rule": "row loses information if predicted std ratio > cut in any of "
            + ", ".join(SPLIT_PARAMS),
            "cut": SPLIT_CUT,
            "cut_chosen_after_seeing_table": True,
            "wide_threshold": WIDE,
            "shift_threshold": SHIFT_LARGE,
            "primary": split_rows(rows, SPLIT_CUT),
            "sensitivity": {f"{c:g}": split_rows(rows, c) for c in SPLIT_SENSITIVITY},
        },
        "correlations": {
            "missing_snr_vs_agreement": spearman(
                [r["missing_snr"] for r in rows], [r["agreement_count"] for r in rows]
            ),
            "is_efficiency_vs_agreement": spearman(
                [r["is_efficiency"] for r in rows], [r["agreement_count"] for r in rows]
            ),
            "is_efficiency_vs_missing_snr": spearman(
                [r["is_efficiency"] for r in rows], [r["missing_snr"] for r in rows]
            ),
            "is_efficiency": "ESS / proposals of the final IS attempt",
        },
    }
    if phase4a is None:
        out["phase4a"] = None
    else:
        a = {k: np.concatenate(v) for k, v in a4.items()}
        t1, t2 = np.percentile(a["mc"], [100 / 3, 200 / 3])
        groups = [
            (f"[{lo:g}, {hi:g})", (a["before"] >= lo) & (a["before"] < hi))
            for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:], strict=True)
        ]
        groups += [
            (f"< {SNR_BINS[0]:g}", a["before"] < SNR_BINS[0]),
            (f">= {SNR_BINS[-1]:g}", a["before"] >= SNR_BINS[-1]),
        ]
        terc = [
            (f"M_c < {t1:.2f}", a["mc"] < t1),
            (f"M_c [{t1:.2f}, {t2:.2f})", (a["mc"] >= t1) & (a["mc"] < t2)),
            (f"M_c >= {t2:.2f}", a["mc"] >= t2),
        ]
        out["phase4a"] = {
            "n": len(a["ratio"]),
            "stored_snr_max_rel_diff": max(snr_check),
            "quantiles_percent": list(QUANTILES),
            "ratio_quantiles": np.percentile(a["ratio"], QUANTILES).tolist(),
            "missing_quantiles": np.percentile(a["missing"], QUANTILES).tolist(),
            "missing_above": missing_fractions(a["missing"]),
            "by_snr": [
                {"bin": b, "n": int(m.sum()), "missing_above": missing_fractions(a["missing"][m])}
                for b, m in groups
            ],
            "by_chirp_mass_tercile": [
                {"bin": b, "n": int(m.sum()), "missing_above": missing_fractions(a["missing"][m])}
                for b, m in terc
            ],
        }
    log_seconds = time.monotonic() - t0
    print(f"analysis {log_seconds:.0f} s")
    return out


# ---------------------------------------------------------------- outputs


def plot(res):  # pragma: no cover - exercised by the local run
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["phase4b_rows"]
    loses = set(res["split"]["primary"]["loses"]["rows"])
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    axes = axes.ravel()
    for j, p in enumerate(STAGE):
        ax = axes[j]
        for name in ("keeps", "loses"):
            g = [r for r in rows if (r["row"] in loses) == (name == "loses")]
            ax.scatter(
                [r["predicted"][p] for r in g],
                [r["measured"][p]["std_ratio"] for r in g],
                color=COLOURS[name],
                edgecolor="k",
                s=30,
                label=f"predicted widening > {res['split']['cut']:g}"
                if name == "loses"
                else "rest",
            )
        lim = [0.8, max(2.8, max(r["measured"][p]["std_ratio"] for r in rows) + 0.1)]
        ax.plot(lim, lim, color="0.4", lw=0.8, label="y = x")
        ax.axhline(WIDE, color="0.6", ls=":", lw=0.8, label=f"std ratio {WIDE:g}")
        ax.set(
            xlim=(0.98, max(1.45, max(r["predicted"][p] for r in rows) + 0.05)),
            ylim=lim,
            xlabel="predicted std ratio (Fisher)",
            ylabel="measured std ratio (flow / IS)",
            title=SHORT[p],
        )
    axes[0].legend(fontsize=7)
    ax = axes[5]
    for name in ("keeps", "loses"):
        g = [r for r in rows if (r["row"] in loses) == (name == "loses")]
        ax.scatter(
            [r["missing_snr"] for r in g],
            [r["agreement_count"] for r in g],
            color=COLOURS[name],
            edgecolor="k",
            s=30,
        )
    ax.set(
        xscale="log",
        xlabel="missing SNR",
        ylabel="parameters agreeing (of 5)",
        title="missing SNR vs agreement",
    )
    fig.suptitle(f"Input projection, Phase 4b injections. {LABEL}")
    fig.tight_layout()
    return fig


def _f(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def split_table(res) -> list[str]:
    s = res["split"]
    lines = [
        f"| Cut | Group | Rows | Median predicted / measured std ratio (M_c, q, χ_eff, d_L, "
        f"cos ι) | Pairs with measured ratio > {WIDE:g} | Rows with \\|shift\\| > "
        f"{SHIFT_LARGE:g} in M_c or χ_eff |",
        "|---|---|---|---|---|---|",
    ]
    for cut, sp in [(f"{s['cut']:g} (primary)", s["primary"])] + [
        (c, v) for c, v in s["sensitivity"].items()
    ]:
        for name, lab in (("loses", "loses information"), ("keeps", "rest")):
            g = sp[name]
            meds = ", ".join(
                f"{_f(g[p]['median_predicted'])}/{_f(g[p]['median_measured'], 2)}" for p in STAGE
            )
            lines.append(
                f"| {cut} | {lab} | {g['n_rows']} | {meds} | "
                f"{g['pairs_measured_above_wide']} | {g['rows_shift_above']} |"
            )
    return lines


def headline(res) -> str:
    out = [LABEL, ""]
    out += split_table(res)
    c = res["correlations"]
    for k in (
        "missing_snr_vs_agreement",
        "is_efficiency_vs_agreement",
        "is_efficiency_vs_missing_snr",
    ):
        out.append(f"Spearman {k}: rho {_f(c[k]['rho'])}, p {_f(c[k]['p_value'])}, n {c[k]['n']}")
    out.append(f"the {res['split']['cut']:g} cut was chosen after seeing the per-row table")
    return "\n".join(out)


def blueprint_block(res) -> str:
    rows = res["phase4b_rows"]
    s = res["split"]
    keeps = s["primary"]["keeps"]
    rot = res["phase_rotation_ratio"]
    fis = res["fisher"]
    c = res["correlations"]
    out = [
        f"Generated by `scripts/analyse_input_projection.py` into "
        f"`docs/results/phase4b/input_projection.json`. **{LABEL}.**",
        "",
    ]
    a = res.get("phase4a")
    if a:
        th = list(a["missing_above"])
        out += [
            f"**Missing SNR over the {a['n']:,} Phase 4a injections** (replayed; the stored "
            f"SNRs agree to {a['stored_snr_max_rel_diff']:.1e} relative). Median ratio "
            f"{_f(a['ratio_quantiles'][4], 4)}, minimum {_f(a['ratio_quantiles'][0], 4)}; "
            f"median missing SNR {_f(a['missing_quantiles'][4])}, 99th percentile "
            f"{_f(a['missing_quantiles'][7])}.",
            "",
            "| Subset | n | " + " | ".join(f"missing > {t}" for t in th) + " |",
            "|---|---|" + "---|" * len(th),
            f"| all | {a['n']} | " + " | ".join(_f(a["missing_above"][t]) for t in th) + " |",
        ]
        for g in a["by_snr"]:
            out.append(
                f"| SNR {g['bin']} | {g['n']} | "
                + " | ".join(_f(g["missing_above"][t]) for t in th)
                + " |"
            )
        for g in a["by_chirp_mass_tercile"]:
            out.append(
                f"| {g['bin']} | {g['n']} | "
                + " | ".join(_f(g["missing_above"][t]) for t in th)
                + " |"
            )
        out.append("")
    miss = [r["missing_snr"] for r in rows]
    out += [
        f"**Phase 4b injections (n = {len(rows)}).** Missing SNR from {_f(min(miss))} to "
        f"{_f(max(miss))}. Phase rotation: |P(i h)| / |P h| from {_f(rot['min'], 4)} to "
        f"{_f(rot['max'], 4)} (median {_f(rot['median'], 4)}).",
        "",
        f"**Fisher prediction against the measured flow-vs-reference std ratio.** Rows split "
        f"by predicted widening > cut in any of M_c, q, χ_eff; the {s['cut']:g} cut was "
        f"chosen after seeing the per-row table, with {', '.join(s['sensitivity'])} as a "
        f"sensitivity check.",
        "",
    ]
    out += split_table(res)
    wide_dl = keeps["luminosity_distance"]["pairs_measured_above_wide"]
    wide_ci = keeps["cos_inclination"]["pairs_measured_above_wide"]
    out += [
        "",
        f"Where the projection loses nothing (the {keeps['n_rows']} rows of the rest group "
        f"at the primary cut), the flow still shows location errors and too-wide d_L and "
        f"cos ι: {keeps['rows_shift_above']} rows with |median shift| > {SHIFT_LARGE:g} in "
        f"M_c or χ_eff; pairs with measured std ratio > {WIDE:g}: d_L {wide_dl}, cos ι "
        f"{wide_ci}.",
        "",
        f"Spearman correlations (n = {c['missing_snr_vs_agreement']['n']}): missing SNR vs "
        f"agreement count ρ = {_f(c['missing_snr_vs_agreement']['rho'])} "
        f"(p = {_f(c['missing_snr_vs_agreement']['p_value'])}); IS efficiency vs agreement "
        f"count ρ = {_f(c['is_efficiency_vs_agreement']['rho'])} "
        f"(p = {_f(c['is_efficiency_vs_agreement']['p_value'])}); IS efficiency vs missing "
        f"SNR ρ = {_f(c['is_efficiency_vs_missing_snr']['rho'])} "
        f"(p = {_f(c['is_efficiency_vs_missing_snr']['p_value'])}).",
        "",
        "**Limits.**",
        "",
        "- The Fisher prediction is a linearisation at the true parameters.",
        f"- A weak Gaussian prior (uniform-prior std) on all {len(fis['parametrisation'])} "
        f"Fisher parameters was needed on {fis['n_rows_with_prior']} of {len(rows)} rows "
        f"and was applied to F and F_P alike.",
        f"- n = {len(rows)}; the split cut is post hoc; no causal claim is made.",
        "- No flow-level verdict is made (none was pre-registered; section 14.5).",
    ]
    return "\n".join(out)


def update_blueprint(path, block: str) -> None:
    p = Path(path)
    s = p.read_text()
    if s.count(BEGIN) != 1 or s.count(END) != 1:
        raise ValueError(f"{p} needs exactly one pair of input-projection markers")
    a, b = s.index(BEGIN) + len(BEGIN), s.index(END)
    p.write_text(s[:a] + "\n" + block + "\n" + s[b:])


def _summariser():
    """``scripts/summarise_reference.py`` (shared README writer)."""
    import importlib.util

    path = Path(__file__).with_name("summarise_reference.py")
    spec = importlib.util.spec_from_file_location("summarise_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default="data/models/stage_a_weights.pt")
    ap.add_argument("--bank", default="data/kaggle_bank")
    ap.add_argument("--phase4a", default="data/phase4a")
    ap.add_argument("--report", default="docs/results/phase4b/report.json")
    ap.add_argument("--out", default="docs/results/phase4b")
    ap.add_argument("--blueprint", default=None)
    args = ap.parse_args(argv)
    if not Path(args.weights).exists() or not Path(args.bank).exists():
        print(f"skipped: needs the trained weights ({args.weights}) and the bank ({args.bank})")
        return
    phase4a = args.phase4a if Path(args.phase4a).exists() else None
    if phase4a is None:
        print(f"Phase 4a part skipped: {args.phase4a} not found")
    res = analyse(
        args.weights,
        args.bank,
        phase4a,
        args.report,
        simulator_config=str(Path(args.bank) / "phase2.yaml"),
        reference_psd=str(Path(args.bank) / "reference_psd" / "GW190521_074359.npz"),
    )
    out = Path(args.out)
    (out / "input_projection.json").write_text(json.dumps(res, indent=1) + "\n")
    import matplotlib.pyplot as plt

    fig = plot(res)
    fig.savefig(out / "input_projection.png", dpi=120, metadata={"Software": None})
    plt.close(fig)
    if args.blueprint:
        update_blueprint(args.blueprint, blueprint_block(res))
    _summariser().write_readme(out)
    print(headline(res))


if __name__ == "__main__":
    main()
