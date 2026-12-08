"""Prior distributions for the simulator (BLUEPRINT.md section 8.1).

Every distribution is a small class with ``sample(n, rng)`` and ``log_prob(x)``.
Randomness always comes from an explicit ``numpy.random.Generator``.

Units: masses in detector-frame Msun, distance in Mpc, angles in radians, times in s.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import integrate

INTRINSIC_KEYS = ("chirp_mass", "mass_ratio", "chi1z", "chi2z")
EXTRINSIC_KEYS = (
    "luminosity_distance",
    "inclination",
    "ra",
    "dec",
    "polarization",
    "phase",
    "delta_tc",
)


def _inside(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (x >= lo) & (x <= hi)


@dataclass(frozen=True)
class Uniform:
    """Uniform density on ``[low, high]``."""

    low: float
    high: float

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, n)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(_inside(x, self.low, self.high), -np.log(self.high - self.low), -np.inf)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x) - self.low) / (self.high - self.low), 0.0, 1.0)


@dataclass(frozen=True)
class PowerLaw:
    """Density ``p(x) ∝ x**alpha`` on ``[low, high]`` (``alpha != -1``)."""

    alpha: float
    low: float
    high: float

    @property
    def _norm(self) -> float:
        a1 = self.alpha + 1.0
        return (self.high**a1 - self.low**a1) / a1

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        a1 = self.alpha + 1.0
        u = rng.uniform(0.0, 1.0, n)
        return (self.low**a1 + u * (self.high**a1 - self.low**a1)) ** (1.0 / a1)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        ok = _inside(x, self.low, self.high)
        safe = np.where(ok, x, 1.0)
        return np.where(ok, self.alpha * np.log(safe) - np.log(self._norm), -np.inf)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        a1 = self.alpha + 1.0
        x = np.clip(np.asarray(x, dtype=float), self.low, self.high)
        return (x**a1 - self.low**a1) / (self.high**a1 - self.low**a1)


@dataclass(frozen=True)
class Sine:
    """Density ``sin(x) / 2`` on ``[0, pi]``: uniform in ``cos x`` (inclination)."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.arccos(rng.uniform(-1.0, 1.0, n))

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        ok = _inside(x, 0.0, np.pi)
        return np.where(ok, np.log(np.abs(np.sin(np.where(ok, x, 1.0))) / 2.0), -np.inf)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 0.0, np.pi)
        return (1.0 - np.cos(x)) / 2.0


@dataclass(frozen=True)
class Cosine:
    """Density ``cos(x) / 2`` on ``[-pi/2, pi/2]``: uniform in ``sin x`` (declination)."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.arcsin(rng.uniform(-1.0, 1.0, n))

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        ok = _inside(x, -np.pi / 2, np.pi / 2)
        return np.where(ok, np.log(np.abs(np.cos(np.where(ok, x, 0.0))) / 2.0), -np.inf)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), -np.pi / 2, np.pi / 2)
        return (np.sin(x) + 1.0) / 2.0


def component_masses(chirp_mass: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Component masses ``(m1, m2)`` in Msun from chirp mass (Msun) and ``q = m2/m1 <= 1``."""
    chirp_mass, q = np.asarray(chirp_mass, dtype=float), np.asarray(q, dtype=float)
    m1 = chirp_mass * (1.0 + q) ** 0.2 * q ** (-0.6)
    return m1, q * m1


def _m1_factor(q: np.ndarray | float) -> np.ndarray | float:
    """``m1 / Mc`` as a function of ``q``."""
    return (1.0 + q) ** 0.2 * q ** (-0.6)


@dataclass
class IntrinsicPrior:
    """Uniform in ``(Mc, q, chi1z, chi2z)``, restricted to ``m_min <= m2 <= m1 <= m_max``.

    The joint density of ``(Mc, q)`` is ``1 / A`` on the allowed region, where ``A`` is
    the region's area, computed by deterministic quadrature (no Monte Carlo). For each
    ``q`` the allowed chirp masses form one interval,
    ``max(Mc_lo, m_min / (q f(q))) <= Mc <= min(Mc_hi, m_max / f(q))`` with
    ``f(q) = m1 / Mc``, so ``A = int L(q) dq``.
    """

    chirp_mass: tuple[float, float]
    mass_ratio: tuple[float, float]
    component_mass: tuple[float, float]
    chi: tuple[float, float]
    area: float = field(init=False)

    def __post_init__(self) -> None:
        q_lo, q_hi = self.mass_ratio
        self.area, _ = integrate.quad(
            self.mc_interval_length, q_lo, q_hi, limit=200, epsabs=0.0, epsrel=1e-12
        )
        self._chi = Uniform(*self.chi)

    def mc_bounds(self, q: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Allowed chirp-mass interval ``(lo, hi)`` at mass ratio ``q``."""
        f = _m1_factor(q)
        lo = np.maximum(self.chirp_mass[0], self.component_mass[0] / (np.asarray(q) * f))
        hi = np.minimum(self.chirp_mass[1], self.component_mass[1] / f)
        return lo, hi

    def mc_interval_length(self, q: float) -> float:
        lo, hi = self.mc_bounds(q)
        return float(max(hi - lo, 0.0))

    def allowed(self, chirp_mass: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Boolean mask of ``(Mc, q)`` inside all ranges and the component-mass limits."""
        m1, m2 = component_masses(chirp_mass, q)
        lo, hi = self.component_mass
        return (
            _inside(np.asarray(chirp_mass), *self.chirp_mass)
            & _inside(np.asarray(q), *self.mass_ratio)
            & (m2 >= lo)
            & (m1 <= hi)
        )

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Draw ``n`` samples by rejection from the bounding box."""
        mc = np.empty(0)
        q = np.empty(0)
        while mc.size < n:
            k = 2 * (n - mc.size) + 16
            mc_t = rng.uniform(*self.chirp_mass, k)
            q_t = rng.uniform(*self.mass_ratio, k)
            keep = self.allowed(mc_t, q_t)
            mc, q = np.concatenate([mc, mc_t[keep]]), np.concatenate([q, q_t[keep]])
        return {
            "chirp_mass": mc[:n],
            "mass_ratio": q[:n],
            "chi1z": self._chi.sample(n, rng),
            "chi2z": self._chi.sample(n, rng),
        }

    def log_prob(self, theta: Mapping[str, np.ndarray]) -> np.ndarray:
        mc, q = np.asarray(theta["chirp_mass"]), np.asarray(theta["mass_ratio"])
        lp = np.where(self.allowed(mc, q), -np.log(self.area), -np.inf)
        return lp + self._chi.log_prob(theta["chi1z"]) + self._chi.log_prob(theta["chi2z"])

    def q_marginal_pdf(self, q: np.ndarray) -> np.ndarray:
        """Marginal density of ``q``: ``L(q) / A``."""
        return np.array([self.mc_interval_length(float(x)) for x in np.atleast_1d(q)]) / self.area


@dataclass
class ExtrinsicPrior:
    """Independent extrinsic priors; ``t_c = t_trigger + delta_tc`` at the geocentre."""

    luminosity_distance: tuple[float, float]
    delta_tc: tuple[float, float]
    components: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        self.components = {
            "luminosity_distance": PowerLaw(2.0, *self.luminosity_distance),
            "inclination": Sine(),
            "ra": Uniform(0.0, 2 * np.pi),
            "dec": Cosine(),
            "polarization": Uniform(0.0, np.pi),
            "phase": Uniform(0.0, 2 * np.pi),
            "delta_tc": Uniform(*self.delta_tc),
        }

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        return {k: p.sample(n, rng) for k, p in self.components.items()}

    def log_prob(self, theta: Mapping[str, np.ndarray]) -> np.ndarray:
        return sum(p.log_prob(theta[k]) for k, p in self.components.items())


def priors_from_config(cfg: Mapping[str, Any]) -> tuple[IntrinsicPrior, ExtrinsicPrior]:
    """Build the intrinsic and extrinsic priors from the ``priors`` block of a config."""
    p = cfg["priors"]
    intrinsic = IntrinsicPrior(
        chirp_mass=tuple(p["chirp_mass"]),
        mass_ratio=tuple(p["mass_ratio"]),
        component_mass=tuple(p["component_mass"]),
        chi=tuple(p["chi"]),
    )
    extrinsic = ExtrinsicPrior(
        luminosity_distance=tuple(p["luminosity_distance"]),
        delta_tc=tuple(p["delta_tc"]),
    )
    return intrinsic, extrinsic
