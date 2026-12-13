"""Run configuration of the real-data pipeline (BLUEPRINT.md 14.10 and 14.12).

A run configuration names the data a run reads and the base seed it uses; every
selection rule, cap and STOP threshold stays in :mod:`straingauge.real.select` and is
not configurable. :data:`PHASE5_O3A` holds the Phase 5 values (14.10, frozen
2026-12-11); ``configs/phase5_o3a.yaml`` must load to exactly that object, and
``configs/phase6_o3b.yaml`` holds the Phase 6 values (14.12, frozen 2026-12-14).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

KEYS = ("name", "run", "gwosc_dataset", "gps", "zenodo_record", "catalog_files", "base_seed",
        "out", "inputs")  # fmt: skip


@dataclass(frozen=True)
class RunConfig:
    """Data and seed of one real-data run.

    Attributes
    ----------
    name : label of the run.
    run : GWOSC observing run, e.g. ``"O3a"``.
    gwosc_dataset : GWOSC strain dataset, e.g. ``"O3a_4KHZ_R1"`` (4,096 Hz).
    gps : (start, end) GPS span of the run (s).
    zenodo_record : Gravity Spy Zenodo record id.
    catalog_files : Gravity Spy file names, H1 first, then L1.
    base_seed : base seed of every SeedSequence of the run.
    out, inputs : default output and fetch-layer folders.
    """

    name: str
    run: str
    gwosc_dataset: str
    gps: tuple[int, int]
    zenodo_record: int
    catalog_files: tuple[str, str]
    base_seed: int
    out: str
    inputs: str


PHASE5_O3A = RunConfig(
    name="phase5_o3a",
    run="O3a",
    gwosc_dataset="O3a_4KHZ_R1",
    gps=(1238166018, 1253977218),
    zenodo_record=5649212,
    catalog_files=("H1_O3a.csv", "L1_O3a.csv"),
    base_seed=20261701,
    out="phase5",
    inputs="phase5_inputs",
)


def load_run_config(path: str | Path) -> RunConfig:
    """Read a run configuration from YAML; unknown or missing keys raise ``ValueError``."""
    raw = yaml.safe_load(Path(path).read_text())
    extra, missing = set(raw) - set(KEYS), set(KEYS) - set(raw)
    if extra or missing:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}, missing keys {sorted(missing)}")
    files = tuple(raw["catalog_files"])
    if len(files) != 2 or not files[0].startswith("H1_") or not files[1].startswith("L1_"):
        raise ValueError(f"{path}: catalog_files must be the H1 then the L1 file")
    gps = tuple(int(x) for x in raw["gps"])
    if len(gps) != 2 or gps[0] >= gps[1]:
        raise ValueError(f"{path}: gps must be [start, end]")
    return RunConfig(
        name=str(raw["name"]), run=str(raw["run"]), gwosc_dataset=str(raw["gwosc_dataset"]),
        gps=gps, zenodo_record=int(raw["zenodo_record"]), catalog_files=files,
        base_seed=int(raw["base_seed"]), out=str(raw["out"]), inputs=str(raw["inputs"]),
    )  # fmt: skip
