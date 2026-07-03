from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

import numpy as np

CONTACT = {"dry": [1, 0, 0], "wet": [0, 1, 0], "loose": [0, 0, 1]}


@dataclass
class Anchor:
    condition: str
    depth_mm: int
    stress: int               # 1 if barrier/stress else 0
    contact: list             # one-hot for surface; [0,0,0] for implants
    freq_MHz: float
    hfss_db: float
    measured_db: float
    noise_db: float           # heteroscedastic obs noise = errorbar(dB)
    features: np.ndarray = field(default=None)

    def __post_init__(self):
        # x = [depth_mm/30, stress, contact(3), freq/40]
        self.features = np.array(
            [self.depth_mm / 30.0, float(self.stress), *self.contact, self.freq_MHz / 40.0],
            dtype=float,
        )


def _parse(condition: str):
    c = condition.strip().lower()
    if c.startswith("surface"):
        parts = c.split()
        contact = parts[1] if len(parts) > 1 and parts[1] in CONTACT else "dry"
        return 0, 0, list(CONTACT[contact])
    m = re.match(r"implant\s*(\d+)\s+(\w+)", c)
    depth = int(m.group(1))
    state = m.group(2)
    stress = 1 if state in ("barrier", "stress") else 0
    return depth, stress, [0, 0, 0]


def load_anchors(path: str, freq_MHz: float) -> list[Anchor]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if abs(float(row["freq_MHz"]) - freq_MHz) > 1e-6:
                continue
            depth, stress, contact = _parse(row["condition"])
            out.append(Anchor(
                condition=row["condition"].strip(), depth_mm=depth, stress=stress, contact=contact,
                freq_MHz=float(row["freq_MHz"]),
                hfss_db=float(row["hfss_delta_s21_dB"]),
                measured_db=float(row["measured_delta_s21_dB"]),
                noise_db=max(float(row["measured_errorbar_dB"]), 1e-3),
            ))
    return out
