"""Configurations of Decide-then-Render, as in Tables C1 and C2 of the paper.

Each configuration is the low-resolution stage (``scale`` of the side, ``k`` steps), the switch point ``sigma_h``, the
full-resolution noise levels from ``sigma_h`` down, and three model-specific settings: the first-step shrink, the
noise-level map of the low-resolution stage and the coarse switch noise. The noise levels are stored with the exact
values used for the paper's results; the paper prints them rounded to two or three decimals.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DtRConfig:
    """One operating point of DtR.

    Attributes:
        scale: ratio of the low-resolution side to the full-resolution side (1/2 or 3/4).
        k: number of low-resolution steps.
        sigma_h: the switch point.
        tail: full-resolution noise levels, starting at ``sigma_h`` (the final level 0 is implied).
        shrink: factor on the first low-resolution clean estimate (``None`` for none).
        sigma_map: ``"identity"`` or ``"snr"``, the map applied to the low-resolution noise levels.
        switch_noise: ``"seed"`` (the seed's own noise) or ``"estimate"`` (coarse part from the stage's noise estimate).
        nfe: cost in full-resolution evaluations, with a low-resolution evaluation counted by its measured cost.
    """

    scale: float
    k: int
    sigma_h: float
    tail: tuple[float, ...]
    shrink: float | None = None
    sigma_map: str = "identity"
    switch_noise: str = "seed"
    nfe: float = 0.0

    @property
    def low_res_sigmas(self) -> list[float]:
        """Noise levels of the low-resolution stage: k levels spaced uniformly from 1 towards ``sigma_h``."""
        sig = [1.0 - j * (1.0 - self.sigma_h) / self.k for j in range(self.k)]
        if self.sigma_map == "snr":
            ratio = 1.0 / self.scale
            sig = [s / (ratio - (ratio - 1.0) * s) for s in sig]
        return sig


_F1_TAIL4 = (0.9, 0.7595109343528748, 0.5128441452980042)

PRESETS: dict[str, dict[int, DtRConfig]] = {
    "flux1-dev": {
        2: DtRConfig(0.5, 3, 0.9, (0.9,), nfe=1.95),
        3: DtRConfig(0.5, 3, 0.9, (0.9, 0.7), nfe=2.95),
        4: DtRConfig(0.5, 3, 0.9, _F1_TAIL4, nfe=3.95),
        5: DtRConfig(0.5, 3, 0.95, (0.95, 0.8372, 0.6123, 0.3871), nfe=4.95),
        6: DtRConfig(0.5, 3, 0.95, (0.95, 0.8511, 0.7349, 0.5128, 0.3109), nfe=5.95),
    },
    # FLUX.2-dev uses the configuration of FLUX.1-dev.
    "flux2-dev": {
        2: DtRConfig(0.5, 3, 0.9, (0.9,), nfe=1.91),
        3: DtRConfig(0.5, 3, 0.9, (0.9, 0.7), nfe=2.91),
        4: DtRConfig(0.5, 3, 0.9, (0.9, 0.7595, 0.5128), nfe=3.91),
    },
    "qwen-image": {
        2: DtRConfig(0.5, 3, 0.9, (0.9,), shrink=0.5, sigma_map="snr", nfe=2.01),
        3: DtRConfig(0.5, 3, 0.9, (0.9, 0.7), shrink=0.5, sigma_map="snr", nfe=3.01),
        4: DtRConfig(0.5, 3, 0.9, (0.9, 0.6667557954788208, 0.4000962972640991), shrink=0.5, sigma_map="snr",
                     switch_noise="estimate", nfe=4.01),
    },
    "sd3.5-large": {
        2: DtRConfig(0.75, 2, 0.9, (0.9,), shrink=0.7, nfe=2.08),
        3: DtRConfig(0.75, 2, 0.9, (0.9, 0.6), shrink=0.7, nfe=3.08),
        4: DtRConfig(0.75, 2, 0.9, (0.9, 0.75, 0.5), shrink=0.7, nfe=4.08),
    },
    "flux2-klein-base": {
        2: DtRConfig(0.75, 2, 0.95, (0.95,), nfe=2.14),
        3: DtRConfig(0.75, 2, 0.95, (0.95, 0.7672), nfe=3.14),
        4: DtRConfig(0.75, 4, 0.95, (0.95, 0.7672), nfe=4.27),
    },
}
