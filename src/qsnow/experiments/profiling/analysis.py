"""The numbers behind the per-distance sweep figures.

Reads `ProfileRunSet`s (see `runs.py`) into tables: the median LER per distance and the
error-suppression factor Λ, both per +2 step and fitted across every distance, plus the
runtime of each sweep phase. `qsnow.visualize.scaling` draws from these, so the figures
and `scaling_summary` cannot disagree about a number.

Λ is the suppression factor of Google Quantum AI, "Suppressing quantum errors by scaling
a surface code logical qubit" (Nature 614, 2023) and "Quantum error correction below the
surface code threshold" (Nature 638, 2025): ln ε_d is fitted linearly in d, so
ε_d ∝ Λ^(-d/2) and Λ = exp(-2β) for slope β. The fit is ordinary least squares
(`scipy.stats.linregress`) with the Student-t interval on its slope.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import linregress
from scipy.stats import t as student_t

from qsnow.experiments.profiling.runs import RUNTIME_PHASES, ProfileRunSet
from qsnow.helpers.paths import PathLike

__all__ = [
    "LambdaFit",
    "SeriesKey",
    "lambda_fit",
    "median_ler_frame",
    "runtime_frame",
    "scaling_summary",
    "series_frames",
    "step_suppression",
    "try_lambda_fit",
]

SeriesKey = Tuple[str, str]
"""`(style_key, color_key)`: how a run set is told apart from the others it is shown with."""


class LambdaFit(NamedTuple):
    """Λ fitted over `distances`, its confidence interval, and the line it came from."""

    value: float
    low: float
    high: float
    slope: float
    intercept: float
    distances: Tuple[int, ...]


def median_ler_frame(runs: ProfileRunSet) -> pd.DataFrame:
    """Per-distance median LER over every placement, with its sampling floor.

    `floor` is one error in the most shots any placement received. `zero` marks a
    median placement that saw no errors, judged from the error counts so a run whose
    zero LERs were overwritten in memory still reads as floored; its `median` is then
    the floor.
    """
    rows = []
    for d, run in sorted(runs.items()):
        floor = 1 / max(e["shots"] for e in run.results.results.values())
        zero = bool(np.median(run.error_counts) == 0)
        median = floor if zero else float(np.median(run.lers))
        rows.append({"distance": d, "median": median, "floor": floor, "zero": zero})
    return pd.DataFrame(rows, columns=["distance", "median", "floor", "zero"])


def step_suppression(frame: pd.DataFrame) -> Dict[int, float]:
    """Return the suppression at each +2 step, `median(d) / median(d + 2)`.

    A median at the sampling floor saw no errors, so it bounds ε_d rather than
    measuring it; a step with such an end is NaN rather than a bound shown as a value.

    Args:
        frame: A `median_ler_frame`.

    Returns:
        `{d: Λ(d)}` for every distance with a successor two above it.
    """
    med = dict(zip(frame["distance"], frame["median"]))
    zero = dict(zip(frame["distance"], frame["zero"]))
    return {
        d: math.nan if zero[d] or zero[d + 2] else med[d] / med[d + 2]
        for d in sorted(med)
        if d + 2 in med
    }


def lambda_fit(frame: pd.DataFrame, confidence: float = 0.95) -> LambdaFit:
    """Λ from the least-squares line through ln(median LER) against distance.

    Medians at the sampling floor saw no errors, so they bound ε_d rather than measure
    it and are left out. The interval is Student's t at `confidence` on the slope, with
    n - 2 degrees of freedom; Λ falls as the slope rises, so `low` comes from the
    steeper end.

    Raises:
        ValueError: If fewer than three distances saw errors.
    """
    fit_on = frame[~frame["zero"]]
    if len(fit_on) < 3:
        raise ValueError(
            "Need at least three distances with errors to fit Λ with an interval; "
            f"got {list(fit_on['distance'])}."
        )
    res = linregress(fit_on["distance"], np.log(fit_on["median"]))
    half = student_t.ppf(0.5 + confidence / 2, len(fit_on) - 2) * res.stderr
    return LambdaFit(
        value=math.exp(-2 * res.slope),
        low=math.exp(-2 * (res.slope + half)),
        high=math.exp(-2 * (res.slope - half)),
        slope=float(res.slope),
        intercept=float(res.intercept),
        distances=tuple(int(d) for d in fit_on["distance"]),
    )


def try_lambda_fit(
    frame: pd.DataFrame, confidence: float = 0.95
) -> Optional[LambdaFit]:
    """Return `lambda_fit(frame, confidence)`, or None if it has too few distances.

    For tables and figures that show several run sets, where one short sweep should
    leave a gap rather than fail the whole output.
    """
    if (~frame["zero"]).sum() < 3:
        return None
    return lambda_fit(frame, confidence)


def series_frames(
    series: Mapping[SeriesKey, ProfileRunSet], reference: Optional[ProfileRunSet]
) -> Dict[Optional[SeriesKey], pd.DataFrame]:
    """`median_ler_frame` of every run set, keyed as in `series`.

    `reference`, if given, comes last, under the key None.
    """
    frames: Dict[Optional[SeriesKey], pd.DataFrame] = {
        key: median_ler_frame(runs) for key, runs in series.items()
    }
    if reference is not None:
        frames[None] = median_ler_frame(reference)
    return frames


def scaling_summary(
    series: Mapping[SeriesKey, ProfileRunSet],
    *,
    reference: Optional[ProfileRunSet] = None,
    reference_label: str = "Monolithic",
    confidence: float = 0.95,
    save: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Tabulate the numbers behind the `qsnow.visualize.scaling` figures.

    The table has one row per run set and distance, holding the LER spread over
    placements (`median` as plotted, quartiles, range, mean and the count of zero-error
    placements), Λ for the step to d + 2, and the set's fitted Λ with its `confidence`
    interval (repeated on every row of the set). A set with fewer than three distances
    that saw errors gets NaN for its fitted Λ, and a step with a no-error end NaN for
    its step Λ.

    Args:
        series: The run sets, keyed `(style_key, color_key)`.
        reference: A run set to list last, as `reference_label`.
        reference_label: The `set` name of `reference`'s rows.
        confidence: Confidence level of each fitted Λ's interval.
        save: If given, the table is also written there as CSV.
    """
    rows = []
    for key, frame in series_frames(series, reference).items():
        runs = reference if key is None else series[key]
        steps = step_suppression(frame)
        fit = try_lambda_fit(frame, confidence)
        for d, median in zip(frame["distance"], frame["median"]):
            run = runs[d]
            lers = run.lers
            q1, q3 = np.quantile(lers, [0.25, 0.75])
            rows.append(
                {
                    "set": reference_label if key is None else f"{key[0]} {key[1]}",
                    "style": None if key is None else key[0],
                    "color": None if key is None else key[1],
                    "distance": d,
                    "placements": lers.size,
                    "median": median,
                    "q1": q1,
                    "q3": q3,
                    "min": lers.min(),
                    "max": lers.max(),
                    "mean": lers.mean(),
                    "zero_error_placements": int(np.sum(run.error_counts == 0)),
                    "step_lambda": steps.get(d, math.nan),
                    "lambda_fit": fit.value if fit else math.nan,
                    "lambda_low": fit.low if fit else math.nan,
                    "lambda_high": fit.high if fit else math.nan,
                }
            )
    table = pd.DataFrame(rows)
    if save is not None:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    return table


def runtime_frame(runs: ProfileRunSet) -> pd.DataFrame:
    """Seconds per distance in each of `RUNTIME_PHASES`, summed as `runtime`."""
    frame = pd.DataFrame(
        [{"distance": d, **run.runtimes()} for d, run in sorted(runs.items())],
        columns=["distance", *RUNTIME_PHASES],
    )
    frame["runtime"] = frame[list(RUNTIME_PHASES)].sum(axis=1)
    return frame
