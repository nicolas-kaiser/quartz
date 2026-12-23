# Types of the compiled `quartz` module, for editors, type checkers and the API reference.
# Types only: the documentation text lives in the Rust doc comments. Compare with the module
# after changing the bindings: python -m mypy.stubtest quartz
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import ClassVar, Literal, final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "QuartzError",
    "SolveStatus",
    "Asset",
    "Universe",
    "Strategy",
    "Tactic",
    "Restrictions",
    "Problem",
    "Solution",
    "Frontier",
    "FrontierPoint",
    "solve",
    "solve_batch",
    "sweep",
    "simplex_grid",
]

class QuartzError(ValueError): ...

@final
class SolveStatus:
    Optimal: ClassVar[SolveStatus]
    Infeasible: ClassVar[SolveStatus]
    DualInfeasible: ClassVar[SolveStatus]
    AlmostOptimal: ClassVar[SolveStatus]
    MaxIterations: ClassVar[SolveStatus]
    NumericalError: ClassVar[SolveStatus]
    def __int__(self) -> int: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

@final
class Asset:
    def __new__(
        cls,
        id: str,
        tags: dict[str, str] | None = None,
        scores: dict[str, float] | None = None,
    ) -> Asset: ...
    @property
    def id(self) -> str: ...

@final
class Universe:
    def __new__(
        cls,
        assets: Sequence[Asset],
        covariance: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
        factor_model: tuple[
            NDArray[np.float64] | Sequence[Sequence[float]],
            NDArray[np.float64] | Sequence[Sequence[float]],
            Sequence[float] | NDArray[np.float64],
        ]
        | None = None,
        scenarios: NDArray[np.float64] | Sequence[Sequence[float]] | None = None,
    ) -> Universe: ...
    @property
    def n_assets(self) -> int: ...
    @property
    def asset_ids(self) -> list[str]: ...

@final
class Strategy:
    def __new__(cls, name: str) -> Strategy: ...
    def minimize_risk(self, weight: float) -> Strategy: ...
    def maximize(self, score_key: str, weight: float) -> Strategy: ...
    def minimize(self, score_key: str, weight: float) -> Strategy: ...
    def group(self, tag_key: str, tag_value: str, lower: float, upper: float) -> Strategy: ...
    def score_min(self, score_key: str, threshold: float) -> Strategy: ...
    def score_max(self, score_key: str, threshold: float) -> Strategy: ...
    def fully_invested(self, value: bool) -> Strategy: ...
    def max_tracking_error(
        self, benchmark_weights: Sequence[float] | NDArray[np.float64], max_te: float
    ) -> Strategy: ...
    def max_cvar(self, alpha: float, max_cvar: float) -> Strategy: ...
    def normalization(self, mode: Literal["range", "raw"]) -> Strategy: ...
    @staticmethod
    def from_yaml(text: str) -> Strategy: ...
    @staticmethod
    def from_json(text: str) -> Strategy: ...
    @staticmethod
    def from_file(path: str | os.PathLike[str]) -> Strategy: ...
    def to_yaml(self) -> str: ...
    def to_json(self) -> str: ...

@final
class Tactic:
    def __new__(cls, name: str) -> Tactic: ...
    def override_group(
        self, tag_key: str, tag_value: str, lower: float, upper: float
    ) -> Tactic: ...
    def override_weight(self, dimension_name: str, weight: float) -> Tactic: ...

@final
class Restrictions:
    def __new__(
        cls,
        long_only: bool = False,
        fully_invested: bool = False,
        max_single_weight: float | None = None,
        exclude_assets: Sequence[str] | None = None,
        exclude_tags: Sequence[tuple[str, str]] | None = None,
        ignore_unknown_assets: bool = False,
    ) -> Restrictions: ...
    def unmatched_exclusions(self, universe: Universe) -> list[list[str]]: ...

@final
class Problem:
    def __new__(
        cls,
        universe: Universe,
        strategy: Strategy,
        *,
        tactic: Tactic | None = None,
        restrictions: Restrictions | None = None,
        turnover: tuple[Sequence[float] | NDArray[np.float64], float] | None = None,
        transaction_costs: tuple[Sequence[float] | NDArray[np.float64], str] | None = None,
    ) -> Problem: ...

@final
class Solution:
    @property
    def status(self) -> SolveStatus: ...
    @property
    def is_optimal(self) -> bool: ...
    @property
    def weights(self) -> dict[str, float]: ...
    @property
    def weights_vec(self) -> list[float]: ...
    @property
    def portfolio_scores(self) -> dict[str, float]: ...
    @property
    def objective_value(self) -> float: ...
    @property
    def dimension_ranges(self) -> dict[str, tuple[float, float]]: ...
    @property
    def solve_time_s(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def raw_x(self) -> list[float]: ...
    @property
    def raw_z(self) -> list[float]: ...

@final
class Frontier:
    @property
    def points(self) -> list[FrontierPoint]: ...
    @property
    def objective_dims(self) -> list[str]: ...
    @property
    def n_skipped(self) -> int: ...
    @property
    def dimension_ranges(self) -> dict[str, tuple[float, float]]: ...
    def __len__(self) -> int: ...

@final
class FrontierPoint:
    @property
    def dimension_weights(self) -> dict[str, float]: ...
    @property
    def weights(self) -> dict[str, float]: ...
    @property
    def weights_vec(self) -> list[float]: ...
    @property
    def portfolio_scores(self) -> dict[str, float]: ...
    @property
    def objective_value(self) -> float: ...
    @property
    def is_efficient(self) -> bool: ...

def solve(
    universe: Universe,
    strategy: Strategy,
    *,
    tactic: Tactic | None = None,
    restrictions: Restrictions | None = None,
    turnover: tuple[Sequence[float] | NDArray[np.float64], float] | None = None,
    transaction_costs: tuple[Sequence[float] | NDArray[np.float64], str] | None = None,
    max_iter: int = 200,
    verbose: bool = False,
    tol_gap_abs: float = 1e-8,
    tol_gap_rel: float = 1e-8,
    tol_feas: float = 1e-8,
    warm_start: Solution | None = None,
) -> Solution: ...
def solve_batch(
    problems: Sequence[Problem | tuple[Universe, Strategy]],
    *,
    restrictions: Restrictions | None = None,
    tactic: Tactic | None = None,
    max_iter: int = 200,
    tol_gap_abs: float = 1e-8,
    tol_gap_rel: float = 1e-8,
    tol_feas: float = 1e-8,
) -> list[Solution | QuartzError]: ...
def sweep(
    universe: Universe,
    strategy: Strategy,
    dim_a: str,
    dim_b: str,
    n_points: int = 25,
    *,
    tactic: Tactic | None = None,
    restrictions: Restrictions | None = None,
    turnover: tuple[Sequence[float] | NDArray[np.float64], float] | None = None,
    transaction_costs: tuple[Sequence[float] | NDArray[np.float64], str] | None = None,
) -> Frontier: ...
def simplex_grid(
    universe: Universe,
    strategy: Strategy,
    resolution: int = 5,
    *,
    tactic: Tactic | None = None,
    restrictions: Restrictions | None = None,
    turnover: tuple[Sequence[float] | NDArray[np.float64], float] | None = None,
    transaction_costs: tuple[Sequence[float] | NDArray[np.float64], str] | None = None,
) -> Frontier: ...
