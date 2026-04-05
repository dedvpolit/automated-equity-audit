from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from models.candidate import FactorScore, PublicProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScorerConfig:
    name:      str
    weight:    float
    enabled:   bool  = True
    min_score: float = 0.0
    max_score: float = 100.0
    extra:     dict  = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"Weight must be in [0, 1], got {self.weight}")


@dataclass
class RawScorerOutput:
    raw_score:  float
    sub_scores: dict[str, float] = field(default_factory=dict)
    evidence:   list[str]        = field(default_factory=list)
    debug_info: dict             = field(default_factory=dict)


class BaseScorerStrategy(ABC):
    def __init__(self, config: ScorerConfig) -> None:
        self.config  = config
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    def score(self, profile: PublicProfile) -> FactorScore:
        self._validate(profile)
        try:
            output = self._compute(profile)
            output.raw_score = max(self.config.min_score, min(self.config.max_score, output.raw_score))
        except Exception as e:
            self._logger.error("Scorer %s failed for %s: %s", self.config.name, profile.anonymized_id, e)
            output = RawScorerOutput(raw_score=50.0, evidence=[f"Scorer error: {type(e).__name__}"])

        return FactorScore(
            factor_name=self.config.name,
            raw_score=output.raw_score,
            weight=self.config.weight,
            explanation=self._build_explanation(profile, output),
            evidence=output.evidence,
        )

    @abstractmethod
    def _compute(self, profile: PublicProfile) -> RawScorerOutput: ...

    @abstractmethod
    def _build_explanation(self, profile: PublicProfile, output: RawScorerOutput) -> str: ...

    def _validate(self, profile: PublicProfile) -> None:
        if not profile.essays:
            raise ValueError(f"{self.config.name}: no essays in profile {profile.anonymized_id}")

    def _normalize(self, value: float, min_val: float, max_val: float) -> float:
        if max_val == min_val:
            return 50.0
        return round(max(0.0, min(100.0, (value - min_val) / (max_val - min_val) * 100)), 2)

    def _level_multiplier(self, level: str) -> float:
        return {"local": 0.5, "regional": 0.7, "national": 0.9, "international": 1.0}.get(level, 0.5)


@runtime_checkable
class ScorerProtocol(Protocol):
    config: ScorerConfig

    def score(self, profile: PublicProfile) -> FactorScore: ...
