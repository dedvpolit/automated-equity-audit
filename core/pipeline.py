from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable

from models.candidate import FactorScore, PublicProfile, RiskFlag, ScoreResult
from core.scoring.base import BaseScorerStrategy, ScorerConfig
from core.scoring.bias_guard import BiasAuditLogger, BiasGuard, BiasRiskLevel
from core.xai.explainer import XAIExplainer, LLMNarrativeEnricher

logger = logging.getLogger(__name__)

PipelineHook = Callable[[PublicProfile], None]


@dataclass
class PipelineConfig:
    version:                str  = "1.0.0"
    enable_llm_narrative:   bool = True
    max_concurrent_scorers: int  = 10
    block_on_bias:          bool = True
    audit_log_path:         str  = "bias_audit.jsonl"


@dataclass
class PipelineRunResult:
    factor_scores: list[FactorScore] = field(default_factory=list)
    risk_flags:    list[RiskFlag]    = field(default_factory=list)
    errors:        list[str]         = field(default_factory=list)


class ScoringPipeline:
    """
    Orchestrates all scorers. To add a scorer: call register_scorer().
    Scorers run in parallel via asyncio.gather — total latency = max(scorer latencies).
    """

    def __init__(
        self,
        config:     PipelineConfig | None = None,
        bias_guard: BiasGuard | None      = None,
        explainer:  XAIExplainer | None   = None,
    ) -> None:
        self._config       = config or PipelineConfig()
        self._scorers:     list[BaseScorerStrategy] = []
        self._hooks_before: list[PipelineHook]      = []
        self._hooks_after:  list[PipelineHook]      = []
        self._bias_guard   = bias_guard or BiasGuard(ScorerConfig(name="bias_guard", weight=0.0))
        self._audit_logger = BiasAuditLogger(self._config.audit_log_path)

        enricher = LLMNarrativeEnricher() if self._config.enable_llm_narrative else None
        self._explainer = explainer or XAIExplainer(
            llm_enricher=enricher,
            pipeline_version=self._config.version,
        )

    def register_scorer(self, scorer: BaseScorerStrategy) -> "ScoringPipeline":
        if not scorer.config.enabled:
            logger.info("Scorer %s disabled, skipping.", scorer.config.name)
            return self
        self._scorers.append(scorer)
        return self

    def add_before_hook(self, hook: PipelineHook) -> "ScoringPipeline":
        self._hooks_before.append(hook)
        return self

    def add_after_hook(self, hook: PipelineHook) -> "ScoringPipeline":
        self._hooks_after.append(hook)
        return self

    async def run(self, profile: PublicProfile) -> ScoreResult:
        logger.info("Pipeline %s: %s", self._config.version, profile.anonymized_id)

        for hook in self._hooks_before:
            hook(profile)

        bias_result = self._bias_guard.pre_check(profile)
        self._audit_logger.log_pre_check(profile, bias_result)

        if bias_result.level == BiasRiskLevel.BLOCK and self._config.block_on_bias:
            raise BiasViolationError(
                f"Profile {profile.anonymized_id} blocked: {bias_result.findings}"
            )

        bias_passed    = bias_result.level == BiasRiskLevel.CLEAR
        all_risk_flags = list(bias_result.flags)

        run_result = await self._run_scorers_parallel(profile)
        all_risk_flags.extend(run_result.risk_flags)

        all_factors = run_result.factor_scores + [self._bias_guard.score(profile)]
        self._validate_weights(all_factors)

        result = await self._explainer.explain(
            profile=profile,
            factor_scores=all_factors,
            risk_flags=all_risk_flags,
            bias_check_passed=bias_passed,
        )

        for hook in self._hooks_after:
            hook(profile)

        logger.info("Pipeline done: %s score=%.1f rec=%s",
                    profile.anonymized_id, result.total_score, result.recommendation)
        return result

    def run_sync(self, profile: PublicProfile) -> ScoreResult:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.run(profile)).result()
        return asyncio.run(self.run(profile))

    async def _run_scorers_parallel(self, profile: PublicProfile) -> PipelineRunResult:
        sem    = asyncio.Semaphore(self._config.max_concurrent_scorers)
        result = PipelineRunResult()

        async def safe_score(scorer: BaseScorerStrategy) -> FactorScore | None:
            async with sem:
                try:
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, scorer.score, profile)
                except Exception as e:
                    logger.error("Scorer %s error: %s", scorer.config.name, e)
                    result.errors.append(f"{scorer.config.name}: {e}")
                    return None

        outcomes = await asyncio.gather(*[safe_score(s) for s in self._scorers])
        result.factor_scores = [f for f in outcomes if f is not None]
        return result

    @staticmethod
    def _validate_weights(factor_scores: list[FactorScore]) -> None:
        total = sum(f.weight for f in factor_scores if f.weight > 0)
        if abs(total - 1.0) > 0.05:
            logger.warning("Weight sum = %.3f (expected 1.0)", total)


class BiasViolationError(Exception):
    pass


class PipelineConfigError(Exception):
    pass


def build_production_pipeline(
    llm_api_key: str | None = None,
    enable_llm:  bool       = True,
) -> ScoringPipeline:
    from core.scoring.trajectory import TrajectoryScorer
    from core.scoring.essay import EssayAuthenticityScorer

    config   = PipelineConfig(version="1.1.0", enable_llm_narrative=enable_llm)
    enricher = LLMNarrativeEnricher(api_key=llm_api_key) if enable_llm else None

    pipeline = ScoringPipeline(
        config=config,
        explainer=XAIExplainer(llm_enricher=enricher, pipeline_version=config.version),
    )
    pipeline.register_scorer(TrajectoryScorer(ScorerConfig(name="Trajectory", weight=0.57)))
    pipeline.register_scorer(EssayAuthenticityScorer(ScorerConfig(name="Essay / Video", weight=0.43)))

    logger.info("Production pipeline v%s assembled.", config.version)
    return pipeline
