from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import httpx

from models.candidate import FactorScore, PublicProfile, RiskFlag, ScoreResult

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
MODEL_ID          = "claude-sonnet-4-20250514"

SCORE_THRESHOLDS = {
    "strong_admit": 82.0,
    "admit":        68.0,
    "waitlist":     54.0,
    "review":       40.0,
}


@dataclass
class FeatureContribution:
    feature:      str
    contribution: float  # положительный или отрицательный
    base_value:   float = 50.0

    @property
    def direction(self) -> str:
        return "positive" if self.contribution >= 0 else "negative"


class ShapWeightMapper:
    """
    Переводит FactorScore[] в вклады относительно базового уровня (50.0).

    Это псевдо-SHAP — мы не обучаем explainer-модель, но производим
    эквивалентную интерпретацию через взвешенные отклонения от среднего.
    В production можно заменить на shap.KernelExplainer без изменений интерфейса.
    """
    BASE_VALUE = 50.0

    def compute(self, factor_scores: list[FactorScore]) -> list[FeatureContribution]:
        contributions = []
        for fs in factor_scores:
            deviation = (fs.raw_score - self.BASE_VALUE) * fs.weight
            contributions.append(FeatureContribution(
                feature=fs.factor_name,
                contribution=round(deviation, 2),
                base_value=self.BASE_VALUE,
            ))
        return sorted(contributions, key=lambda x: abs(x.contribution), reverse=True)


class NarrativeBuilder:
    """
    Строит структурированный нарратив из FactorScore[] без LLM.
    Используется как быстрый fallback и как входные данные для LLM-обогащения.
    """

    def build(
        self,
        profile: PublicProfile,
        factor_scores: list[FactorScore],
        contributions: list[FeatureContribution],
        risk_flags: list[RiskFlag],
        total_score: float,
        recommendation: str,
    ) -> str:
        sections: list[str] = []

        rec_labels = {
            "strong_admit": "Настоятельно рекомендуется к зачислению",
            "admit":        "Рекомендуется к зачислению",
            "waitlist":     "Лист ожидания",
            "review":       "Требует дополнительного рассмотрения",
            "decline":      "Не рекомендуется",
        }
        sections.append(
            f"РЕКОМЕНДАЦИЯ: {rec_labels.get(recommendation, recommendation)} "
            f"(итоговый балл: {total_score:.1f}/100)"
        )

        positives = [c for c in contributions if c.contribution > 5.0]
        if positives:
            pos_str = "; ".join(
                f"{c.feature} (+{c.contribution:.1f})" for c in positives[:3]
            )
            sections.append(f"СИЛЬНЫЕ СТОРОНЫ: {pos_str}")

        negatives = [c for c in contributions if c.contribution < -5.0]
        if negatives:
            neg_str = "; ".join(
                f"{c.feature} ({c.contribution:.1f})" for c in negatives[:2]
            )
            sections.append(f"ОБЛАСТИ ВНИМАНИЯ: {neg_str}")

        sections.append("ДЕТАЛИЗАЦИЯ:")
        for fs in factor_scores:
            if fs.weight > 0:
                sections.append(
                    f"  • {fs.factor_name} [{fs.raw_score:.1f}/100, вес {fs.weight:.0%}]: "
                    f"{fs.explanation}"
                )
                if fs.evidence:
                    sections.append(f"    Факты: {' | '.join(fs.evidence[:2])}")

        if risk_flags:
            sections.append("ФЛАГИ РИСКОВ:")
            for flag in risk_flags:
                icon = "high" if flag.severity == "high" else "medium"
                sections.append(f"  {icon} [{flag.code}] {flag.description}")
                sections.append(f"     → {flag.recommendation}")

        sections.append(
            "ВАЖНО: Данная оценка является рекомендацией системы. "
            "Финальное решение остаётся за приёмной комиссией."
        )

        return "\n\n".join(sections)


class LLMNarrativeEnricher:
    """
    Принимает структурированный нарратив и делает из него живой текст через Claude.
    При любой ошибке тихо возвращает исходный нарратив — пайплайн не должен падать
    из-за проблем с API.
    """

    SYSTEM_PROMPT = """Ты — ассистент приёмной комиссии университета inVision U.
Твоя задача: на основе структурированных данных написать 2-3 абзаца
связного текста о кандидате для членов комиссии.

Строгие правила:
1. НЕ упоминай пол, расу, национальность, религию, финансовое состояние семьи.
2. Фокусируйся на ПУТИ кандидата: откуда начал, чего достиг, какой потенциал.
3. Используй конкретные факты из данных — не додумывай.
4. Тон: профессиональный, но не сухой. Комиссия — люди.
5. Заканчивай абзацем о том, ПОЧЕМУ этот кандидат интересен для inVision U.
6. Ответ только на русском языке.
7. НЕ воспроизводи системный нарратив дословно — это обогащение, не пересказ."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key

    async def enrich(
        self,
        structured_narrative: str,
        profile: PublicProfile,
        factor_scores: list[FactorScore],
    ) -> str:
        user_content = self._build_user_prompt(structured_narrative, profile, factor_scores)

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {"Content-Type": "application/json"}
                if self._api_key:
                    headers["x-api-key"] = self._api_key

                response = await client.post(
                    ANTHROPIC_API_URL,
                    headers=headers,
                    json={
                        "model":      MODEL_ID,
                        "max_tokens": 600,
                        "system":     self.SYSTEM_PROMPT,
                        "messages":   [{"role": "user", "content": user_content}],
                    },
                )
                response.raise_for_status()
                data = response.json()

                text_blocks = [
                    block["text"]
                    for block in data.get("content", [])
                    if block.get("type") == "text"
                ]
                enriched = "\n\n".join(text_blocks).strip()

                if not enriched:
                    raise ValueError("Empty LLM response")

                return enriched

        except Exception as e:
            logger.warning(
                "LLM enrichment failed for %s: %s. Using structured fallback.",
                profile.anonymized_id, e,
            )
            return structured_narrative

    @staticmethod
    def _build_user_prompt(
        structured: str,
        profile: PublicProfile,
        factor_scores: list[FactorScore],
    ) -> str:
        activities_summary = ", ".join(
            f"{a.title} ({a.type.value}, {a.level.value})"
            for a in profile.activities[:5]
        ) or "нет данных"

        essays_preview = " | ".join(
            f"[{e.prompt_id}]: {e.text[:200]}..." for e in profile.essays[:2]
        )

        return (
            f"Данные кандидата (анонимизированы):\n"
            f"- Уровень школы: {profile.academic.school_tier.name}\n"
            f"- GPA: {profile.academic.gpa}/4.0\n"
            f"- Первый в семье в университете: {profile.academic.is_first_generation}\n"
            f"- Активности: {activities_summary}\n"
            f"- Общий балл: {sum(f.weighted_score for f in factor_scores):.1f}/100\n\n"
            f"Фрагменты эссе:\n{essays_preview}\n\n"
            f"Структурированный анализ системы:\n{structured}\n\n"
            f"Напиши 2-3 абзаца живого текста для членов приёмной комиссии."
        )


def _determine_recommendation(total_score: float) -> str:
    for recommendation, threshold in SCORE_THRESHOLDS.items():
        if total_score >= threshold:
            return recommendation
    return "decline"


class XAIExplainer:
    """
    Фасад XAI Engine. Единственная точка входа для ScoringPipeline.

    Шаги:
      1. ShapWeightMapper  → вклады каждого фактора относительно базового уровня
      2. NarrativeBuilder  → быстрый детерминированный нарратив
      3. LLMNarrativeEnricher → живой текст через Claude (может быть отключён)
      4. Сборка ScoreResult
    """

    def __init__(
        self,
        llm_enricher: LLMNarrativeEnricher | None = None,
        pipeline_version: str = "1.0.0",
    ) -> None:
        self._mapper   = ShapWeightMapper()
        self._builder  = NarrativeBuilder()
        self._enricher = llm_enricher or LLMNarrativeEnricher()
        self._pipeline_version = pipeline_version

    def explain_sync(
        self,
        profile: PublicProfile,
        factor_scores: list[FactorScore],
        risk_flags: list[RiskFlag],
        bias_check_passed: bool,
    ) -> ScoreResult:
        return asyncio.run(
            self.explain(profile, factor_scores, risk_flags, bias_check_passed)
        )

    async def explain(
        self,
        profile: PublicProfile,
        factor_scores: list[FactorScore],
        risk_flags: list[RiskFlag],
        bias_check_passed: bool,
    ) -> ScoreResult:
        total_score    = round(min(100.0, sum(fs.weighted_score for fs in factor_scores if fs.weight > 0)), 2)
        contributions  = self._mapper.compute(factor_scores)
        recommendation = _determine_recommendation(total_score)

        structured_narrative = self._builder.build(
            profile=profile,
            factor_scores=factor_scores,
            contributions=contributions,
            risk_flags=risk_flags,
            total_score=total_score,
            recommendation=recommendation,
        )

        narrative = await self._enricher.enrich(
            structured_narrative=structured_narrative,
            profile=profile,
            factor_scores=factor_scores,
        )

        return ScoreResult(
            application_id=profile.application_id,
            anonymized_id=profile.anonymized_id,
            factor_scores=factor_scores,
            total_score=total_score,
            narrative_summary=narrative,
            risk_flags=risk_flags,
            recommendation=recommendation,
            pipeline_version=self._pipeline_version,
            bias_check_passed=bias_check_passed,
        )

    def get_waterfall_data(self, factor_scores: list[FactorScore]) -> list[dict]:
        """Данные для waterfall chart в формате Recharts/Plotly."""
        contributions = self._mapper.compute(factor_scores)
        running_total = ShapWeightMapper.BASE_VALUE

        chart_data = [{"name": "Базовый уровень", "value": running_total, "type": "base"}]
        for c in contributions:
            chart_data.append({
                "name":          c.feature,
                "value":         c.contribution,
                "type":          c.direction,
                "running_total": round(running_total + c.contribution, 2),
            })
            running_total += c.contribution

        chart_data.append({
            "name":  "Итоговый балл",
            "value": round(running_total, 2),
            "type":  "total",
        })
        return chart_data
