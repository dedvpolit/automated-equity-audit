from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from models.candidate import FactorScore, PublicProfile, RiskFlag, ScoreResult
from core.scoring.base import BaseScorerStrategy, RawScorerOutput, ScorerConfig


_GENDER_PATTERNS = re.compile(
    r"\b(он|она|его|её|мальчик|девочка|мужчина|женщина|"
    r"he|she|his|her|boy|girl|man|woman|male|female|"
    r"gender|пол|гендер)\b",
    re.IGNORECASE,
)

_ETHNICITY_PATTERNS = re.compile(
    r"\b(раса|этнос|этнич|nationality|нация|национальн|"
    r"казах|русский|узбек|кыргыз|уйгур|ethnic)\b",
    re.IGNORECASE,
)

_RELIGION_PATTERNS = re.compile(
    r"\b(мусульман|христиан|православ|католик|иудей|буддист|"
    r"muslim|christian|jewish|buddhist|religion|религи)\b",
    re.IGNORECASE,
)

_WEALTH_PATTERNS = re.compile(
    r"\b(богат|миллион|состоятел|роскош|villa|yacht|"
    r"wealthy|rich|affluent|luxury|поместье)\b",
    re.IGNORECASE,
)


class BiasRiskLevel(str, Enum):
    CLEAR   = "clear"    # всё чисто
    WARNING = "warning"  # что-то нашли, но не критично — пусть комиссия посмотрит
    BLOCK   = "block"    # стоп, дальше не идём


@dataclass
class BiasCheckResult:
    level:    BiasRiskLevel
    findings: list[str]   = field(default_factory=list)
    flags:    list[RiskFlag] = field(default_factory=list)


class BiasGuard(BaseScorerStrategy):
    """
    Запускается дважды: до пайплайна (pre_check) и после как обычная стратегия.

    pre_check может заблокировать весь пайплайн, если найдёт что-то серьёзное.
    Как стратегия — просто фиксирует результат проверки в ScoreResult,
    на итоговый балл не влияет (weight=0.0).
    """

    def _validate(self, profile: PublicProfile) -> None:
        pass

    def pre_check(self, profile: PublicProfile) -> BiasCheckResult:
        findings: list[str]    = []
        flags:    list[RiskFlag] = []

        for essay in profile.essays:
            findings.extend(
                self._scan_text_for_bias(essay.text, source=f"essay[{essay.prompt_id}]")
            )

        for activity in profile.activities:
            findings.extend(
                self._scan_text_for_bias(activity.description, source=f"activity[{activity.title}]")
            )

        flags.extend(self._check_wealth_proxy(profile))

        if any("BLOCK" in f for f in findings):
            level = BiasRiskLevel.BLOCK
        elif findings or flags:
            level = BiasRiskLevel.WARNING
        else:
            level = BiasRiskLevel.CLEAR

        if findings:
            flags.append(RiskFlag(
                code="BIAS_TEXT_MARKERS",
                severity="medium" if level == BiasRiskLevel.WARNING else "high",
                description=(
                    f"Найдены потенциальные маркеры запрещённых признаков "
                    f"в {len(findings)} местах: {'; '.join(findings[:3])}..."
                ),
                recommendation=(
                    "Комиссии следует убедиться, что эти маркеры не влияли на оценку. "
                    "Тексты не маскируются автоматически — они могут быть контекстуально нейтральны."
                ),
            ))

        return BiasCheckResult(level=level, findings=findings, flags=flags)

    def _compute(self, profile: PublicProfile) -> RawScorerOutput:
        check    = self.pre_check(profile)
        evidence = [f"Bias check: {check.level.value}"] + check.findings[:5]

        return RawScorerOutput(
            raw_score=100.0,  # weight=0.0, поэтому в total_score всё равно не войдёт
            evidence=evidence,
            debug_info={"bias_level": check.level.value, "flags": len(check.flags)},
        )

    def _build_explanation(self, profile: PublicProfile, output: RawScorerOutput) -> str:
        level   = output.debug_info.get("bias_level", "unknown")
        n_flags = output.debug_info.get("flags", 0)

        if level == BiasRiskLevel.CLEAR:
            return (
                "Проверка на bias пройдена: в профиле не обнаружено "
                "маркеров запрещённых признаков (пол, раса, финансы, религия)."
            )
        return (
            f"Bias check: уровень {level}. Найдено {n_flags} потенциальных флагов. "
            "Рекомендуется ручная проверка перед финальным решением."
        )

    @staticmethod
    def _scan_text_for_bias(text: str, source: str) -> list[str]:
        findings = []
        for pattern, category in [
            (_GENDER_PATTERNS,    "gender"),
            (_ETHNICITY_PATTERNS, "ethnicity"),
            (_RELIGION_PATTERNS,  "religion"),
            (_WEALTH_PATTERNS,    "wealth"),
        ]:
            matches = pattern.findall(text)
            if matches:
                unique = list(dict.fromkeys(m.lower() for m in matches))[:3]
                findings.append(f"{source}: {category} markers [{', '.join(unique)}]")
        return findings

    @staticmethod
    def _check_wealth_proxy(profile: PublicProfile) -> list[RiskFlag]:
        from models.candidate import AchievementLevel, SchoolTier

        flags = []
        international_acts = [
            a for a in profile.activities if a.level == AchievementLevel.INTERNATIONAL
        ]

        # Элитная школа + 5+ международных активностей — не нарушение,
        # но Hardship Index это уже учёл. Флаг информационный.
        if (
            profile.academic.school_tier == SchoolTier.PRIVATE_ELITE
            and len(international_acts) >= 5
        ):
            flags.append(RiskFlag(
                code="WEALTH_PROXY_ACTIVITIES",
                severity="low",
                description=(
                    f"Профиль содержит признаки высокого доступа к ресурсам "
                    f"({len(international_acts)} international активностей, элитная школа). "
                    "Hardship Index скорректирован соответственно."
                ),
                recommendation="Это не нарушение. Флаг информационный.",
            ))
        return flags


class BiasAuditLogger:
    """Пишет все события BiasGuard в append-only JSONL файл."""

    def __init__(self, log_file: str = "bias_audit.jsonl") -> None:
        self._log_file = log_file

    def log_pre_check(self, profile: PublicProfile, result: BiasCheckResult) -> None:
        import json
        from datetime import datetime

        entry = {
            "event":            "bias_pre_check",
            "timestamp":        datetime.utcnow().isoformat(),
            "anonymized_id":    profile.anonymized_id,
            "application_id":   str(profile.application_id),
            "bias_level":       result.level.value,
            "findings_count":   len(result.findings),
            "flags_count":      len(result.flags),
        }
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_override(
        self,
        anonymized_id: str,
        original_recommendation: str,
        new_recommendation: str,
        reviewer_id: str,
        reason: str,
    ) -> None:
        import json
        from datetime import datetime

        entry = {
            "event":          "human_override",
            "timestamp":      datetime.utcnow().isoformat(),
            "anonymized_id":  anonymized_id,
            "original":       original_recommendation,
            "overridden_to":  new_recommendation,
            "reviewer_id":    reviewer_id,
            "reason":         reason,
        }
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
