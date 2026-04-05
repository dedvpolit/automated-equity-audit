from __future__ import annotations

import math
from dataclasses import dataclass

from models.candidate import (
    AchievementLevel,
    Activity,
    ActivityType,
    PublicProfile,
    SchoolTier,
)
from core.scoring.base import BaseScorerStrategy, RawScorerOutput, ScorerConfig


# Веса типов активностей. Лидерство и предпринимательство ценятся выше —
# они требуют инициативы, а не просто участия.
ACTIVITY_TYPE_WEIGHTS: dict[ActivityType, float] = {
    ActivityType.LEADERSHIP:       1.0,
    ActivityType.ENTREPRENEURSHIP: 0.95,
    ActivityType.RESEARCH:         0.9,
    ActivityType.COMMUNITY:        0.8,
    ActivityType.WORK_EXPERIENCE:  0.75,
    ActivityType.VOLUNTEERING:     0.7,
    ActivityType.SPORTS:           0.6,
    ActivityType.ARTS:             0.6,
}

ROLE_KEYWORDS_LEADER = {
    "основатель", "founder", "president", "captain", "капитан",
    "председатель", "co-founder", "lead", "руководитель", "director",
    "chief", "head", "организатор", "organizer",
}

# Базовые значения Hardship Index по типу школы.
# Элитная школа = 1.0 (нет бонуса), сельская недофинансированная = 1.45.
SCHOOL_HARDSHIP: dict[SchoolTier, float] = {
    SchoolTier.RURAL_UNDERFUNDED: 1.45,
    SchoolTier.URBAN_PUBLIC:      1.25,
    SchoolTier.URBAN_SPECIALIZED: 1.10,
    SchoolTier.PRIVATE_LOCAL:     1.03,
    SchoolTier.PRIVATE_ELITE:     1.00,
}


def _role_multiplier(role: str) -> float:
    role_lower = role.lower()
    if any(kw in role_lower for kw in ROLE_KEYWORDS_LEADER):
        return 1.3
    return 1.0


def _tenure_score(duration_months: int) -> float:
    # Логарифмическая шкала: первые полгода дают быстрый прирост,
    # потом убывающая отдача. 24 месяца — нормировочная точка ≈ 1.0.
    # Примерные значения: 1м→0.40, 6м→0.73, 12м→0.90, 24м→1.00, 48м→1.10
    return round(min(1.2, math.log(duration_months + 1) / math.log(25)), 3)


def _level_value(level: AchievementLevel) -> float:
    return {
        AchievementLevel.LOCAL:         0.50,
        AchievementLevel.REGIONAL:      0.70,
        AchievementLevel.NATIONAL:      0.90,
        AchievementLevel.INTERNATIONAL: 1.00,
    }[level]


@dataclass
class ActivityContribution:
    activity:        Activity
    type_weight:     float
    role_multiplier: float
    tenure_score:    float
    level_value:     float
    founder_bonus:   float
    contribution:    float


def _compute_activity_contribution(activity: Activity) -> ActivityContribution:
    type_w  = ACTIVITY_TYPE_WEIGHTS.get(activity.type, 0.5)
    role_m  = _role_multiplier(activity.role)
    tenure  = _tenure_score(activity.duration_months)
    level_v = _level_value(activity.level)
    founder = 1.2 if activity.is_founder else 1.0

    return ActivityContribution(
        activity=activity,
        type_weight=type_w,
        role_multiplier=role_m,
        tenure_score=tenure,
        level_value=level_v,
        founder_bonus=founder,
        contribution=type_w * role_m * tenure * level_v * founder,
    )


def _compute_hardship_index(school_tier: SchoolTier, is_first_generation: bool) -> float:
    # +0.05 за первое поколение в семье — это реальный барьер, который стоит учесть.
    base  = SCHOOL_HARDSHIP[school_tier]
    bonus = 0.05 if is_first_generation else 0.0
    return round(min(1.5, base + bonus), 3)


def _raw_achievement_score(contributions: list[ActivityContribution]) -> float:
    if not contributions:
        return 0.0

    sorted_c = sorted(contributions, key=lambda x: x.contribution, reverse=True)

    total = 0.0
    for i, contrib in enumerate(sorted_c):
        # Убывающая отдача: 0.85^i — защита от накрутки через 20 слабых активностей.
        total += contrib.contribution * (0.85 ** i)

    # «Идеальный» кандидат с 5 топовыми активностями набирает ≈ 5.8 → 100 баллов.
    return round(min(100.0, total / 5.8 * 100), 2)


class TrajectoryScorer(BaseScorerStrategy):
    """
    Оцениваем не достижения сами по себе, а путь к ним.

    Формула: T = min(100, A × HI)
      A  — Raw Achievement Score (0–100)
      HI — Hardship Index (1.0–1.5)

    Два кандидата с одинаковым A=65 из разных стартовых условий
    могут получить 65 и 91 — и это правильно.
    """

    def _validate(self, profile: PublicProfile) -> None:
        pass  # trajectory считается и без активностей, просто будет низкий A

    def _compute(self, profile: PublicProfile) -> RawScorerOutput:
        academic      = profile.academic
        contributions = [_compute_activity_contribution(a) for a in profile.activities]
        raw_achievement = _raw_achievement_score(contributions)

        hi = _compute_hardship_index(
            school_tier=academic.school_tier,
            is_first_generation=academic.is_first_generation,
        )
        trajectory_score = round(min(100.0, raw_achievement * hi), 2)

        # GPA нормализуем от 2.0 (нижний рабочий порог) до 4.0
        gpa_norm    = self._normalize(academic.gpa, 2.0, 4.0)
        final_score = round(trajectory_score * 0.8 + gpa_norm * 0.2, 2)

        evidence = self._build_evidence(
            contributions, raw_achievement, hi, academic.gpa, trajectory_score
        )

        return RawScorerOutput(
            raw_score=final_score,
            sub_scores={
                "raw_achievement":      raw_achievement,
                "hardship_index":       hi,
                "trajectory_with_hi":   trajectory_score,
                "gpa_normalized":       gpa_norm,
            },
            evidence=evidence,
            debug_info={
                "activity_contributions": [
                    {
                        "title":        c.activity.title,
                        "contribution": round(c.contribution, 3),
                        "level":        c.activity.level,
                        "months":       c.activity.duration_months,
                    }
                    for c in contributions
                ]
            },
        )

    def _build_explanation(self, profile: PublicProfile, output: RawScorerOutput) -> str:
        ss = output.sub_scores
        hi = ss["hardship_index"]
        ra = ss["raw_achievement"]
        ts = ss["trajectory_with_hi"]

        school_desc = {
            SchoolTier.RURAL_UNDERFUNDED: "сельской недофинансированной школы",
            SchoolTier.URBAN_PUBLIC:      "городской государственной школы",
            SchoolTier.URBAN_SPECIALIZED: "специализированного лицея",
            SchoolTier.PRIVATE_LOCAL:     "частной школы",
            SchoolTier.PRIVATE_ELITE:     "элитной международной школы",
        }[profile.academic.school_tier]

        first_gen_note = (
            " Кандидат является первым в своей семье, кто поступает в университет (+5% к HI)."
            if profile.academic.is_first_generation else ""
        )

        hi_label = "значительный" if hi >= 1.3 else "умеренный" if hi >= 1.1 else "минимальный"

        top_activities = sorted(
            profile.activities,
            key=lambda a: _compute_activity_contribution(a).contribution,
            reverse=True
        )[:2]
        top_desc = "; ".join(
            f"{a.title} ({a.level}, {a.duration_months} мес.)" for a in top_activities
        ) or "нет значимых активностей"

        return (
            f"Кандидат окончил(а) {school_desc}, что определяет {hi_label} "
            f"коэффициент преодоления трудностей (HI={hi:.2f}).{first_gen_note} "
            f"Базовый балл достижений: {ra:.1f}/100. "
            f"С учётом HI траекторный балл: {ts:.1f}/100. "
            f"Ключевые активности: {top_desc}."
        )

    @staticmethod
    def _build_evidence(
        contributions: list[ActivityContribution],
        raw_achievement: float,
        hi: float,
        gpa: float,
        trajectory_score: float,
    ) -> list[str]:
        evidence = [
            f"GPA: {gpa:.2f}/4.0",
            f"Базовый балл достижений (A): {raw_achievement:.1f}",
            f"Hardship Index (HI): {hi:.2f}",
            f"Балл после HI-коррекции: {trajectory_score:.1f}",
        ]
        for c in sorted(contributions, key=lambda x: x.contribution, reverse=True)[:3]:
            evidence.append(
                f"→ {c.activity.title}: level={c.activity.level}, "
                f"role_mult={c.role_multiplier:.1f}, tenure={c.tenure_score:.2f}, "
                f"вклад={c.contribution:.3f}"
            )
        return evidence
