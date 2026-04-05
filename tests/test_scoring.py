from __future__ import annotations

import sys
import os
import uuid
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.candidate import (
    AcademicRecord,
    AchievementLevel,
    Activity,
    ActivityType,
    EssaySubmission,
    FactorScore,
    PublicProfile,
    RawApplicationData,
    SchoolTier,
    _ForbiddenFeatures,
)
from core.scoring.base import ScorerConfig
from core.scoring.trajectory import (
    TrajectoryScorer,
    _compute_hardship_index,
    _role_multiplier,
    _tenure_score,
    _level_value,
    _raw_achievement_score,
    _compute_activity_contribution,
)
from core.scoring.bias_guard import BiasGuard, BiasRiskLevel
from core.xai.explainer import ShapWeightMapper, NarrativeBuilder, _determine_recommendation


# ---------------------------------------------------------------------------
# Фикстуры
# ---------------------------------------------------------------------------

def make_activity(
    type_=ActivityType.LEADERSHIP,
    level=AchievementLevel.REGIONAL,
    duration=12,
    role="Председатель",
    is_founder=False,
    title="Студенческий совет",
) -> Activity:
    return Activity(
        type=type_, title=title,
        description="Организация мероприятий для студентов факультета",
        duration_months=duration, level=level, role=role,
        year_started=2022, is_founder=is_founder,
    )


def make_essay(text: str = "", prompt_id: str = "p1") -> EssaySubmission:
    default = (
        "Моё детство прошло в небольшом городе. "
        "Я всегда стремился к знаниям и организовывал мероприятия в школе. "
        "Этот опыт научил меня работать в команде и брать ответственность. "
        "В университете я планирую развить лидерские навыки и помочь другим."
    )
    return EssaySubmission(prompt_id=prompt_id, text=text or default)


def make_academic(
    gpa: float = 3.5,
    school_tier: SchoolTier = SchoolTier.URBAN_PUBLIC,
    is_first_gen: bool = False,
) -> AcademicRecord:
    return AcademicRecord(
        gpa=gpa, school_tier=school_tier,
        graduation_year=2024, is_first_generation=is_first_gen,
    )


def make_profile(
    gpa: float = 3.5,
    school_tier: SchoolTier = SchoolTier.URBAN_PUBLIC,
    activities: list[Activity] | None = None,
    is_first_gen: bool = False,
) -> PublicProfile:
    return PublicProfile(
        anonymized_id="a" * 16,
        application_id=uuid.uuid4(),
        submitted_at=date.today(),
        academic=make_academic(gpa, school_tier, is_first_gen),
        activities=activities or [make_activity()],
        essays=[make_essay()],
    )


# ---------------------------------------------------------------------------
# Математика
# ---------------------------------------------------------------------------

class TestMathFunctions:

    def test_tenure_score_increases_with_duration(self):
        scores = [_tenure_score(m) for m in [1, 6, 12, 24, 48]]
        assert all(scores[i] < scores[i+1] for i in range(len(scores)-1))

    def test_tenure_score_capped_at_1_2(self):
        assert _tenure_score(1000) <= 1.2

    def test_role_multiplier_leader(self):
        for role in ["Основатель", "President", "Капитан", "Director"]:
            assert _role_multiplier(role) == 1.3, f"Expected 1.3 for role={role}"

    def test_role_multiplier_non_leader(self):
        assert _role_multiplier("Участник") == 1.0

    def test_level_value_ordering(self):
        values = [_level_value(l) for l in [
            AchievementLevel.LOCAL, AchievementLevel.REGIONAL,
            AchievementLevel.NATIONAL, AchievementLevel.INTERNATIONAL,
        ]]
        assert values == sorted(values)

    def test_hardship_index_rural_higher_than_elite(self):
        hi_rural  = _compute_hardship_index(SchoolTier.RURAL_UNDERFUNDED, False)
        hi_elite  = _compute_hardship_index(SchoolTier.PRIVATE_ELITE, False)
        assert hi_rural > hi_elite

    def test_hardship_index_first_gen_bonus(self):
        hi_base = _compute_hardship_index(SchoolTier.URBAN_PUBLIC, False)
        hi_fg   = _compute_hardship_index(SchoolTier.URBAN_PUBLIC, True)
        assert hi_fg > hi_base
        assert abs(hi_fg - hi_base - 0.05) < 0.001

    def test_hardship_index_capped_at_1_5(self):
        assert _compute_hardship_index(SchoolTier.RURAL_UNDERFUNDED, True) <= 1.5

    def test_raw_achievement_no_activities(self):
        assert _raw_achievement_score([]) == 0.0

    def test_raw_achievement_diminishing_returns(self):
        # 5 одинаковых активностей должны давать больше, чем 1, но не в 5 раз больше
        activities = [make_activity() for _ in range(5)]
        c5 = [_compute_activity_contribution(a) for a in activities]
        c1 = [_compute_activity_contribution(a) for a in activities[:1]]
        assert _raw_achievement_score(c5) > _raw_achievement_score(c1)
        assert _raw_achievement_score(c5) < _raw_achievement_score(c1) * 5


# ---------------------------------------------------------------------------
# TrajectoryScorer
# ---------------------------------------------------------------------------

class TestTrajectoryScorer:

    def setup_method(self):
        self.scorer = TrajectoryScorer(ScorerConfig(name="trajectory", weight=0.4))

    def test_score_returns_factor_score(self):
        result = self.scorer.score(make_profile())
        assert isinstance(result, FactorScore)
        assert 0.0 <= result.raw_score <= 100.0

    def test_rural_school_gets_hi_bonus(self):
        # Главный тест — ради этого и написан весь Hardship Index
        acts = [make_activity(level=AchievementLevel.REGIONAL, duration=12)]
        score_rural = self.scorer.score(make_profile(school_tier=SchoolTier.RURAL_UNDERFUNDED, activities=acts)).raw_score
        score_elite = self.scorer.score(make_profile(school_tier=SchoolTier.PRIVATE_ELITE,     activities=acts)).raw_score
        assert score_rural > score_elite, f"Rural ({score_rural}) should score higher than elite ({score_elite})"

    def test_first_generation_bonus(self):
        assert (
            self.scorer.score(make_profile(is_first_gen=True)).raw_score >
            self.scorer.score(make_profile(is_first_gen=False)).raw_score
        )

    def test_score_capped_at_100(self):
        top_activities = [
            make_activity(
                type_=ActivityType.LEADERSHIP, level=AchievementLevel.INTERNATIONAL,
                duration=36, role="Founder", is_founder=True, title=f"Проект {i}",
            )
            for i in range(10)
        ]
        profile = make_profile(
            gpa=4.0, school_tier=SchoolTier.RURAL_UNDERFUNDED,
            activities=top_activities, is_first_gen=True,
        )
        assert self.scorer.score(profile).raw_score <= 100.0

    def test_explanation_mentions_hi(self):
        result = self.scorer.score(make_profile(school_tier=SchoolTier.RURAL_UNDERFUNDED))
        assert "HI" in result.explanation or "сельской" in result.explanation.lower()

    def test_evidence_non_empty(self):
        assert len(self.scorer.score(make_profile()).evidence) >= 3


# ---------------------------------------------------------------------------
# BiasGuard
# ---------------------------------------------------------------------------

class TestBiasGuard:

    def setup_method(self):
        self.guard = BiasGuard(ScorerConfig(name="bias_guard", weight=0.0))

    def test_clean_essay_passes(self):
        assert self.guard.pre_check(make_profile()).level == BiasRiskLevel.CLEAR

    def test_gender_marker_triggers_warning(self):
        essay = make_essay("Я — девушка из Алматы. Она всегда стремилась к успеху.")
        profile = PublicProfile(
            anonymized_id="a" * 16, application_id=uuid.uuid4(),
            submitted_at=date.today(), academic=make_academic(),
            activities=[make_activity()], essays=[essay],
        )
        result = self.guard.pre_check(profile)
        assert result.level in (BiasRiskLevel.WARNING, BiasRiskLevel.BLOCK)

    def test_bias_guard_score_weight_is_zero(self):
        # BiasGuard не должен влиять на итоговый балл
        assert self.guard.score(make_profile()).weight == 0.0

    def test_wealth_proxy_flagged_for_elite_profile(self):
        elite_activities = [
            make_activity(level=AchievementLevel.INTERNATIONAL, title=f"Act{i}")
            for i in range(6)
        ]
        profile = make_profile(school_tier=SchoolTier.PRIVATE_ELITE, activities=elite_activities)
        result  = self.guard.pre_check(profile)
        wealth_flags = [f for f in result.flags if f.code == "WEALTH_PROXY_ACTIVITIES"]
        assert len(wealth_flags) == 1
        assert wealth_flags[0].severity == "low"


# ---------------------------------------------------------------------------
# Модели данных
# ---------------------------------------------------------------------------

class TestDataModels:

    def test_forbidden_features_not_in_public_profile(self):
        forbidden = _ForbiddenFeatures(email="test@example.com", full_name="Алиса")
        raw       = RawApplicationData(
            forbidden=forbidden, academic=make_academic(), essays=[make_essay()]
        )
        profile     = raw.to_public_profile()
        profile_str = str(profile.model_dump())

        assert "test@example.com" not in profile_str
        assert "Алиса" not in profile_str

    def test_anonymized_id_is_case_insensitive(self):
        f1 = _ForbiddenFeatures(email="USER@EXAMPLE.COM", full_name="A")
        f2 = _ForbiddenFeatures(email="user@example.com", full_name="B")
        assert f1.anonymized_id == f2.anonymized_id

    def test_anonymized_id_length(self):
        assert len(_ForbiddenFeatures(email="x@y.com", full_name="Z").anonymized_id) == 16

    def test_essay_financial_masking(self):
        essay = EssaySubmission(
            prompt_id="p1",
            text="Моя семья потратила $50,000 на моё образование. " * 5
        )
        assert "[FINANCIAL_DETAIL]" in essay.text
        assert "$50,000" not in essay.text

    def test_activity_diversity_score(self):
        activities = [
            make_activity(type_=ActivityType.LEADERSHIP),
            make_activity(type_=ActivityType.RESEARCH),
            make_activity(type_=ActivityType.SPORTS),
        ]
        profile  = make_profile(activities=activities)
        expected = round(3 / len(ActivityType), 3)
        assert profile.activity_diversity_score == expected

    def test_score_result_consistency_validator(self):
        import pytest
        from models.candidate import ScoreResult

        factor = FactorScore(factor_name="test", raw_score=90.0, weight=1.0, explanation="test")
        with pytest.raises(Exception):
            ScoreResult(
                application_id=uuid.uuid4(), anonymized_id="a" * 16,
                factor_scores=[factor],
                total_score=20.0,  # явное несоответствие с weighted_score=90
                narrative_summary="test", recommendation="decline",
                pipeline_version="test", bias_check_passed=True,
            )


# ---------------------------------------------------------------------------
# XAI
# ---------------------------------------------------------------------------

class TestXAI:

    def test_shap_positive_negative(self):
        mapper  = ShapWeightMapper()
        factors = [
            FactorScore(factor_name="A", raw_score=80.0, weight=0.5, explanation="", evidence=[]),
            FactorScore(factor_name="B", raw_score=20.0, weight=0.5, explanation="", evidence=[]),
        ]
        contribs = mapper.compute(factors)
        assert next(c for c in contribs if c.feature == "A").contribution > 0
        assert next(c for c in contribs if c.feature == "B").contribution < 0

    def test_recommendation_thresholds(self):
        assert _determine_recommendation(90.0) == "strong_admit"
        assert _determine_recommendation(70.0) == "admit"
        assert _determine_recommendation(55.0) == "waitlist"
        assert _determine_recommendation(42.0) == "review"
        assert _determine_recommendation(30.0) == "decline"

    def test_narrative_has_required_sections(self):
        builder = NarrativeBuilder()
        factors = [FactorScore(
            factor_name="Траектория роста", raw_score=75.0, weight=0.4,
            explanation="Хороший путь", evidence=["GPA: 3.5"]
        )]
        narrative = builder.build(
            profile=make_profile(), factor_scores=factors,
            contributions=ShapWeightMapper().compute(factors),
            risk_flags=[], total_score=75.0, recommendation="admit",
        )
        assert "РЕКОМЕНДАЦИЯ" in narrative
        assert "ДЕТАЛИЗАЦИЯ" in narrative

    def test_waterfall_has_base_and_total(self):
        from core.xai.explainer import XAIExplainer
        explainer = XAIExplainer(llm_enricher=None)
        factors   = [FactorScore(factor_name="Test", raw_score=70.0, weight=1.0, explanation="ok", evidence=[])]
        data      = explainer.get_waterfall_data(factors)
        names     = [d["name"] for d in data]
        assert "Базовый уровень" in names
        assert "Итоговый балл" in names


# ---------------------------------------------------------------------------
# Интеграционный тест
# ---------------------------------------------------------------------------

class TestPipelineIntegration:

    def test_full_pipeline_end_to_end(self):
        from core.pipeline import build_production_pipeline

        pipeline = build_production_pipeline(enable_llm=False)
        profile  = make_profile(
            gpa=3.7, school_tier=SchoolTier.URBAN_PUBLIC, is_first_gen=True,
            activities=[
                make_activity(type_=ActivityType.LEADERSHIP, level=AchievementLevel.NATIONAL,
                              duration=18, role="Основатель", is_founder=True),
                make_activity(type_=ActivityType.RESEARCH, level=AchievementLevel.REGIONAL, duration=8),
            ],
        )

        result = pipeline.run_sync(profile)

        assert result is not None
        assert 0.0 <= result.total_score <= 100.0
        assert result.recommendation in {"strong_admit", "admit", "waitlist", "review", "decline"}
        assert result.bias_check_passed
        assert len(result.narrative_summary) > 50
        assert result.pipeline_version == "1.0.0"

        print(f"\n  Score: {result.total_score:.1f}/100")
        print(f"  Recommendation: {result.recommendation}")
        print(f"  Top strengths: {result.top_strengths}")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
