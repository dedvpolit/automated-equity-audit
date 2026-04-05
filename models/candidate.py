from __future__ import annotations

import hashlib
import re
import uuid
from datetime import date
from enum import Enum
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)


class ActivityType(str, Enum):
    LEADERSHIP       = "leadership"
    VOLUNTEERING     = "volunteering"
    ENTREPRENEURSHIP = "entrepreneurship"
    RESEARCH         = "research"
    SPORTS           = "sports"
    ARTS             = "arts"
    COMMUNITY        = "community"
    WORK_EXPERIENCE  = "work_experience"


class SchoolTier(int, Enum):
    # Используется только для расчёта Hardship Index.
    # Чем ниже tier, тем выше коэффициент преодоления при тех же достижениях.
    RURAL_UNDERFUNDED = 0
    URBAN_PUBLIC      = 1
    URBAN_SPECIALIZED = 2
    PRIVATE_LOCAL     = 3
    PRIVATE_ELITE     = 4


class AchievementLevel(str, Enum):
    LOCAL         = "local"
    REGIONAL      = "regional"
    NATIONAL      = "national"
    INTERNATIONAL = "international"


class AcademicRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    gpa: Annotated[float, Field(ge=0.0, le=4.0)]
    sat_score:           Annotated[int   | None, Field(ge=400, le=1600)] = None
    ielts_score:         Annotated[float | None, Field(ge=0.0, le=9.0)]  = None
    school_tier:         SchoolTier
    graduation_year:     Annotated[int, Field(ge=2000, le=2030)]
    is_first_generation: bool

    @field_validator("gpa")
    @classmethod
    def round_gpa(cls, v: float) -> float:
        return round(v, 2)


class Activity(BaseModel):
    model_config = ConfigDict(frozen=True)

    type:            ActivityType
    title:           Annotated[str, Field(min_length=3,  max_length=200)]
    description:     Annotated[str, Field(min_length=10, max_length=1000)]
    duration_months: Annotated[int, Field(ge=1, le=120)]
    level:           AchievementLevel
    role:            Annotated[str, Field(max_length=100)]
    year_started:    Annotated[int, Field(ge=2000, le=2030)]
    is_founder:      bool = False

    @field_validator("title", "description", "role", mode="before")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class EssaySubmission(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_id:  str
    text:       Annotated[str, Field(min_length=100, max_length=10_000)]
    word_count: int = 0

    @model_validator(mode="after")
    def set_word_count(self) -> "EssaySubmission":
        object.__setattr__(self, "word_count", len(self.text.split()))
        return self

    @field_validator("text")
    @classmethod
    def mask_financial_pii(cls, v: str) -> str:
        # Убираем суммы вида $50,000 или ₸1,200,000 прямо на входе —
        # не хотим, чтобы упоминание денег влияло на восприятие эссе комиссией.
        pattern = re.compile(r"\b(\$|€|£|₸)\s?\d[\d,.]+|\b\d{12,}\b")
        return pattern.sub("[FINANCIAL_DETAIL]", v)


class _ForbiddenFeatures(BaseModel):
    """
    Сюда попадают имя и email из формы заявки. Дальше этого класса они не идут —
    в скоринг передаётся только anonymized_id, который из них производится.

    Намеренно нет полей: gender, race, ethnicity, family_income, nationality,
    religion, disability_status, parental_occupation.
    """
    model_config = ConfigDict(frozen=True)

    email:     str
    full_name: str

    @computed_field  # type: ignore[misc]
    @property
    def anonymized_id(self) -> str:
        # SHA-256 от email даёт стабильный ID — можно дедуплицировать заявки
        # не зная чей это email.
        return hashlib.sha256(self.email.lower().encode()).hexdigest()[:16]


class RawApplicationData(BaseModel):
    """
    Всё, что прислал кандидат. После того как мы создали PublicProfile,
    этот объект уходит в зашифрованный архив и больше не участвует в скоринге.
    """
    model_config = ConfigDict(frozen=True)

    application_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    submitted_at:   date      = Field(default_factory=date.today)
    academic:       AcademicRecord
    activities:     list[Activity]        = Field(default_factory=list, max_length=20)
    essays:         list[EssaySubmission] = Field(min_length=1, max_length=5)

    _pii: _ForbiddenFeatures  # не сериализуется в model_dump()

    def __init__(self, forbidden: _ForbiddenFeatures, **data: Any) -> None:
        super().__init__(**data)
        object.__setattr__(self, "_pii", forbidden)

    def to_public_profile(self) -> "PublicProfile":
        # Единственный способ получить PublicProfile — через этот метод.
        # Так мы гарантируем, что имя и email туда не просочатся.
        return PublicProfile(
            anonymized_id=self._pii.anonymized_id,
            application_id=self.application_id,
            submitted_at=self.submitted_at,
            academic=self.academic,
            activities=self.activities,
            essays=self.essays,
        )


class PublicProfile(BaseModel):
    """
    Анонимизированный профиль — единственное, что видит Scoring Engine и комиссия.
    Нет имени, email, пола, расы, национальности, религии, финансов семьи.
    """
    model_config = ConfigDict(frozen=True)

    anonymized_id:  str       = Field(min_length=16, max_length=16)
    application_id: uuid.UUID
    submitted_at:   date
    academic:       AcademicRecord
    activities:     list[Activity]        = Field(default_factory=list)
    essays:         list[EssaySubmission] = Field(min_length=1)

    @computed_field  # type: ignore[misc]
    @property
    def activity_diversity_score(self) -> float:
        """Доля уникальных типов активностей от всех возможных."""
        if not self.activities:
            return 0.0
        unique = {a.type for a in self.activities}
        return round(len(unique) / len(ActivityType), 3)

    @computed_field  # type: ignore[misc]
    @property
    def total_activity_months(self) -> int:
        return sum(a.duration_months for a in self.activities)

    @computed_field  # type: ignore[misc]
    @property
    def leadership_activities(self) -> list[Activity]:
        return [a for a in self.activities if a.type == ActivityType.LEADERSHIP]

    @computed_field  # type: ignore[misc]
    @property
    def founder_activities(self) -> list[Activity]:
        return [a for a in self.activities if a.is_founder]

    def get_essay(self, prompt_id: str) -> EssaySubmission | None:
        return next((e for e in self.essays if e.prompt_id == prompt_id), None)


class FactorScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    factor_name: str
    raw_score:   Annotated[float, Field(ge=0.0, le=100.0)]
    weight:      Annotated[float, Field(ge=0.0, le=1.0)]
    explanation: str
    evidence:    list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[misc]
    @property
    def weighted_score(self) -> float:
        return round(self.raw_score * self.weight, 2)


class RiskFlag(BaseModel):
    """Предупреждение для комиссии. Не блокирует кандидата — только информирует."""
    model_config = ConfigDict(frozen=True)

    code:           str
    severity:       Annotated[str, Field(pattern="^(low|medium|high)$")]
    description:    str
    recommendation: str


class ScoreResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    application_id:    uuid.UUID
    anonymized_id:     str
    factor_scores:     list[FactorScore]
    total_score:       Annotated[float, Field(ge=0.0, le=100.0)]
    narrative_summary: str
    risk_flags:        list[RiskFlag] = Field(default_factory=list)
    recommendation:    Annotated[
        str,
        Field(pattern="^(strong_admit|admit|waitlist|review|decline)$")
    ]
    pipeline_version:  str
    scored_at:         date = Field(default_factory=date.today)
    bias_check_passed: bool

    @model_validator(mode="after")
    def validate_score_consistency(self) -> "ScoreResult":
        # Допуск 10 баллов — на Hardship Bonus и другие нелинейные корректировки.
        if not self.factor_scores:
            return self
        computed = sum(f.weighted_score for f in self.factor_scores)
        if abs(computed - self.total_score) > 10.0:
            raise ValueError(
                f"Score inconsistency: computed={computed:.1f}, "
                f"declared={self.total_score:.1f}. "
                "Проверьте веса стратегий в ScoringPipeline."
            )
        return self

    @computed_field  # type: ignore[misc]
    @property
    def top_strengths(self) -> list[str]:
        return [
            f.factor_name
            for f in sorted(
                self.factor_scores, key=lambda x: x.weighted_score, reverse=True
            )[:3]
        ]

    @computed_field  # type: ignore[misc]
    @property
    def has_high_risk(self) -> bool:
        return any(f.severity == "high" for f in self.risk_flags)
