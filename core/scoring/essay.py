from __future__ import annotations

import math
import re
import string
from dataclasses import dataclass

from models.candidate import EssaySubmission, PublicProfile, RiskFlag
from core.scoring.base import BaseScorerStrategy, RawScorerOutput, ScorerConfig


# Пороги для флагов. Подобраны эмпирически на текстах студентов —
# можно будет скорректировать после накопления реальных данных.
BURSTINESS_AI_THRESHOLD   = 0.38  # ниже → текст подозрительно ровный
BURSTINESS_HUMAN_BASELINE = 0.65  # выше → хорошая вариативность

TTR_AI_THRESHOLD          = 0.52  # type-token ratio ниже этого — словарь беден
TTR_HUMAN_BASELINE        = 0.70

PERPLEXITY_LOW_THRESHOLD  = 30.0  # слишком предсказуемо
PERPLEXITY_HIGH_THRESHOLD = 120.0 # слишком хаотично — скорее всего, нормально

# Веса сигналов в итоговом essay score
W_BURSTINESS  = 0.40
W_TTR         = 0.35
W_PERPLEXITY  = 0.25


@dataclass
class EssaySignals:
    burstiness:       float  # вариативность длины предложений
    ttr:              float  # type-token ratio (лексическое разнообразие)
    perplexity_proxy: float  # псевдо-перплексия через биграммы
    sentence_count:   int
    word_count:       int
    avg_sentence_len: float


def _split_sentences(text: str) -> list[str]:
    # Простой сплиттер по знакам конца предложения.
    # Для русского и английского этого достаточно.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if len(p.split()) >= 2]


def _compute_burstiness(sentence_lengths: list[int]) -> float:
    """
    Burstiness = std / mean длин предложений.

    У GPT предложения выходят примерно одинаковой длины (std низкое),
    у человека длина скачет — короткие эмоциональные фразы перемежаются
    с длинными объяснениями. Нормируем на 0.8 (эмпирический максимум
    для живой речи), чтобы получить [0, 1].
    """
    if len(sentence_lengths) < 3:
        return 0.5  # нечего считать, возвращаем нейтраль

    n    = len(sentence_lengths)
    mean = sum(sentence_lengths) / n
    if mean == 0:
        return 0.0

    variance = sum((l - mean) ** 2 for l in sentence_lengths) / n
    std      = math.sqrt(variance)

    return round(min(1.0, (std / mean) / 0.8), 4)


def _compute_ttr(words: list[str]) -> float:
    """
    Type-Token Ratio — доля уникальных слов.

    Используем скользящее окно по 100 слов (MATTR), иначе TTR
    искусственно падает просто из-за длины текста.
    """
    if len(words) < 10:
        return 0.5

    window   = 100
    if len(words) <= window:
        return round(len(set(w.lower() for w in words)) / len(words), 4)

    ratios = []
    for i in range(len(words) - window + 1):
        chunk = [w.lower() for w in words[i:i + window]]
        ratios.append(len(set(chunk)) / window)

    return round(sum(ratios) / len(ratios), 4)


def _compute_perplexity_proxy(words: list[str]) -> float:
    """
    Псевдо-перплексия на биграммах без обученной языковой модели.

    Идея: считаем, насколько каждая пара слов «ожидаема» внутри самого
    текста (внутренние биграммные частоты). Если текст очень повторяющийся
    (все биграммы частые) — перплексия низкая, характерно для AI.
    Если биграммы разнообразные — перплексия высокая, ближе к живому тексту.

    Это НЕ замена настоящей LM-перплексии — это сигнал, один из трёх.
    В Milestone 3 планируем подключить реальную модель через Qdrant.
    """
    if len(words) < 10:
        return 70.0  # нейтральное значение при нехватке данных

    clean   = [w.lower().strip(string.punctuation) for w in words if w.strip(string.punctuation)]
    bigrams = list(zip(clean, clean[1:]))

    if not bigrams:
        return 70.0

    bigram_counts: dict[tuple[str, str], int] = {}
    for bg in bigrams:
        bigram_counts[bg] = bigram_counts.get(bg, 0) + 1

    total      = len(bigrams)
    unique     = len(bigram_counts)
    repetition = (total - unique) / total  # 0 = все уникальные, 1 = один повтор

    # Масштабируем в диапазон [10, 200] — примерно как настоящая перплексия
    perplexity = round(10 + (1 - repetition) * 190, 2)
    return perplexity


def _analyze_essay(essay: EssaySubmission) -> EssaySignals:
    sentences        = _split_sentences(essay.text)
    sentence_lengths = [len(s.split()) for s in sentences]
    words            = essay.text.split()

    avg_len = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0.0

    return EssaySignals(
        burstiness       = _compute_burstiness(sentence_lengths),
        ttr              = _compute_ttr(words),
        perplexity_proxy = _compute_perplexity_proxy(words),
        sentence_count   = len(sentences),
        word_count       = len(words),
        avg_sentence_len = round(avg_len, 1),
    )


def _signals_to_score(signals: EssaySignals) -> float:
    """
    Переводим три сигнала в итоговый балл подлинности [0, 100].

    Burstiness и TTR нормализуем в [0, 1] относительно пороговых значений.
    Перплексию считаем за человеческую при значениях 50–150, штрафуем за края.
    """
    burst_score = _normalize_signal(
        signals.burstiness, low=BURSTINESS_AI_THRESHOLD, high=BURSTINESS_HUMAN_BASELINE
    )
    ttr_score = _normalize_signal(
        signals.ttr, low=TTR_AI_THRESHOLD, high=TTR_HUMAN_BASELINE
    )

    # Перплексия: слишком низкая = AI, оптимум 60–150, очень высокая = нейтрально
    if signals.perplexity_proxy < PERPLEXITY_LOW_THRESHOLD:
        perp_score = 0.2
    elif signals.perplexity_proxy > PERPLEXITY_HIGH_THRESHOLD:
        perp_score = 0.85
    else:
        perp_score = _normalize_signal(
            signals.perplexity_proxy, low=PERPLEXITY_LOW_THRESHOLD, high=PERPLEXITY_HIGH_THRESHOLD
        )

    composite = W_BURSTINESS * burst_score + W_TTR * ttr_score + W_PERPLEXITY * perp_score
    return round(composite * 100, 2)


def _normalize_signal(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.5
    return max(0.0, min(1.0, (value - low) / (high - low)))


def _build_risk_flag(score: float, signals: EssaySignals) -> RiskFlag | None:
    if score >= 55.0:
        return None

    if score < 30.0:
        return RiskFlag(
            code        = "AI_ESSAY_HIGH_CONFIDENCE",
            severity    = "high",
            description = (
                f"Эссе демонстрирует признаки AI-генерации с высокой вероятностью. "
                f"Burstiness={signals.burstiness:.2f} (норма >{BURSTINESS_AI_THRESHOLD}), "
                f"TTR={signals.ttr:.2f} (норма >{TTR_AI_THRESHOLD}). "
                f"Балл подлинности: {score:.0f}/100."
            ),
            recommendation=(
                "Рекомендуется запросить дополнительное письменное задание на месте "
                "или провести короткое интервью по теме эссе."
            ),
        )

    return RiskFlag(
        code        = "AI_ESSAY_POSSIBLE",
        severity    = "medium",
        description = (
            f"Эссе содержит признаки, характерные для AI-текстов, но сигнал неоднозначный. "
            f"Burstiness={signals.burstiness:.2f}, TTR={signals.ttr:.2f}. "
            f"Балл подлинности: {score:.0f}/100."
        ),
        recommendation=(
            "Обратите внимание на однородность стиля. "
            "Возможно, кандидат использовал AI для редактуры, а не написания с нуля."
        ),
    )


class EssayAuthenticityScorer(BaseScorerStrategy):
    """
    Оценивает вероятность того, что эссе написано самим кандидатом.

    Три независимых сигнала:
      burstiness  — вариативность длины предложений (главный сигнал)
      TTR         — лексическое разнообразие через MATTR
      perplexity  — псевдо-перплексия на внутренних биграммах

    Итоговый балл — взвешенная сумма. Низкий балл (< 30) добавляет
    RiskFlag с severity=high в ScoreResult, но не блокирует кандидата —
    решение за комиссией.

    Если эссе несколько — берём среднее по всем, но дополнительно
    штрафуем за высокую межэссейную однородность (у живого автора стиль
    немного меняется от промпта к промпту).
    """

    def _compute(self, profile: PublicProfile) -> RawScorerOutput:
        essay_signals: list[EssaySignals] = []
        essay_scores:  list[float]        = []
        risk_flags:    list[RiskFlag]     = []

        for essay in profile.essays:
            signals = _analyze_essay(essay)
            score   = _signals_to_score(signals)
            essay_signals.append(signals)
            essay_scores.append(score)

            flag = _build_risk_flag(score, signals)
            if flag:
                risk_flags.append(flag)

        if not essay_scores:
            return RawScorerOutput(raw_score=50.0, evidence=["Нет эссе для анализа."])

        avg_score = sum(essay_scores) / len(essay_scores)

        # Штраф за стилистическую однородность между эссе.
        # Если все эссе написаны одинаково ровно — это само по себе подозрительно.
        cross_essay_penalty = 0.0
        if len(essay_signals) > 1:
            burst_values = [s.burstiness for s in essay_signals]
            burst_spread = max(burst_values) - min(burst_values)
            if burst_spread < 0.05:
                # Все эссе одинаково ровные — добавляем до 8 баллов штрафа
                cross_essay_penalty = 8.0

        final_score = round(max(0.0, avg_score - cross_essay_penalty), 2)

        evidence = self._build_evidence(essay_signals, essay_scores, cross_essay_penalty)

        return RawScorerOutput(
            raw_score  = final_score,
            sub_scores = {
                "avg_essay_score":       round(avg_score, 2),
                "cross_essay_penalty":   cross_essay_penalty,
                "essays_analyzed":       float(len(essay_scores)),
                "avg_burstiness":        round(sum(s.burstiness for s in essay_signals) / len(essay_signals), 3),
                "avg_ttr":               round(sum(s.ttr for s in essay_signals) / len(essay_signals), 3),
            },
            evidence   = evidence,
            debug_info = {
                "per_essay": [
                    {
                        "prompt_id":    profile.essays[i].prompt_id,
                        "score":        essay_scores[i],
                        "burstiness":   essay_signals[i].burstiness,
                        "ttr":          essay_signals[i].ttr,
                        "perplexity":   essay_signals[i].perplexity_proxy,
                        "sentences":    essay_signals[i].sentence_count,
                        "avg_sent_len": essay_signals[i].avg_sentence_len,
                    }
                    for i in range(len(essay_scores))
                ]
            },
        )

    def _build_explanation(self, profile: PublicProfile, output: RawScorerOutput) -> str:
        ss    = output.sub_scores
        score = output.raw_score
        burst = ss.get("avg_burstiness", 0.0)
        ttr   = ss.get("avg_ttr", 0.0)
        n     = int(ss.get("essays_analyzed", 1))
        penalty = ss.get("cross_essay_penalty", 0.0)

        # Описание burstiness человеческим языком
        if burst >= BURSTINESS_HUMAN_BASELINE:
            burst_label = "высокую вариативность длины предложений — характерно для живого автора"
        elif burst >= BURSTINESS_AI_THRESHOLD:
            burst_label = "умеренную вариативность предложений — в пределах нормы"
        else:
            burst_label = "низкую вариативность длины предложений — текст подозрительно однороден"

        ttr_label = (
            "богатый словарный запас" if ttr >= TTR_HUMAN_BASELINE
            else "средний словарный запас" if ttr >= TTR_AI_THRESHOLD
            else "ограниченный словарный запас с повторами"
        )

        base = (
            f"Проанализировано {n} эссе. "
            f"Текст демонстрирует {burst_label}. "
            f"Лексический анализ: {ttr_label} (TTR={ttr:.2f}). "
            f"Балл подлинности: {score:.0f}/100."
        )

        if penalty > 0:
            base += (
                f" Обнаружена стилистическая однородность между эссе (штраф -{penalty:.0f} баллов): "
                f"все тексты написаны в одном и том же ритме, что нетипично для живого автора."
            )

        return base

    @staticmethod
    def _build_evidence(
        signals:  list[EssaySignals],
        scores:   list[float],
        penalty:  float,
    ) -> list[str]:
        evidence = []
        for i, (sig, sc) in enumerate(zip(signals, scores)):
            evidence.append(
                f"Эссе {i+1}: балл={sc:.0f}, burstiness={sig.burstiness:.2f}, "
                f"TTR={sig.ttr:.2f}, perplexity≈{sig.perplexity_proxy:.0f}, "
                f"предложений={sig.sentence_count}, слов={sig.word_count}"
            )
        if penalty > 0:
            evidence.append(f"Штраф за межэссейную однородность: -{penalty:.0f}")
        return evidence
