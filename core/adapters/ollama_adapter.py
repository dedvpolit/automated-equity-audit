"""
Ollama адаптер для локального GGUF inference.

Требует запущенного Ollama: ollama serve
Модель должна быть создана заранее: ollama create invision-eval -f Modelfile
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import httpx

logger = logging.getLogger('invision_u.ollama')

OLLAMA_HOST = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'invision-eval')


def _extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return {}


def ollama_analyze(text: str) -> dict[str, Any]:
    """
    Отправляет текст в локальную модель Ollama для оценки.
    Возвращает словарь с полями: motivation_score, leadership_score,
    creativity_score, overall_score, key_evidence, red_flags, committee_note.
    """
    prompt = f"""Оцени следующий ответ кандидата и верни JSON объект.

Ответ кандидата:
\"\"\"
{text}
\"\"\"

Верни JSON со следующими ключами:
- motivation_score (0-100)
- leadership_score (0-100)
- creativity_score (0-100)
- overall_score (0-100)
- key_evidence (список строк)
- red_flags (список строк)
- committee_note (строка)
"""
    try:
        with httpx.Client(timeout=120) as client:
            r = client.post(
                f'{OLLAMA_HOST}/api/generate',
                json={
                    'model': OLLAMA_MODEL,
                    'prompt': prompt,
                    'stream': False,
                    'options': {'temperature': 0.3},
                },
            )
            r.raise_for_status()
            result = _extract_json(r.json().get('response', ''))
            if result:
                return result
            logger.warning('Ollama вернул не-JSON ответ')
    except Exception as exc:
        logger.warning('Ollama запрос завершился ошибкой: %s', exc)
    return {}


def ollama_available() -> bool:
    """Проверяет доступность Ollama и наличие нужной модели."""
    try:
        with httpx.Client(timeout=5) as client:
            r = client.get(f'{OLLAMA_HOST}/api/tags')
            r.raise_for_status()
            models = [m.get('name', '') for m in r.json().get('models', [])]
            return any(OLLAMA_MODEL in m for m in models)
    except Exception:
        return False
