from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger('invision_u.gpt')

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / 'prompts'


def _read_prompt(name: str, fallback: str) -> str:
    path = PROMPTS_DIR / name
    if path.exists():
        return path.read_text(encoding='utf-8').strip()
    return fallback


GEN_CASE_SYSTEM = _read_prompt(
    'generate_case_system.txt',
    'You are an admissions assessment designer. Return only valid JSON.',
)
EVAL_CASE_SYSTEM = _read_prompt(
    'evaluate_case_system.txt',
    'You are an admissions case evaluator. Return only valid JSON.',
)


class ExternalLLM:
    """
    Обёртка над OpenAI chat/completions.
    Переменные окружения читаются при каждом вызове — перезапуск сервера
    после добавления ключа не требуется.
    """

    def _api_key(self) -> str | None:
        return os.getenv('OPENAI_API_KEY') or os.getenv('EXTERNAL_LLM_API_KEY')

    def _model(self) -> str:
        return os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

    def _base_url(self) -> str:
        return (os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1').rstrip('/')

    def _timeout(self) -> float:
        return float(os.getenv('OPENAI_TIMEOUT', '90'))

    @property
    def enabled(self) -> bool:
        return bool(self._api_key())

    async def chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(
                'OPENAI_API_KEY не задан. Добавьте ключ в файл .env:\n'
                'OPENAI_API_KEY=sk-...\nЗатем перезапустите сервер.'
            )

        url = f'{self._base_url()}/chat/completions'
        payload = {
            'model': self._model(),
            'temperature': 0.4,
            'response_format': {'type': 'json_object'},
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user',   'content': user_prompt},
            ],
        }
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        }

        logger.info('GPT request → model=%s', self._model())

        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            r = await client.post(url, headers=headers, json=payload)
            if r.status_code == 401:
                raise RuntimeError('Неверный OPENAI_API_KEY (401). Проверьте ключ в .env.')
            if r.status_code == 429:
                raise RuntimeError('Превышен лимит запросов OpenAI (429). Проверьте баланс.')
            r.raise_for_status()
            data = r.json()

        content = data['choices'][0]['message']['content']
        if isinstance(content, list):
            content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))

        content = content.strip()
        # Убираем markdown-обёртку если модель вернула ```json ... ```
        if content.startswith('```'):
            content = content.split('```')[1]
            if content.startswith('json'):
                content = content[4:]
            content = content.strip()

        return json.loads(content)


external_llm = ExternalLLM()
