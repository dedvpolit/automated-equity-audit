from __future__ import annotations

# Load .env from project root
try:
    from dotenv import load_dotenv
    from pathlib import Path as _Path
    load_dotenv(dotenv_path=_Path(__file__).resolve().parent.parent / ".env", override=True)
except ImportError:
    pass


import io
import logging
import mimetypes
import os
import re
import sys
import uuid as _uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from pydantic import BaseModel, EmailStr, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import ai_engine
from core.external_llm import EVAL_CASE_SYSTEM, GEN_CASE_SYSTEM, external_llm
from data_store import (
    STATUS_LABELS,
    APPLICANT_STATUS_LABELS,
    init_db,
    add_application,
    add_audit_event,
    authenticate,
    create_applicant,
    generate_email_code,
    verify_email_code,
    is_email_verified,
    get_application,
    get_audit_log,
    list_applications,
    list_applications_for_applicant,
    save_upload_file,
    update_application,
)

# Email sending (optional — falls back to console if not configured)
try:
    import smtplib
    from email.mime.text import MIMEText
    _SMTP_HOST = os.getenv('SMTP_HOST', '')
    _SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
    _SMTP_USER = os.getenv('SMTP_USER', '')
    _SMTP_PASS = os.getenv('SMTP_PASS', '')
    _SMTP_FROM = os.getenv('SMTP_FROM', _SMTP_USER)
    _SMTP_ENABLED = bool(_SMTP_HOST and _SMTP_USER and _SMTP_PASS)
except Exception:
    _SMTP_ENABLED = False

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s %(message)s')
logger = logging.getLogger('invision_u')


def _send_email(to: str, subject: str, body: str) -> bool:
    if not _SMTP_ENABLED:
        logger.info('EMAIL (console fallback) → %s | %s | %s', to, subject, body)
        return False
    try:
        msg = MIMEText(body, 'plain', 'utf-8')
        msg['Subject'] = subject
        msg['From'] = _SMTP_FROM
        msg['To'] = to
        with smtplib.SMTP(_SMTP_HOST, _SMTP_PORT, timeout=10) as s:
            s.starttls()
            s.login(_SMTP_USER, _SMTP_PASS)
            s.sendmail(_SMTP_FROM, [to], msg.as_string())
        return True
    except Exception as exc:
        logger.warning('Email send failed: %s', exc)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    model_ok = ai_engine.load_model()
    logger.info('AI mode: %s', 'neural' if model_ok else 'rule-based')
    yield


app = FastAPI(title='inVision U — Admissions Portal', version='7.0.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
STATIC_DIR = Path(__file__).resolve().parent.parent / 'web'
if STATIC_DIR.exists():
    app.mount('/portal', StaticFiles(directory=str(STATIC_DIR), html=True), name='portal')


@app.get('/')
async def root():
    index = STATIC_DIR / 'index.html'
    return FileResponse(index) if index.exists() else {'status': 'ok'}


@app.get('/health')
async def health():
    return {
        'status': 'ok',
        'ai_mode': ai_engine.get_status()['mode'],
        'external_llm': external_llm.enabled,
        'version': '7.0.0',
    }


# Auth models
class SendCodeRequest(BaseModel):
    email: EmailStr


class VerifyCodeRequest(BaseModel):
    email: EmailStr
    code: str


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=3)
    phone: str = Field(min_length=5)
    email: EmailStr
    password: str = Field(min_length=6)
    confirm_password: str = Field(min_length=6)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1)
    role: Optional[str] = Field(default='auto', pattern='^(applicant|admin|auto)$')


class DecisionRequest(BaseModel):
    decision: str = Field(pattern='^(admit|waitlist|review|decline)$')
    reviewer_id: str
    note: str = Field(min_length=2)


# Email verification
@app.post('/api/auth/send-code')
async def send_verification_code(body: SendCodeRequest):
    code = generate_email_code(str(body.email))
    sent = _send_email(
        str(body.email),
        'inVision U — код подтверждения',
        f'Ваш код подтверждения: {code}\n\nВведите его на странице регистрации.',
    )
    # Always return success; in dev the code is logged to console
    return {'success': True, 'sent_via_email': sent, 'dev_code': code if not sent else None}


@app.post('/api/auth/verify-code')
async def check_verification_code(body: VerifyCodeRequest):
    ok = verify_email_code(str(body.email), body.code)
    if not ok:
        raise HTTPException(400, 'Неверный код подтверждения')
    return {'success': True, 'verified': True}


@app.post('/api/auth/register')
async def register_applicant(body: RegisterRequest):
    if body.password != body.confirm_password:
        raise HTTPException(400, 'Пароли не совпадают')
    if not is_email_verified(str(body.email)):
        raise HTTPException(400, 'Почта не подтверждена. Сначала подтвердите почту кодом.')
    try:
        user = create_applicant(body.full_name, body.phone, str(body.email), body.password)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {'success': True, 'user': user}


@app.post('/api/auth/login')
async def login(body: LoginRequest):
    user = authenticate(str(body.email), body.password, body.role)
    if not user:
        raise HTTPException(401, 'Неверный email или пароль')
    sanitized = dict(user)
    sanitized.pop('password', None)
    sanitized.pop('password_hash', None)
    return {'success': True, 'user': sanitized}


# AI status (internal)
@app.get('/api/ai/status')
async def ai_status():
    return {
        **ai_engine.get_status(),
        'external_llm_enabled': external_llm.enabled,
        'status_labels': STATUS_LABELS,
    }


# Text helpers
def _text_metrics(text: str) -> dict:
    text = (text or '').strip()
    words = re.findall(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүІіЁё]+", text.lower())
    word_count = len(words)
    unique_count = len(set(words))
    unique_ratio = unique_count / max(1, word_count)
    sentences = len(re.findall(r'[.!?]+', text))
    alpha_chars = len(re.findall(r'[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүІіЁё]', text))
    total_chars = max(1, len(text))
    alpha_ratio = alpha_chars / total_chars
    long_words = sum(1 for w in words if len(w) >= 5)
    repeated_ratio = sum(text.lower().count(ch * 3) for ch in 'abcdefghijklmnopqrstuvwxyzабвгдежзийклмнопрстуфхцчшщъыьэюя')
    quality_penalty = 0.0
    flags: list[str] = []

    if word_count < 8:
        quality_penalty += 55
        flags.append('Ответ слишком короткий для содержательной оценки')
    elif word_count < 20:
        quality_penalty += 35
        flags.append('Очень мало содержания')
    elif word_count < 45:
        quality_penalty += 18

    if unique_ratio < 0.45 and word_count >= 8:
        quality_penalty += 18
        flags.append('Много повторов, мало смыслового разнообразия')
    if sentences == 0 and word_count >= 8:
        quality_penalty += 12
        flags.append('Нет оформленных предложений')
    if alpha_ratio < 0.55:
        quality_penalty += 12
        flags.append('Текст выглядит шумным или несвязным')
    if long_words < max(1, word_count // 12) and word_count > 15:
        quality_penalty += 8
    if repeated_ratio > 0:
        quality_penalty += 6

    likely_gibberish = word_count < 8 or (word_count < 20 and unique_count <= 4) or alpha_ratio < 0.45
    if likely_gibberish:
        flags.append('Похоже на случайный или пустой текст')

    return {
        'text': text,
        'word_count': word_count,
        'unique_ratio': unique_ratio,
        'sentences': sentences,
        'alpha_ratio': alpha_ratio,
        'likely_gibberish': likely_gibberish,
        'quality_penalty': quality_penalty,
        'flags': list(dict.fromkeys(flags)),
    }


# Applications
@app.post('/api/applications/submit')
async def submit_application(
    applicant_id: str = Form(...),
    full_name: str = Form(...),
    phone: str = Form(...),
    email: str = Form(...),
    graduation_year: int = Form(...),
    school_tier: str = Form('URBAN_PUBLIC'),
    gpa: float = Form(0.0),
    ielts_score: Optional[float] = Form(None),
    ent_score: Optional[int] = Form(None),
    is_first_generation: bool = Form(False),
    essay_text: str = Form(...),
    attestate_file: UploadFile = File(...),
    ielts_file: Optional[UploadFile] = File(None),
    ent_file: Optional[UploadFile] = File(None),
    video_file: UploadFile = File(...),
):
    existing = list_applications_for_applicant(applicant_id)
    if existing:
        raise HTTPException(409, 'Для MVP разрешена одна активная заявка на одного абитуриента.')

    application_id = f'app-{_uuid.uuid4().hex[:12]}'
    files = {
        'attestate_file': save_upload_file(application_id, 'attestate', attestate_file),
        'video_file': save_upload_file(application_id, 'video', video_file),
    }
    if ielts_file and (ielts_file.filename or '').strip():
        files['ielts_file'] = save_upload_file(application_id, 'ielts', ielts_file)
    if ent_file and (ent_file.filename or '').strip():
        files['ent_file'] = save_upload_file(application_id, 'ent', ent_file)

    record = {
        'id': application_id,
        'applicant_id': applicant_id,
        'full_name': full_name,
        'phone': phone,
        'email': email.lower().strip(),
        'graduation_year': graduation_year,
        'school_tier': school_tier,
        'gpa': gpa,
        'ielts_score': ielts_score,
        'ent_score': ent_score,
        'is_first_generation': is_first_generation,
        'essay_text': essay_text,
        'files': files,
        'status': 'submitted',
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'ai_review': None,
        'committee_decision': None,
        'case_task': None,
        'case_submission': None,
        'case_ai_review': None,
        'final_committee_decision': None,
    }
    add_application(record)
    return {'success': True, 'application': get_application(application_id)}


@app.get('/api/applications/mine/{applicant_id}')
async def my_applications(applicant_id: str):
    apps = list_applications_for_applicant(applicant_id)
    # Strip internal AI data from applicant-facing response
    cleaned = []
    for a in apps:
        c = {k: v for k, v in a.items() if k not in ('ai_review', 'case_ai_review', 'video_transcript')}
        # Replace status_label with applicant-safe version
        c['status_label'] = APPLICANT_STATUS_LABELS.get(c.get('status', ''), c.get('status', ''))
        # Strip AI notes from status_history
        safe_history = []
        for item in (a.get('status_history') or []):
            safe_item = dict(item)
            safe_item['label'] = APPLICANT_STATUS_LABELS.get(item.get('status', ''), item.get('label', item.get('status', '')))
            # Remove any AI-related notes in history visible to applicant
            note = safe_item.get('note', '')
            for phrase in ['AI review', 'AI-анализ', 'Primary AI', 'Adaptive case generated', 'case AI']:
                note = note.replace(phrase, 'Комиссия')
            safe_item['note'] = note
            safe_history.append(safe_item)
        c['status_history'] = safe_history
        cleaned.append(c)
    return {'applications': cleaned}


@app.post('/api/applications/{application_id}/case-submit')
async def applicant_submit_case(
    application_id: str,
    applicant_id: str = Form(...),
    answer_text: str = Form(''),
    answer_file: Optional[UploadFile] = File(None),
    support_file: Optional[UploadFile] = File(None),
):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')
    if app_record['applicant_id'] != applicant_id:
        raise HTTPException(403, 'This application does not belong to the current applicant')
    if not app_record.get('case_task'):
        raise HTTPException(409, 'Case has not been assigned yet')
    if not answer_text.strip() and not (answer_file and answer_file.filename):
        raise HTTPException(400, 'Provide text answer or at least one uploaded file')

    files = {}
    if answer_file and (answer_file.filename or '').strip():
        files['answer_file'] = save_upload_file(application_id, 'case_answer', answer_file)
    if support_file and (support_file.filename or '').strip():
        files['support_file'] = save_upload_file(application_id, 'case_support', support_file)

    submission = {
        'answer_text': answer_text.strip(),
        'files': files,
        'submitted_at': datetime.utcnow().isoformat() + 'Z',
    }
    updated = update_application(
        application_id,
        {'case_submission': submission, 'status': 'case_submitted'},
        append_status=True,
        status_note='Дополнительное задание выполнено и отправлено.',
        actor='applicant',
    )
    add_audit_event({'event': 'case_submitted', 'application_id': application_id, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated}


# Admin
@app.get('/api/admin/applications')
async def admin_list_applications(status: Optional[str] = None):
    apps = list_applications()
    if status:
        apps = [a for a in apps if a.get('status') == status]
    apps = sorted(apps, key=lambda a: a.get('created_at', ''), reverse=True)
    summary = {}
    for key in ['submitted', 'ai_reviewed', 'review', 'waitlist', 'case_assigned', 'case_submitted', 'under_case_review', 'admit', 'decline']:
        summary[key] = sum(1 for a in apps if a.get('status') == key)
    return {'total': len(apps), 'summary': summary, 'applications': apps}


@app.get('/api/admin/applications/{application_id}')
async def admin_get_application(application_id: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')
    return app_record


@app.get('/api/files/{application_id}/{field_name}')
async def get_uploaded_file(application_id: str, field_name: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')

    locations = [
        app_record.get('files', {}),
        (app_record.get('case_submission') or {}).get('files', {}),
    ]
    file_info = None
    for mapping in locations:
        file_info = mapping.get(field_name)
        if file_info:
            break
    if not file_info:
        raise HTTPException(404, 'File not found')
    path = file_info.get('path')
    if not path or not Path(path).exists():
        raise HTTPException(404, 'Stored file missing')
    media_type, _ = mimetypes.guess_type(path)
    return FileResponse(path, filename=file_info.get('filename'), media_type=media_type)


@app.post('/api/admin/applications/{application_id}/decision')
async def admin_decide(application_id: str, body: DecisionRequest):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')

    updated = update_application(
        application_id,
        {
            'status': body.decision,
            'committee_decision': {
                'decision': body.decision,
                'reviewer_id': body.reviewer_id,
                'note': body.note,
                'at': datetime.utcnow().isoformat() + 'Z',
            },
        },
        append_status=True,
        status_note=body.note,
        actor='committee',
    )
    add_audit_event({'event': 'committee_decision', 'application_id': application_id, 'decision': body.decision, 'reviewer_id': body.reviewer_id, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated}


@app.post('/api/admin/applications/{application_id}/final-decision')
async def admin_final_decide(application_id: str, body: DecisionRequest):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')

    updated = update_application(
        application_id,
        {
            'status': body.decision,
            'final_committee_decision': {
                'decision': body.decision,
                'reviewer_id': body.reviewer_id,
                'note': body.note,
                'at': datetime.utcnow().isoformat() + 'Z',
            },
        },
        append_status=True,
        status_note='Финальное решение комиссии: ' + body.note,
        actor='committee',
    )
    add_audit_event({'event': 'final_committee_decision', 'application_id': application_id, 'decision': body.decision, 'reviewer_id': body.reviewer_id, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated}


@app.post('/api/admin/applications/{application_id}/transcribe')
async def admin_transcribe(application_id: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')
    video_info = app_record.get('files', {}).get('video_file')
    if not video_info or not video_info.get('path') or not Path(video_info['path']).exists():
        raise HTTPException(404, 'Video/audio file not found')
    with open(video_info['path'], 'rb') as f:
        raw = f.read()
    transcript = ai_engine.transcribe_audio(raw, video_info.get('filename', 'video.mp4'))
    if 'error' in transcript:
        raise HTTPException(422, transcript['error'])
    updated = update_application(application_id, {'video_transcript': transcript})
    add_audit_event({'event': 'transcription_completed', 'application_id': application_id, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated, 'transcript': transcript}


def _fallback_review(text: str, label: str) -> dict:
    metrics = _text_metrics(text)
    if metrics['likely_gibberish']:
        overall = max(3.0, 18.0 - metrics['quality_penalty'] * 0.08)
        return {
            'label': label,
            'overall_score': round(overall, 1),
            'motivation_score': round(min(overall + 3, 20), 1),
            'leadership_score': round(min(overall + 1, 18), 1),
            'creativity_score': round(min(overall + 2, 19), 1),
            'summary': f'{label}: текста недостаточно для содержательной положительной оценки.',
            'evidence': [],
            'red_flags': metrics['flags'],
        }

    analyzed = ai_engine.analyze(text)
    motivation = max(8.0, float(analyzed.get('motivation_score', 0)) - metrics['quality_penalty'] * 0.55)
    leadership = max(8.0, float(analyzed.get('leadership_score', 0)) - metrics['quality_penalty'] * 0.55)
    creativity = max(8.0, float(analyzed.get('creativity_score', 0)) - metrics['quality_penalty'] * 0.45)
    overall = round(max(6.0, min(96.0, motivation * 0.35 + leadership * 0.35 + creativity * 0.30)), 1)
    return {
        'label': label,
        'overall_score': overall,
        'motivation_score': round(motivation, 1),
        'leadership_score': round(leadership, 1),
        'creativity_score': round(creativity, 1),
        'summary': analyzed.get('committee_note', f'{label} review completed.'),
        'evidence': analyzed.get('key_evidence', []),
        'red_flags': list(dict.fromkeys((analyzed.get('red_flags') or []) + metrics['flags'])),
    }


@app.post('/api/admin/applications/{application_id}/ai-review')
async def admin_ai_review(application_id: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')

    transcript = app_record.get('video_transcript')
    if not transcript:
        try:
            await admin_transcribe(application_id)
            app_record = get_application(application_id)
            transcript = app_record.get('video_transcript')
        except HTTPException:
            transcript = None

    essay_text = (app_record.get('essay_text') or '').strip()
    video_text = ((transcript or {}).get('text') or '').strip()
    if len((essay_text + ' ' + video_text).split()) < 6:
        raise HTTPException(400, 'Not enough text to run AI review')

    essay_review = _fallback_review(essay_text, 'Essay') if essay_text else None
    video_review = _fallback_review(video_text, 'Video presentation') if video_text else None

    essay_weight = 0.55 if essay_review else 0
    video_weight = 0.45 if video_review else 0
    total_weight = essay_weight + video_weight or 1
    overall = round((((essay_review or {}).get('overall_score', 0) * essay_weight) + ((video_review or {}).get('overall_score', 0) * video_weight)) / total_weight, 1)

    # Map score to recommendation — no strong_admit
    if overall >= 70:
        rec = 'admit'
    elif overall >= 58:
        rec = 'waitlist'
    elif overall >= 42:
        rec = 'review'
    else:
        rec = 'decline'

    ai_review = {
        'total_score': overall,
        'recommendation': rec,
        'essay_review': essay_review,
        'video_review': video_review,
        'factor_scores': [
            {'factor_name': 'Motivation', 'raw_score': round((((essay_review or {}).get('motivation_score', 0) + ((video_review or {}).get('motivation_score', 0))) / 2), 1), 'weight': 0.35},
            {'factor_name': 'Leadership', 'raw_score': round((((essay_review or {}).get('leadership_score', 0) + ((video_review or {}).get('leadership_score', 0))) / 2), 1), 'weight': 0.35},
            {'factor_name': 'Creativity / Structure', 'raw_score': round((((essay_review or {}).get('creativity_score', 0) + ((video_review or {}).get('creativity_score', 0))) / 2), 1), 'weight': 0.30},
        ],
        'risk_flags': list(dict.fromkeys((essay_review or {}).get('red_flags', []) + (video_review or {}).get('red_flags', []))),
        'summary': 'Combined review generated from essay and transcribed video.',
        'video_transcript': transcript,
        'generated_at': datetime.utcnow().isoformat() + 'Z',
    }
    updated = update_application(
        application_id,
        {'status': 'ai_reviewed', 'ai_review': ai_review},
        append_status=True,
        status_note='Первичная проверка заявки завершена.',
        actor='committee',
    )
    add_audit_event({'event': 'ai_review_completed', 'application_id': application_id, 'recommendation': rec, 'score': overall, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated, 'review': ai_review}


# Case generation — only after committee places in review or waitlist
def _case_generation_fallback(app_record: dict) -> dict:
    review = app_record.get('ai_review') or {}
    weak = []
    for part in [review.get('essay_review') or {}, review.get('video_review') or {}]:
        weak.extend(part.get('red_flags', []))
    focus = weak[0] if weak else 'verify real ownership, prioritization and communication under constraints'
    return {
        'title': 'Дополнительное проверочное задание',
        'purpose': 'Проверить, может ли кандидат подтвердить заявленные в эссе и видео навыки в действии.',
        'what_this_tests': ['ownership', 'practical reasoning', 'clarity', 'leadership under constraints'],
        'scenario': f'Вам предложена реальная задача в рамках студенческого сообщества. Ваш ответ должен напрямую затрагивать: {focus}. Разработайте план небольшой студенческой инициативы с дедлайном 7 дней, небольшой командой волонтёров и минимальным бюджетом.',
        'constraints': ['Дедлайн: 48 часов на подачу ответа', 'Команда: 3 волонтёра с разной мотивацией', 'Бюджет: минимальный', 'Необходимо расставить приоритеты и обосновать компромиссы'],
        'candidate_instructions': ['Опишите проблему, которую вы решаете', 'Предоставьте пошаговый план действий', 'Опишите риски и способы реагирования', 'Покажите, какой результат докажет успешность идеи'],
        'accepted_submission_formats': ['текст', 'pdf', 'видео'],
        'deadline_hours': 48,
        'difficulty': 'medium',
        'rubric': [
            {'criterion': 'Понимание задачи', 'weight': 20, 'description': 'Правильно ли кандидат выявил суть проблемы?'},
            {'criterion': 'Качество рассуждений', 'weight': 20, 'description': 'Есть ли логичный план и расстановка приоритетов?'},
            {'criterion': 'Практичность', 'weight': 15, 'description': 'Реалистично ли решение в рамках ограничений?'},
            {'criterion': 'Лидерство / ответственность', 'weight': 15, 'description': 'Берёт ли кандидат ответственность и координирует ли действия?'},
            {'criterion': 'Креативность / оригинальность', 'weight': 10, 'description': 'Есть ли нестандартное решение?'},
            {'criterion': 'Коммуникация / структура', 'weight': 10, 'description': 'Ясен ли и организован ли ответ?'},
            {'criterion': 'Аргументация', 'weight': 10, 'description': 'Обоснованы ли решения?'},
        ],
        'internal_rationale': f'Сгенерировано как запасной вариант. Фокус: {focus}.',
    }


@app.post('/api/admin/applications/{application_id}/generate-case')
async def admin_generate_case(application_id: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')
    # Case can only be generated after committee explicitly moves to review or waitlist
    if app_record.get('status') not in ('review', 'waitlist'):
        raise HTTPException(409, 'Кейс можно назначить только после того, как комиссия переводит кандидата в статус "review" или "waitlist".')
    if not app_record.get('ai_review'):
        raise HTTPException(409, 'Сначала запустите первичный AI-анализ')

    ai_review  = app_record.get('ai_review') or {}
    essay_rev  = ai_review.get('essay_review') or {}
    video_rev  = ai_review.get('video_review') or {}

    # Rich structured payload so GPT generates a truly personalised case
    payload = {
        'applicant_name': app_record.get('full_name'),
        'essay_text': (app_record.get('essay_text') or '')[:1200],
        'video_transcript': ((ai_review.get('video_transcript') or {}).get('text') or '')[:800],
        'scores': {
            'overall':    ai_review.get('total_score'),
            'motivation': round(((essay_rev.get('motivation_score') or 0) + (video_rev.get('motivation_score') or 0)) / 2, 1),
            'leadership': round(((essay_rev.get('leadership_score') or 0) + (video_rev.get('leadership_score') or 0)) / 2, 1),
            'creativity': round(((essay_rev.get('creativity_score') or 0) + (video_rev.get('creativity_score') or 0)) / 2, 1),
        },
        'strengths': list(dict.fromkeys(
            (essay_rev.get('evidence') or []) + (video_rev.get('evidence') or [])
        )),
        'red_flags': list(dict.fromkeys(
            (essay_rev.get('red_flags') or []) +
            (video_rev.get('red_flags') or []) +
            (ai_review.get('risk_flags') or [])
        )),
        'essay_summary': essay_rev.get('summary', ''),
        'video_summary': video_rev.get('summary', ''),
        'committee_recommendation': ai_review.get('recommendation'),
        'instruction': (
            'Generate ONE adaptive case that (1) verifies the specific strengths the applicant claimed '
            'and (2) stress-tests the exact red flags and lowest-scoring pillars. '
            'Use their actual essay text and transcript — reference their real words and claimed experience. '
            'Never generate a generic case.'
        ),
    }
    llm_error = None
    try:
        case_data = await external_llm.chat_json(GEN_CASE_SYSTEM, str(payload)) if external_llm.enabled else _case_generation_fallback(app_record)
    except Exception as e:
        llm_error = str(e)
        case_data = _case_generation_fallback(app_record)
    case_data['generated_at'] = datetime.utcnow().isoformat() + 'Z'
    case_data['llm_mode'] = 'external_openai_compatible' if external_llm.enabled and not llm_error else 'fallback'
    if llm_error:
        case_data['llm_error'] = llm_error

    updated = update_application(
        application_id,
        {'case_task': case_data, 'status': 'case_assigned'},
        append_status=True,
        status_note='Комиссия назначила дополнительное задание.',
        actor='committee',
    )
    add_audit_event({'event': 'case_generated', 'application_id': application_id, 'timestamp': datetime.utcnow().isoformat() + 'Z'})
    return {'success': True, 'application': updated, 'case_task': case_data}


def _evaluate_case_fallback(app_record: dict) -> dict:
    case_task = app_record.get('case_task') or {}
    submission = app_record.get('case_submission') or {}
    text = (submission.get('answer_text') or '').strip()
    metrics = _text_metrics(text)

    if metrics['likely_gibberish']:
        overall = 8.0 if metrics['word_count'] < 4 else 16.0
        return {
            'overall_score': overall,
            'recommendation': 'decline',
            'confidence': 'high',
            'summary': 'Ответ на кейс слишком слабый или бессодержательный.',
            'strengths': [],
            'weaknesses': ['Не раскрыта задача', 'Нет структуры', 'Нет аргументации'],
            'red_flags': metrics['flags'],
            'claim_verification': 'not_confirmed',
            'scores': [
                {'criterion': rubric.get('criterion', 'Criterion'), 'score': 5, 'weight': rubric.get('weight', 10), 'justification': 'Ответ слишком слабый.'}
                for rubric in case_task.get('rubric', [])
            ],
        }

    wc = metrics['word_count']
    structure_bonus = 10 if re.search(r'(1\.|2\.|3\.|first|second|finally|во-первых|во-вторых|итог)', text.lower()) else 0
    reasoning_bonus = 10 if any(tok in text.lower() for tok in ['risk', 'trade-off', 'constraint', 'because', 'если', 'риск', 'приоритет', 'ресурс']) else 0
    evidence_bonus = 8 if any(tok in text.lower() for tok in ['metric', 'kpi', 'result', 'impact', 'measure', 'метрика', 'результат']) else 0
    base = 18 + min(wc, 260) * 0.18 + structure_bonus + reasoning_bonus + evidence_bonus - metrics['quality_penalty'] * 0.35
    overall = round(max(12.0, min(93.0, base)), 1)

    if overall >= 70:
        recommendation = 'admit'
    elif overall >= 58:
        recommendation = 'waitlist'
    elif overall >= 45:
        recommendation = 'review'
    else:
        recommendation = 'decline'

    scores = []
    for rubric in case_task.get('rubric', []):
        weight = float(rubric.get('weight', 10))
        modifier = 0.5 if weight >= 15 else 0.25
        score = round(max(10.0, min(95.0, overall + (weight - 10) * modifier - metrics['quality_penalty'] * 0.2)), 1)
        scores.append({'criterion': rubric.get('criterion', 'Criterion'), 'score': score, 'weight': weight, 'justification': 'Эвристическая оценка.'})
    return {
        'overall_score': overall,
        'recommendation': recommendation,
        'confidence': 'medium',
        'summary': 'Оценка кейса завершена.',
        'strengths': ['Есть структура ответа' if structure_bonus else 'Есть попытка дать решение'],
        'weaknesses': ['Нужно больше конкретных доказательств' if not evidence_bonus else 'Можно сильнее раскрыть последствия решения'],
        'red_flags': metrics['flags'],
        'claim_verification': 'confirmed' if overall >= 80 else ('partially_confirmed' if overall >= 58 else 'not_confirmed'),
        'scores': scores,
    }


@app.post('/api/admin/applications/{application_id}/evaluate-case')
async def admin_evaluate_case(application_id: str):
    app_record = get_application(application_id)
    if not app_record:
        raise HTTPException(404, 'Application not found')
    if not app_record.get('case_task'):
        raise HTTPException(409, 'Кейс ещё не назначен')
    if not app_record.get('case_submission'):
        raise HTTPException(409, 'Кандидат ещё не отправил решение кейса')

    ai_rev = app_record.get('ai_review') or {}
    essay_r = ai_rev.get('essay_review') or {}
    video_r = ai_rev.get('video_review') or {}

    # Pass original essay + transcript so GPT can verify claimed strengths against case response
    prompt_payload = {
        'original_essay': (app_record.get('essay_text') or '')[:1200],
        'original_video_transcript': ((ai_rev.get('video_transcript') or {}).get('text') or '')[:800],
        'original_scores': {
            'motivation': round(((essay_r.get('motivation_score') or 0) + (video_r.get('motivation_score') or 0)) / 2, 1),
            'leadership': round(((essay_r.get('leadership_score') or 0) + (video_r.get('leadership_score') or 0)) / 2, 1),
            'creativity': round(((essay_r.get('creativity_score') or 0) + (video_r.get('creativity_score') or 0)) / 2, 1),
        },
        'original_strengths': list(dict.fromkeys(
            (essay_r.get('evidence') or []) + (video_r.get('evidence') or [])
        )),
        'original_red_flags': list(dict.fromkeys(
            (essay_r.get('red_flags') or []) +
            (video_r.get('red_flags') or []) +
            (ai_rev.get('risk_flags') or [])
        )),
        'case_task': app_record.get('case_task'),
        'case_response': app_record.get('case_submission'),
    }
    llm_error = None
    try:
        review = await external_llm.chat_json(EVAL_CASE_SYSTEM, str(prompt_payload)) if external_llm.enabled else _evaluate_case_fallback(app_record)
    except Exception as e:
        llm_error = str(e)
        review = _evaluate_case_fallback(app_record)

    review['generated_at'] = datetime.utcnow().isoformat() + 'Z'
    review['llm_mode'] = 'external_openai_compatible' if external_llm.enabled and not llm_error else 'fallback'
    if llm_error:
        review['llm_error'] = llm_error

    updated = update_application(
        application_id,
        {'status': 'under_case_review', 'case_ai_review': review},
        append_status=True,
        status_note='Задание проверено. Ожидайте финального решения комиссии.',
        actor='committee',
    )
    add_audit_event({'event': 'case_ai_review_completed', 'application_id': application_id, 'timestamp': datetime.utcnow().isoformat() + 'Z', 'score': review.get('overall_score')})
    return {'success': True, 'application': updated, 'case_review': review}


@app.get('/api/admin/export.xlsx')
async def export_excel(decision: Optional[str] = None):
    apps = list_applications()
    if decision:
        apps = [a for a in apps if (a.get('final_committee_decision') or {}).get('decision') == decision or (a.get('committee_decision') or {}).get('decision') == decision or a.get('status') == decision]

    wb = Workbook()
    ws = wb.active
    ws.title = 'Applications'
    headers = [
        'Application ID', 'Full name', 'Email', 'Phone', 'Status', 'Status label', 'Primary decision', 'Final decision',
        'Primary recommendation', 'Primary score', 'Case assigned', 'Case submitted', 'Case recommendation', 'Case score',
        'IELTS', 'ENT', 'Created at'
    ]
    ws.append(headers)
    for app_record in apps:
        ai_review = app_record.get('ai_review') or {}
        case_review = app_record.get('case_ai_review') or {}
        ws.append([
            app_record.get('id'),
            app_record.get('full_name'),
            app_record.get('email'),
            app_record.get('phone'),
            app_record.get('status'),
            app_record.get('status_label'),
            (app_record.get('committee_decision') or {}).get('decision'),
            (app_record.get('final_committee_decision') or {}).get('decision'),
            ai_review.get('recommendation'),
            ai_review.get('total_score'),
            'yes' if app_record.get('case_task') else 'no',
            'yes' if app_record.get('case_submission') else 'no',
            case_review.get('recommendation'),
            case_review.get('overall_score'),
            app_record.get('ielts_score'),
            app_record.get('ent_score'),
            app_record.get('created_at'),
        ])
    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    suffix = decision or 'all'
    return StreamingResponse(
        out,
        media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        headers={'Content-Disposition': f'attachment; filename=invision_u_{suffix}.xlsx'}
    )


@app.get('/api/admin/audit-log')
async def admin_audit_log():
    return {'events': get_audit_log()}


@app.get('/api/admin/gpt-check')
async def gpt_check():
    """Quick endpoint to verify ChatGPT key is working."""
    if not external_llm.enabled:
        return {
            'ok': False,
            'status': 'not_configured',
            'message': 'OPENAI_API_KEY не задан в .env. Добавьте ключ и перезапустите сервер.',
            'model': external_llm._model(),
        }
    try:
        result = await external_llm.chat_json(
            'You are a test assistant. Return only JSON.',
            'Return {"status": "ok", "message": "ChatGPT connection successful"}'
        )
        return {
            'ok': True,
            'status': 'connected',
            'message': f'GPT подключён. Модель: {external_llm._model()}',
            'model': external_llm._model(),
            'gpt_response': result,
        }
    except Exception as e:
        return {
            'ok': False,
            'status': 'error',
            'message': str(e),
            'model': external_llm._model(),
        }
