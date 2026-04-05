from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / 'data'
UPLOADS_DIR = DATA_DIR / 'uploads'
DB_PATH    = DATA_DIR / 'invision.db'

DEFAULT_ADMIN = {
    'id':        'admin-1',
    'role':      'admin',
    'full_name': 'Commission Admin',
    'email':     'admin@invisionu.kz',
    'password':  '123456',
}

# Labels shown to applicants — no AI mentions
APPLICANT_STATUS_LABELS = {
    'submitted':         'Заявка отправлена',
    'under_ai_review':   'Заявка на проверке',
    'ai_reviewed':       'Заявка проверена',
    'review':            'Заявка на дополнительной проверке',
    'waitlist':          'В листе ожидания',
    'case_assigned':     'Назначено дополнительное задание',
    'case_submitted':    'Дополнительное задание отправлено',
    'under_case_review': 'Задание проверяется',
    'committee_review':  'На рассмотрении комиссии',
    'final_review':      'Ожидает финального решения',
    'admit':             'Рекомендован к зачислению',
    'decline':           'Отклонён',
    'waitlist_final':    'В листе ожидания',
}

# Full labels for admin panel
STATUS_LABELS = {
    'submitted':         'Заявка отправлена',
    'under_ai_review':   'Идёт анализ заявки',
    'ai_reviewed':       'Анализ завершён',
    'review':            'Нужна дополнительная проверка',
    'waitlist':          'В листе ожидания / нужна верификация',
    'case_assigned':     'Назначен адаптивный кейс',
    'case_submitted':    'Решение кейса отправлено',
    'under_case_review': 'Идёт проверка кейса',
    'committee_review':  'На рассмотрении комиссии',
    'final_review':      'Ожидает финального решения комиссии',
    'admit':             'Рекомендован к зачислению',
    'decline':           'Отклонён',
    'waitlist_final':    'В листе ожидания',
}


# SQLite connection with WAL mode for concurrent reads
@contextmanager
def _conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA foreign_keys=ON')
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    """Create tables and seed default admin if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with _conn() as con:
        con.executescript('''
            CREATE TABLE IF NOT EXISTS admins (
                id        TEXT PRIMARY KEY,
                role      TEXT NOT NULL DEFAULT 'admin',
                full_name TEXT NOT NULL,
                email     TEXT NOT NULL UNIQUE,
                password  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS applicants (
                id            TEXT PRIMARY KEY,
                role          TEXT NOT NULL DEFAULT 'applicant',
                full_name     TEXT NOT NULL,
                phone         TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS applications (
                id           TEXT PRIMARY KEY,
                applicant_id TEXT NOT NULL,
                data         TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'submitted',
                created_at   TEXT NOT NULL,
                updated_at   TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                event     TEXT NOT NULL,
                data      TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS email_codes (
                email      TEXT PRIMARY KEY,
                code       TEXT NOT NULL,
                created_at TEXT NOT NULL,
                verified   INTEGER NOT NULL DEFAULT 0
            );
        ''')
        # Seed default admin
        existing = con.execute('SELECT id FROM admins WHERE id = ?', (DEFAULT_ADMIN['id'],)).fetchone()
        if not existing:
            con.execute(
                'INSERT INTO admins (id, role, full_name, email, password) VALUES (?,?,?,?,?)',
                (DEFAULT_ADMIN['id'], DEFAULT_ADMIN['role'],
                 DEFAULT_ADMIN['full_name'], DEFAULT_ADMIN['email'],
                 DEFAULT_ADMIN['password'])
            )


def now_iso() -> str:
    return datetime.utcnow().isoformat() + 'Z'


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode('utf-8')).hexdigest()


def status_event(status: str, note: str | None = None, actor: str = 'system') -> dict[str, Any]:
    label = APPLICANT_STATUS_LABELS.get(status, STATUS_LABELS.get(status, status))
    return {'status': status, 'label': label, 'note': note or '', 'at': now_iso(), 'actor': actor}


# Email verification

def generate_email_code(email: str) -> str:
    code = str(random.randint(100000, 999999))
    with _conn() as con:
        con.execute(
            'INSERT INTO email_codes (email, code, created_at, verified) VALUES (?,?,?,0) '
            'ON CONFLICT(email) DO UPDATE SET code=excluded.code, created_at=excluded.created_at, verified=0',
            (email.strip().lower(), code, now_iso())
        )
    return code


def verify_email_code(email: str, code: str) -> bool:
    with _conn() as con:
        row = con.execute('SELECT code FROM email_codes WHERE email = ?', (email.strip().lower(),)).fetchone()
        if row and row['code'] == code.strip():
            con.execute('UPDATE email_codes SET verified = 1 WHERE email = ?', (email.strip().lower(),))
            return True
    return False


def is_email_verified(email: str) -> bool:
    with _conn() as con:
        row = con.execute('SELECT verified FROM email_codes WHERE email = ?', (email.strip().lower(),)).fetchone()
        return bool(row and row['verified'])


# Admins

def find_admin_by_email(email: str) -> dict[str, Any] | None:
    with _conn() as con:
        row = con.execute('SELECT * FROM admins WHERE LOWER(email) = ?', (email.strip().lower(),)).fetchone()
        return dict(row) if row else None


# Applicants

def find_applicant_by_email(email: str) -> dict[str, Any] | None:
    with _conn() as con:
        row = con.execute('SELECT * FROM applicants WHERE LOWER(email) = ?', (email.strip().lower(),)).fetchone()
        return dict(row) if row else None


def create_applicant(full_name: str, phone: str, email: str, password: str) -> dict[str, Any]:
    normalized = email.strip().lower()
    if find_admin_by_email(normalized):
        raise ValueError('This email belongs to the admissions committee.')
    if find_applicant_by_email(normalized):
        raise ValueError('Applicant with this email already exists')
    applicant = {
        'id':        f'applicant-{uuid.uuid4().hex[:12]}',
        'role':      'applicant',
        'full_name': full_name.strip(),
        'phone':     phone.strip(),
        'email':     normalized,
        'created_at': now_iso(),
    }
    with _conn() as con:
        con.execute(
            'INSERT INTO applicants (id, role, full_name, phone, email, password_hash, created_at) VALUES (?,?,?,?,?,?,?)',
            (applicant['id'], applicant['role'], applicant['full_name'],
             applicant['phone'], applicant['email'], hash_password(password), applicant['created_at'])
        )
    return applicant


def authenticate(email: str, password: str, role: str | None = None) -> dict[str, Any] | None:
    email = email.strip().lower()
    admin = find_admin_by_email(email)
    applicant = find_applicant_by_email(email)

    if role in (None, '', 'auto'):
        if admin and admin.get('password') == password:
            return {k: v for k, v in admin.items() if k != 'password'}
        if applicant and applicant.get('password_hash') == hash_password(password):
            return {k: v for k, v in applicant.items() if k != 'password_hash'}
        return None

    if role == 'admin':
        if admin and admin.get('password') == password:
            return {k: v for k, v in admin.items() if k != 'password'}
        return None

    if role == 'applicant' and applicant and applicant.get('password_hash') == hash_password(password):
        return {k: v for k, v in applicant.items() if k != 'password_hash'}
    return None


# File uploads

def sanitize_filename(name: str) -> str:
    name = os.path.basename(name or 'file')
    safe = ''.join(c if c.isalnum() or c in '._-' else '_' for c in name)
    return safe[:120] or 'file'


def save_upload_file(application_id: str, field_name: str, upload_file) -> dict[str, Any]:
    folder = UPLOADS_DIR / application_id
    folder.mkdir(parents=True, exist_ok=True)
    original = sanitize_filename(upload_file.filename or field_name)
    target = folder / f'{field_name}_{original}'
    with target.open('wb') as f:
        shutil.copyfileobj(upload_file.file, f)
    return {
        'field_name':   field_name,
        'filename':     original,
        'path':         str(target),
        'size_bytes':   target.stat().st_size,
        'content_type': getattr(upload_file, 'content_type', None),
        'uploaded_at':  now_iso(),
    }


# Applications
# The full application record is stored as JSON in the `data` column.
# This keeps the schema simple while allowing flexible nested structures
# (files, ai_review, case_task, status_history, etc.)

def _deserialize(row: sqlite3.Row) -> dict[str, Any]:
    record = json.loads(row['data'])
    record['status']     = row['status']
    record['created_at'] = row['created_at']
    if row['updated_at']:
        record['updated_at'] = row['updated_at']
    return record


def _with_computed_fields(app: dict[str, Any]) -> dict[str, Any]:
    copied = dict(app)
    copied.setdefault('status_history', [])
    copied['status_label']          = STATUS_LABELS.get(copied.get('status', ''), copied.get('status', ''))
    copied['applicant_status_label'] = APPLICANT_STATUS_LABELS.get(copied.get('status', ''), copied.get('status', ''))
    copied['has_case']      = bool(copied.get('case_task'))
    copied['case_submitted'] = bool(copied.get('case_submission'))
    copied['is_locked']     = copied.get('status') not in ('draft', '')
    return copied


def add_application(record: dict[str, Any]) -> dict[str, Any]:
    record.setdefault('status_history', [status_event(record.get('status', 'submitted'), 'Заявка подана', actor='applicant')])
    with _conn() as con:
        con.execute(
            'INSERT INTO applications (id, applicant_id, data, status, created_at) VALUES (?,?,?,?,?)',
            (record['id'], record['applicant_id'], json.dumps(record, ensure_ascii=False),
             record.get('status', 'submitted'), record.get('created_at', now_iso()))
        )
        con.execute(
            'INSERT INTO audit_log (event, data, timestamp) VALUES (?,?,?)',
            ('application_submitted', json.dumps({'application_id': record['id'], 'applicant_id': record['applicant_id']}), now_iso())
        )
    return record


def get_application(application_id: str) -> dict[str, Any] | None:
    with _conn() as con:
        row = con.execute('SELECT * FROM applications WHERE id = ?', (application_id,)).fetchone()
        if not row:
            return None
        return _with_computed_fields(_deserialize(row))


def list_applications() -> list[dict[str, Any]]:
    with _conn() as con:
        rows = con.execute('SELECT * FROM applications ORDER BY created_at DESC').fetchall()
        return [_with_computed_fields(_deserialize(r)) for r in rows]


def list_applications_for_applicant(applicant_id: str) -> list[dict[str, Any]]:
    with _conn() as con:
        rows = con.execute('SELECT * FROM applications WHERE applicant_id = ?', (applicant_id,)).fetchall()
        return [_with_computed_fields(_deserialize(r)) for r in rows]


def update_application(
    application_id: str,
    updates: dict[str, Any],
    *,
    append_status: bool = False,
    status_note: str | None = None,
    actor: str = 'system',
) -> dict[str, Any]:
    with _conn() as con:
        row = con.execute('SELECT * FROM applications WHERE id = ?', (application_id,)).fetchone()
        if not row:
            raise KeyError(application_id)
        merged = {**_deserialize(row), **updates, 'updated_at': now_iso()}
        if append_status and updates.get('status'):
            history = list(merged.get('status_history') or [])
            history.append(status_event(updates['status'], status_note, actor=actor))
            merged['status_history'] = history
        con.execute(
            'UPDATE applications SET data = ?, status = ?, updated_at = ? WHERE id = ?',
            (json.dumps(merged, ensure_ascii=False), merged.get('status', row['status']), merged['updated_at'], application_id)
        )
    return _with_computed_fields(merged)


# Audit log

def add_audit_event(event: dict[str, Any]) -> None:
    with _conn() as con:
        con.execute(
            'INSERT INTO audit_log (event, data, timestamp) VALUES (?,?,?)',
            (event.get('event', 'event'), json.dumps(event, ensure_ascii=False), now_iso())
        )


def get_audit_log() -> list[dict[str, Any]]:
    with _conn() as con:
        rows = con.execute('SELECT data FROM audit_log ORDER BY id DESC LIMIT 500').fetchall()
        return [json.loads(r['data']) for r in rows]
