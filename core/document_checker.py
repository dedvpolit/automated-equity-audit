from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


IELTS_MIN_PASS   = 5.5
IELTS_MIN_STRONG = 6.5
TOEFL_MIN_PASS   = 46
TOEFL_MIN_STRONG = 79
ENT_MIN_PASS     = 50
ENT_MIN_GOOD     = 90
MAX_VIDEO_MB     = 500
MAX_DOC_MB       = 20
MIN_ESSAY_WORDS  = 80
MAX_ESSAY_WORDS  = 10_000

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".m4a"}
DOC_EXTENSIONS   = {".pdf", ".jpg", ".jpeg", ".png", ".doc", ".docx"}


class CheckStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class CheckItem:
    name:    str
    status:  CheckStatus
    message: str
    detail:  str = ""
    value:   str = ""


@dataclass
class CheckReport:
    anonymized_id: str
    items:         list[CheckItem] = field(default_factory=list)

    @property
    def overall_status(self) -> CheckStatus:
        statuses = {i.status for i in self.items}
        if CheckStatus.FAIL in statuses:
            return CheckStatus.FAIL
        if CheckStatus.WARN in statuses:
            return CheckStatus.WARN
        return CheckStatus.PASS

    @property
    def fail_count(self) -> int:
        return sum(1 for i in self.items if i.status == CheckStatus.FAIL)

    @property
    def warn_count(self) -> int:
        return sum(1 for i in self.items if i.status == CheckStatus.WARN)

    @property
    def pass_count(self) -> int:
        return sum(1 for i in self.items if i.status == CheckStatus.PASS)

    @property
    def summary(self) -> str:
        total = len(self.items)
        if self.overall_status == CheckStatus.PASS:
            return f"All {total} checks passed."
        if self.overall_status == CheckStatus.WARN:
            return f"{self.warn_count} warning(s), {self.pass_count} passed."
        return f"{self.fail_count} critical issue(s), {self.warn_count} warning(s)."

    def to_dict(self) -> dict:
        return {
            "anonymized_id":  self.anonymized_id,
            "overall_status": self.overall_status.value,
            "summary":        self.summary,
            "fail_count":     self.fail_count,
            "warn_count":     self.warn_count,
            "pass_count":     self.pass_count,
            "items": [
                {"name": i.name, "status": i.status.value,
                 "message": i.message, "detail": i.detail, "value": i.value}
                for i in self.items
            ],
        }


def check_required_fields(profile: dict) -> list[CheckItem]:
    items = []
    for key, label in [("full_name", "Full name"), ("email", "Email address"),
                        ("program", "Chosen program"), ("graduation_year", "Graduation year")]:
        value = profile.get(key, "")
        if not value or str(value).strip() == "":
            items.append(CheckItem(f"Required field: {label}", CheckStatus.FAIL, "Missing",
                                   detail=f"'{key}' is empty."))
        else:
            items.append(CheckItem(f"Required field: {label}", CheckStatus.PASS, "Present",
                                   value=str(value)[:50]))

    email = profile.get("email", "")
    if email and not re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email):
        items.append(CheckItem("Email format", CheckStatus.WARN, "Invalid format", value=email))

    return items


def check_language_scores(profile: dict) -> list[CheckItem]:
    items = []
    ielts = profile.get("ielts_score")
    toefl = profile.get("toefl_score")

    if ielts is None and toefl is None:
        return [CheckItem("Language score", CheckStatus.FAIL, "Missing",
                          detail="IELTS or TOEFL required.")]

    if ielts is not None:
        try:
            score = float(ielts)
        except (ValueError, TypeError):
            return [CheckItem("IELTS score", CheckStatus.FAIL, "Invalid value", value=str(ielts))]

        if score < IELTS_MIN_PASS:
            items.append(CheckItem("IELTS score", CheckStatus.FAIL,
                                   f"Below minimum ({IELTS_MIN_PASS})", value=f"IELTS {score}"))
        elif score < IELTS_MIN_STRONG:
            items.append(CheckItem("IELTS score", CheckStatus.WARN,
                                   f"Passes minimum, below {IELTS_MIN_STRONG}", value=f"IELTS {score}"))
        else:
            items.append(CheckItem("IELTS score", CheckStatus.PASS, "Meets requirements",
                                   value=f"IELTS {score}"))

    if toefl is not None:
        try:
            score = int(toefl)
        except (ValueError, TypeError):
            return [CheckItem("TOEFL score", CheckStatus.FAIL, "Invalid value", value=str(toefl))]

        if score < TOEFL_MIN_PASS:
            items.append(CheckItem("TOEFL score", CheckStatus.FAIL,
                                   f"Below minimum ({TOEFL_MIN_PASS})", value=f"TOEFL {score}"))
        elif score < TOEFL_MIN_STRONG:
            items.append(CheckItem("TOEFL score", CheckStatus.WARN,
                                   "Passes minimum, below strong threshold", value=f"TOEFL {score}"))
        else:
            items.append(CheckItem("TOEFL score", CheckStatus.PASS, "Meets requirements",
                                   value=f"TOEFL {score}"))

    return items


def check_ent_score(profile: dict) -> list[CheckItem]:
    ent = profile.get("ent_score")
    if ent is None:
        return [CheckItem("ENT score", CheckStatus.WARN, "Not provided",
                          detail="Can be submitted later per inVision U policy.")]
    try:
        score = int(ent)
    except (ValueError, TypeError):
        return [CheckItem("ENT score", CheckStatus.FAIL, "Invalid value", value=str(ent))]

    if score < ENT_MIN_PASS:
        return [CheckItem("ENT score", CheckStatus.FAIL, f"Below minimum ({ENT_MIN_PASS})",
                          value=f"ENT {score}")]
    if score < ENT_MIN_GOOD:
        return [CheckItem("ENT score", CheckStatus.WARN, "Low but passing", value=f"ENT {score}")]
    return [CheckItem("ENT score", CheckStatus.PASS, "Meets requirements", value=f"ENT {score}")]


def check_file(file_info: dict, file_label: str, required: bool = True,
               allowed_extensions: Optional[set] = None, max_mb: float = MAX_DOC_MB) -> CheckItem:
    if allowed_extensions is None:
        allowed_extensions = DOC_EXTENSIONS

    if not file_info:
        return CheckItem(file_label,
                         CheckStatus.FAIL if required else CheckStatus.WARN,
                         "Not uploaded" if required else "Not provided (optional)")

    filename = file_info.get("filename", "")
    size_mb  = file_info.get("size_bytes", 0) / (1024 * 1024)
    filepath = file_info.get("path", "")
    ext      = Path(filename).suffix.lower() if filename else ""

    if ext not in allowed_extensions:
        return CheckItem(file_label, CheckStatus.FAIL, f"Wrong format ({ext or 'unknown'})",
                         value=filename)
    if size_mb < 0.001:
        return CheckItem(file_label, CheckStatus.FAIL, "File is empty", value=filename)
    if size_mb > max_mb:
        return CheckItem(file_label, CheckStatus.WARN, f"Large file ({size_mb:.0f}MB)",
                         value=f"{filename} ({size_mb:.1f}MB)")

    if filepath and Path(filepath).exists():
        readable, reason = _check_file_readable(filepath, ext)
        if not readable:
            return CheckItem(file_label, CheckStatus.FAIL, "File may be corrupted",
                             detail=reason, value=filename)

    return CheckItem(file_label, CheckStatus.PASS, "OK", value=f"{filename} ({size_mb:.1f}MB)")


def _check_file_readable(filepath: str, ext: str) -> tuple[bool, str]:
    magic = {
        ".pdf":           b"%PDF",
        ".jpg":           b"\xff\xd8\xff",
        ".jpeg":          b"\xff\xd8\xff",
        ".png":           b"\x89PNG",
        ".docx":          b"PK",
        ".xlsx":          b"PK",
    }
    try:
        with open(filepath, "rb") as f:
            header = f.read(8)
        if not header:
            return False, "empty file"
        expected = magic.get(ext)
        if expected and not header.startswith(expected):
            return False, f"invalid {ext} header"
        return True, ""
    except PermissionError:
        return False, "permission denied"
    except OSError as e:
        return False, str(e)


def check_video(video_info: dict) -> CheckItem:
    if not video_info:
        return CheckItem("Video interview", CheckStatus.FAIL, "Not uploaded",
                         detail="Direct upload required — external links may expire.")

    url = video_info.get("url", "")
    if url and not video_info.get("path"):
        return CheckItem("Video interview", CheckStatus.WARN, "External link (may expire)",
                         detail=f"Verify access now: {url[:80]}", value=url[:80])

    return check_file(video_info, "Video interview", required=True,
                      allowed_extensions=VIDEO_EXTENSIONS, max_mb=MAX_VIDEO_MB)


def check_essay_text(essay_text: str) -> CheckItem:
    if not essay_text or not essay_text.strip():
        return CheckItem("Personal essay", CheckStatus.FAIL, "Empty")
    words = len(essay_text.split())
    if words < MIN_ESSAY_WORDS:
        return CheckItem("Personal essay", CheckStatus.FAIL, f"Too short ({words} words)",
                         value=f"{words} words")
    if words > MAX_ESSAY_WORDS:
        return CheckItem("Personal essay", CheckStatus.WARN, f"Very long ({words} words)",
                         value=f"{words} words")
    return CheckItem("Personal essay", CheckStatus.PASS, f"Present ({words} words)",
                     value=f"{words} words")


def check_data_consistency(profile: dict) -> list[CheckItem]:
    import datetime
    items = []

    grad_year = profile.get("graduation_year")
    if grad_year:
        try:
            year = int(grad_year)
            now  = datetime.datetime.now().year
            if year > now + 1:
                items.append(CheckItem("Graduation year", CheckStatus.WARN,
                                       f"Future year ({year})", value=str(year)))
            elif year < 2010:
                items.append(CheckItem("Graduation year", CheckStatus.WARN,
                                       f"Unusual year ({year})", value=str(year)))
            else:
                items.append(CheckItem("Graduation year", CheckStatus.PASS, "Valid",
                                       value=str(year)))
        except (ValueError, TypeError):
            items.append(CheckItem("Graduation year", CheckStatus.FAIL, "Invalid value",
                                   value=str(grad_year)))

    gpa = profile.get("gpa")
    if gpa is not None:
        try:
            v = float(gpa)
            if v < 0 or v > 4.0:
                items.append(CheckItem("GPA", CheckStatus.WARN, f"Unusual value ({v})",
                                       detail="Expected 0.0 - 4.0.", value=str(v)))
            else:
                items.append(CheckItem("GPA", CheckStatus.PASS, "Valid", value=f"{v:.2f}/4.0"))
        except (ValueError, TypeError):
            items.append(CheckItem("GPA", CheckStatus.WARN, "Non-numeric value", value=str(gpa)))

    return items


class DocumentChecker:
    def check(self, application: dict) -> CheckReport:
        anon_id = application.get("anonymized_id", "unknown")
        profile = application.get("profile", {})
        docs    = application.get("documents", {})
        video   = application.get("video", {})
        essay   = application.get("essay", "")

        report = CheckReport(anonymized_id=anon_id)
        report.items.extend(check_required_fields(profile))
        report.items.extend(check_language_scores(profile))
        report.items.extend(check_ent_score(profile))
        report.items.append(check_video(video))
        report.items.append(check_file(
            docs.get("ielts_certificate") or docs.get("toefl_certificate"),
            "Language certificate (IELTS/TOEFL)", required=True,
        ))
        report.items.append(check_file(docs.get("transcript"), "Academic transcript", required=True))
        report.items.append(check_file(docs.get("id_document"), "ID document", required=True))
        report.items.append(check_file(docs.get("ent_certificate"), "ENT certificate", required=False))
        report.items.append(check_essay_text(essay))
        report.items.extend(check_data_consistency(profile))
        return report

    def check_batch(self, applications: list[dict]) -> list[CheckReport]:
        order   = {CheckStatus.FAIL: 0, CheckStatus.WARN: 1, CheckStatus.PASS: 2}
        reports = [self.check(app) for app in applications]
        return sorted(reports, key=lambda r: order[r.overall_status])

    def summary_stats(self, reports: list[CheckReport]) -> dict:
        total     = len(reports)
        by_status = {s.value: 0 for s in CheckStatus}
        for r in reports:
            by_status[r.overall_status.value] += 1
        return {
            "total":              total,
            "pass":               by_status["pass"],
            "warn":               by_status["warn"],
            "fail":               by_status["fail"],
            "pass_rate":          round(by_status["pass"] / total * 100, 1) if total else 0,
            "needs_attention":    by_status["fail"] + by_status["warn"],
            "time_saved_minutes": total * 35,
        }
