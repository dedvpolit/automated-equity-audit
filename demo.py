"""
demo.py
========
Quick demo of the inVision U scoring system.
Runs without a browser — shows the full pipeline output in terminal.

Usage:
    python demo.py

No GPU or trained model needed — uses rule-based mode.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import ai_engine
from core.document_checker import DocumentChecker

print()
print("=" * 60)
print("  inVision U — Admissions AI Demo")
print("  Decentrathon 5.0 · AI inDrive Track")
print("=" * 60)

# Load AI model (falls back to rule-based if not trained yet)
print()
print("[1/4] Loading AI engine...")
model_ok = ai_engine.load_model()
status   = ai_engine.get_status()
print(f"  Mode: {status['mode']}")

# ── Demo candidate 1: Strong (give > take leader) ──────────────────────

print()
print("[2/4] Analyzing strong candidate interview...")
strong_answer = """
I'm applying because of something that happened in my village two years ago.
Our only clinic lost a patient file and she waited four hours for a simple
follow-up appointment. That night I went home and started mapping our
clinic's paper records into a spreadsheet — nobody asked me to.
Over the next six months, working every Saturday with a team of 3 volunteers
I recruited myself, we digitized 2,400 records. Wait times dropped by 52%.
The clinic director offered to pay us, but we said no — it wasn't about money.
That specific experience is why I need inVision U's systems design track.
I want to build tools that work for clinics like ours, not just city hospitals.
"""

r1 = ai_engine.analyze(strong_answer)
print(f"  Motivation:  {r1['motivation_score']}/100")
print(f"  Leadership:  {r1['leadership_score']}/100  ← give>take signals detected")
print(f"  Creativity:  {r1['creativity_score']}/100")
print(f"  Overall:     {r1['overall_score']}/100")
print(f"  Status:      {r1['status']}")
print(f"  GPT markers: {r1['marker_count']}")
print(f"  Evidence:    {r1['key_evidence']}")

# ── Demo candidate 2: Weak (AI-written) ────────────────────────────────

print()
print("[3/4] Analyzing weak (AI-written) candidate interview...")
weak_answer = """
Throughout my academic journey, I have always been passionate about making
a positive impact on my community. From a young age, I recognized the
importance of education and dedicated myself to pursuing excellence in all
my endeavors. Furthermore, my involvement in various extracurricular
activities has shaped me into a well-rounded individual. Moreover, my
leadership experiences have taught me the value of collaboration and teamwork.
It is worth noting that I have always been committed to bringing my unique
perspective. In conclusion, I am dedicated to this prestigious institution.
"""

r2 = ai_engine.analyze(weak_answer)
print(f"  Motivation:  {r2['motivation_score']}/100")
print(f"  Leadership:  {r2['leadership_score']}/100")
print(f"  Overall:     {r2['overall_score']}/100")
print(f"  Status:      {r2['status']}  ← AI-written detected")
print(f"  GPT markers: {r2['marker_count']}")
print(f"  Red flags:   {r2['red_flags']}")

# ── Demo document check ─────────────────────────────────────────────────

print()
print("[4/4] Document check demo...")
checker = DocumentChecker()

complete_app = {
    "anonymized_id": "demo_strong_001",
    "profile": {
        "full_name":       "Demo Candidate",
        "email":           "candidate@example.com",
        "program":         "Systems Design",
        "graduation_year": 2024,
        "gpa":             3.7,
        "ielts_score":     7.0,
        "ent_score":       110,
    },
    "documents": {
        "ielts_certificate": {"filename": "ielts.pdf",      "size_bytes": 204800},
        "transcript":        {"filename": "transcript.pdf", "size_bytes": 512000},
        "id_document":       {"filename": "passport.jpg",   "size_bytes": 102400},
        "ent_certificate":   {"filename": "ent.pdf",        "size_bytes": 153600},
    },
    "video": {"filename": "interview.mp4", "size_bytes": 48 * 1024 * 1024},
    "essay": strong_answer,
}

report = checker.check(complete_app)
print(f"  Overall: {report.overall_status.value.upper()}")
print(f"  Pass: {report.pass_count}  Warn: {report.warn_count}  Fail: {report.fail_count}")
print(f"  Summary: {report.summary}")

# ── Full pipeline (if pydantic available) ──────────────────────────────

print()
try:
    from models.candidate import (
        PublicProfile, AcademicRecord, Activity, EssaySubmission,
        ActivityType, AchievementLevel, SchoolTier,
    )
    from core.pipeline import build_production_pipeline
    import uuid
    from datetime import date

    print("[5/5] Running full scoring pipeline...")

    profile = PublicProfile(
        anonymized_id  = "demo_strong_001",
        application_id = uuid.uuid4(),
        submitted_at   = date.today(),
        academic = AcademicRecord(
            gpa=3.7, school_tier=SchoolTier.RURAL_UNDERFUNDED,
            graduation_year=2024, is_first_generation=True,
        ),
        activities = [
            Activity(
                type=ActivityType.LEADERSHIP, title="Free clinic records digitization",
                description="Digitized 2400 patient records with volunteer team",
                duration_months=6, level=AchievementLevel.REGIONAL,
                role="Founder", year_started=2022, is_founder=True,
            )
        ],
        essays = [EssaySubmission(prompt_id="Q3", text=strong_answer)],
    )

    pipeline = build_production_pipeline(enable_llm=False)
    result   = pipeline.run_sync(profile)

    print(f"  Total score:     {result.total_score:.1f}/100")
    print(f"  Recommendation:  {result.recommendation}")
    print(f"  Top strengths:   {result.top_strengths}")
    print(f"  Bias check:      {'passed' if result.bias_check_passed else 'review needed'}")
    print()
    print("  Factor breakdown:")
    for f in result.factor_scores:
        if f.weight > 0:
            bar = "█" * int(f.raw_score / 5)
            print(f"    {f.factor_name:<20} {bar:<20} {f.raw_score:.0f} raw / {f.weighted_score:.1f} wtd")

except ImportError:
    print("[5/5] Skipping pipeline demo (pydantic not installed)")
    print("  Run: pip install -r requirements.txt")

print()
print("=" * 60)
print("  Demo complete.")
print()
print("  To start the full system:")
print("    pip install -r requirements.txt")
print("    uvicorn api.main:app --reload --port 8000")
print("    # Then open dashboard.html in browser")
print()
print("  To train the AI model (needs RTX 4060+):")
print("    python step1_prepare_video.py")
print("    python step2_train.py")
print("=" * 60)
print()
