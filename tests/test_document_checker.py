"""
tests/test_document_checker.py
================================
Tests for DocumentChecker — covers every real scenario the committee faces.
Run: python -m pytest tests/test_document_checker.py -v
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.document_checker import (
    DocumentChecker, CheckStatus,
    check_required_fields, check_language_scores, check_ent_score,
    check_video, check_essay_text, check_file, check_data_consistency,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_application(
    full_name="John Smith",
    email="john@example.com",
    program="Business & Technology",
    grad_year=2024,
    gpa=3.5,
    ielts=6.5,
    toefl=None,
    ent=105,
    video_path="interview.mp4",
    video_size=40 * 1024 * 1024,
    video_url=None,
    has_ielts_cert=True,
    has_transcript=True,
    has_id=True,
    has_ent_cert=True,
    essay="I am applying because two years ago I founded a tutoring program " * 10,
) -> dict:
    """Build a default complete valid application."""
    video = {}
    if video_url:
        video = {"url": video_url}
    elif video_path:
        video = {"filename": video_path, "size_bytes": video_size}

    def doc(filename, size=204800):
        return {"filename": filename, "size_bytes": size} if filename else {}

    return {
        "anonymized_id": "test_" + full_name.replace(" ", "_").lower(),
        "profile": {
            "full_name":       full_name,
            "email":           email,
            "program":         program,
            "graduation_year": grad_year,
            "gpa":             gpa,
            "ielts_score":     ielts,
            "toefl_score":     toefl,
            "ent_score":       ent,
        },
        "documents": {
            "ielts_certificate": doc("ielts.pdf")       if has_ielts_cert else {},
            "transcript":        doc("transcript.pdf")  if has_transcript else {},
            "id_document":       doc("passport.jpg")    if has_id else {},
            "ent_certificate":   doc("ent.pdf")         if has_ent_cert else {},
        },
        "video": video,
        "essay": essay,
    }


checker = DocumentChecker()


# ---------------------------------------------------------------------------
# Happy path — complete valid application
# ---------------------------------------------------------------------------

class TestCompleteApplication:

    def test_full_pass(self):
        """A complete, valid application should have overall PASS."""
        app    = make_application()
        report = checker.check(app)
        assert report.overall_status == CheckStatus.PASS, (
            f"Expected PASS but got {report.overall_status}. "
            f"Items: {[(i.name, i.status, i.message) for i in report.items if i.status != CheckStatus.PASS]}"
        )

    def test_summary_text_on_pass(self):
        report = checker.check(make_application())
        assert "passed" in report.summary.lower()

    def test_all_required_items_present(self):
        """Check all expected check categories appear in report."""
        report = checker.check(make_application())
        names  = [i.name for i in report.items]
        assert any("Video" in n for n in names)
        assert any("IELTS" in n or "Language" in n for n in names)
        assert any("essay" in n.lower() or "Essay" in n for n in names)
        assert any("ENT" in n for n in names)


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------

class TestRequiredFields:

    def test_missing_full_name(self):
        app    = make_application(full_name="")
        report = checker.check(app)
        fails  = [i for i in report.items if i.status == CheckStatus.FAIL]
        assert any("name" in i.name.lower() for i in fails)

    def test_missing_email(self):
        app    = make_application(email="")
        report = checker.check(app)
        fails  = [i for i in report.items if i.status == CheckStatus.FAIL]
        assert any("email" in i.name.lower() for i in fails)

    def test_bad_email_format(self):
        app    = make_application(email="notanemail")
        report = checker.check(app)
        warns  = [i for i in report.items if i.status == CheckStatus.WARN]
        assert any("email" in i.name.lower() for i in warns)

    def test_valid_email_passes(self):
        items = check_required_fields({"full_name": "A", "email": "a@b.com",
                                       "program": "P", "graduation_year": 2024})
        email_item = next(i for i in items if "email" in i.name.lower()
                          and "format" not in i.name.lower())
        assert email_item.status == CheckStatus.PASS


# ---------------------------------------------------------------------------
# Language scores
# ---------------------------------------------------------------------------

class TestLanguageScores:

    def test_no_scores_at_all(self):
        app = make_application(ielts=None, toefl=None)
        app["profile"].pop("ielts_score", None)
        app["profile"].pop("toefl_score", None)
        report = checker.check(app)
        assert report.overall_status == CheckStatus.FAIL
        fails = [i for i in report.items if i.status == CheckStatus.FAIL]
        assert any("language" in i.name.lower() or "ielts" in i.name.lower()
                   for i in fails)

    def test_ielts_below_minimum(self):
        items = check_language_scores({"ielts_score": 4.5})
        assert items[0].status == CheckStatus.FAIL
        assert "minimum" in items[0].message.lower() or "below" in items[0].message.lower()

    def test_ielts_at_minimum(self):
        # 5.5 is the passing threshold — should be WARN not FAIL
        items = check_language_scores({"ielts_score": 5.5})
        assert items[0].status == CheckStatus.WARN

    def test_ielts_strong(self):
        items = check_language_scores({"ielts_score": 7.0})
        assert items[0].status == CheckStatus.PASS

    def test_ielts_9_0(self):
        items = check_language_scores({"ielts_score": 9.0})
        assert items[0].status == CheckStatus.PASS
        assert "9.0" in items[0].value

    def test_toefl_below_minimum(self):
        items = check_language_scores({"toefl_score": 40})
        assert items[0].status == CheckStatus.FAIL

    def test_toefl_passing(self):
        items = check_language_scores({"toefl_score": 90})
        assert items[0].status == CheckStatus.PASS

    def test_invalid_ielts_string(self):
        items = check_language_scores({"ielts_score": "good"})
        assert items[0].status == CheckStatus.FAIL


# ---------------------------------------------------------------------------
# ENT score
# ---------------------------------------------------------------------------

class TestENTScore:

    def test_no_ent_is_warn_not_fail(self):
        """ENT can be submitted later — missing should be WARN not FAIL."""
        items = check_ent_score({})
        assert items[0].status == CheckStatus.WARN

    def test_ent_below_minimum(self):
        items = check_ent_score({"ent_score": 30})
        assert items[0].status == CheckStatus.FAIL

    def test_ent_passing(self):
        items = check_ent_score({"ent_score": 105})
        assert items[0].status == CheckStatus.PASS

    def test_ent_low_but_passing(self):
        # Between ENT_MIN_PASS (50) and ENT_MIN_GOOD (90) = WARN
        items = check_ent_score({"ent_score": 70})
        assert items[0].status == CheckStatus.WARN


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------

class TestVideo:

    def test_no_video_is_fail(self):
        item = check_video({})
        assert item.status == CheckStatus.FAIL

    def test_external_link_is_warn(self):
        """External Drive/YouTube links might expire — should be WARN."""
        item = check_video({"url": "https://drive.google.com/file/xyz"})
        assert item.status == CheckStatus.WARN
        assert "expire" in item.detail.lower() or "external" in item.detail.lower()

    def test_valid_mp4_upload(self):
        item = check_video({
            "filename":   "interview.mp4",
            "size_bytes": 50 * 1024 * 1024,  # 50MB
        })
        assert item.status == CheckStatus.PASS

    def test_wrong_video_format(self):
        item = check_video({"filename": "interview.docx", "size_bytes": 1024})
        assert item.status == CheckStatus.FAIL

    def test_empty_video_file(self):
        item = check_video({"filename": "interview.mp4", "size_bytes": 0})
        assert item.status == CheckStatus.FAIL

    def test_very_large_video_is_warn(self):
        item = check_video({
            "filename":   "interview.mp4",
            "size_bytes": 600 * 1024 * 1024,  # 600MB — over limit
        })
        assert item.status == CheckStatus.WARN


# ---------------------------------------------------------------------------
# Essay
# ---------------------------------------------------------------------------

class TestEssay:

    def test_empty_essay(self):
        item = check_essay_text("")
        assert item.status == CheckStatus.FAIL

    def test_too_short_essay(self):
        item = check_essay_text("I want to apply." * 3)
        assert item.status == CheckStatus.FAIL
        assert "short" in item.message.lower()

    def test_good_essay(self):
        essay = "I am applying because " + "meaningful content here " * 30
        item  = check_essay_text(essay)
        assert item.status == CheckStatus.PASS

    def test_essay_word_count_in_value(self):
        essay = "word " * 200
        item  = check_essay_text(essay)
        assert "200" in item.value


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class TestDocuments:

    def test_missing_required_document(self):
        item = check_file({}, "IELTS Certificate", required=True)
        assert item.status == CheckStatus.FAIL

    def test_missing_optional_document(self):
        item = check_file({}, "ENT Certificate", required=False)
        assert item.status == CheckStatus.WARN

    def test_wrong_extension(self):
        item = check_file(
            {"filename": "cert.exe", "size_bytes": 1024},
            "IELTS Certificate",
        )
        assert item.status == CheckStatus.FAIL

    def test_valid_pdf(self):
        item = check_file(
            {"filename": "ielts.pdf", "size_bytes": 204800},
            "IELTS Certificate",
        )
        assert item.status == CheckStatus.PASS

    def test_valid_jpg(self):
        item = check_file(
            {"filename": "passport.jpg", "size_bytes": 153600},
            "ID Document",
        )
        assert item.status == CheckStatus.PASS


# ---------------------------------------------------------------------------
# Data consistency
# ---------------------------------------------------------------------------

class TestDataConsistency:

    def test_future_graduation_year(self):
        items = check_data_consistency({"graduation_year": 2050})
        warn = next((i for i in items if "graduation" in i.name.lower()), None)
        assert warn is not None
        assert warn.status == CheckStatus.WARN

    def test_valid_graduation_year(self):
        items = check_data_consistency({"graduation_year": 2023})
        grad  = next((i for i in items if "graduation" in i.name.lower()), None)
        assert grad.status == CheckStatus.PASS

    def test_gpa_out_of_range(self):
        items = check_data_consistency({"gpa": 5.0})
        gpa   = next((i for i in items if "gpa" in i.name.lower()), None)
        assert gpa is not None
        assert gpa.status == CheckStatus.WARN

    def test_gpa_valid(self):
        items = check_data_consistency({"gpa": 3.7})
        gpa   = next((i for i in items if "gpa" in i.name.lower()), None)
        assert gpa.status == CheckStatus.PASS


# ---------------------------------------------------------------------------
# Integration — realistic scenarios
# ---------------------------------------------------------------------------

class TestRealisticScenarios:

    def test_strong_candidate_all_pass(self):
        """Top candidate: IELTS 7.5, ENT 120, all docs, good video."""
        app    = make_application(ielts=7.5, ent=120)
        report = checker.check(app)
        assert report.overall_status == CheckStatus.PASS
        assert report.fail_count == 0

    def test_strong_candidate_missing_ent(self):
        """Strong candidate but ENT not yet submitted — warn not fail."""
        app = make_application(ielts=7.0, ent=None)
        app["profile"].pop("ent_score", None)
        app["documents"]["ent_certificate"] = {}
        report = checker.check(app)
        # Should be WARN (missing ENT) but not FAIL
        assert report.overall_status in (CheckStatus.WARN, CheckStatus.PASS)
        assert report.fail_count == 0

    def test_broken_video_link(self):
        """Candidate submitted Google Drive link instead of upload."""
        app = make_application(
            video_path=None,
            video_url="https://drive.google.com/file/d/abc123/view"
        )
        report = checker.check(app)
        video_item = next(i for i in report.items if "video" in i.name.lower())
        assert video_item.status == CheckStatus.WARN
        assert report.overall_status == CheckStatus.WARN

    def test_missing_multiple_docs(self):
        """Incomplete application — missing transcript and ID."""
        app = make_application(has_transcript=False, has_id=False)
        report = checker.check(app)
        assert report.overall_status == CheckStatus.FAIL
        assert report.fail_count >= 2

    def test_ielts_too_low(self):
        """IELTS 4.0 — below minimum, should be FAIL."""
        app    = make_application(ielts=4.0)
        report = checker.check(app)
        assert report.overall_status == CheckStatus.FAIL

    def test_batch_check_sorted(self):
        """Batch check returns FAIL first, then WARN, then PASS."""
        apps = [
            make_application(full_name="Good Student", ielts=7.0),
            make_application(full_name="No Video", video_path=None, video_url=None),
            make_application(full_name="Drive Link",  video_path=None,
                             video_url="https://drive.google.com/xyz"),
        ]
        reports = checker.check_batch(apps)
        statuses = [r.overall_status for r in reports]
        # FAIL should come before PASS
        fail_idx = statuses.index(CheckStatus.FAIL) if CheckStatus.FAIL in statuses else -1
        pass_idx = statuses.index(CheckStatus.PASS) if CheckStatus.PASS in statuses else 999
        assert fail_idx < pass_idx

    def test_summary_stats(self):
        """Summary stats include time_saved estimate."""
        apps    = [make_application(ielts=7.0) for _ in range(10)]
        reports = checker.check_batch(apps)
        stats   = checker.summary_stats(reports)
        assert stats["total"] == 10
        assert stats["time_saved_minutes"] == 350  # 10 × 35 min
        assert "pass_rate" in stats

    def test_to_dict_complete(self):
        """to_dict() returns all expected keys for API response."""
        app    = make_application()
        report = checker.check(app)
        d      = report.to_dict()
        assert "overall_status" in d
        assert "summary"        in d
        assert "fail_count"     in d
        assert "warn_count"     in d
        assert "items"          in d
        assert len(d["items"])  > 0
        for item in d["items"]:
            assert "name"    in item
            assert "status"  in item
            assert "message" in item


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
