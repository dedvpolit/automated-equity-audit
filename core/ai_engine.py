from __future__ import annotations

import json
import math
import re
import os
import subprocess
import tempfile
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _get_ffmpeg_path() -> str | None:
    import shutil
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and Path(p).exists():
            return p
    except Exception:
        pass
    return None


def _setup_ffmpeg_env() -> bool:
    ffmpeg_path = _get_ffmpeg_path()
    if not ffmpeg_path:
        return False
    ffmpeg_path = str(Path(ffmpeg_path).resolve())
    ffmpeg_dir  = str(Path(ffmpeg_path).parent)
    current = os.environ.get("PATH", "")
    if ffmpeg_dir not in current:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + current
    os.environ["FFMPEG_BINARY"] = ffmpeg_path
    import shutil as _shutil
    _orig = _shutil.which
    def _patched(name, *args, **kwargs):
        if isinstance(name, str) and name.lower().startswith("ffmpeg"):
            return ffmpeg_path
        return _orig(name, *args, **kwargs)
    _shutil.which = _patched
    try:
        import whisper.audio as _wa
        _wa.which = _patched
    except Exception:
        pass
    return True


_ffmpeg_ready = _setup_ffmpeg_env()
_model_loaded = False  # set to True when Ollama model is confirmed available

GPT_MARKERS = [
    "furthermore", "moreover", "in conclusion", "it is worth noting",
    "it should be noted", "in summary", "to summarize", "in essence",
    "needless to say", "with that being said", "all things considered",
    "from a young age", "i have always been passionate",
    "this experience taught me", "i am committed to", "i am dedicated to",
    "in today's world", "going forward", "as society evolves",
    "it goes without saying", "on the other hand", "in light of this",
]

LEADERSHIP_GIVE_PATTERNS = [
    r"\b(without pay|for free|no compensation|unpaid|volunteered|pro bono)\b",
    r"\b(i taught|i mentored|i coached|i trained others|i tutored)\b",
    r"\b(gave back|give back|for others|for the community|not for myself)\b",
    r"\b(not for credit|not for a grade|not for money|not for recognition)\b",
    r"\b(others benefit|benefit of others|helping others|supporting others)\b",
]

# Instruction sent to the model at inference time.
# Must match the format used during fine-tuning (step1_prepare_video.py / step2_train.py).
INSTRUCTION = (
    "You are an interview evaluator for inVision U admissions committee. "
    "Official criteria: Motivation, Leadership potential, Creativity and structure. "
    "Return ONLY a valid JSON object with: motivation_score (0-100), "
    "leadership_score (0-100), creativity_score (0-100), overall_score (0-100), "
    "key_evidence (list), red_flags (list), committee_note (string)."
)

PROMPT = """\
### Instruction:
{instruction}

### Interview Answer:
{text}

### Analysis:
"""


def load_model() -> bool:
    """
    Try to connect to the Ollama model (invision-eval).
    Falls back to rule-based mode if Ollama is not available.
    No llama-cpp-python required.
    """
    global _model_loaded
    from core.adapters.ollama_adapter import ollama_available
    if ollama_available():
        _model_loaded = True
        logger.info("Ollama model available — neural mode active")
        return True
    logger.info("Ollama model not available — rule-based mode")
    _model_loaded = False
    return False


def get_status() -> dict:
    return {
        "ok":    True,
        "model": _model_loaded,
        "mode":  "neural_network" if _model_loaded else "rule_based",
    }


def _convert_to_wav(input_path: str) -> str | None:
    ffmpeg = _get_ffmpeg_path()
    if not ffmpeg:
        return None
    try:
        wav_fd = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        wav_path = wav_fd.name
        wav_fd.close()
    except Exception as e:
        logger.warning("Could not create temp WAV: %s", e)
        return None
    try:
        r = subprocess.run(
            [ffmpeg, "-i", input_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
             wav_path, "-y", "-loglevel", "error"],
            capture_output=True, timeout=300
        )
        if r.returncode == 0 and Path(wav_path).stat().st_size > 0:
            return wav_path
        logger.warning("ffmpeg failed (rc=%d): %s", r.returncode, r.stderr.decode(errors="replace")[:200])
        try:
            os.unlink(wav_path)
        except Exception:
            pass
    except Exception as e:
        logger.warning("ffmpeg error: %s", e)
    return None


def transcribe_audio(file_bytes: bytes, filename: str) -> dict:
    _setup_ffmpeg_env()
    try:
        import whisper
        import whisper.audio as _wa
        import numpy as np
    except ImportError:
        return {"error": "Whisper not installed. Run: pip install openai-whisper"}

    ffmpeg_bin = _get_ffmpeg_path()
    if ffmpeg_bin:
        if hasattr(_wa, "FFMPEG_BINARY"):
            _wa.FFMPEG_BINARY = ffmpeg_bin
        if hasattr(_wa, "ffmpeg"):
            _wa.ffmpeg = ffmpeg_bin

    suffix   = Path(filename).suffix.lower() or ".mp4"
    tmp_path = None
    wav_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        logger.info("Transcribing: %s (%d bytes)", filename, len(file_bytes))
        wav_path = _convert_to_wav(tmp_path)
        if not wav_path:
            return {"error": "ffmpeg not found or conversion failed. Install: winget install ffmpeg"}

        try:
            audio = _wa.load_audio(wav_path)
        except Exception:
            try:
                import wave, array as _arr
                with wave.open(wav_path, "rb") as wf:
                    frames     = wf.readframes(wf.getnframes())
                    n_channels = wf.getnchannels()
                    framerate  = wf.getframerate()
                raw   = _arr.array("h", frames)
                audio = np.array(raw, dtype=np.float32) / 32768.0
                if n_channels > 1:
                    audio = audio.reshape(-1, n_channels).mean(axis=1)
                if framerate != 16000:
                    new_len = int(len(audio) * 16000 / framerate)
                    audio   = np.interp(
                        np.linspace(0, len(audio) - 1, new_len),
                        np.arange(len(audio)), audio,
                    )
            except Exception as e2:
                return {"error": f"Could not read audio: {e2}"}

        model  = whisper.load_model("base")
        result = model.transcribe(audio, fp16=False)
        text   = result["text"].strip()
        lang   = result.get("language", "unknown")
        logger.info("Transcription done: %d words, lang=%s", len(text.split()), lang)
        return {"text": text, "language": lang, "word_count": len(text.split())}

    except FileNotFoundError as e:
        logger.error("Transcription FileNotFoundError: %s", e)
        return {"error": "ffmpeg not found. Install: winget install ffmpeg"}
    except Exception as e:
        logger.error("Transcription error: %s", e)
        return {"error": str(e)}
    finally:
        for path in [tmp_path, wav_path]:
            if path:
                try:
                    os.unlink(path)
                except Exception:
                    pass


def analyze(text: str) -> dict:
    """
    Analyze candidate text.
    Uses Ollama (our fine-tuned model) if available, otherwise falls back to rule-based scoring.
    """
    if _model_loaded:
        result = _ollama_analyze(text)
        if result:
            return result
    return _rule_based_analyze(text)


def _ollama_analyze(text: str) -> Optional[dict]:
    """Send text to the local Ollama model and parse the JSON response."""
    from core.adapters.ollama_adapter import ollama_analyze
    prompt_text = PROMPT.format(instruction=INSTRUCTION, text=text[:1500])
    try:
        result = ollama_analyze(prompt_text)
        if not result:
            return None

        required = ["motivation_score", "leadership_score", "creativity_score"]
        if not all(k in result for k in required):
            logger.warning("Ollama response missing required fields")
            return None

        for field in required:
            result[field] = max(0.0, min(100.0, float(result[field])))

        if "overall_score" not in result:
            result["overall_score"] = round(
                result["motivation_score"] * 0.35 +
                result["leadership_score"] * 0.35 +
                result["creativity_score"] * 0.30, 1
            )
        result["overall_score"] = max(0.0, min(100.0, float(result["overall_score"])))

        avg = (result["motivation_score"] + result["leadership_score"] + result["creativity_score"]) / 3
        result["authenticity_score"] = round(avg / 100, 3)
        result["status"]             = _auth_status(result["authenticity_score"])
        result["source"]             = "ollama_neural"
        result["word_count"]         = len(text.split())
        result["sentence_count"]     = len([s for s in re.split(r'[.!?]+', text) if s.strip()])
        result["marker_count"]       = sum(1 for m in GPT_MARKERS if m in text.lower())
        result.setdefault("key_evidence",   [])
        result.setdefault("red_flags",      [])
        result.setdefault("committee_note", "")
        return result

    except Exception as e:
        logger.warning("Ollama analysis failed: %s", e)
        return None


def _rule_based_analyze(text: str) -> dict:
    """
    Fallback scoring when Ollama is unavailable.
    Uses regex patterns and heuristics based on the inVision U rubric.
    """
    text  = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    sents = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    tl    = text.lower()

    lengths = [len(s.split()) for s in sents]
    mu      = sum(lengths) / max(1, len(lengths))
    var     = sum((x - mu) ** 2 for x in lengths) / max(1, len(lengths))
    b       = round(min(1.0, math.sqrt(var) / (mu + 1e-9) / 0.8), 3)
    wl      = re.findall(r'\b\w+\b', tl)
    t       = round(min(1.0, len(set(wl)) / max(1, len(wl)) / 0.7), 3)
    mc      = sum(1 for m in GPT_MARKERS if m in tl)
    s       = round(max(0.0, 1.0 - (mc / max(1, len(words) / 100)) * 0.4), 3)
    auth    = round(0.35 * b + 0.35 * t + 0.30 * s, 3)
    spec    = len(re.findall(r'\b\d+\b', text))

    mot_h = sum(len(re.findall(p, tl)) for p in [
        r"\b(because i saw|because i experienced|i witnessed|specifically)\b",
        r"\b(i want to solve|i want to build|i want to change|i want to fix)\b",
        r"\b(my region|my community|my village|back home)\b",
        r"\b(alumni|graduate|this specific program|not any university)\b",
    ])
    mot_l = sum(len(re.findall(p, tl)) for p in [
        r"\b(prestigious|great opportunity|excellent reputation)\b",
        r"\b(i have always been passionate|from a young age)\b",
        r"\b(achieve my goals|make a difference|bright future)\b",
    ])
    motivation_score = round(min(100, max(10, 50 + mot_h * 8 + spec * 3 - mot_l * 10)))

    lea_h = sum(len(re.findall(p, tl)) for p in [
        r"\b(i founded|i started|i created|i organized|i launched|i built)\b",
        r"\b(team of \d+|group of \d+|\d+ students|\d+ people)\b",
        r"\b(result|achieved|raised|grew|increased|won|placed)\b",
        r"\b(no one asked|without being asked|on my own initiative)\b",
    ])
    give_bonus = sum(len(re.findall(p, tl)) for p in LEADERSHIP_GIVE_PATTERNS)
    lea_l = sum(len(re.findall(p, tl)) for p in [
        r"\b(i have always been a leader|natural leader|born leader)\b",
        r"\b(leadership means|a good leader is)\b",
    ])
    leadership_score = round(min(100, max(10, 45 + lea_h * 9 + give_bonus * 6 - lea_l * 12)))

    cre_h = sum(len(re.findall(p, tl)) for p in [
        r"\b(unexpectedly|surprisingly|different approach|instead of)\b",
        r"\b(what most people|what others do|one thing nobody)\b",
    ])
    cre_l = sum(len(re.findall(p, tl)) for p in [
        r"\b(firstly|secondly|in conclusion|to summarize|furthermore)\b",
        r"\b(i will talk about|i want to share|i would like to say)\b",
    ])
    creativity_score = round(min(100, max(10, 50 + b * 25 + cre_h * 7 - cre_l * 8)))

    overall_score = round(motivation_score * 0.35 + leadership_score * 0.35 + creativity_score * 0.30, 1)

    evidence = []
    for m in re.finditer(r'\d+\s+\w+', text):
        c = m.group().strip()
        if len(c) > 4:
            evidence.append(c)
    for p in [r'(founded|started|organized|led|created|launched|built|taught|mentored)\s+\w+(\s+\w+)?']:
        for m in re.finditer(p, tl):
            evidence.append(m.group().strip())
    seen, uniq = set(), []
    for e in evidence:
        if e.lower() not in seen and len(e) > 4:
            seen.add(e.lower())
            uniq.append(e)
    evidence = uniq[:4]

    red_flags = []
    status = _auth_status(auth)
    if status == "likely_ai":
        red_flags.append("High probability of AI-generated text")
    if mc > 3:
        red_flags.append(f"{mc} generic AI phrases detected")
    if motivation_score < 40:
        red_flags.append("Generic motivation — no specific reason for inVision U")
    if leadership_score < 35:
        red_flags.append("Leadership claim without concrete example")
    if not evidence and leadership_score < 50:
        red_flags.append("No specific numbers or concrete details")

    if overall_score >= 70:
        ev   = evidence[0] if evidence else "specific personal details"
        note = f"Strong response. Evidence: {ev}. Motivation {motivation_score}/100, Leadership {leadership_score}/100, Creativity {creativity_score}/100."
    elif overall_score >= 50:
        weak = "motivation" if motivation_score < 50 else "leadership"
        note = f"Moderate response. Overall {overall_score}/100. Consider follow-up on {weak}."
    else:
        issues = "; ".join(red_flags[:2]) if red_flags else "vague responses"
        note   = f"Weak response. {issues}. Overall {overall_score}/100."

    return {
        "motivation_score":   motivation_score,
        "leadership_score":   leadership_score,
        "creativity_score":   creativity_score,
        "overall_score":      overall_score,
        "authenticity_score": auth,
        "burstiness":         b,
        "ttr":                t,
        "stylometry":         s,
        "status":             status,
        "marker_count":       mc,
        "key_evidence":       evidence,
        "red_flags":          red_flags[:3],
        "committee_note":     note,
        "source":             "rule_based",
        "word_count":         len(words),
        "sentence_count":     len(sents),
    }


def _auth_status(score: float) -> str:
    if score >= 0.65:
        return "likely_human"
    if score >= 0.45:
        return "review"
    return "likely_ai"
