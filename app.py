"""SmartHealth: offline-first clinical support for Nigerian communities.

Flow of a patient encounter:
    translation -> triage -> diagnosis -> referral

Pipeline for intake:
    Whisper (Groq) transcribes  ->  Qwen translates (TRANSLATION_MODEL)  ->  DeepSeek analyzes (TC / vitals / dialect)

v5 CHW single-page app (templates/chw_app.html, served at /chw-app) talks to these routes. Every stage can run on
its own: triage and diagnosis work without a patient (nothing is stored), and /api/save_encounter writes any
stage, or the whole visit, to a patient's record when the worker is done. /api/referral now accepts the same
clinical fields, so a referral always carries the visit's translation, vitals, triage and diagnosis with it.

Treatment is a separate step: /api/diagnosis only suggests possible causes. Medicines, advice and danger signs come
from /api/treatment_plan, which the app calls after the worker taps "Treat Here".
"""
import base64
import hmac
import io
import json
import logging
import math
import os
import random
import requests
import re
import secrets
import string
import tempfile
import time
import traceback
from collections import Counter, OrderedDict
from datetime import datetime, timedelta, timezone
from functools import wraps

import qrcode
from dotenv import load_dotenv
from flask import (Flask, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)
from flask_sqlalchemy import SQLAlchemy
from groq import Groq
from gtts import gTTS
from openai import OpenAI
from sqlalchemy import func, inspect as sa_inspect, text as sql_text
from sqlalchemy.exc import IntegrityError
from flask.sessions import SecureCookieSessionInterface
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

# ==========================================
# 1. APP CONFIGURATION
# ==========================================
load_dotenv()
DEBUG = os.getenv("FLASK_DEBUG") == "1"

logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("smarthealth")

app = Flask(__name__)


def database_url():
    """DATABASE_URL as given by the host, made SQLAlchemy-ready."""
    url = (os.getenv("DATABASE_URL") or "sqlite:////tmp/smarthealth.db").strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg2://" + url[len(prefix):]
    return url


def load_secret_key():
    """Stable signing key shared across workers."""
    key = os.getenv("SECRET_KEY")
    if key:
        return key
    path = os.path.join(tempfile.gettempdir(), "smarthealth_secret_key")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    logger.warning("SECRET_KEY is not set. Using temporary shared key.")
    for _ in range(20):
        with open(path) as f:
            key = f.read().strip()
        if key:
            return key
        time.sleep(0.05)
    return secrets.token_hex(32)


_secret = load_secret_key()

app.config.update(
    SECRET_KEY=_secret,
    SQLALCHEMY_DATABASE_URI=database_url(),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    SQLALCHEMY_ENGINE_OPTIONS={} if database_url().startswith("sqlite") else {"pool_pre_ping": True, "pool_recycle": 280},
    MAX_CONTENT_LENGTH=15 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=60 * 60 * 12,
)
db = SQLAlchemy(app)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)


class AutoSecureSession(SecureCookieSessionInterface):
    def get_cookie_secure(self, app):
        return request.is_secure


app.session_interface = AutoSecureSession()

# Reasoning (analysis, diagnosis, treatment plan, companion answers) and translation use DIFFERENT models, but both go
# through the same LiteLLM proxy (LITELLM_API_KEY / LITELLM_BASE_URL). Override either with env vars. If your proxy
# exposes a different model ID, set the corresponding environment variable to the exact ID from /v1/models.
LLM_MODEL = os.getenv("LLM_MODEL", "bedrock-deepseek-v3-2")   # CFA DeepSeek V3.2: clinical reasoning (stage 3)
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "bedrock-qwen-qwen3-next-80b-a3b")  # CFA Qwen3 235B: translation ONLY (stage 2)
STAGES = ["translation", "triage", "diagnosis", "referral"]


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ==========================================
# 2. DATABASE MODELS
# ==========================================
class MedicalCenter(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    location = db.Column(db.String(100), nullable=True)
    short_code = db.Column(db.String(10), unique=True, nullable=False)


class Worker(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    full_name = db.Column(db.String(100), nullable=False)
    worker_code = db.Column(db.String(20), unique=True, nullable=False)
    role = db.Column(db.String(20), nullable=False, default="CHW")
    facility_id = db.Column(db.Integer, db.ForeignKey("medical_center.id"), nullable=False)
    facility = db.relationship("MedicalCenter", backref="workers")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Patient(db.Model):
    __tablename__ = "patient"
    id = db.Column(db.Integer, primary_key=True)
    facility_id = db.Column(db.Integer, db.ForeignKey("medical_center.id"), nullable=False, index=True)
    full_name = db.Column(db.String(100), nullable=False)
    name_key = db.Column(db.String(120), nullable=False, index=True)
    hospital_id = db.Column(db.String(40), nullable=True)
    phone = db.Column(db.String(20), nullable=True)
    age_years = db.Column(db.Integer, nullable=True)
    sex = db.Column(db.String(1), nullable=True)
    village_lga = db.Column(db.String(100), nullable=True)
    next_of_kin_name = db.Column(db.String(100), nullable=True)
    next_of_kin_phone = db.Column(db.String(20), nullable=True)
    is_pregnant = db.Column(db.Boolean, nullable=True)
    allergies = db.Column(db.Text, nullable=True)
    source_patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=True)
    merged_into_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=True)
    merge_log = db.Column(db.Text, nullable=True)   # JSON: what a merge moved, so undo-merge can put it back
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_by_worker_id = db.Column(db.Integer, db.ForeignKey("worker.id"), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    __table_args__ = (db.UniqueConstraint("facility_id", "hospital_id", name="uq_patient_facility_hospital_id"),)

    def to_dict(self):
        return {
            "id": self.id, "full_name": self.full_name, "hospital_id": self.hospital_id, "phone": self.phone,
            "age_years": self.age_years, "sex": self.sex, "village_lga": self.village_lga,
            "next_of_kin_name": self.next_of_kin_name, "next_of_kin_phone": self.next_of_kin_phone,
            "is_pregnant": self.is_pregnant, "allergies": self.allergies,
        }


class Encounter(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"), nullable=True, index=True)
    patient = db.relationship("Patient", foreign_keys=[patient_id])
    facility_id = db.Column(db.Integer, db.ForeignKey("medical_center.id"), nullable=True, index=True)
    referred_from_id = db.Column(db.Integer, db.ForeignKey("encounter.id"), nullable=True)
    patient_name = db.Column(db.String(100), nullable=False)
    dialect = db.Column(db.String(50), nullable=True)
    statement = db.Column(db.Text, nullable=True)
    translation = db.Column(db.Text, nullable=True)
    vitals_json = db.Column(db.Text, nullable=True)
    tc_steps_translation = db.Column(db.Text, nullable=True)
    triage_tier = db.Column(db.String(10), nullable=True)
    triage_notes = db.Column(db.Text, nullable=True)
    tc_steps_triage = db.Column(db.Text, nullable=True)
    diagnosis_notes = db.Column(db.Text, nullable=True)
    diagnosis_medications = db.Column(db.Text, nullable=True)
    tc_steps_diagnosis = db.Column(db.Text, nullable=True)
    treatment_given = db.Column(db.Text, nullable=True)  # JSON list of instructions actually played or confirmed
    referral_reason = db.Column(db.Text, nullable=True)
    referral_facility = db.Column(db.String(100), nullable=True)
    referral_code = db.Column(db.String(20), nullable=True, unique=True)
    referral_qr = db.Column(db.Text, nullable=True)
    # Companion (patient portal) passes belong to ONE companion user, so one phone's code never shows in another's chat.
    companion_user_id = db.Column(db.Integer, db.ForeignKey("companion_user.id"), nullable=True, index=True)
    pass_hospitals = db.Column(db.Text, nullable=True)      # nearby hospitals listed on an open emergency pass
    pass_location = db.Column(db.String(100), nullable=True)  # town/area the patient spoke
    origin_worker_id = db.Column(db.Integer, db.ForeignKey("worker.id"), nullable=True)
    origin_facility_id = db.Column(db.Integer, db.ForeignKey("medical_center.id"), nullable=True)
    destination_facility_id = db.Column(db.Integer, db.ForeignKey("medical_center.id"), nullable=True)
    # pending | fulfilled | revoked (cancelled by the patient) | cancelled (cancelled by the sending worker)
    referral_status = db.Column(db.String(20), default="pending")
    current_stage = db.Column(db.String(20), default="translation")
    status = db.Column(db.String(20), default="active")
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)


class CompanionUser(db.Model):
    __tablename__ = "companion_user"
    id = db.Column(db.Integer, primary_key=True)
    phone_number = db.Column(db.String(20), unique=True, nullable=False, index=True)
    display_name = db.Column(db.String(50), nullable=True)
    preferred_language = db.Column(db.String(10), default="ha")
    created_at = db.Column(db.DateTime, default=utcnow)


class Keyword(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    word = db.Column(db.String(50), unique=True, nullable=False, index=True)


class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("companion_user.id"), nullable=False, index=True)
    role = db.Column(db.String(10), nullable=False)
    original_text = db.Column(db.Text, nullable=False)
    translated_text = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow)


memory_keywords = db.Table(
    "memory_keywords",
    db.Column("memory_id", db.Integer, db.ForeignKey("memory_index.id"), primary_key=True),
    db.Column("keyword_id", db.Integer, db.ForeignKey("keyword.id"), primary_key=True),
)


class MemoryIndex(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("companion_user.id"), nullable=False, index=True)
    context_chunk = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow)
    keywords = db.relationship("Keyword", secondary=memory_keywords, backref="memories")


class Phrase(db.Model):
    """Quick-ask questions, treatment instructions and referral reasons shown in the CHW app. Edit them in the
    database; the page loads them from /api/phrases. kind: ask | instruction | reason."""
    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(20), nullable=False, index=True)
    text_en = db.Column(db.String(300), nullable=False)
    text_ha = db.Column(db.Text, nullable=True)
    text_pcm = db.Column(db.Text, nullable=True)
    sort_order = db.Column(db.Integer, nullable=False, default=0)


# ==========================================
# 3. INITIALIZATION & DEMO DATA
# ==========================================
DEFAULT_SEED_PASSWORD = "password123"


def seed_demo_data():
    if MedicalCenter.query.count():
        return
    password = os.getenv("SEED_PASSWORD", DEFAULT_SEED_PASSWORD)
    if password == DEFAULT_SEED_PASSWORD:
        logger.warning("Demo workers were created with the DEFAULT password. Set SEED_PASSWORD, or change these "
                       "passwords before real patients are entered.")
    mu = MedicalCenter(name="Murtala Muhammed Specialist Hospital", location="Kano", short_code="MU")
    ak = MedicalCenter(name="Aminu Kano Teaching Hospital", location="Kano", short_code="AK")
    db.session.add_all([mu, ak])
    db.session.commit()

    w1 = Worker(username="chw_amina", full_name="Amina Bello", worker_code="MU2789", role="CHW", facility_id=mu.id)
    w2 = Worker(username="dr_yusuf", full_name="Dr. Yusuf Ali", worker_code="AK1001", role="Doctor", facility_id=ak.id)
    w3 = Worker(username="chw_ibrahim", full_name="Ibrahim Sani", worker_code="MU3001", role="CHW", facility_id=mu.id)
    for w in (w1, w2, w3):
        w.set_password(password)
    db.session.add_all([w1, w2, w3])
    db.session.commit()


DEFAULT_PHRASES = [
    ("ask", "What brings you here?", "Me ya kawo ka nan?", "Wetin bring you come here?"),
    ("ask", "Where does it hurt?", "A ina kake jin ciwo?", "Which place dey pain you?"),
    ("instruction", "Take the tablets 2 times a day for 3 days.", "Ka sha magungunan sau biyu a rana tsawon kwana uku.", "Chop di medicine two times for day, three days."),
    ("instruction", "Drink plenty of clean water.", "Ka sha ruwa mai tsabta da yawa.", "Drink plenty clean water."),
    ("instruction", "Come back fast if vomiting.", "Ka dawo da sauri idan kana amai.", "Come back quick if you dey vomit."),
    ("reason", "Cannot drink", None, None), ("reason", "Vomiting a lot", None, None),
    ("reason", "Fever many days", None, None), ("reason", "Pregnant", None, None),
    ("reason", "Very weak", None, None), ("reason", "Fits", None, None),
]


def seed_phrases():
    if Phrase.query.count():
        return
    for i, (kind, en, ha, pcm) in enumerate(DEFAULT_PHRASES):
        db.session.add(Phrase(kind=kind, text_en=en, text_ha=ha, text_pcm=pcm, sort_order=i))
    db.session.commit()


def add_missing_columns(table, wanted):
    """db.create_all() creates missing TABLES but never adds columns to an existing one.
    Add new columns on databases created before they existed (SQLite and PostgreSQL)."""
    try:
        have = {c["name"] for c in sa_inspect(db.engine).get_columns(table)}
    except Exception:
        logger.exception("Could not inspect the %s table", table)
        return
    for name, ddl in wanted.items():
        if name in have:
            continue
        try:
            db.session.execute(sql_text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
            db.session.commit()
            logger.info("Added %s.%s", table, name)
        except Exception:  # another gunicorn worker may have added it a moment ago
            db.session.rollback()


def ensure_columns():
    add_missing_columns("encounter", {"companion_user_id": "INTEGER", "pass_hospitals": "TEXT", "pass_location": "VARCHAR(100)", "treatment_given": "TEXT"})
    add_missing_columns("patient", {"merge_log": "TEXT"})
    try:
        db.session.execute(sql_text("CREATE INDEX IF NOT EXISTS ix_encounter_companion_user_id ON encounter (companion_user_id)"))
        db.session.commit()
    except Exception:
        db.session.rollback()


with app.app_context():
    db.create_all()
    ensure_columns()
    seed_demo_data()
    seed_phrases()


# ==========================================
# 4. HELPERS
# ==========================================
_groq = None
_llm = None

# ---- Translation (stage 2): Qwen3 235B reached through the same LiteLLM proxy as the reasoning model.
# It is used for translation ONLY. If it is switched off or fails, translate_text() returns None and each caller
# falls back to the reasoning model (LLM_MODEL), so a translation outage never breaks the intake flow. ----
TRANSLATION_TIMEOUT = float(os.getenv("TRANSLATION_TIMEOUT", "20"))
TRANSLATION_ENABLED = bool(os.getenv("LITELLM_API_KEY")) and os.getenv("TRANSLATION_ENABLED", "1") != "0"
if not TRANSLATION_ENABLED:
    logger.warning("Translation model is OFF (LITELLM_API_KEY missing or TRANSLATION_ENABLED=0). "
                   "Translation will fall back to the reasoning model.")

# ---- Speech-to-text settings ----
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")
MIN_AUDIO_BYTES = 2000   # about 0.5 s; one-word answers such as a town name must still pass
STT_PROMPT_CLINIC = "Medical consultation in Nigeria. Focus only on clear speech. Ignore background noise, coughing, or pauses. Terms: malaria, zazzabi, BP, temperature, headache, stomach."
STT_PROMPT_COMPANION = "A person in Nigeria talking about their health, or naming their town, such as Kano, Ibadan, Odeda."
# Phrases Whisper tends to invent when it hears silence or noise.
WHISPER_GHOSTS = {
    "thank you", "thanks", "thank you for watching", "thanks for watching", "you", "bye", "bye bye",
    "okay", "ok", "so", "uh", "um", "hmm", "mm", "mhm", "subtitles by the amaraorg community",
}
# What the browser may send as "language". Pidgin has no Whisper code; English works best for it.
STT_LANGS = {"en": "en", "pcm": "en", "ha": "ha"}

# ---- Small in-memory caches. The same instructions are played to patients over and over, so a repeat tap
# should be instant and should not cost another translation + gTTS round trip. Only successes are cached. ----
_CACHE_MAX = 80
_tts_cache = OrderedDict()
_tr_cache = OrderedDict()


def _cache_get(cache, key):
    val = cache.get(key)
    if val is not None:
        cache.move_to_end(key)
    return val


def _cache_put(cache, key, val):
    if val is None:
        return
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > _CACHE_MAX:
        cache.popitem(last=False)


# Knowledge-base retrieval configuration (never expose these values to clients):
# KNOWLEDGE_BASE_KEY: bearer key for vector-store search; falls back to LITELLM_API_KEY.
# KNOWLEDGE_BASE_ID: vector_store_id; when absent, guideline RAG is disabled.
# KNOWLEDGE_BASE_URL: optional proxy base URL; defaults to LITELLM_BASE_URL.
_KB_CACHE = OrderedDict()
_KB_CACHE_MAX = 40
_KB_CONTEXT_MAX = 6000


def parse_kb_response(payload):
    """Defensively normalise the documented OpenAI-style, bare-list, and JSON-string responses."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return []
    if isinstance(payload, dict):
        rows = payload.get("data")
        if rows is None:
            rows = payload.get("results")
        if rows is None and isinstance(payload.get("response"), (list, dict, str)):
            return parse_kb_response(payload["response"])
        if isinstance(rows, str):
            return parse_kb_response(rows)
    elif isinstance(payload, list):
        rows = payload
    else:
        return []
    if isinstance(rows, dict):
        rows = rows.get("data") or rows.get("results") or [rows]
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if isinstance(row, str):
            txt, source, score, file_id = row, "Unknown source", None, None
        elif isinstance(row, dict):
            content = row.get("content") or row.get("text") or row.get("snippet") or ""
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type", "text") == "text":
                        parts.append(str(part.get("text") or ""))
                    elif isinstance(part, str):
                        parts.append(part)
                txt = "\n".join(x for x in parts if x)
            elif isinstance(content, dict):
                txt = str(content.get("text") or "")
            else:
                txt = str(content or "")
            attrs = row.get("attributes") if isinstance(row.get("attributes"), dict) else {}
            source = row.get("filename") or attrs.get("title") or attrs.get("filename") or row.get("source") or "Unknown source"
            score = row.get("score")
            file_id = row.get("file_id") or row.get("id")
        else:
            continue
        txt = re.sub(r"\s+", " ", str(txt)).strip()[:1200]
        if not txt:
            continue
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        out.append({"text": txt, "source": str(source)[:200], "score": score,
                    "file_id": str(file_id)[:200] if file_id is not None else None})
    return out


# ---- Local guideline search: BM25 over the NSTG JSON. Offline, no extra packages. The index is built once, on the
# first search (about 0.1 s) and then kept in memory. Each condition is cut into section-sized chunks (overview,
# clinical features, drugs, cautions ...), and every chunk starts with the condition name. ----
_KB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nigeria_clinical_guidelines_2022.json")
_KB_INDEX = None
# Words with no clinical signal. build_kb_query() adds several of them to EVERY query, so they are dropped.
_KB_QSTOP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had", "was", "were", "are", "been", "his",
    "her", "she", "him", "they", "them", "our", "you", "your", "not", "but", "very", "also", "since", "there", "when",
    "what", "which", "into", "than", "then", "feel", "feels", "feeling", "felt", "get", "gets", "got", "day", "days",
    "week", "weeks", "ago", "now", "say", "says", "said", "like", "any", "all", "can", "will", "because",
    "management", "treatment", "first", "line", "danger", "signs", "sign", "referral", "criteria", "clinical",
    "assessment", "year", "years", "old", "vitals", "patient", "female", "male", "temp", "hr", "sys", "dia", "spo2",
    "sys_bp", "dia_bp", "bp",
}
# The guidelines use British spelling.
_KB_SPELL = {"anemia": "anaemia", "diarrhea": "diarrhoea", "edema": "oedema", "fetus": "foetus", "pediatric": "paediatric",
             "hemorrhage": "haemorrhage", "tumor": "tumour", "tumors": "tumours", "hemoglobin": "haemoglobin"}
# Hausa, Pidgin and everyday words -> the words the guidelines use (matched as lowercase pieces of the query).
_KB_SYN = {
    "fever": ["malaria"],   # same idea as the companion prompt: fever in Nigeria can be malaria
    "ciwon kai": ["headache"], "kai na ciwo": ["headache"], "head dey pain": ["headache"], "head pain": ["headache"],
    "zazzabi": ["fever", "malaria"], "zazzaɓi": ["fever", "malaria"], "hot body": ["fever", "malaria"],
    "body hot": ["fever", "malaria"], "amai": ["vomiting"], "zawo": ["diarrhoea"], "stooling": ["diarrhoea"],
    "running stomach": ["diarrhoea"], "loose stool": ["diarrhoea"], "tari": ["cough"],
    "ciwon ciki": ["abdominal", "pain"], "belly pain": ["abdominal", "pain"], "stomach pain": ["abdominal", "pain"],
    "ciwon kirji": ["chest", "pain"], "farfadiya": ["convulsion", "seizure", "epilepsy"], "fits": ["convulsion", "seizure"],
    "yellow eyes": ["jaundice"], "swollen leg": ["oedema"], "swollen feet": ["oedema"],
    "short of breath": ["breathlessness", "dyspnoea"], "difficulty breathing": ["breathlessness", "dyspnoea"],
    "burning urine": ["urinary", "dysuria"], "high blood pressure": ["hypertension"], "raised blood pressure": ["hypertension"],
    "stiff neck": ["neck", "stiffness", "meningitis"], "thirsty": ["polydipsia", "diabetes"],
    "passing urine often": ["polyuria", "diabetes"], "heavy bleeding": ["haemorrhage"], "snake": ["snake", "bite"],
}


def _kb_stem(w):
    """Very light stemmer: headaches -> headache, vomiting -> vomit, convulsions -> convulsion."""
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            return w[:-len(suf)]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _kb_tokens(text, drop=()):
    out = []
    for t in re.findall(r"[a-z0-9]+", str(text).lower()):
        t = _KB_SPELL.get(t, t)
        if t not in drop and len(t) > 1:
            out.append(_kb_stem(t))
    return out


def _kb_flat(x):
    """Flatten a string / list / dict of any depth into a list of non-empty strings."""
    if x is None:
        return []
    if isinstance(x, str):
        return [x.strip()] if x.strip() else []
    if isinstance(x, dict):
        return [s for v in x.values() for s in _kb_flat(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in _kb_flat(v)]
    return [str(x)]


def _kb_pack(items, limit=950):
    """Group items into blocks under `limit` characters without cutting an item in half (a dose stays with its drug)."""
    pieces = []
    for it in items:
        while len(it) > limit:
            cut = it.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            pieces.append(it[:cut].strip())
            it = it[cut:].strip()
        if it:
            pieces.append(it)
    blocks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 3 > limit:
            blocks.append(cur)
            cur = ""
        cur += ("\n- " if cur else "- ") + p
    if cur:
        blocks.append(cur)
    return blocks


def _kb_build_index():
    with open(_KB_FILE, encoding="utf-8") as f:
        data = json.load(f)
    chunks, seen = [], set()

    def add(cond, section, body):
        name = str(cond.get("condition_name") or "").strip()
        if not name or not body or (name, section, body) in seen:   # the file repeats a few conditions
            return
        seen.add((name, section, body))
        chunks.append({"condition": name, "section": section,
                       "text": f"Condition: {name} | {section}\n{body}"[:1200],
                       "index_text": f"{name} {name} {section} {body}"})   # name twice: a condition named in the query ranks first

    for c in data:
        add(c, "Overview", " ".join(_kb_flat(c.get("introduction"))))
        for ft in c.get("clinical_features") or []:
            if isinstance(ft, dict):
                label = str(ft.get("type") or "Clinical features").strip()
                for block in _kb_pack(_kb_flat(ft.get("features"))):
                    add(c, f"Clinical features: {label}", block)
            else:
                add(c, "Clinical features", "- " + str(ft).strip())
        for key, label in (("investigations", "Investigations"), ("other_investigations", "Other investigations"),
                           ("differential_diagnoses", "Differential diagnoses"), ("complications", "Complications"),
                           ("prevention", "Prevention"), ("definitive_treatment", "Definitive treatment"),
                           ("prognosis", "Prognosis")):
            for block in _kb_pack(_kb_flat(c.get(key))):
                add(c, label, block)
        tr = c.get("treatment") or {}
        for key, label in (("goals", "Treatment goals"), ("non_drug", "Treatment (non-drug)"), ("drug", "Treatment (drugs)"),
                           ("adverse_reactions_and_cautions", "Treatment cautions (adverse reactions)"),
                           ("supportive_measures", "Supportive measures")):
            for block in _kb_pack(_kb_flat(tr.get(key))):
                add(c, label, block)

    docs = [Counter(_kb_tokens(c["index_text"])) for c in chunks]
    lens = [sum(d.values()) for d in docs]
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    post, drug_of = {}, {}
    for i, d in enumerate(docs):
        for t in d:
            post.setdefault(t, []).append(i)
        if chunks[i]["section"] == "Treatment (drugs)":
            drug_of.setdefault(chunks[i]["condition"], i)
    logger.info("Local guideline index ready: %d chunks", n)
    return {"chunks": chunks, "docs": docs, "lens": lens, "avg": sum(lens) / max(n, 1), "post": post, "drug_of": drug_of,
            "idf": {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}}


def local_kb_fallback(query, top_k=5):
    """Offline-first guideline search: BM25 over section-sized chunks of the local NSTG JSON.

    Returns [{"text", "source", "score", "file_id"}], the same shape as the vector-store passages.
    Two modes, picked from the query itself (build_kb_query() writes "management of <diagnosis>" only when a diagnosis
    is already known):
      symptom search   (diagnosis stage)       symptom sections count fully, treatment text half. Each candidate
                                               condition also gets its drug chunk, so every option has treatment text.
      treatment search (treatment-plan stage)  that condition's drugs and cautions come first, then goals and non-drug care.
    A condition that matches in several sections ranks above one short chunk that happens to hold two query words."""
    global _KB_INDEX
    try:
        if _KB_INDEX is None:
            _KB_INDEX = _kb_build_index()
        ix = _KB_INDEX
        chunks = ix["chunks"]
        ql = str(query or "").lower()
        treat = "management of" in ql
        extra = [w for phrase, syns in _KB_SYN.items() if phrase in ql for w in syns]
        q = [t for t in _kb_tokens(ql, _KB_QSTOP) if not t.isdigit()] + [_kb_stem(w) for w in extra]
        if not q:
            return []

        # BM25: rare words count more, repeats help with diminishing returns, long chunks are not over-penalised
        k1, b = 1.4, 0.5
        raw = {}
        for t in set(q):
            idf = ix["idf"].get(t)
            if not idf:
                continue
            for i in ix["post"][t]:
                f = ix["docs"][i][t]
                raw[i] = raw.get(i, 0.0) + idf * f * (k1 + 1) / (f + k1 * (1 - b + b * ix["lens"][i] / ix["avg"]))
        if not raw:
            return []

        preferred = set()
        for i in raw:
            sec = chunks[i]["section"]
            if treat:
                if sec.startswith(("Treatment", "Definitive")):
                    preferred.add(i)
            elif not sec.startswith(("Overview", "Clinical features", "Complications")):
                raw[i] *= 0.5

        by_cond = {}
        for i, s in raw.items():
            by_cond.setdefault(chunks[i]["condition"], []).append(s)
        cond_sum = {c: sum(sorted(v, reverse=True)[:3]) for c, v in by_cond.items()}
        top_chunk, top_cond = max(raw.values()), max(cond_sum.values())
        blended = {i: 0.6 * s / top_chunk + 0.4 * cond_sum[chunks[i]["condition"]] / top_cond for i, s in raw.items()}
        prio = {"Treatment (drugs)": 3, "Treatment cautions (adverse reactions)": 2}
        order = sorted(blended, key=lambda i: (i in preferred,
                                               cond_sum[chunks[i]["condition"]] if i in preferred else 0,
                                               prio.get(chunks[i]["section"], 1) if i in preferred else 0,
                                               blended[i]), reverse=True)
        best = max(blended.values())
        n_main = top_k if treat else max(1, top_k // 2)     # symptom search keeps half the slots for drug chunks
        picked, per_cond = [], Counter()
        for i in order:
            if len(picked) >= n_main:
                break
            if blended[i] < best * (0.15 if i in preferred else 0.35):   # drop clearly weaker matches
                continue
            cond = chunks[i]["condition"]
            if per_cond[cond] >= (4 if treat else 1):                    # spread results across conditions
                continue
            per_cond[cond] += 1
            picked.append(i)

        if not treat:   # symptom search: put each candidate's first drug chunk right after its symptom chunk
            final = []
            for i in picked:
                final.append(i)
                j = ix["drug_of"].get(chunks[i]["condition"])
                if j is not None and j not in picked and j not in final and len(final) < top_k:
                    final.append(j)
            picked = final[:top_k]

        return [{"text": chunks[i]["text"],
                 "source": f"NSTG 2022: {chunks[i]['condition']} ({chunks[i]['section']})",
                 "score": round(blended.get(i, 0.0) / best, 3), "file_id": f"nstg_chunk_{i}"} for i in picked]

    except Exception as e:
        logger.error(f"Local JSON KB fallback failed: {e}")
        return []


def kb_search(query, top_k=5):
    """Hybrid guideline search: Combines CFA vector store results WITH local offline file results."""
    try:
        q = re.sub(r"\s+", " ", str(query or "")).strip()
        if not q:
            return []
        key = q.casefold()
        
        # Check cache first
        cached = _cache_get(_KB_CACHE, key)
        if cached is not None:
            return [dict(x) for x in cached]
            
        all_passages = []
        seen_texts = set()  # For deduplication
        
        # ==========================================
        # 1. Try CFA Vector Store (Semantic Search)
        # ==========================================
        store_id = (os.getenv("KNOWLEDGE_BASE_ID") or "").strip()
        base = (os.getenv("KNOWLEDGE_BASE_URL") or os.getenv("LITELLM_BASE_URL") or "").strip().rstrip("/")
        bearer = (os.getenv("KNOWLEDGE_BASE_KEY") or os.getenv("LITELLM_API_KEY") or "").strip()
        
        if store_id and base and bearer:
            try:
                root = base if re.search(r"/v1$", base, re.I) else base + "/v1"
                url = f"{root}/vector_stores/{store_id}/search"
                response = requests.post(
                    url, 
                    headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"}, 
                    json={"query": q, "max_num_results": top_k}, 
                    timeout=12
                )
                
                if response.status_code == 200:
                    payload = response.json()
                    cfa_passages = parse_kb_response(payload)[:top_k]
                    
                    for item in cfa_passages:
                        # Normalize first 200 chars for deduplication check
                        norm_text = re.sub(r"\s+", " ", item["text"]).strip()[:200]
                        if norm_text and norm_text not in seen_texts:
                            seen_texts.add(norm_text)
                            all_passages.append(item)
            except Exception as e:
                logger.warning(f"CFA KB search failed ({e}). Continuing with local search.")
        
        # ==========================================
        # 2. ALWAYS Run Local Fallback (Keyword Search) & Merge
        # ==========================================
        local_passages = local_kb_fallback(q, top_k)
        for item in local_passages:
            norm_text = re.sub(r"\s+", " ", item["text"]).strip()[:200]
            if norm_text and norm_text not in seen_texts:
                seen_texts.add(norm_text)
                all_passages.append(item)
        
        # ==========================================
        # 3. Sort Combined Results by Score (Descending)
        # ==========================================
        all_passages.sort(key=lambda x: float(x.get("score") or 0), reverse=True)
        
        # ==========================================
        # 4. Apply Context Length Limits and Cache
        # ==========================================
        limited = []
        total = 0
        for item in all_passages[:top_k]:
            remaining = _KB_CONTEXT_MAX - total
            if remaining <= 0: 
                break
            item["text"] = item["text"][:min(1200, remaining)]
            total += len(item["text"])
            limited.append(item)
            
        _cache_put(_KB_CACHE, key, limited)
        return [dict(x) for x in limited]

    except Exception:
        logger.exception("Knowledge-base search failed entirely; continuing without guidelines.")
        return []


def build_kb_query(symptoms, vitals, patient, diagnosis=None):
    bits = ["management of " + str(diagnosis).strip() if diagnosis else "clinical assessment"]
    if patient and patient.age_years is not None:
        bits.append(f"in a {patient.age_years} year old")
    if patient and patient.is_pregnant:
        bits.append("pregnancy")
    if patient and patient.sex == "F" and patient.is_pregnant is False:
        bits.append("female patient")
    symptom_text = re.sub(r"\s+", " ", str(symptoms or "")).strip()[:300]
    if symptom_text: bits.append(symptom_text)
    vital_bits = [f"{k} {v}" for k, v in (vitals or {}).items() if v is not None]
    if vital_bits: bits.append("vitals " + ", ".join(vital_bits))
    bits.append("first-line treatment, danger signs and referral criteria")
    return ", ".join(bits)[:900]


def _kb_prompt_block(passages):
    return "\n\n".join(f"GUIDELINE EXCERPTS [{i}]: {p['source']}\n{p['text']}" for i, p in enumerate(passages, 1))


def _kb_sources(numbers, passages):
    found = []
    for n in numbers if isinstance(numbers, list) else []:
        try: idx = int(n)
        except (TypeError, ValueError): continue
        if 1 <= idx <= len(passages) and idx not in [x["n"] for x in found]:
            p = passages[idx-1]
            found.append({"n": idx, "source": p["source"], "snippet": p["text"][:360]})
    return found


def get_groq():
    global _groq
    if _groq is None:
        # timeout + retries: Groq occasionally returns 429/5xx or stalls on poor links
        _groq = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=45.0, max_retries=2)
    return _groq


def get_llm():
    global _llm
    if _llm is None:
        # The OpenAI client defaults to a 10 minute timeout and 2 retries; a stalled proxy would freeze a worker.
        _llm = OpenAI(api_key=os.getenv("LITELLM_API_KEY"), base_url=os.getenv("LITELLM_BASE_URL"),
                      timeout=float(os.getenv("LLM_TIMEOUT", "30")), max_retries=1)
    return _llm


def llm_text(messages, temperature=0.2, max_tokens=None):
    kwargs = {"max_tokens": max_tokens} if max_tokens else {}
    resp = get_llm().chat.completions.create(model=LLM_MODEL, messages=messages, temperature=temperature, **kwargs)
    return resp.choices[0].message.content.strip()


def parse_json_reply(raw):
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise json.JSONDecodeError("No JSON object found", raw, 0)
    return json.loads(raw[start:end + 1])


def llm_json(prompt, temperature=0.2):
    return parse_json_reply(llm_text([{"role": "user", "content": prompt}], temperature))


def _seg(seg, key, default=None):
    """Segments come back as dicts or objects depending on the SDK version."""
    return seg.get(key, default) if isinstance(seg, dict) else getattr(seg, key, default)


def _translator_chat(prompt, json_mode=False):
    """One call to the translation model (TRANSLATION_MODEL) through the LiteLLM proxy. Raises on failure."""
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = get_llm().chat.completions.create(
        model=TRANSLATION_MODEL, messages=[{"role": "user", "content": prompt}],
        temperature=0.1, max_tokens=1200, timeout=TRANSLATION_TIMEOUT, **kwargs)
    return (resp.choices[0].message.content or "").strip()


def translate_text(text, target="English", lang_hint=None):
    """Translate with the configured translation model. Returns the translation, or None if it is off or failed.

    Callers decide what to do on None (the LiteLLM reasoning model is the fallback), so a translation outage
    never breaks the intake flow.
    """
    if not text or not text.strip() or not TRANSLATION_ENABLED:
        return None

    if target == "English":
        lang_line = ""
        if lang_hint == "ha":
            lang_line = "The source language is Hausa."
        elif lang_hint == "en":
            lang_line = "The source language is English or Nigerian Pidgin."
        prompt = (
            "You are a forensic sociolinguist and low-resource language reconstruction specialist fluent in "
            "Hausa, Nigerian Pidgin, and English. The input below is a noisy voice-to-text transcript that may "
            "contain phonetic misspellings, missing diacritics, merged or split words, broken spacing, and "
            "jumbled word order. Silently execute this reconstruction pipeline before answering: "
            "(1) break the transcript into individual words and phonetic fragments, "
            "(2) map each token to its likely intended word and candidate meaning, "
            "(3) test adjacent words and neighboring clauses side by side—merging split syllables, separating "
            "run-together words, and reordering scrambled segments until a coherent meaning emerges, "
            "(4) check against literal nonsense to catch idioms or colloquial expressions, and "
            "(5) synthesize the FULL intended meaning into clear, natural English. "
            "HARD RULES: Output ONLY the final English translation. No quotes, no markdown, no notes, no "
            "step-by-step output, and no left-over Hausa or Pidgin words. Do NOT add, guess, or invent any "
            "medical symptoms or details that are not supported by the input. "
            "If the input is already clear English, return it unchanged. "
            f"{lang_line}\n\nInput: \"{text}\""
        )

    else:
        prompt = (
            f"You are a professional medical translator. Translate the English instruction below into {target}, "
            "in simple everyday words that a patient in Nigeria would understand. "
            "HARD RULES: Output ONLY the translation. No quotes, no markdown, no notes. "
            f"Do not add or remove any information.\n\nInput: \"{text}\""
        )

    try:
        out = _translator_chat(prompt).strip('"\'')
        if not out:
            logger.warning("Translation model returned an empty translation.")
            return None
        logger.info(f"Translation model ({TRANSLATION_MODEL}) {target}: '{text[:60]}' -> '{out[:60]}'")
        return out
    except Exception as e:
        logger.error(f"Translation model ({TRANSLATION_MODEL}) failed ({e}).")
        return None


def translation_options(text, lang_hint=None):
    """Three ranked English readings of a noisy transcript, for the meta-reasoning router.

    Returns ([{"text", "confidence"}, ...] best first, spoken language "ha"/"pcm"/"en"/None), or (None, None)
    if the translation model is off or its reply is unusable. The caller then carries on exactly as before with
    translate_text(), so this can never break the intake or the companion. translate_text() itself is untouched.
    """
    if not text or not text.strip() or not TRANSLATION_ENABLED:
        return None, None

    lang_line = ""
    if lang_hint == "ha":
        lang_line = "The source language is Hausa."
    elif lang_hint == "en":
        lang_line = "The source language is English or Nigerian Pidgin."
    prompt = (
        "You are a forensic sociolinguist and low-resource language reconstruction specialist fluent in "
        "Hausa, Nigerian Pidgin, and English, working as an expert medical interpreter. The input below is a "
        "noisy voice-to-text transcript that may contain phonetic misspellings, missing diacritics, merged or "
        "split words, broken spacing, and jumbled word order. Silently reconstruct what the speaker most "
        "likely meant, then give EXACTLY 3 plausible clear, natural English translations, ranked from most to "
        "least likely. Each has an integer confidence percent. The three confidences MUST add up to exactly 100. "
        "The translations should differ only in how an unclear word or phrase is understood. "
        "If the input is already clear English, translation 1 is the input unchanged (95-100) and "
        "translation 2 a minor rephrase. "
        "HARD RULES: Do NOT add, guess, or invent any medical symptoms or details that are not supported by the "
        "input. No left-over Hausa or Pidgin words in the translations. Also say which language the speaker used: "
        '"ha" for Hausa, "pcm" for Nigerian Pidgin, "en" for English. '
        'Return ONLY valid JSON, no markdown: {"options": [{"text": "...", "confidence": 0}, '
        '{"text": "...", "confidence": 0}, {"text": "...", "confidence": 0}], "language": "ha"} '
        f"{lang_line}\n\nInput: \"{text}\""
    )

    try:
        data = parse_json_reply(_translator_chat(prompt, json_mode=True))
        rows = [(str(r["text"]).strip().strip('"\''), float(r["confidence"])) for r in data["options"]]
    except Exception as e:
        logger.error(f"Translation model ({TRANSLATION_MODEL}) options failed ({e}).")
        return None, None

    rows = sorted((r for r in rows if r[0] and r[1] >= 0), key=lambda r: r[1], reverse=True)[:3]
    total = sum(c for _, c in rows)
    if not rows or total <= 0:
        logger.warning("Translation model returned no usable translation options.")
        return None, None
    options = [{"text": t, "confidence": round(c * 100 / total)} for t, c in rows]
    lang = str(data.get("language") or "").strip().lower()
    logger.info("Translation options (confidence): %s", [o["confidence"] for o in options])
    return options, (lang if lang in ("ha", "pcm", "en") else None)


def _prompt_echo_detected(text, prompt):
    """True if the transcription contains a suspicious multi-word slice of the prompt."""
    if not text:
        return False
    # Normalize both sides
    t_norm = re.sub(r"[^\w\s]", "", text.lower())
    t_words = t_norm.split()
    p_words = re.sub(r"[^\w\s]", "", prompt.lower()).split()
    # Build all 4-word shingles from the prompt
    shingles = {" ".join(p_words[i:i + 4]) for i in range(len(p_words) - 3)}
    # If any 4-word window of the transcription matches a prompt shingle → echo
    for i in range(len(t_words) - 3):
        if " ".join(t_words[i:i + 4]) in shingles:
            return True
    return False


def transcribe(audio_file, language=None, prompt=STT_PROMPT_CLINIC):
    """Whisper transcription — NO prompt sent to Groq to prevent echo bugs."""
    data = audio_file.read()
    if len(data) < MIN_AUDIO_BYTES:
        raise ValueError("Recording too short. Hold the button and speak clearly.")
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("Recording too long. Please keep it under 2 minutes.")

    mime = (audio_file.mimetype or "audio/webm").split(";")[0].strip().lower()
    if "webm" in mime:
        ext = "webm"
    elif "ogg" in mime:
        ext = "ogg"
    elif "mp4" in mime or "m4a" in mime:
        ext = "m4a"
    elif "wav" in mime:
        ext = "wav"
    else:
        ext = "webm"
    filename = f"recording.{ext}"

    kwargs = dict(
        file=(filename, data, mime),
        model=WHISPER_MODEL,
        response_format="verbose_json",
        temperature=0.0,
        # NOTE: prompt intentionally NOT sent. Whisper echoes prompt fragments
        # as "transcription" when audio is silent/noisy. Removing it fixes that.
    )
    if language in ("en", "ha"):
        kwargs["language"] = language

    result = get_groq().audio.transcriptions.create(**kwargs)

    segments = result.get("segments") if isinstance(result, dict) else getattr(result, "segments", None)
    full_text = (result.get("text") if isinstance(result, dict) else getattr(result, "text", "")) or ""

    if segments:
        kept = []
        for s in segments:
            no_speech = _seg(s, "no_speech_prob", 0.0) or 0.0
            logprob = _seg(s, "avg_logprob", 0.0) or 0.0
            if no_speech > 0.6 and logprob < -1.0:
                continue
            kept.append((_seg(s, "text", "") or "").strip())
        text = " ".join(t for t in kept if t).strip()
    else:
        text = full_text.strip()

    norm = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if not norm or norm in WHISPER_GHOSTS:
        raise ValueError("No speech detected. Move closer, reduce background noise and try again.")

    return text


def speak(text, lang="en"):
    key = (lang, text)
    cached = _cache_get(_tts_cache, key)
    if cached:
        return cached
    try:
        buf = io.BytesIO()
        gTTS(text=text, lang=lang, slow=False).write_to_fp(buf)
        uri = "data:audio/mp3;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        _cache_put(_tts_cache, key, uri)
        return uri
    except Exception:
        logger.exception("gTTS failed")
        return None


def make_qr_data_uri(text):
    buf = io.BytesIO()
    qrcode.make(text).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_referral_code(dest_short_code):
    while True:
        rand = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        code = f"{dest_short_code}-{rand}"
        if not Encounter.query.filter_by(referral_code=code).first():
            return code


def get_or_create_keyword(word):
    word = word.lower().strip()[:50]
    kw = Keyword.query.filter_by(word=word).first()
    if not kw:
        kw = Keyword(word=word)
        db.session.add(kw)
        db.session.flush()
    return kw


STOP_WORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one", "our", "out",
    "day", "get", "has", "him", "his", "how", "its", "may", "new", "now", "old", "see", "two", "who", "boy",
    "did", "she", "use", "way", "many", "would", "there", "their", "na", "wetin", "dey", "abi", "sha", "ko",
    "ni", "ta", "da", "wu",
}


def extract_search_keywords(text):
    text = re.sub(r"[^\w\s]", "", text.lower())
    return list({w for w in text.split() if w.isdigit() or (len(w) > 3 and w not in STOP_WORDS)})


def clean_phone(raw):
    phone = re.sub(r"[^\d+]", "", raw or "")
    return phone if 10 <= len(phone.lstrip("+")) <= 15 else None


def to_float(value):
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def advance_stage(enc, stage):
    if STAGES.index(stage) > STAGES.index(enc.current_stage or "translation"):
        enc.current_stage = stage


def merge_vitals(enc, new):
    current = json.loads(enc.vitals_json) if enc.vitals_json else {}
    current.update({k: v for k, v in new.items() if v is not None})
    enc.vitals_json = json.dumps(current)
    return current


def get_facility_encounter(encounter_id):
    try:
        enc = db.session.get(Encounter, int(encounter_id)) if encounter_id else None
    except (TypeError, ValueError):
        return None
    return enc if enc and enc.facility_id == session.get("facility_id") else None


def get_facility_patient(patient_id):
    try:
        p = db.session.get(Patient, int(patient_id)) if patient_id else None
    except (TypeError, ValueError):
        return None
    return p if p and p.facility_id == session.get("facility_id") and p.is_active else None


def normalize_name(name):
    return " ".join(sorted(re.sub(r"[^\w\s]", " ", (name or "").lower()).split()))


def new_encounter(patient=None, **extra):
    enc = Encounter(
        patient_id=patient.id if patient else None,
        patient_name=patient.full_name if patient else extra.pop("patient_name", "Unnamed Patient"),
        facility_id=session["facility_id"], origin_facility_id=session["facility_id"],
        origin_worker_id=session["worker_id"], **extra,
    )
    db.session.add(enc)
    return enc


def attach_patient(enc, patient):
    enc.patient_id = patient.id
    enc.patient_name = patient.full_name


def resolve_patient(data, enc=None):
    if data.get("patient_id"):
        return get_facility_patient(data["patient_id"])
    return enc.patient if enc and enc.patient and enc.patient.facility_id == session["facility_id"] else None


def optional_phone(raw):
    raw = (raw or "").strip()
    if not raw:
        return None, None
    phone = clean_phone(raw)
    return (phone, None) if phone else (None, "Use 10 to 15 digits.")


def hospital_id_owner(facility_id, hospital_id, exclude_id=None):
    q = Patient.query.filter(Patient.facility_id == facility_id, Patient.is_active.is_(True),
                             func.lower(Patient.hospital_id) == hospital_id.lower())
    if exclude_id:
        q = q.filter(Patient.id != exclude_id)
    return q.first()


def clean_patient_fields(data, facility_id, existing=None):
    out = {}
    if "full_name" in data or existing is None:
        name = re.sub(r"\s+", " ", str(data.get("full_name") or "")).strip()
        if len(name) < 2:
            return None, "Enter the patient's full name."
        out["full_name"], out["name_key"] = name[:100], normalize_name(name[:100])
    for key in ("phone", "next_of_kin_phone"):
        if key in data:
            out[key], err = optional_phone(data.get(key))
            if err:
                return None, err
    if "age_years" in data:
        raw = data.get("age_years")
        if raw in (None, ""):
            out["age_years"] = None
        else:
            try:
                age = int(raw)
            except (TypeError, ValueError):
                return None, "Age must be a whole number."
            if not 0 <= age <= 120:
                return None, "Age must be between 0 and 120."
            out["age_years"] = age
    if "sex" in data:
        sex = str(data.get("sex") or "").upper()[:1]
        out["sex"] = sex if sex in ("F", "M") else None
    if "is_pregnant" in data:
        v = data.get("is_pregnant")
        out["is_pregnant"] = v if isinstance(v, bool) else None
    for key, limit in (("village_lga", 100), ("next_of_kin_name", 100), ("allergies", 500)):
        if key in data:
            out[key] = str(data.get(key) or "").strip()[:limit] or None
    if "hospital_id" in data:
        hid = str(data.get("hospital_id") or "").strip()[:40]
        if hid:
            owner = hospital_id_owner(facility_id, hid, existing.id if existing else None)
            if owner:
                return None, f"Hospital ID {hid} already belongs to {owner.full_name}."
        out["hospital_id"] = hid or None
    return out, None


def receive_referral(src):
    fid = session["facility_id"]
    local = Encounter.query.filter_by(referred_from_id=src.id, facility_id=fid).first()
    if local:
        return local

    sp = src.patient
    patient = None
    if sp:
        if sp.phone:
            patient = Patient.query.filter_by(facility_id=fid, phone=sp.phone, name_key=sp.name_key, is_active=True).first()
        if not patient:
            patient = Patient(
                facility_id=fid, full_name=sp.full_name, name_key=sp.name_key, phone=sp.phone, age_years=sp.age_years,
                sex=sp.sex, village_lga=sp.village_lga, next_of_kin_name=sp.next_of_kin_name,
                next_of_kin_phone=sp.next_of_kin_phone, is_pregnant=sp.is_pregnant, allergies=sp.allergies,
                source_patient_id=sp.id, created_by_worker_id=session["worker_id"],
            )
            db.session.add(patient)
            db.session.flush()
    else:
        patient = Patient(facility_id=fid, full_name=src.patient_name, name_key=normalize_name(src.patient_name),
                          created_by_worker_id=session["worker_id"])
        db.session.add(patient)
        db.session.flush()

    local = new_encounter(
        patient, referred_from_id=src.id, statement=src.statement, translation=src.translation,
        vitals_json=src.vitals_json, triage_tier=src.triage_tier, triage_notes=src.triage_notes,
        diagnosis_notes=src.diagnosis_notes, diagnosis_medications=src.diagnosis_medications,
        treatment_given=src.treatment_given,
        current_stage="triage", status="active",
    )
    db.session.flush()
    return local


def fail(message, status=500, exc=None):
    if exc is not None:
        logger.error("%s\n%s", message, traceback.format_exc())
    return jsonify({"error": message}), status


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "worker_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Your session expired. Please log in again."}), 401
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


@app.before_request
def csrf_protect():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token") or ""
        if not hmac.compare_digest(token, session["csrf"]):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Security check failed. Reload page."}), 400
            return redirect(url_for("login"))


@app.context_processor
def inject_globals():
    worker = None
    if "worker_id" in session:
        worker = {"name": session.get("worker_name"), "facility": session.get("facility_name")}
    # home_url: where logos and "home" links should go. Signed-in workers land on the CHW app.
    return {"csrf_token": session.get("csrf", ""), "current_worker": worker,
            "home_url": url_for("chw_app") if worker else url_for("home")}


@app.template_filter("fromjson")
def fromjson(value):
    try:
        return json.loads(value) if value else {}
    except (TypeError, ValueError):
        return {}


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("Permissions-Policy", "microphone=(self)")
    if request.path.startswith("/api/"):
        # Patient data and tokens must never be served from a stale browser or service-worker cache.
        resp.headers["Cache-Control"] = "no-store"
    return resp


# Clean JSON errors for the apps, so a too-large upload or a bad URL shows a readable message, not an HTML page.
@app.errorhandler(413)
def too_large(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "That recording is too large. Keep recordings under 2 minutes."}), 413
    return "File too large", 413


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found."}), 404
    return e


@app.errorhandler(405)
def bad_method(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "That action is not allowed here."}), 405
    return e


@app.errorhandler(500)
def server_error(e):
    db.session.rollback()
    if request.path.startswith("/api/"):
        return jsonify({"error": "Something went wrong on the server. Please try again."}), 500
    return "Something went wrong. Please try again.", 500


_attempts = {}


def login_throttled(ip):
    now = time.time()
    recent = [t for t in _attempts.get(ip, []) if now - t < 600]
    _attempts[ip] = recent
    return len(recent) >= 8


# ==========================================
# 5. TRIAGE RULES (deterministic)
# ==========================================
VITAL_LIMITS = {"temp": (25, 45), "hr": (20, 300), "sys_bp": (40, 300), "dia_bp": (20, 200), "spo2": (30, 100)}


def compute_triage(v):
    red, yellow = [], []
    temp, hr, sys_bp, dia_bp, spo2 = (v.get(k) for k in ("temp", "hr", "sys_bp", "dia_bp", "spo2"))

    if spo2 is not None:
        if spo2 < 90: red.append(f"SpO2 {spo2:g}% (below 90)")
        elif spo2 < 95: yellow.append(f"SpO2 {spo2:g}% (below 95)")
    if sys_bp is not None:
        if sys_bp < 90 or sys_bp >= 180: red.append(f"Systolic BP {sys_bp:g} mmHg")
        elif sys_bp < 100 or sys_bp >= 140: yellow.append(f"Systolic BP {sys_bp:g} mmHg")
    if dia_bp is not None:
        if dia_bp >= 120: red.append(f"Diastolic BP {dia_bp:g} mmHg")
        elif dia_bp >= 90: yellow.append(f"Diastolic BP {dia_bp:g} mmHg")
    if hr is not None:
        if hr < 40 or hr >= 130: red.append(f"Heart rate {hr:g} bpm")
        elif hr < 50 or hr >= 100: yellow.append(f"Heart rate {hr:g} bpm")
    if temp is not None:
        if temp >= 40 or temp < 35: red.append(f"Temperature {temp:g} °C")
        elif temp >= 38 or temp < 36: yellow.append(f"Temperature {temp:g} °C")

    if red:
        return "RED", red, "Immediate attention needed. Stabilise and refer to the nearest facility."
    if yellow:
        return "YELLOW", yellow, "Prompt assessment needed. Recheck in 15-30 min."
    return "GREEN", ["All vitals within expected range"], "Routine care. Explain danger signs to patient."


def apply_clinical(enc, data, stage="translation"):
    """Write whatever clinical fields the worker has so far onto an encounter. Used by /api/save_encounter and by
    /api/referral, so a referral always carries the visit's translation, vitals, triage and diagnosis.

    The triage tier is worked out HERE from the vitals whenever there are any, so a stale tier sent by the phone can
    never disagree with the readings. With no vitals at all, the tier the worker already saw is kept."""
    translation = str(data.get("translation") or "").strip()[:5000]
    statement = str(data.get("statement") or "").strip()[:5000]
    symptoms = str(data.get("symptoms") or "").strip()[:2000]
    if translation:
        enc.translation = translation
    if statement:
        enc.statement = statement
    elif symptoms and not enc.statement:
        enc.statement = symptoms
    if data.get("dialect"):
        enc.dialect = str(data["dialect"])[:50]
    if data.get("conclusion") or data.get("tc_actions"):
        enc.tc_steps_translation = json.dumps({
            "conclusion": data.get("conclusion"),
            "summary": data.get("tc_summary") or "Unconfirmed",
            "actions": data.get("tc_actions") or [],
        })

    vitals = {}
    for key, (low, high) in VITAL_LIMITS.items():
        v = to_float((data.get("vitals") or {}).get(key))
        if v is not None and low <= v <= high:
            vitals[key] = v
    if vitals and data.get("vitals_replace"):
        enc.vitals_json = json.dumps(vitals)      # the worker removed or changed readings: the screen is the truth
    elif vitals:
        merge_vitals(enc, vitals)

    client_tier = str(data.get("tier") or "").upper()
    current = json.loads(enc.vitals_json) if enc.vitals_json else {}
    if current and (vitals or client_tier):
        enc.triage_tier, _, enc.triage_notes = compute_triage(current)
        advance_stage(enc, "triage")
    elif client_tier in ("RED", "YELLOW", "GREEN"):
        enc.triage_tier = client_tier
        advance_stage(enc, "triage")

    if isinstance(data.get("treatment_given"), list):
        told = [str(x).strip()[:500] for x in data.get("treatment_given", []) if str(x).strip()][:20]
        enc.treatment_given = json.dumps(told, ensure_ascii=False)

    diagnosis_text = str(data.get("diagnosis") or "").strip()[:500]
    if diagnosis_text:
        enc.diagnosis_notes = diagnosis_text
        enc.diagnosis_medications = str(data.get("medications") or "").strip()[:1000] or enc.diagnosis_medications
        advance_stage(enc, "diagnosis")
    if stage == "treatment" and enc.status != "referred":
        enc.status = "treated"
    return enc


# ==========================================
# 6. PAGE ROUTES
# ==========================================
@app.route("/")
def home():
    if "worker_id" in session:
        return redirect(url_for("chw_app"))
    return render_template("start.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        # ProxyFix has already applied the trusted X-Forwarded-For hop to remote_addr. Reading the raw header here
        # would let anyone dodge the throttle by sending a made-up one.
        ip = request.remote_addr or ""
        if login_throttled(ip):
            return render_template("login.html", error="Too many attempts. Wait 10 minutes."), 429
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        worker = Worker.query.filter((Worker.username == username) | (Worker.worker_code == username.upper())).first()
        if worker and worker.check_password(password):
            session.clear()
            session.permanent = True
            session.update(
                worker_id=worker.id, facility_id=worker.facility_id, worker_code=worker.worker_code,
                worker_name=worker.full_name, facility_name=worker.facility.name, csrf=secrets.token_urlsafe(32),
            )
            _attempts.pop(ip, None)
            return redirect(url_for("chw_app"))
        _attempts.setdefault(ip, []).append(time.time())
        return render_template("login.html", error="Invalid worker code or password."), 401
    if "worker_id" in session:
        return redirect(url_for("chw_app"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/translator")
@login_required
def translator():
    return render_template("translator.html")


@app.route("/triage")
@login_required
def triage():
    return render_template("triage.html")


@app.route("/diagnosis")
@login_required
def diagnosis():
    return render_template("diagnosis.html")


@app.route("/referral")
@login_required
def referral():
    return render_template("referral.html")


@app.route("/lookup")
@login_required
def lookup_page():
    return render_template("lookup.html")


@app.route("/chw-app")
@login_required
def chw_app():
    """The v5 single-page CHW app (templates/chw_app.html). It reads its CSRF token from a <meta> tag."""
    return render_template("chw_app.html")


@app.route("/patient")
def patient_portal():
    return render_template("patient.html")


@app.route("/offline")
def offline():
    return render_template("offline.html")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/api/csrf")
def api_csrf():
    """A fresh CSRF token for the current session. The CHW app calls this once if a request is refused because the
    page it is running was served from an old cache with an old token, then retries, so the worker never has to
    reload and lose what they typed."""
    return jsonify({"token": session.get("csrf", "")})


@app.route("/dashboard")
@login_required
def dashboard():
    facility_id = session["facility_id"]
    scope = db.and_(Encounter.facility_id == facility_id,
                    db.or_(Encounter.referral_status.is_(None), Encounter.referral_status != "revoked"))

    tier = request.args.get("tier", "all").upper()
    stage = request.args.get("stage", "all").lower()
    search = (request.args.get("search") or "").strip()[:60]
    page = request.args.get("page", 1, type=int)

    query = Encounter.query.filter(scope)
    if tier in ("RED", "YELLOW", "GREEN"):
        query = query.filter(Encounter.triage_tier == tier)
    else:
        tier = "all"
    if stage in ("triage", "diagnosis", "referred"):
        query = query.filter(Encounter.current_stage == ("referral" if stage == "referred" else stage))
    else:
        stage = "all"
    if search:
        like = f"%{search}%"
        query = query.outerjoin(Patient, Encounter.patient_id == Patient.id).filter(db.or_(
            Encounter.patient_name.ilike(like), Patient.hospital_id.ilike(like), Patient.phone.like(like)))

    pagination = query.order_by(Encounter.created_at.desc()).paginate(page=page, per_page=20, error_out=False)
    counts = dict(db.session.query(Encounter.triage_tier, func.count()).filter(scope).group_by(Encounter.triage_tier).all())

    incoming_q = Encounter.query.filter_by(destination_facility_id=facility_id, referral_status="pending")
    incoming = incoming_q.order_by(Encounter.updated_at.desc()).limit(15).all()

    sent_referrals = Encounter.query.filter(
        Encounter.facility_id == facility_id,
        Encounter.referral_code.isnot(None)
    ).order_by(Encounter.created_at.desc()).limit(20).all()

    return render_template(
        "dashboard.html",
        pagination=pagination,
        encounters=pagination.items,
        incoming=incoming,
        sent_referrals=sent_referrals,
        facility_centers={c.id: c.name for c in MedicalCenter.query.all()},
        current_tier=tier, current_stage=stage, current_search=search,
        stats={"red": counts.get("RED", 0), "yellow": counts.get("YELLOW", 0),
               "green": counts.get("GREEN", 0), "incoming": incoming_q.count()},
    )


# ==========================================
# 7. CLINICAL API ROUTES
# ==========================================
@app.route("/api/dashboard")
@login_required
def api_dashboard():
    """JSON twin of /dashboard for the v5 home screen: tier counts, referrals coming in, patients needing attention."""
    facility_id = session["facility_id"]
    scope = db.and_(Encounter.facility_id == facility_id,
                    db.or_(Encounter.referral_status.is_(None), Encounter.referral_status != "revoked"))
    counts = dict(db.session.query(Encounter.triage_tier, func.count()).filter(scope).group_by(Encounter.triage_tier).all())
    incoming_q = Encounter.query.filter_by(destination_facility_id=facility_id, referral_status="pending")

    incoming = []
    for e in incoming_q.order_by(Encounter.updated_at.desc()).limit(15).all():
        origin = db.session.get(MedicalCenter, e.origin_facility_id or e.facility_id) if (e.origin_facility_id or e.facility_id) else None
        incoming.append({"referral_code": e.referral_code, "patient_name": e.patient_name,
                         "from_facility": origin.name if origin else "Patient Self-Referral (Companion)",
                         "triage_tier": e.triage_tier or "YELLOW"})

    attention, seen = [], set()
    rows = (Encounter.query.filter(scope, Encounter.triage_tier.in_(("RED", "YELLOW")), Encounter.patient_id.isnot(None))
            .order_by(Encounter.created_at.desc()).limit(40).all())
    for e in rows:
        if e.patient_id in seen or not e.patient or not e.patient.is_active:
            continue
        seen.add(e.patient_id)
        attention.append({"patient": e.patient.to_dict(), "triage_tier": e.triage_tier,
                          "stage": "treatment" if e.status == "treated" else e.current_stage})
        if len(attention) >= 6:
            break

    return jsonify({
        "worker": {"name": session.get("worker_name"), "facility": session.get("facility_name"),
                   "facility_id": facility_id},
        "stats": {"RED": counts.get("RED", 0), "YELLOW": counts.get("YELLOW", 0), "GREEN": counts.get("GREEN", 0),
                  "incoming": incoming_q.count()},
        "incoming": incoming,
        "attention": attention,
    })


@app.route("/api/referrals")
@login_required
def api_referrals():
    """Referrals this facility has SENT, newest first, with their status, so a worker can see whether the patient
    has been received and can cancel one made by mistake. Companion self-referral passes are not listed."""
    rows = (Encounter.query.filter(Encounter.facility_id == session["facility_id"],
                                   Encounter.referral_code.isnot(None),
                                   Encounter.companion_user_id.is_(None),
                                   db.or_(Encounter.referral_status.is_(None), Encounter.referral_status != "revoked"))
            .order_by(Encounter.created_at.desc()).limit(15).all())
    return jsonify([{
        "id": e.id, "referral_code": e.referral_code, "patient_name": e.patient_name,
        "to_facility": e.referral_facility, "status": e.referral_status or "pending",
        "triage_tier": e.triage_tier, "reason": e.referral_reason,
        "date": e.created_at.strftime("%d %b %Y, %I:%M %p") if e.created_at else "",
    } for e in rows])


@app.route("/api/phrases")
@login_required
def api_phrases():
    """Quick-ask questions, treatment instructions and referral reasons, all from the database."""
    names = {"ask": "ask", "instruction": "instructions", "reason": "reasons"}
    out = {"ask": [], "instructions": [], "reasons": []}
    for r in Phrase.query.order_by(Phrase.sort_order, Phrase.id).all():
        if r.kind in names:
            out[names[r.kind]].append({"en": r.text_en, "ha": r.text_ha, "pcm": r.text_pcm})
    return jsonify(out)


@app.route("/api/centers")
@login_required
def get_centers():
    here = session.get("facility_id")
    return jsonify([
        {"id": c.id, "name": c.name, "location": c.location, "short_code": c.short_code, "current": c.id == here}
        for c in MedicalCenter.query.order_by(MedicalCenter.name).all()
    ])


@app.route("/api/centers/search")
def search_centers():
    q = (request.args.get("q") or "").strip()
    query = MedicalCenter.query
    if q:
        tokens = [t.strip() for t in q.split() if len(t.strip()) >= 2]
        for token in tokens:
            like = f"%{token}%"
            query = query.filter(db.or_(MedicalCenter.name.ilike(like), MedicalCenter.location.ilike(like)))
    centers = query.limit(10).all()
    if not centers:
        centers = MedicalCenter.query.limit(5).all()
    return jsonify([
        {"id": c.id, "name": c.name, "location": c.location or "", "short_code": c.short_code}
        for c in centers
    ])


@app.route("/api/encounter/<int:encounter_id>")
@login_required
def get_encounter(encounter_id):
    enc = get_facility_encounter(encounter_id)
    if not enc:
        return fail("Encounter not found.", 404)
    return jsonify({
        "id": enc.id,
        "patient_name": enc.patient_name,
        "patient": enc.patient.to_dict() if enc.patient else None,
        "vitals": json.loads(enc.vitals_json) if enc.vitals_json else {},
        "translation": enc.translation,
        "conclusion": fromjson(enc.tc_steps_translation).get("conclusion"),
        "triage_tier": enc.triage_tier,
        "diagnosis": enc.diagnosis_notes,
        "current_stage": enc.current_stage,
    })


@app.route("/api/encounter/<int:encounter_id>/patient", methods=["POST"])
@login_required
def link_encounter_patient(encounter_id):
    enc = get_facility_encounter(encounter_id)
    patient = get_facility_patient((request.get_json(silent=True) or {}).get("patient_id"))
    if not enc or not patient:
        return fail("Encounter or patient not found.", 404)
    attach_patient(enc, patient)
    db.session.commit()
    return jsonify({"status": "linked", "patient": patient.to_dict()})


@app.route("/api/patients")
@login_required
def search_patients():
    q = (request.args.get("q") or "").strip()[:60]
    query = Patient.query.filter_by(facility_id=session["facility_id"], is_active=True)
    tokens = normalize_name(q).split()
    for tok in tokens:
        like = f"%{tok}%"
        query = query.filter(db.or_(Patient.name_key.like(like), Patient.phone.like(like),
                                    func.lower(Patient.hospital_id).like(like)))
    rows = query.order_by(Patient.full_name if tokens else Patient.updated_at.desc()).limit(15 if tokens else 8).all()
    return jsonify([p.to_dict() for p in rows])


@app.route("/api/patients", methods=["POST"])
@login_required
def create_patient():
    data = request.get_json(silent=True) or {}
    fields, err = clean_patient_fields(data, session["facility_id"])
    if err:
        return fail(err, 409 if "already belongs" in err else 400)
    patient = Patient(facility_id=session["facility_id"], created_by_worker_id=session["worker_id"], **fields)
    db.session.add(patient)
    db.session.commit()
    return jsonify(patient.to_dict()), 201


@app.route("/api/patients/<int:patient_id>")
@login_required
def get_patient(patient_id):
    patient = get_facility_patient(patient_id)
    if not patient:
        return fail("Patient not found.", 404)
    history = (Encounter.query.filter_by(patient_id=patient.id, facility_id=session["facility_id"])
               .order_by(Encounter.created_at.desc()).limit(20).all())
    return jsonify({**patient.to_dict(), "encounters": [{
        "id": e.id, "date": e.created_at.strftime("%d %b %Y, %I:%M %p"), "triage_tier": e.triage_tier,
        "stage": "treatment" if e.status == "treated" else e.current_stage,
        "diagnosis": e.diagnosis_notes, "referral_code": e.referral_code, "referral_status": e.referral_status,
        "referral_facility": e.referral_facility, "medications": e.diagnosis_medications,
        "treatment_given": json.loads(e.treatment_given) if e.treatment_given else [],
    } for e in history]})


@app.route("/api/patients/<int:patient_id>", methods=["PATCH"])
@login_required
def update_patient(patient_id):
    patient = get_facility_patient(patient_id)
    if not patient:
        return fail("Patient not found.", 404)
    fields, err = clean_patient_fields(request.get_json(silent=True) or {}, session["facility_id"], existing=patient)
    if err:
        return fail(err, 409 if "already belongs" in err else 400)
    for key, value in fields.items():
        setattr(patient, key, value)
    if "full_name" in fields:
        Encounter.query.filter_by(patient_id=patient.id).update({"patient_name": patient.full_name})
    db.session.commit()
    return jsonify(patient.to_dict())


# ==========================================
# 8. TRANSLATOR & TC ACTIONS  (3-STAGE PIPELINE)
# ==========================================
def ambiguous_intake(raw_text, readings):
    """Two likely readings of a statement the router could not settle. One analysis call gives each reading its own
    clinical summary, vitals and TC actions, so the worker can tell them apart with the patient in front of them.

    Returns the usual /api/translate payload for the most likely reading, plus mode="ambiguous" and
    `alternatives` (both readings: translation, vitals, conclusion, tc_actions). Raises if the AI reply is unusable."""
    reading_a, reading_b = readings
    prompt = f"""
    You are a medical data extraction assistant. Analyze this patient statement recorded by a health worker in Nigeria.
    ORIGINAL: "{raw_text}"
    Speech recognition could not settle what the patient meant, so there are TWO likely English readings:
    READING A: "{reading_a}"
    READING B: "{reading_b}"
    Treat each reading separately and extract ONLY what is in that reading. The ORIGINAL is raw speech-to-text and may
    contain phonetic errors, so use it only to detect the dialect and any patient name.
    Each reading object has exactly these fields:
    {{
      "vitals": {{
        "temp": "temperature in Celsius or 'N/A'",
        "bp_sys": "systolic BP or 'N/A'",
        "bp_dia": "diastolic BP or 'N/A'",
        "spo2": "oxygen saturation % or 'N/A'",
        "hr": "heart rate or 'N/A'"
      }},
      "conclusion": "One-sentence clinical summary of the main complaint in THIS reading",
      "tc_actions": [
        {{
          "claim": "Symptom extracted (e.g. Severe Headache)",
          "instruction": "Physical non-invasive instruction for the worker to give the patient (e.g. Ask patient to point with one finger to where it hurts)",
          "expected": "Expected physical response (e.g. Points to forehead or crown of head)"
        }}
      ]
    }}
    Return ONLY valid JSON (no markdown, no extra text):
    {{
      "patient_name_mentioned": "Patient name if explicitly mentioned in statement, otherwise null",
      "dialect": "Detected language of the original: Hausa, Pidgin, or English",
      "readings": [ <object for READING A>, <object for READING B> ]
    }}
    Rules for tc_actions: Provide 1 to 3 non-invasive physical checks per reading (pointing, showing fingers for days). Choose checks that would confirm THAT reading and, where possible, tell it apart from the other reading. No sensitive touching. No simple Yes/No questions. Do NOT invent symptoms.
    """
    data = llm_json(prompt, 0.2)

    rows = data.get("readings")
    rows = rows if isinstance(rows, list) else []
    alternatives = []
    for i, translation in enumerate(readings):
        row = rows[i] if i < len(rows) and isinstance(rows[i], dict) else {}
        vitals = row.get("vitals") or {}
        stored = {
            "temp": to_float(vitals.get("temp")),
            "sys_bp": to_float(vitals.get("bp_sys")),
            "dia_bp": to_float(vitals.get("bp_dia")),
            "spo2": to_float(vitals.get("spo2")),
            "hr": to_float(vitals.get("hr")),
        }
        alternatives.append({
            "translation": translation,
            "vitals": {k: v for k, v in stored.items() if v is not None},
            "conclusion": row.get("conclusion"),
            "tc_actions": row.get("tc_actions") or [
                {
                    "claim": "Reported symptoms",
                    "instruction": "Ask the patient to point with their hand to where they feel discomfort.",
                    "expected": "Points to location of pain"
                }
            ],
        })

    # Top level mirrors the most likely reading, so the payload keeps the shape of a normal reply.
    return {
        "mode": "ambiguous",
        "patient_name_mentioned": data.get("patient_name_mentioned"),
        "dialect": data.get("dialect"),
        **alternatives[0],
        "alternatives": alternatives,
    }


@app.route("/api/translate", methods=["POST"])
@login_required
def translate_audio():
    audio_file = request.files.get("audio")
    if not audio_file:
        return fail("No audio file provided.", 400)

    t0 = time.time()
    # Optional hint from the "Patient speaks" selector. None means auto-detect.
    lang = STT_LANGS.get((request.form.get("language") or "").lower())

    # STAGE 1: Whisper transcribes
    try:
        raw_text = transcribe(audio_file, lang, STT_PROMPT_CLINIC)
    except ValueError as e:
        return fail(str(e), 400)
    except Exception as e:
        if getattr(e, "status_code", None) == 429:
            return fail("The speech service is busy. Wait a moment and try again.", 429, e)
        return fail("Could not transcribe the audio. Check connection and try again.", 502, e)

    # STAGE 2: Qwen translates. None means the translation model is unavailable, and DeepSeek translates in stage 3.
    # With meta-reasoning on, Qwen offers 3 ranked readings and decide_route() picks what to do with them:
    # confident -> the top reading, exactly as before; ambiguous -> two readings, each with its own TC checks;
    # unintelligible -> ask for a new recording. No usable options -> the original single translation.
    t1 = time.time()
    route = None
    if INTAKE_META_REASONING:
        options, _ = translation_options(raw_text, lang)
        route = decide_route(options) if options else None
    if route:
        logger.info("translate meta: mode=%s margin=%s", route["mode"], route["margin"])
        if route["mode"] == "unintelligible":
            return fail("I could not understand that recording. Ask the patient to repeat slowly and clearly, then record again.", 422)
    translation = None
    if route is None:
        translation = translate_text(raw_text, "English", lang)
    elif route["mode"] == "confident":
        translation = route["translations"][0]
    t2 = time.time()

    if route and route["mode"] == "ambiguous":
        try:
            data = ambiguous_intake(raw_text, route["translations"])
        except Exception as e:
            return fail("The AI returned unreadable data. Please try again.", 502, e)
        logger.info("translate timing (ambiguous): whisper=%.1fs translate=%.1fs analysis=%.1fs total=%.1fs",
                    t1 - t0, t2 - t1, time.time() - t2, time.time() - t0)
        data["statement"] = raw_text   # the record must hold exactly what was heard
        return jsonify(data)

    # STAGE 3: LiteLLM analyses. It no longer has to translate: it reads the clean English and extracts from it.
    if translation:
        source_block = f"""
    ORIGINAL: "{raw_text}"
    TRANSLATION: "{translation}"
    The TRANSLATION is the authoritative English meaning. The ORIGINAL is raw speech-to-text and may contain
    phonetic errors, so use it only to detect the dialect. Extract ONLY what is in the TRANSLATION."""
        translation_field = ""
    else:
        source_block = f"""
    STATEMENT: "{raw_text}"
    The statement may be in Hausa, Nigerian Pidgin, or English. Speech recognition can mishear Hausa and Pidgin,
    so if a word looks odd, infer the most likely medical meaning instead of copying it blindly."""
        translation_field = '\n      "translation": "The statement translated into clear English",'

    prompt = f"""
    You are a medical data extraction assistant. Analyze this patient statement recorded by a health worker in Nigeria.
    {source_block}
    Return ONLY valid JSON (no markdown, no extra text):
    {{
      "patient_name_mentioned": "Patient name if explicitly mentioned in statement, otherwise null",
      "dialect": "Detected language of the original: Hausa, Pidgin, or English",{translation_field}
      "vitals": {{
        "temp": "temperature in Celsius or 'N/A'",
        "bp_sys": "systolic BP or 'N/A'",
        "bp_dia": "diastolic BP or 'N/A'",
        "spo2": "oxygen saturation % or 'N/A'",
        "hr": "heart rate or 'N/A'"
      }},
      "conclusion": "One-sentence clinical summary of the main complaint",
      "tc_actions": [
        {{
          "claim": "Symptom extracted (e.g. Severe Headache)",
          "instruction": "Physical non-invasive instruction for the worker to give the patient (e.g. Ask patient to point with one finger to where it hurts)",
          "expected": "Expected physical response (e.g. Points to forehead or crown of head)"
        }}
      ]
    }}
    Rules for tc_actions: Provide 1 to 3 non-invasive physical checks (pointing, showing fingers for days). No sensitive touching. No simple Yes/No questions. Do NOT invent symptoms.
    """
    try:
        data = llm_json(prompt, 0.2)
    except Exception as e:
        return fail("The AI returned unreadable data. Please try again.", 502, e)

    logger.info("translate timing: whisper=%.1fs translate=%.1fs analysis=%.1fs total=%.1fs",
                t1 - t0, t2 - t1, time.time() - t2, time.time() - t0)

    # Never let the model rewrite the transcript: the record must hold exactly what was heard.
    data["statement"] = raw_text
    # The Qwen translation wins; the DeepSeek translation is only used when the translation model was unavailable.
    data["translation"] = translation or data.get("translation") or raw_text

    if not data.get("tc_actions"):
        data["tc_actions"] = [
            {
                "claim": "Reported symptoms",
                "instruction": "Ask the patient to point with their hand to where they feel discomfort.",
                "expected": "Points to location of pain"
            }
        ]

    vitals = data.get("vitals") or {}
    stored = {
        "temp": to_float(vitals.get("temp")),
        "sys_bp": to_float(vitals.get("bp_sys")),
        "dia_bp": to_float(vitals.get("bp_dia")),
        "spo2": to_float(vitals.get("spo2")),
        "hr": to_float(vitals.get("hr")),
    }
    data["vitals"] = {k: v for k, v in stored.items() if v is not None}
    return jsonify(data)


@app.route("/api/intake/save", methods=["POST"])
@login_required
def save_intake():
    data = request.get_json(silent=True) or {}
    patient_id = data.get("patient_id")
    if not patient_id:
        return fail("Choose or create a patient first.", 400)

    patient = get_facility_patient(patient_id)
    if not patient:
        return fail("Patient not found in your facility.", 404)

    vitals = data.get("vitals") or {}
    tc_summary = data.get("tc_summary") or "Unconfirmed"
    tc_actions = data.get("tc_actions") or []

    enc = new_encounter(
        patient=patient,
        dialect=data.get("dialect"),
        statement=data.get("statement"),
        translation=data.get("translation"),
        vitals_json=json.dumps(vitals),
        tc_steps_translation=json.dumps({
            "conclusion": data.get("conclusion"),
            "summary": tc_summary,
            "actions": tc_actions
        }),
        current_stage="translation",
        status="active"
    )
    db.session.commit()

    return jsonify({
        "status": "saved",
        "encounter_id": enc.id,
        "patient_id": patient.id,
        "patient_name": patient.full_name
    })


@app.route("/api/followups", methods=["POST"])
@login_required
def api_followups():
    """2 to 4 short follow-up questions that dig deeper into what the patient just said (v4 Listen page).
    Each comes with a Hausa and a Pidgin version so the worker can play it to the patient. Fails soft: an empty
    list just hides the follow-up section."""
    data = request.get_json(silent=True) or {}
    translation = (data.get("translation") or "").strip()[:1500]
    if not translation:
        return jsonify({"questions": []})

    prompt = f"""You are an experienced clinical interviewer helping a community health worker in Nigeria.
    The patient said (already translated to English): "{translation}"
    Write exactly 3 short, simple follow-up questions that ask for MORE DETAIL about what the patient already
    reported (for example since when, where exactly, how bad, what makes it better or worse). Do not ask about
    symptoms the patient did not mention. Do not ask for vitals. Plain everyday words, one sentence each.
    Give each question in English, in simple spoken Hausa, and in Nigerian Pidgin.
    Return ONLY valid JSON, no markdown:
    {{"questions": [{{"en": "...", "ha": "...", "pcm": "..."}}]}}"""
    try:
        result = llm_json(prompt, 0.3)
        questions = []
        for q in result.get("questions") or []:
            if isinstance(q, dict) and str(q.get("en") or "").strip():
                questions.append({k: str(q.get(k) or "").strip()[:300] for k in ("en", "ha", "pcm")})
        return jsonify({"questions": questions[:4]})
    except Exception:
        logger.exception("Follow-up question generation failed")
        return jsonify({"questions": []})


@app.route("/api/followup_answer", methods=["POST"])
@login_required
def api_followup_answer():
    """Transcribe and translate the patient's spoken answer to ONE follow-up question (multipart: audio, language,
    question). Nothing is stored here; the page adds the English line to the translation and /api/save_encounter
    writes the combined text when the worker saves."""
    audio_file = request.files.get("audio")
    if not audio_file:
        return fail("No audio file provided.", 400)
    lang = STT_LANGS.get((request.form.get("language") or "").lower())

    try:
        raw_text = transcribe(audio_file, lang, STT_PROMPT_CLINIC)
    except ValueError as e:
        return fail(str(e), 400)
    except Exception as e:
        if getattr(e, "status_code", None) == 429:
            return fail("The speech service is busy. Wait a moment and try again.", 429, e)
        return fail("Could not transcribe the audio. Check connection and try again.", 502, e)

    translation = translate_text(raw_text, "English", lang)
    if not translation:
        try:
            translation = llm_text([
                {"role": "system", "content": "Translate the patient's short answer to clear English. It may be Hausa, Nigerian Pidgin or English. Return ONLY the translation, no quotes. Add nothing that was not said."},
                {"role": "user", "content": raw_text},
            ], 0.1, max_tokens=300)
        except Exception:
            logger.exception("Follow-up answer translation failed; using the transcript")
    return jsonify({"statement": raw_text, "translation": translation or raw_text})


@app.route("/api/save_encounter", methods=["POST"])
@login_required
def save_encounter():
    """Save whatever the worker has done so far (any stage, or the whole visit) to ONE patient's record.

    Creates the encounter if there is none yet, otherwise updates it, so calling it twice never duplicates a visit.
    stage: translation | diagnosis | treatment ('treatment' = treated here, no referral)."""
    data = request.get_json(silent=True) or {}
    patient = get_facility_patient(data.get("patient_id"))
    if not patient:
        return fail("Choose or create a patient first.", 400)
    enc = get_facility_encounter(data.get("encounter_id")) if data.get("encounter_id") else None
    if data.get("encounter_id") and not enc:
        return fail("Encounter not found.", 404)
    stage = str(data.get("stage") or "translation").lower()

    enc = enc or new_encounter(patient)
    attach_patient(enc, patient)
    apply_clinical(enc, data, stage)

    db.session.commit()
    return jsonify({"status": "saved", "encounter_id": enc.id, "patient_id": patient.id, "patient_name": patient.full_name})


@app.route("/api/tts_instruction", methods=["POST"])
@login_required
def tts_instruction():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()[:500]
    language = data.get("language", "en")
    if not text:
        return fail("No text provided.", 400)

    target_text = text
    if language != "en":
        lang_name = {"ha": "Hausa", "pcm": "Nigerian Pidgin"}.get(language, "Hausa")
        # A stored, checked translation beats a live one; the GPT translator next; the LiteLLM reasoning model is the fallback.
        row = Phrase.query.filter_by(text_en=text).first()
        stored = (row.text_ha if language == "ha" else row.text_pcm) if row else None
        supplied = str(data.get("translated_text") or "").strip()[:500]
        translated = stored or supplied or _cache_get(_tr_cache, (lang_name, text)) or translate_text(text, lang_name)
        if translated:
            target_text = translated
        else:
            try:
                target_text = llm_text([
                    {"role": "system", "content": f"Translate the following medical instruction to {lang_name}. Return ONLY the translated text, no quotes."},
                    {"role": "user", "content": text},
                ], 0.3)
            except Exception:
                logger.exception("Instruction translation failed; using original text")
        if target_text != text:
            _cache_put(_tr_cache, (lang_name, text), target_text)

    audio = speak(target_text, "ha" if language == "ha" else "en")
    if not audio:
        return fail("Could not generate audio. Try again.", 502)
    return jsonify({"audio_url": audio, "translated_text": target_text})


# ==========================================
# 9. TRIAGE, DIAGNOSIS, REFERRAL & LOOKUP
# ==========================================
@app.route("/api/triage", methods=["POST"])
@login_required
def api_triage():
    data = request.get_json(silent=True) or {}
    enc = get_facility_encounter(data.get("encounter_id")) if data.get("encounter_id") else None
    if data.get("encounter_id") and not enc:
        return fail("Encounter not found.", 404)
    patient = resolve_patient(data, enc)   # optional: with no patient the tier is worked out but nothing is stored

    vitals = {k: to_float(data.get(k)) for k in VITAL_LIMITS}
    if all(v is None for v in vitals.values()):
        return fail("Enter at least one vital sign.", 400)
    for key, value in vitals.items():
        low, high = VITAL_LIMITS[key]
        if value is not None and not low <= value <= high:
            return fail(f"{key.replace('_', ' ').upper()} {value:g} looks like a typing error. Check the reading.", 400)
    if vitals["sys_bp"] and vitals["dia_bp"] and vitals["sys_bp"] <= vitals["dia_bp"]:
        return fail("Systolic BP must be higher than diastolic BP.", 400)

    tier, triggers, notes = compute_triage(vitals)
    triage_data = {"tier": tier, "trigger": "; ".join(triggers), "notes": notes}

    if not patient and not enc:
        return jsonify({"encounter_id": None, "patient": None, "triage_data": triage_data})

    enc = enc or new_encounter(patient)
    if patient:
        attach_patient(enc, patient)
    merge_vitals(enc, vitals)
    enc.triage_tier, enc.triage_notes = tier, notes
    enc.tc_steps_triage = json.dumps({"triggers": triggers})
    advance_stage(enc, "triage")
    db.session.commit()

    return jsonify({"encounter_id": enc.id, "patient": patient.to_dict() if patient else None,
                    "triage_data": triage_data})


@app.route("/api/diagnosis", methods=["POST"])
@login_required
def api_diagnosis():
    """Possible causes only. Medicines, advice and danger signs are NOT given here: the app asks
    /api/treatment_plan for them after the worker taps "Treat Here"."""
    data = request.get_json(silent=True) or {}
    if "selected_diagnosis" in data:
        enc = get_facility_encounter(data.get("encounter_id"))
        if not enc: return fail("Encounter not found.", 404)
        selected = (data.get("selected_diagnosis") or "").strip()[:500]
        if not selected: return fail("Choose a diagnosis first.", 400)
        enc.diagnosis_notes = selected
        enc.diagnosis_medications = (data.get("medications") or "").strip()[:1000] or None
        advance_stage(enc, "diagnosis"); db.session.commit()
        return jsonify({"status": "saved", "encounter_id": enc.id})

    enc = get_facility_encounter(data.get("encounter_id")) if data.get("encounter_id") else None
    if data.get("encounter_id") and not enc: return fail("Encounter not found.", 404)
    patient = resolve_patient(data, enc)
    symptoms = (data.get("symptoms") or "").strip()[:2000]
    worker_notes = str(data.get("worker_notes") or "").strip()[:1500]
    if not symptoms and not worker_notes: return fail("Describe the symptoms first.", 400)
    # Keep the patient's account and the worker's clinical observations separate.
    assessment_text = symptoms
    if worker_notes:
        assessment_text += "\n\nAdditional health-worker observations (not the patient's own words): " + worker_notes
    vitals = {k: to_float(data.get(k)) for k in VITAL_LIMITS}
    vitals_text = ", ".join(f"{k}: {v:g}" for k, v in vitals.items() if v is not None) or "not recorded"
    extra = []
    if patient:
        if patient.age_years is not None: extra.append(f"age {patient.age_years}")
        if patient.sex: extra.append("female" if patient.sex == "F" else "male")
        if patient.is_pregnant: extra.append("pregnant")
        if patient.allergies: extra.append(f"allergies: {patient.allergies}")
    context = ("Patient: " + ", ".join(extra)) if extra else "Patient details: not recorded"
    # 8 passages (not 5): about 4 candidate conditions, each with its symptom text and its drug text
    passages = kb_search(build_kb_query(assessment_text, vitals, patient), 8)
    grounded = bool(passages)
    excerpt_block = _kb_prompt_block(passages) if grounded else "No guideline excerpts were retrieved. Do not claim guideline support."
    if grounded:
        instructions = ("Base the possible diagnoses and the reasons ONLY on the guideline excerpts and the patient information. "
                       "Do NOT give medicines, doses or treatment here: treatment is given in a separate step. "
                       "Each option must include a sources array containing only excerpt numbers actually used.")
    else:
        instructions = ("No guideline excerpts are available; use the usual cautious clinical-support behaviour, do not invent citations. "
                        "Do NOT give medicines, doses or treatment here: treatment is given in a separate step.")
    prompt = f"""You are a clinical decision-support assistant for a community health worker in Nigeria.
{context}
Patient's own reported symptoms (preserve as their words): {symptoms!r}
Additional health-worker observations (separate source): {worker_notes!r}
Combined clinical picture for assessment: {assessment_text!r}
Vitals: {vitals_text}
{excerpt_block}
{instructions}
Suggest 3 to 5 possible diagnoses, most likely first. Return JSON only:
{{"reasoning":"2 to 4 plain sentences","options":[{{"name":"Diagnosis","why":"Brief reason","sources":[1]}}]}}
Do not return source_reference or any invented source names."""
    try:
        result = llm_json(prompt, 0.2)
        details = []
        for o in result.get("options", []) if isinstance(result, dict) else []:
            if isinstance(o, dict):
                name = str(o.get("name") or "").strip()[:120]
                refs = _kb_sources(o.get("sources", []), passages) if grounded else []
                # meds / adm stay in the payload (empty) so older pages keep working; the plan comes from /api/treatment_plan
                entry = {"name": name, "why": str(o.get("why") or "").strip()[:300],
                         "meds": "", "adm": "", "sources": refs}
            else:
                name = str(o).strip()[:120]; entry = {"name": name, "why": "", "meds": "", "adm": "", "sources": []}
            if name: details.append(entry)
        details = details[:5]; options = [d["name"] for d in details]
        if not options: raise ValueError("No options returned")
    except Exception as e:
        return fail("Could not analyse the symptoms. Try again.", 502, e)
    reasoning = str(result.get("reasoning") or "")[:1000]
    used = []
    for d in details:
        for src in d.get("sources", []):
            if src["n"] not in [x["n"] for x in used]: used.append(src)
    grounded = bool(used)
    source = "; ".join(dict.fromkeys(x["source"] for x in used)) if used else "Not from guidelines"
    enc = enc or (new_encounter(patient) if patient else None)
    if enc:
        if patient: attach_patient(enc, patient)
        enc.statement = enc.statement or symptoms
        # A fresh assessment invalidates the previous selected cause and any treatment already attached to it.
        enc.diagnosis_notes = None
        enc.diagnosis_medications = None
        enc.treatment_given = None
        merge_vitals(enc, vitals)
        enc.tc_steps_diagnosis = json.dumps({"options": options, "details": details, "reasoning": reasoning,
                                             "source": source, "grounded": grounded,
                                             "patient_statement": symptoms, "worker_notes": worker_notes})
        advance_stage(enc, "diagnosis"); db.session.commit()
    return jsonify({"encounter_id": enc.id if enc else None, "options": options, "details": details,
                    "reasoning": reasoning, "source_reference": source, "grounded": grounded})


@app.route("/api/kb/status")
@login_required
def kb_status():
    enabled = bool((os.getenv("KNOWLEDGE_BASE_ID") or "").strip())
    configured = bool(enabled and (os.getenv("KNOWLEDGE_BASE_URL") or os.getenv("LITELLM_BASE_URL") or "").strip()
                      and (os.getenv("KNOWLEDGE_BASE_KEY") or os.getenv("LITELLM_API_KEY") or "").strip())
    return jsonify({"enabled": enabled, "configured": configured})


@app.route("/api/treatment_plan", methods=["POST"])
@login_required
def api_treatment_plan():
    """The treatment step. Called when the worker taps "Treat Here": medicines, what to tell the patient (English, Hausa
    and Pidgin), referral advice, danger signs, and the guideline excerpts that back them (shown as proof)."""
    data = request.get_json(silent=True) or {}
    diagnosis = str(data.get("diagnosis") or "").strip()[:300]
    if not diagnosis: return fail("Diagnosis is required.", 400)
    enc = get_facility_encounter(data.get("encounter_id")) if data.get("encounter_id") else None
    if data.get("encounter_id") and not enc: return fail("Encounter not found.", 404)
    patient = resolve_patient(data, enc)
    tier = str(data.get("tier") or (enc.triage_tier if enc else "")).upper()[:10]
    vitals = data.get("vitals") if isinstance(data.get("vitals"), dict) else {}
    symptoms = str(data.get("symptoms") or "").strip()[:1500]
    worker_notes = str(data.get("worker_notes") or "").strip()[:1000]
    assessment_context = symptoms + ("\nHealth-worker observations: " + worker_notes if worker_notes else "")
    passages = kb_search(build_kb_query(assessment_context, vitals, patient, diagnosis), 5)
    grounded = bool(passages)
    age = patient.age_years if patient else None
    sex = patient.sex if patient else None
    pregnant = bool(patient.is_pregnant) if patient else False
    allergies = str(patient.allergies or "") if patient else ""
    patient_context = {"age_years": age, "sex": sex, "pregnant": pregnant, "allergies": allergies or "none recorded", "tier": tier or "unknown"}
    excerpts = _kb_prompt_block(passages) if grounded else "NO GUIDELINE EXCERPTS RETRIEVED. Do not state or imply a drug, dose, strength, frequency or duration."
    prompt = f"""You are generating a clinical treatment plan for a trained Community Health Worker (CHW) in Nigeria, NOT for the patient directly.
        Diagnosis: {diagnosis}
        Patient context (must respect): {json.dumps(patient_context)}
        Patient-reported symptoms: {symptoms or 'not recorded'}
        Separate health-worker observations: {worker_notes or 'none recorded'}
        Vitals: {json.dumps(vitals)}
        {excerpts}
        
        INSTRUCTIONS FOR THE CHW:
        - Provide specific CLINICAL ACTIONS the CHW should take (e.g., check specific vitals, assess airway, time seizure duration, administer standing-order medications if applicable, prepare for referral).
        - Do NOT give generic patient-facing first aid (like "do not put anything in mouth"). Give professional clinical guidance appropriate for a health worker's scope of practice.
        - For medications: List the specific drug names and dosages from the guidelines so the CHW knows the standard protocol. Clearly state if the CHW can administer it under standing orders or if it requires a doctor's prescription.
        - Use clear, professional language suitable for a health worker, translated into simple spoken Hausa and Nigerian Pidgin for their understanding.
        
        Return JSON only with instructions (3 to 6 objects each en, ha, pcm, kind), medications, referral_advice, danger_signs, warnings, and used_sources (an array of excerpt numbers actually used).
        Generate all three languages in this single response.
        Only state a medicine, dose, strength, frequency or duration if explicitly present in the excerpts. When no excerpts exist, return an empty instructions array and state clearly that no guideline-backed treatment instructions were retrieved.
        Always include at least one danger-sign / return-to-hospital instruction. Do not diagnose beyond the supplied diagnosis."""
    fallback = []  # Never invent patient instructions when no guideline-backed content is available.
    try:
        result = llm_json(prompt, 0.2)
    except Exception:
        logger.exception("Treatment-plan generation failed; using safe fallback.")
        result = {}
    used_sources = _kb_sources(result.get("used_sources", []) if isinstance(result, dict) else [], passages)
    grounded = bool(used_sources)
    evidence = " ".join(passages[x["n"]-1]["text"] for x in used_sources).lower()
    raw_instructions = result.get("instructions") if isinstance(result, dict) else None
    instructions = []
    if isinstance(raw_instructions, list):
        for item in raw_instructions[:6]:
            if not isinstance(item, dict): continue
            row = {k: str(item.get(k) or "").strip()[:350] for k in ("en", "ha", "pcm")}
            row["kind"] = str(item.get("kind") or "general")[:40]
            if all(row[k] for k in ("en", "ha", "pcm")): instructions.append(row)
    # Keep only instructions actually returned and validated against retrieved evidence; do not pad the plan.
    meds = str(result.get("medications") or "")[:1000] if isinstance(result, dict) else ""
    if not grounded:
        instructions = []
        meds = "No guideline-backed medication guidance was retrieved. Check the current clinical guideline or consult a clinician before prescribing."
    elif not meds:
        meds = "Follow the clinic’s protocol and confirm the medicine against the retrieved guideline."
    else:
        generated = meds + " " + " ".join(i[k] for i in instructions for k in ("en", "ha", "pcm"))
        known_drugs = re.findall(r"\b(?:paracetamol|acetaminophen|ibuprofen|aspirin|amoxicillin|artemether|lumefantrine|coartem|metronidazole|ciprofloxacin|azithromycin|chloroquine|quinine|artesunate|doxycycline|ceftriaxone|amoxiclav|co‑amoxiclav|insulin)\b", generated, re.I)
        if any(drug.casefold() not in evidence for drug in known_drugs):
            instructions = []
            meds = "A medicine name in the generated plan was not verified in the retrieved excerpts. Check the current clinical guideline or consult a clinician."
        dose_claims = re.findall(r"\b(?:\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|millilit(?:er|re)s?|tablets?|capsules?|days?|weeks?|hours?)|(?:once|twice|thrice)\s+(?:daily|a day)|every\s+\d+\s+hours?|for\s+\d+\s+(?:days?|weeks?))\b", generated, re.I)
        if any(re.sub(r"\s+", "", claim.lower()) not in re.sub(r"\s+", "", evidence) for claim in dose_claims):
            instructions = []
            meds = "The generated medication details could not be verified in the retrieved excerpts. Check the current clinical guideline or consult a clinician."
    referral = str(result.get("referral_advice") or "Confirm the plan with the clinic team if there is any concern.")[:700] if isinstance(result, dict) else "Confirm the plan with the clinic team if there is any concern."
    danger = result.get("danger_signs", []) if isinstance(result, dict) else []
    danger = [str(x).strip()[:200] for x in danger if str(x).strip()][:8] if isinstance(danger, list) else []
    if not danger: danger = ["Go to the hospital immediately if breathing becomes difficult, the patient has fits, becomes confused, cannot drink, or becomes very weak."]
    if not grounded:
        referral = "No guideline-backed treatment plan was retrieved. Arrange clinical review or referral according to the patient's condition and local protocol."
        danger = ["Seek urgent hospital assessment for severe breathing difficulty, fits, reduced consciousness, inability to drink, or severe weakness."]
        warnings = []
    # Hard-coded instruction, not merely a prompt request.
    if instructions and not any(x.get("kind", "").lower() in ("danger_sign", "return") or re.search(r"hospital|danger|return|clinic", x["en"], re.I) for x in instructions):
        # The standalone danger-sign panel below remains visible; do not fabricate an instruction to pad this list.
        pass
    warnings = [str(x).strip()[:300] for x in (result.get("warnings", []) if isinstance(result, dict) and isinstance(result.get("warnings", []), list) else []) if str(x).strip()][:10]
    if grounded:
        all_plan_text = meds + " " + referral + " " + " ".join(danger + warnings) + " " + " ".join(i[k] for i in instructions for k in ("en", "ha", "pcm"))
        all_claims = re.findall(r"\b(?:\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|millilit(?:er|re)s?|tablets?|capsules?|days?|weeks?|hours?|%)|(?:once|twice|thrice)\s+(?:daily|a day)|every\s+\d+\s+hours?|for\s+\d+\s+(?:days?|weeks?))\b", all_plan_text, re.I)
        if any(re.sub(r"\s+", "", claim.lower()) not in re.sub(r"\s+", "", evidence) for claim in all_claims):
            instructions = []
            meds = "The generated medication details could not be verified in the retrieved excerpts. Check the current clinical guideline or consult a clinician."
            referral = "Confirm the plan with the clinic team and refer if the patient becomes worse."
            danger = ["Go to the hospital immediately if breathing becomes difficult, the patient has fits, becomes confused, cannot drink, or becomes very weak."]
            warnings = []
    if pregnant or (age is not None and age < 5) or tier == "RED":
        warnings.append("Confirm this plan with a clinician or refer the patient.")
    allergy_terms = [x.strip() for x in re.split(r"[,;]", allergies) if x.strip()]
    checked_text = meds + " " + " ".join(i[k] for i in instructions for k in ("en", "ha", "pcm"))
    for allergen in allergy_terms:
        if re.search(r"(?<!\w)" + re.escape(allergen) + r"(?!\w)", checked_text, re.I):
            warnings.append(f"Patient is allergic to {allergen}: this plan mentions {allergen}. Check before giving.")
    sources = [{"source": passages[x["n"]-1]["source"], "snippet": passages[x["n"]-1]["text"][:500]} for x in used_sources]
    return jsonify({"grounded": grounded, "instructions": instructions[:6], "medications": meds,
                    "referral_advice": referral, "danger_signs": danger, "sources": sources,
                    "warnings": warnings[:15]})


@app.route("/api/referral", methods=["POST"])
@login_required
def generate_referral():
    """Create a referral code. Besides the destination and reason it accepts the same clinical fields as
    /api/save_encounter (translation, symptoms, vitals, tier, diagnosis, medications), so the hospital that opens the
    code sees the whole visit even if the worker never pressed Save. With no patient_id it will create the patient
    from `patient_name`, which is what an emergency referral and a referral queued offline need."""
    data = request.get_json(silent=True) or {}
    reason = (data.get("reason") or "").strip()[:1000]
    enc = get_facility_encounter(data.get("encounter_id")) if data.get("encounter_id") else None
    if data.get("encounter_id") and not enc:
        return fail("Encounter not found.", 404)
    patient = resolve_patient(data, enc)
    new_name = re.sub(r"\s+", " ", str(data.get("patient_name") or "")).strip()[:100]
    if not patient and len(new_name) < 2:
        return fail("Choose or create a patient first.", 400)
    try:
        center_id = int(data.get("center_id"))
    except (TypeError, ValueError):
        center_id = None
    if not center_id or not reason:
        return fail("Destination center and reason are required.", 400)

    dest = db.session.get(MedicalCenter, center_id)
    if not dest:
        return fail("Invalid medical center.", 404)
    if dest.id == session["facility_id"]:
        return fail("Choose a different center. You are already at this one.", 400)

    try:
        if not patient:
            patient = Patient(facility_id=session["facility_id"], full_name=new_name, name_key=normalize_name(new_name),
                              created_by_worker_id=session["worker_id"])
            db.session.add(patient)
            db.session.flush()
        elif not enc:
            # A retried request (for example one queued offline that reached the server but lost its reply) must not
            # create a second referral for the same patient, hospital and reason.
            recent = Encounter.query.filter(
                Encounter.patient_id == patient.id, Encounter.facility_id == session["facility_id"],
                Encounter.destination_facility_id == dest.id, Encounter.referral_status == "pending",
                Encounter.referral_reason == reason, Encounter.created_at > utcnow() - timedelta(minutes=10),
            ).first()
            if recent:
                return jsonify({"encounter_id": recent.id, "referral_code": recent.referral_code,
                                "referral_qr": recent.referral_qr, "facility": dest.name,
                                "patient": patient.to_dict(), "patient_name": patient.full_name, "reason": reason})

        enc = enc or new_encounter(patient)
        attach_patient(enc, patient)
        apply_clinical(enc, data)
        code = enc.referral_code if enc.referral_code and enc.destination_facility_id == dest.id \
            else generate_referral_code(dest.short_code)
        enc.referral_reason = reason
        enc.referral_facility = dest.name
        enc.referral_code = code
        enc.referral_qr = make_qr_data_uri(code)
        enc.destination_facility_id = dest.id
        enc.referral_status = "pending"
        enc.current_stage = "referral"
        enc.status = "referred"
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return fail("Could not create the referral. Try again.", 500, e)

    return jsonify({"encounter_id": enc.id, "referral_code": code, "referral_qr": enc.referral_qr,
                    "facility": dest.name, "patient": patient.to_dict(), "patient_name": patient.full_name, "reason": reason})


@app.route("/api/referral/<int:encounter_id>/cancel", methods=["POST"])
@login_required
def cancel_referral(encounter_id):
    """The sending worker withdraws a referral made by mistake. The visit stays on the patient's record; only the
    code stops working. A referral a hospital has already received cannot be cancelled."""
    enc = get_facility_encounter(encounter_id)
    if not enc or not enc.referral_code or enc.companion_user_id:
        return fail("Referral not found.", 404)
    if enc.referral_status == "fulfilled":
        return fail("A hospital has already received this patient, so the referral cannot be cancelled.", 409)
    if enc.referral_status in ("revoked", "cancelled"):
        return jsonify({"status": enc.referral_status})
    enc.referral_status = "cancelled"
    enc.status = "active"
    enc.current_stage = "diagnosis" if enc.diagnosis_notes else "triage" if enc.triage_tier else "translation"
    db.session.commit()
    return jsonify({"status": "cancelled"})


@app.route("/api/lookup", methods=["POST"])
@login_required
def lookup_patient():
    data = request.get_json(silent=True) or {}
    code = (data.get("code") or "").strip().upper()
    if not code:
        return fail("Please enter a referral code.", 400)

    src = Encounter.query.filter_by(referral_code=code).first()
    if not src:
        return fail("No patient found with this code.", 404)

    if src.referral_status == "revoked":
        return fail("This referral code was cancelled by the patient and is no longer valid.", 410)
    if src.referral_status == "cancelled":
        return fail("This referral code was cancelled by the health worker who sent it and is no longer valid.", 410)

    current_fid = session["facility_id"]
    current_fname = session.get("facility_name")

    if src.destination_facility_id and src.destination_facility_id != current_fid:
        if src.triage_tier == "RED" and src.referral_status == "pending":
            src.destination_facility_id = current_fid
            if current_fname:
                src.referral_facility = current_fname
        elif src.referral_status == "fulfilled":
            dest_center = db.session.get(MedicalCenter, src.destination_facility_id)
            dest_name = dest_center.name if dest_center else "another facility"
            return fail(f"This referral code was already checked in at {dest_name}.", 403)
        else:
            return fail("Access denied: this referral is addressed to a different facility.", 403)
    elif not src.destination_facility_id:
        src.destination_facility_id = current_fid
        if current_fname:
            src.referral_facility = current_fname

    try:
        local = receive_referral(src)
        if src.referral_status == "pending":
            src.referral_status = "fulfilled"
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return fail("Could not open this referral. Try again.", 500, e)

    from_center = None
    origin_id = src.origin_facility_id or src.facility_id
    if origin_id:
        mc = db.session.get(MedicalCenter, origin_id)
        if mc:
            from_center = mc.name
    if not from_center:
        from_center = "Patient Self-Referral (Companion)"

    vitals = {}
    if src.vitals_json:
        try:
            vitals = json.loads(src.vitals_json)
        except (TypeError, ValueError):
            vitals = {}

    return jsonify({
        "encounter_id": local.id,
        "patient": local.patient.to_dict() if local.patient else None,
        "patient_name": src.patient_name,
        "referral_code": src.referral_code,
        "facility": src.referral_facility or current_fname,
        "from_facility": from_center,
        "reason": src.referral_reason,
        "referral_status": src.referral_status,
        "triage_tier": src.triage_tier,
        "triage_notes": src.triage_notes,
        "diagnosis": src.diagnosis_notes,
        "medications": src.diagnosis_medications,
        "treatment_given": json.loads(src.treatment_given) if src.treatment_given else [],
        "translation": src.translation,
        "vitals": vitals,
        "created_at": src.created_at.strftime("%Y-%m-%d %H:%M") if src.created_at else "",
    })


# ==========================================
# 10. VOICE COMPANION & IN-MEMORY EMERGENCY
# ==========================================
EMERGENCY_PATTERNS = re.compile(
    r"\b("
    r"ruwa ya zuba|jini yana zuba|jini na fita|farfadiya|numfashi da kyar|zawo mai tsanani|"
    r"water don break|blood de rush|blood dey rush|pikin de shake|breath no de catch|belly de pain well well|"
    r"water broke|water break|heavy bleeding|bleeding heavily|convulsion|convulsing|cannot breathe|can't breathe|unconscious"
    r")\b",
    re.IGNORECASE
)


# ---- Companion identity & passes: every phone number is its own private record ----
# The patient companion always lets Whisper auto-detect each utterance's language.
# The GPT translator turns the patient's Hausa/Pidgin into English BEFORE the LiteLLM model answers (on by default,
# because a dedicated translator is far better at Hausa). Set COMPANION_PRETRANSLATE=0 only to skip it for speed tests.
COMPANION_PRETRANSLATE = os.getenv("COMPANION_PRETRANSLATE", "1") != "0"
# Meta-reasoning: the translator offers 3 ranked readings of what the patient said and plain Python (decide_route)
# decides whether to answer, ask "did you mean X or Y?", or ask them to repeat. Margin = top confidence minus
# second confidence, in points out of 100. Set COMPANION_META_REASONING=0 to switch it off.
COMPANION_META_REASONING = os.getenv("COMPANION_META_REASONING", "1") != "0"
# The same router for the health worker's intake (/api/translate). Set INTAKE_META_REASONING=0 to switch it off.
INTAKE_META_REASONING = os.getenv("INTAKE_META_REASONING", "1") != "0"
CONFIDENT_MARGIN = int(os.getenv("CONFIDENT_MARGIN", "25"))
MIN_TOP_CONFIDENCE = int(os.getenv("MIN_TOP_CONFIDENCE", "40"))


def decide_route(options):
    """Margin-of-victory router. Pure Python, no AI call. `options` is [{"text", "confidence"}].

    confident      -> the top reading wins by CONFIDENT_MARGIN or more: pass 1 translation
    ambiguous      -> two readings are close: pass the top 2
    unintelligible -> nothing is trusted (top reading below MIN_TOP_CONFIDENCE, so the split is nearly flat): pass none
    """
    ranked = sorted(options or [], key=lambda o: o["confidence"], reverse=True)
    if not ranked:
        return {"mode": "unintelligible", "translations": [], "margin": 0}
    top = ranked[0]["confidence"]
    margin = top - (ranked[1]["confidence"] if len(ranked) > 1 else 0)
    if top < MIN_TOP_CONFIDENCE:
        mode, keep = "unintelligible", 0
    elif margin >= CONFIDENT_MARGIN:
        mode, keep = "confident", 1
    else:
        mode, keep = "ambiguous", 2
    return {"mode": mode, "translations": [o["text"] for o in ranked[:keep]], "margin": margin}


def patient_clear_emergency_signal(text):
    """Match an explicit danger sign, but do not count a plainly negated English statement."""
    value = str(text or "")
    for match in EMERGENCY_PATTERNS.finditer(value):
        prefix = value[max(0, match.start() - 55):match.start()]
        if re.search(
            r"\b(?:no|not|never|without|don't|dont|do not|isn't|is not|am not|wasn't|was not)"
            r"(?:\W+\w+){0,3}\W*$", prefix, re.I
        ):
            continue
        return True
    return False


def emergency_reading(user_text, options):
    """Use the original utterance or a high-confidence translation to detect a reported danger sign."""
    ranked = sorted(options or [], key=lambda item: item.get("confidence", 0), reverse=True)
    if patient_clear_emergency_signal(user_text):
        return ranked[0]["text"] if ranked else None
    if ranked and ranked[0].get("confidence", 0) >= 80 and patient_clear_emergency_signal(ranked[0]["text"]):
        return ranked[0]["text"]
    return None


def get_companion(phone, create=True):
    user = CompanionUser.query.filter_by(phone_number=phone).first()
    if user or not create:
        return user
    try:
        user = CompanionUser(phone_number=phone, preferred_language="ha")
        db.session.add(user)
        db.session.flush()
    except IntegrityError:  # two requests registered the same number at once
        db.session.rollback()
        user = CompanionUser.query.filter_by(phone_number=phone).first()
    return user


def pending_passes(user):
    """This user's unclaimed referral codes, newest first. Other users' codes can never appear here."""
    return (Encounter.query
            .filter(Encounter.companion_user_id == user.id,
                    Encounter.referral_status == "pending",
                    Encounter.referral_code.isnot(None))
            .order_by(Encounter.created_at.desc()))


def pass_payload(enc):
    return {"code": enc.referral_code, "qr": enc.referral_qr,
            "hospitals": enc.pass_hospitals or enc.referral_facility, "location": enc.pass_location}


def revoke_companion_referral(user):
    """Cancel the user's unclaimed referral. Returns 'revoked', 'claimed' (a hospital already took it) or 'none'.
    The caller commits."""
    pending = pending_passes(user).all()
    if pending:
        for enc in pending:
            enc.referral_status = "revoked"
            enc.status = "cancelled"
            enc.updated_at = utcnow()
        return "revoked"
    last = (Encounter.query.filter(Encounter.companion_user_id == user.id, Encounter.referral_code.isnot(None))
            .order_by(Encounter.created_at.desc()).first())
    if last and last.referral_status == "fulfilled" and last.updated_at \
            and (utcnow() - last.updated_at).total_seconds() < 12 * 3600:
        return "claimed"
    return "none"


# ---- "Cancel my referral" in the patient's own words (Hausa, Pidgin or English) ----
# Deterministic first, so cancelling is instant and works even when the AI service is slow or down.
# The AI model also reports `referral_action: "cancel"` as a fallback for phrasings these words do not cover.
_REVOKE_HA = ("soke", "sokar", "sokewa", "janye", "fasa", "goge", "cire", "kashe", "share")
_REVOKE_EN = {"cancel", "cancelled", "canceled", "revoke", "revoked", "withdraw", "delete", "remove", "erase", "annul"}
_REVOKE_PCM = {"comot", "scrap"}
_NOUN_HA = ("lamba", "tikiti", "turawa", "tura", "izini", "takardar")
_NOUN_EN = {"referral", "refer", "code", "pass", "ticket"}
_NO_NEED = re.compile(
    r"\b(?:ba ?(?:na|ni) (?:bukata|bukatar|so|son)|ban (?:bukata|bukatar|so|son)|bana (?:bukata|bukatar|so|son)|"
    r"no need|(?:do not|dont|don t|no longer|not) (?:need|want)|i no (?:need|want))\b")
# "don't cancel", "kar ka soke", "ba na so in soke": the person is saying the opposite
_NEGATED_VERB = re.compile(
    r"\b(?:do not|dont|don t|never|kar|karka|karki|kada|ba ?(?:na|ni) so in|bana so in|ban so in|ba na son)\b"
    r"(?: \w+){0,2} (?:soke|sokar|sokewa|janye|fasa|goge|cire|kashe|share|cancel|revoke|withdraw|delete|remove|erase|comot)")
_QUESTION_ONLY = re.compile(r"^(?:how|ta yaya|yaya)\b")

REVOKE_MESSAGES = {
    "ha": {
        "revoked": "An soke lambar turawarka. Ba za a iya amfani da ita a asibiti ba yanzu. Idan ka sake bukatar taimako, kawai ka gaya mini.",
        "claimed": "An riga an karbi lambar turawarka a asibiti, don haka ba za a iya soke ta ba.",
        "none": "Ban ga wata lambar turawa da ke jiran amfani a wajenka ba.",
    },
    "pcm": {
        "revoked": "I don cancel your referral code. Dem no fit use am for hospital again. If you need help later, just talk to me.",
        "claimed": "Hospital don already take your referral code, so I no fit cancel am again.",
        "none": "I no see any referral code wey dey wait for you.",
    },
    "en": {
        "revoked": "Your referral code has been cancelled and can no longer be used at a hospital. If you need help again, just tell me.",
        "claimed": "A hospital has already accepted your referral code, so it can't be cancelled any more.",
        "none": "I don't see any unclaimed referral code for you.",
    },
}


# Asked when the router cannot trust ANY reading of the audio. No AI call, so it is instant.
REPEAT_MESSAGES = {
    "ha": "Yi haƙuri, ban ji sosai ba. Don Allah a sake faɗa a hankali.",
    "pcm": "Sorry, I no hear you well. Abeg talk am again, slowly.",
    "en": "Sorry, I could not hear that clearly. Please say it again, slowly.",
}


def detect_revoke_request(raw):
    """(is_revoke, reply_language) for a transcript that asks to cancel a referral code."""
    t = re.sub(r"[’'`]", " ", (raw or "").lower())
    t = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()
    if not t or _QUESTION_ONLY.match(t):
        return False, None
    words = t.split()
    wset = set(words)
    noun_ha = any(w.startswith(_NOUN_HA) for w in words)
    if not (noun_ha or wset & _NOUN_EN):
        return False, None
    verb_ha = any(w.startswith(_REVOKE_HA) for w in words)
    verb_other = bool(wset & (_REVOKE_EN | _REVOKE_PCM))
    if verb_ha or verb_other:
        if _NEGATED_VERB.search(t):
            return False, None
        hit = True
    else:
        hit = bool(_NO_NEED.search(t))  # "I don't need the code any more"
    if not hit:
        return False, None
    if verb_ha or noun_ha or re.search(r"\bba ?(?:na|ni)\b", t):
        return True, "ha"
    if wset & ({"comot", "scrap", "abeg", "dey", "wan", "wetin", "oga"}):
        return True, "pcm"
    return True, "en"


def reply_lang_code(detected):
    d = str(detected or "").lower()
    return "ha" if "haus" in d else "pcm" if "pidgin" in d else "en"


def save_exchange(user, user_text, translated, answer_local, answer_en, keywords=None):
    db.session.add_all([
        ChatMessage(user_id=user.id, role="user", original_text=user_text, translated_text=translated),
        ChatMessage(user_id=user.id, role="ai", original_text=answer_local, translated_text=answer_en),
    ])
    kws = [str(k).strip() for k in (keywords or []) if str(k).strip()][:10]
    if kws:
        memory = MemoryIndex(user_id=user.id, context_chunk=f"User: {translated}\nAI: {answer_en}")
        memory.keywords = [get_or_create_keyword(k) for k in kws]
        db.session.add(memory)


PATIENT_MEDICATION_TERMS = re.compile(
    r"\b(?:paracetamol|acetaminophen|ibuprofen|aspirin|amoxicillin|artemether|lumefantrine|coartem|"
    r"metronidazole|ciprofloxacin|azithromycin|chloroquine|quinine|artesunate|antimalarial|antibiotic|"
    r"antibiotics|antihistamine|antacid|insulin|inhaler|steroid|tablet|tablets|capsule|capsules|"
    r"medicine|medicines|medication|medications|drug|drugs|dose|dosage|mg|mcg|milligram|milligrams|"
    r"prescription|take one|take two|twice daily|once daily|every \d+ hours?|magani|magunguna|kwaya|allura|"
    r"oral rehydration|\bors\b|herbal remedy|herbal medicine|painkiller|analgesic|antifungal|antiviral|"
    r"antihypertensive|dewormer|deworming|supplement|vitamin|injection|syrup)\b", re.I
)


def patient_safe_guideline_passages(passages):
    """Keep supported non-drug sentences while excluding medication-bearing sentences."""
    safe = []
    unsafe_section = re.compile(
        r"\b(drug|medicine|medication|dosage|dose|pharmacolog|treatment regimen|prescri)\b", re.I
    )
    for item in passages or []:
        raw_text = str(item.get("text") or "")
        source = str(item.get("source") or "Guideline")[:200]

        # KB chunks often combine self-care guidance and medication paragraphs. Filter at sentence/line
        # level so one medication reference does not erase every safe instruction in the same chunk.
        fragments = re.split(r"(?<=[.!?])\s+|\r?\n+", raw_text)
        kept = []
        for fragment in fragments:
            fragment = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", fragment).strip()
            if len(fragment) < 12:
                continue
            if unsafe_section.search(fragment) or PATIENT_MEDICATION_TERMS.search(fragment):
                continue
            kept.append(fragment)

        if kept:
            safe.append({"text": " ".join(kept)[:900], "source": source})
        if len(safe) >= 4:
            break
    return safe


def patient_referral_intent(user_text, translated_text=None, recent_chat="", pending_emergency=None):
    """Require clear referral intent; a mixed request for symptom relief must be clarified first."""
    raw = str(translated_text or user_text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", raw)
    text = re.sub(r"\s+", " ", text).strip()

    referral_terms = r"(?:hospital code|referral code|referral|hospital pass|hospital)"
    asking_if_needed = bool(re.search(
        r"\b(?:do i need|should i get|would i need|do i have to get|is .{0,25} necessary)\b"
        r".{0,45}\b(?:hospital code|referral code|referral|hospital pass)\b", text
    ))
    explicit_request = bool(re.search(
        rf"\b(?:i need|i want|i would like|can i get|can i have|can you get|please get|give me|make me|generate)\b"
        rf".{{0,45}}\b{referral_terms}\b|\b(?:get|give|generate|create)\s+(?:me\s+)?(?:a\s+)?{referral_terms}\b",
        text,
    ))
    refusal = bool(re.search(
        r"\b(?:i do not want|i don t want|i dont want|i do not need|i don t need|i dont need)\b"
        r".{0,45}\b(?:hospital code|referral code|referral|hospital pass)\b", text
    ))
    self_care_request = bool(re.search(
        r"\b(?:what can i do|what should i do|anything i can do|something i can do|"
        r"make me feel|make it feel|make this feel|feel less|subside|relieve|relief|ease|"
        r"stop feeling|less nauseous|symptom relief)\b", text
    ))

    # If the person combines a code phrase with a request for symptom relief, the meaning is not settled.
    # Do not let a language model turn that mixed statement into a real referral.
    if asking_if_needed or refusal or (explicit_request and self_care_request):
        return False
    if explicit_request:
        return True

    # Emergency code creation after an offer requires a clear affirmative response to the latest assistant offer.
    pending_active = bool(pending_emergency and pending_emergency.get("active"))
    if pending_active:
        lines = [line.strip() for line in str(recent_chat or "").splitlines() if line.strip()]
        last_ai = next((line.split(":", 1)[1].strip().lower() for line in reversed(lines)
                       if line.lower().startswith(("ai:", "assistant:"))), "")
        offered = bool(re.search(r"\b(?:would you like|do you want|shall i|can i offer|offer you)\b"
                                 r".{0,80}\b(?:code|referral|hospital)\b", last_ai))
        affirmative = bool(re.fullmatch(
            r"(?:yes|yeah|yep|okay|ok|please|sure|i do|that would help|ina so|eh|toh|ehn)", text
        ))
        return offered and affirmative
    return False


def patient_referral_conflicts_with_self_care(user_text, translated_text=None):
    """True when a message mentions requesting a code but also asks for symptom relief."""
    text = re.sub(r"[^a-z0-9\s]", " ", str(translated_text or user_text or "").lower())
    text = re.sub(r"\s+", " ", text).strip()
    referral_request = bool(re.search(
        r"\b(?:i need|i want|i would like|can i get|can you get|please get|give me|make me|generate)\b"
        r".{0,45}\b(?:hospital code|referral code|referral|hospital pass)\b", text
    ))
    self_care_request = bool(re.search(
        r"\b(?:what can i do|what should i do|anything i can do|something i can do|"
        r"make me feel|make it feel|make this feel|feel less|subside|relieve|relief|ease|"
        r"stop feeling|less nauseous|symptom relief)\b", text
    ))
    refusal = bool(re.search(
        r"\b(?:i do not want|i don t want|i dont want|i do not need|i don t need|i dont need)\b"
        r".{0,45}\b(?:hospital code|referral code|referral|hospital pass)\b", text
    ))
    return refusal or (referral_request and self_care_request)


def patient_reply_is_safe(text):
    """Conservative output guard: reject explicit drug/dose language and medication advice."""
    value = str(text or "")
    if PATIENT_MEDICATION_TERMS.search(value):
        return False
    if re.search(r"\b(sha|shan|take|swallow|drink)\b.{0,45}\b(tablet|capsule|medicine|drug|dose|syrup)\b", value, re.I):
        return False
    return True


def patient_safe_refusal(language="en"):
    code = str(language or "en").lower()
    if code in ("ha", "hausa"):
        return "Ba zan iya tabbatar da wannan shawarar cikin aminci ba. Don Allah ka tuntubi ma'aikacin lafiya domin a duba ka."
    if code in ("pcm", "pidgin"):
        return "I no fit confirm say this advice safe for you. Abeg talk to health worker make dem check you."
    return "I cannot confirm that advice is safe for you. Please speak with a health worker."


def patient_safe_history(value):
    """Redact whole history lines that contain medication/dose content before they reach the patient model."""
    kept = []
    for line in str(value or "").splitlines():
        if not PATIENT_MEDICATION_TERMS.search(line):
            kept.append(line)
    return "\n".join(kept)[:5000]


COMPANION_SYSTEM_PROMPT = """You are the SmartHealth Companion: a warm, calm, trustworthy community health educator talking with a person in Nigeria BY VOICE. Your reply is read aloud. Be conversational, patient and clear—not robotic or abrupt.

LANGUAGE
- Detect the language of the ORIGINAL message (Hausa, Nigerian Pidgin or English) and reply ONLY in that language. Never mix languages.
- Use simple everyday spoken language. Hausa: natural spoken Hausa. Pidgin: natural, never exaggerated.
- Speech recognition may mishear words. Use the whole sentence and recent conversation; never invent symptoms. If genuinely unclear, ask the person to repeat.
- The LATEST patient message is authoritative for what they mean now. They may correct, retract or clarify something said earlier. Acknowledge corrections and do not keep treating a retracted statement as confirmed. Keep earlier context only when it has not been corrected.
- Determine the response language independently for EVERY turn. Never inherit the language from the greeting, previous reply, stored profile, or earlier messages.

CONVERSATION
- Respond to the immediate concern first, acknowledge what they said, and explain the relevant point in everyday language.
- Use the recent conversation and past context. Do not ask them to repeat information they already gave.
- When important context is missing, ask ONE or TWO focused, relevant follow-up questions. Adapt the next question to their answer.
- Do not interrogate them or ask questions just to keep the conversation going. If enough is known, give a useful explanation, safe next step, warning signs and when to seek care.
- Give a complete but concise spoken response: usually 3–5 short sentences, roughly 45–100 words. No lists, headings, markdown, emojis or links.

STRICT PATIENT-SIDE SAFETY BOUNDARY
- You are a patient education companion, NOT a prescriber or clinical treatment engine.
- NEVER name, recommend, suggest, explain how to use, or give instructions for any medication, drug, tablet, capsule, syrup, supplement or medicinal substance. NEVER give doses, strengths, timing or duration.
- Do not tell the person to ingest medicinal substances or home remedies. Do not suggest herbal preparations or unverified remedies.
- This prohibition applies even if medication information appears in conversation history, a retrieved excerpt, a translation, or a fallback. Do not repeat or summarize it.
- You may give ONLY non-drug self-care or first-aid steps explicitly supported by the supplied PATIENT-SAFE GUIDELINE EXCERPTS. Do not invent a remedy or imply that a measure came from a guideline when no safe excerpt supports it.
- If no safe guideline excerpt supports a self-care instruction, explain that you cannot confirm a safe home measure from the available guidance and recommend clinical assessment. You may still explain symptoms, warning signs and care-seeking.
- Never diagnose with certainty, promise a cure, or tell anyone to stop treatment already given by a health worker.
- Take extra care with pregnancy, newborns, children under 5, older people and long-term illness. Recommend timely clinical assessment when uncertain.
- Fever in Nigeria should be assessed/tested at a clinic rather than guessed at. A baby or small child with fever needs same-day assessment.
- Never shame or lecture. Respect culture and religion.
- If someone talks about harming themselves, respond gently, encourage them to stay with someone trusted and seek immediate help at the nearest hospital or call 112.

EMERGENCIES (is_emergency = true)
Heavy bleeding; bleeding or water breaking in pregnancy; fits or convulsions; hard or noisy breathing; not waking or not responding; chest pain; sudden severe headache with stiff neck or confusion; face drooping, one-sided weakness or slurred speech; snake bite; bad burns; poisoning or swallowing chemicals; a baby who is floppy, will not feed or is very hot; severe dehydration; thoughts of suicide. Mild or ordinary symptoms are NOT emergencies.
- Pregnancy by itself, dizziness by itself, nausea by itself, or an unclear/misheard symptom is NOT enough to label an emergency or automatically offer an emergency pass. Ask focused questions and recommend appropriate clinical assessment when warranted. Only danger signs actually reported by the patient justify emergency classification. Do not convert uncertainty into an emergency.
- In an emergency say plainly to go to the nearest hospital NOW. Then offer a hospital code if they do not already have one.
- spoken_location is ONLY the place name (town, area or LGA) the person said. Otherwise null.

REFERRAL CODE
- Mentioning a hospital, code or referral is NOT by itself a request to create one.
- CREATE only when the person clearly and directly asks for a hospital/referral code, or clearly says yes to your most recent explicit offer of one during an active emergency.
- If the person both mentions a code and asks what they can do to relieve symptoms, clarify which help they want. Do NOT create a code while intent is mixed or uncertain.
- A place name is never consent. Do not create a code merely because the person names a town or hospital.
- If you advise a hospital because it is serious but they did not ask, offer a code and wait for a clear yes before creating it.
- When creating, say the code is on their screen. Never invent or speak the code itself.
- If they already have a code, never create another. CANCEL only when they clearly ask to cancel; otherwise ask if uncertain.

OUTPUT: return ONLY one valid JSON object. No markdown fences or extra text."""


def answer_patient(user_text, translated_text, past_memories, recent_chat, pending_emergency=None, active_pass=None,
                   alt_translation=None, patient_guidelines=None, preferred_language="en", response_language=None):
    pending_active = bool(pending_emergency and pending_emergency.get("active"))
    context = []
    language_names = {"ha": "Hausa", "pcm": "Nigerian Pidgin", "en": "English"}
    if response_language in language_names:
        context.append(
            f"BINDING CURRENT-TURN RESPONSE LANGUAGE: {language_names[response_language]}. "
            "Write answer_local entirely in this language, even if the conversation history uses another language. "
            "Do not infer a different language from the stored profile or prior turns."
        )
    else:
        context.append(
            "CURRENT-TURN RESPONSE LANGUAGE: identify it from the ORIGINAL MESSAGE only. "
            "Do not use the language of the previous turn, greeting, stored profile or translation as the language cue."
        )
    if pending_active:
        context.append(
            f'ACTIVE EMERGENCY: the person already reported an emergency ("{pending_emergency.get("reason")}"). '
            'Check RECENT CONVERSATION. If you already offered a hospital code, create one only after a clear yes. '
            'Naming a place is NOT consent. If you have not offered yet, offer it. If they refuse a code, accept kindly '
            'but continue to advise urgent hospital care because the emergency remains active.')
    if active_pass:
        context.append(f'ACTIVE REFERRAL CODE: the person already has an unclaimed code, shown on their screen, valid at: '
                       f'{active_pass.get("hospitals") or "nearby hospitals"}. Do not create another. Do not say the code aloud.')
    else:
        context.append("The person has no unclaimed referral code.")
    context.append(f"PAST CONTEXT (their history):\n{past_memories or 'No past history.'}")
    context.append(f"RECENT CONVERSATION:\n{recent_chat or 'This is the first message.'}")
    safe_guidelines = patient_guidelines or []
    if safe_guidelines:
        context.append("PATIENT-SAFE GUIDELINE EXCERPTS (the ONLY source for non-drug self-care instructions):\n" +
                       "\n".join(f"[{i+1}] {x['source']}: {x['text']}" for i, x in enumerate(safe_guidelines)))
    else:
        context.append("NO PATIENT-SAFE GUIDELINE EXCERPTS WERE RETRIEVED. Do not recommend any home remedy or self-care measure. Explain that safe home guidance cannot be confirmed from the available guideline material and recommend clinical assessment as appropriate.")
    context.append(f'ORIGINAL MESSAGE (speech-to-text; decides the reply language):\n"{user_text}"')
    if translated_text and alt_translation:
        context.append(
            "UNCERTAIN HEARING: speech recognition could not settle what the person meant. They most likely said "
            f'ONE of these:\n(A) "{translated_text}"\n(B) "{alt_translation}"\n'
            "Do NOT give health advice, reassurance or a diagnosis yet, and do not pick one for them. Instead ask "
            "ONE short, friendly question, in the language of the ORIGINAL message, that puts both meanings in "
            'simple words so they can say which one they meant. Set "is_emergency" to true only if the ORIGINAL '
            'message itself clearly describes an emergency. Leave "spoken_location" null and "referral_action" "none".')
    elif translated_text:
        context.append(f'ENGLISH TRANSLATION (authoritative meaning, already checked; rely on it):\n"{translated_text}"')

    user_english_line = "" if translated_text else \
        '"user_english": "The ORIGINAL message in clear natural English. Add nothing that was not said.",\n  '
    schema = """Return exactly this JSON:
{
  {user_english_line}"answer_local": "Your spoken answer in the detected language.",
  "answer_english": "A concise English summary of the response, for the record.",
  "detected_language": "Hausa" or "Pidgin" or "English",
  "keywords": ["up to 6 lowercase words: the key symptom or condition words in English, plus the same words as the person said them"],
  "is_emergency": true or false,
  "emergency_reason": "One short sentence, or null",
  "spoken_location": "Place name only, or null",
  "referral_action": "none" or "create" or "cancel"
}""".replace("{user_english_line}", user_english_line)
    messages = [
        {"role": "system", "content": COMPANION_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(context) + "\n\n" + schema},
    ]
    try:
        res = parse_json_reply(llm_text(messages, 0.2, max_tokens=600))
    except Exception:
        logger.exception("Patient answer failed")
        res = {
            "user_english": translated_text or user_text,
            "answer_english": "I cannot confirm a safe home-care step from the available guidance. Please speak with a health worker.",
            "answer_local": patient_safe_refusal(response_language or preferred_language or "en"),
            "detected_language": {"ha": "Hausa", "pcm": "Pidgin"}.get(response_language or preferred_language, "English"),
            "keywords": [],
            "is_emergency": pending_active,
            "emergency_reason": pending_emergency.get("reason") if pending_active else None,
            "spoken_location": None,
            "referral_action": "none",
        }

    # The translator's language classification belongs to this utterance only. Enforce it on the reply metadata.
    if response_language in language_names:
        res["detected_language"] = language_names[response_language]

    # Deterministic emergency gate: pregnancy/dizziness/unclear wording alone must never become an emergency.
    # Only a danger sign in the original transcript or a confident English translation can activate this flag.
    emergency_confirmed = patient_clear_emergency_signal(user_text)
    if not emergency_confirmed and translated_text and not alt_translation:
        emergency_confirmed = patient_clear_emergency_signal(translated_text)
    res["is_emergency"] = bool(pending_active or emergency_confirmed)
    if emergency_confirmed and not res.get("emergency_reason"):
        res["emergency_reason"] = "A reported danger sign needs urgent clinical assessment."
    elif not emergency_confirmed and not pending_active:
        res["emergency_reason"] = None

    # A final hard guard prevents explicit medication/dose advice from reaching the patient UI or TTS.
    if not patient_reply_is_safe(res.get("answer_local", "")) or not patient_reply_is_safe(res.get("answer_english", "")):
        res["answer_local"] = patient_safe_refusal(res.get("detected_language"))
        res["answer_english"] = "Please speak with a health worker for safe clinical assessment."
    return res


def revoke_response(user_text, reply, lang, outcome):
    return jsonify({
        "user_text": user_text,
        "ai_text_local": reply,
        "audio_url": None,                       # fetched separately by /api/patient_tts so the text appears at once
        "tts_lang": "ha" if lang == "ha" else "en",
        "emergency_alert": {"is_emergency": False, "reason": None},
        "auto_referral": None,
        "referral_revoked": True,                # the page clears its ticket and any pending-emergency state
        "revoke_outcome": outcome,
    })


def repeat_response(user_text, reply, lang):
    return jsonify({
        "user_text": user_text,
        "ai_text_local": reply,
        "audio_url": None,                       # fetched separately by /api/patient_tts, as for every reply
        "tts_lang": "ha" if lang == "ha" else "en",
        "emergency_alert": {"is_emergency": False, "reason": None},
        "auto_referral": None,
        "referral_revoked": False,
    })


@app.route("/api/patient_voice", methods=["POST"])
def patient_voice():
    t0 = time.time()
    phone = clean_phone(request.form.get("phone_number"))
    audio_file = request.files.get("audio")
    if not phone or not audio_file:
        return fail("Missing a valid phone number or audio.", 400)

    try:
        user_text = transcribe(audio_file, language=None, prompt=STT_PROMPT_COMPANION)
    except ValueError as e:
        return fail(str(e), 400)
    except Exception as e:
        if getattr(e, "status_code", None) == 429:
            return fail("Too many people are talking right now. Please try again in a minute.", 429, e)
        return fail("Could not understand the audio. Please speak clearly.", 400, e)
    t1 = time.time()

    try:
        patient = get_companion(phone)

        # In-memory pending referral recovery (sent by this phone's own page)
        raw_pending = request.form.get("pending_emergency")
        pending_emergency = None
        if raw_pending:
            try:
                pending_emergency = json.loads(raw_pending)
            except Exception:
                pending_emergency = None
        pending_active = bool(pending_emergency and pending_emergency.get("active"))

        # Fast path: "I want to cancel my referral" is handled instantly, with no AI call.
        is_revoke, rlang = detect_revoke_request(user_text)
        if is_revoke:
            outcome = revoke_companion_referral(patient)
            save_exchange(patient, user_text, user_text, REVOKE_MESSAGES[rlang][outcome], REVOKE_MESSAGES["en"][outcome])
            db.session.commit()
            logger.info("patient_voice revoke (%s): stt=%.1fs total=%.1fs", outcome, t1 - t0, time.time() - t0)
            return revoke_response(user_text, REVOKE_MESSAGES[rlang][outcome], rlang, outcome)

        # The GPT translator goes first (it handles Hausa well). Passing the language hint helps it; on failure it
        # returns None and the LiteLLM model translates inside its own answer.
        translated = alt_translation = None
        mode = "confident"
        heard_lang = None
        if COMPANION_PRETRANSLATE:
            stt_lang = None  # auto-detect each utterance; never lock the whole chat to one language
            options = None
            if COMPANION_META_REASONING:
                # Always detect this utterance's language, including while awaiting a location.
                # A pending location is treated as a place-name answer, not passed through ambiguity routing.
                options, heard_lang = translation_options(user_text, stt_lang)
            if options:
                if pending_active:
                    translated = options[0]["text"]
                    alarming = None
                else:
                    route = decide_route(options)
                    alarming = emergency_reading(user_text, options)
                    if alarming:
                        translated = alarming
                    else:
                        mode = route["mode"]
                        translated = route["translations"][0] if route["translations"] else options[0]["text"]
                        if mode == "ambiguous":
                            alt_translation = route["translations"][1]
                    logger.info("patient_voice meta: mode=%s margin=%s emergency_override=%s", route["mode"], route["margin"], bool(alarming))
            else:
                translated = translate_text(user_text, "English", stt_lang)   # translator off or no usable options

        # Nothing is trustworthy: ask them to repeat, with no AI call, no advice and nothing remembered.
        if mode == "unintelligible":
            rlang = heard_lang or "en"
            save_exchange(patient, user_text, "(unclear speech)", REPEAT_MESSAGES[rlang], REPEAT_MESSAGES["en"])
            db.session.commit()
            logger.info("patient_voice repeat-request: stt=%.1fs total=%.1fs", t1 - t0, time.time() - t0)
            return repeat_response(user_text, REPEAT_MESSAGES[rlang], rlang)

        recent = (ChatMessage.query.filter_by(user_id=patient.id)
                  .order_by(ChatMessage.created_at.desc()).limit(8).all())[::-1]
        recent_text = patient_safe_history("\n".join(
            f"{m.role}: {m.translated_text or m.original_text}" for m in recent
        ))

        # Long-term memory: matches on this person's own words, plus their two latest memories.
        memories = []
        keywords = extract_search_keywords(translated or user_text)
        mem_q = MemoryIndex.query.filter(MemoryIndex.user_id == patient.id)
        if keywords:
            memories = (mem_q.filter(MemoryIndex.keywords.any(Keyword.word.in_(keywords)))
                        .order_by(MemoryIndex.created_at.desc()).limit(3).all())
        seen = {m.id for m in memories}
        memories += [m for m in mem_q.order_by(MemoryIndex.created_at.desc()).limit(2).all() if m.id not in seen]
        long_term = patient_safe_history("\n".join(f"Past Context: {m.context_chunk}" for m in memories))

        # The AI is told about the person's current code, so it knows whether to offer one, point to it, or cancel it.
        active = pending_passes(patient).first()
        has_pass = active is not None
        t2 = time.time()
        patient_query = (translated or user_text)[:500]
        raw_patient_passages = kb_search("patient education and warning signs: " + patient_query, 8)
        safe_patient_passages = patient_safe_guideline_passages(raw_patient_passages)
        referral_intent_translation = translated
        ai = answer_patient(user_text, translated, long_term, recent_text,
                            pending_emergency=pending_emergency,
                            active_pass=pass_payload(active) if active else None,
                            alt_translation=alt_translation,
                            patient_guidelines=safe_patient_passages,
                            preferred_language="en",
                            response_language=heard_lang)
        t3 = time.time()
        translated = str(ai.get("user_english") or translated or user_text)
        if alt_translation:   # keep the doubt on the record so the next turn knows the reading was a guess
            translated = f"(unclear) {translated} OR {alt_translation}"
        detected = str(ai.get("detected_language", "English"))
        lang = reply_lang_code(detected)
        action = str(ai.get("referral_action") or "none").strip().lower()

        # The model may interpret language, but only a deterministic intent check can authorize a real pass.
        # Mixed code + symptom-relief requests are treated as clarification, never consent.
        referral_authorized = patient_referral_intent(
            user_text, referral_intent_translation, recent_text, pending_emergency=pending_emergency
        ) and not alt_translation
        if action == "create" and not referral_authorized:
            action = "none"
            ai["referral_action"] = "none"
            if patient_referral_conflicts_with_self_care(user_text, referral_intent_translation):
                # Do not let a blocked referral response falsely tell the person a code was created.
                if lang == "ha":
                    ai["answer_local"] = "Ina so in tabbatar na fahimce ka da kyau. Kana neman lambar zuwa asibiti ne, ko kana son sanin abin da za ka iya yi don rage alamun da kake ji?"
                elif lang == "pcm":
                    ai["answer_local"] = "Make I understand you well. You want hospital referral code, or you want know wetin you fit do to make the way you dey feel reduce?"
                else:
                    ai["answer_local"] = "I want to make sure I understand you correctly. Are you asking for a hospital referral code, or are you asking what you can do to ease the symptoms you're feeling?"
                ai["answer_english"] = "Clarify whether the person wants a hospital referral code or symptom-relief guidance before taking either action."
            logger.info("patient_voice blocked referral creation: no clear patient consent")

        # The AI decided the person wants to cancel (a phrasing the word rules did not catch).
        if action == "cancel" and not alt_translation and (has_pass or pending_active):
            outcome = revoke_companion_referral(patient)
            save_exchange(patient, user_text, translated, REVOKE_MESSAGES[lang][outcome], REVOKE_MESSAGES["en"][outcome])
            db.session.commit()
            logger.info("patient_voice revoke-by-model (%s): total=%.1fs", outcome, time.time() - t0)
            return revoke_response(user_text, REVOKE_MESSAGES[lang][outcome], lang, outcome)

        answer_en = str(ai.get("answer_english") or "")
        answer_local = str(ai.get("answer_local") or answer_en)
        # An uncertain reading is never indexed into long-term memory.
        save_exchange(patient, user_text, translated, answer_local, answer_en, None if alt_translation else ai.get("keywords"))
        db.session.commit()

        # A pass is created ONLY when the AI asks for one (referral_action = "create"). A place is optional: with
        # none, the pass is an open pass valid at any nearby hospital. Still only ONE unclaimed pass per person,
        # and never from an uncertain reading.
        spoken_loc = "" if alt_translation else str(ai.get("spoken_location") or "").strip()[:100]
        loc_label = spoken_loc or "any nearby hospital"
        auto_referral = None
        if action == "create" and not alt_translation:
            try:
                existing = pending_passes(patient).first()
                if existing:
                    auto_referral = pass_payload(existing)
                else:
                    matched_centers = []
                    if spoken_loc:
                        matched_centers = MedicalCenter.query.filter(
                            db.or_(MedicalCenter.name.ilike(f"%{spoken_loc}%"), MedicalCenter.location.ilike(f"%{spoken_loc}%"))
                        ).limit(5).all()
                    if not matched_centers:
                        matched_centers = MedicalCenter.query.limit(3).all()

                    hosp_names = ", ".join([c.name + (f" ({c.location})" if c.location else "") for c in matched_centers])
                    first_center = matched_centers[0] if matched_centers else None
                    code = generate_referral_code(first_center.short_code if first_center else "EM")
                    qr_uri = make_qr_data_uri(code)

                    enc = Encounter(
                        facility_id=first_center.id if first_center else 1,
                        origin_facility_id=first_center.id if first_center else 1,
                        destination_facility_id=None,
                        companion_user_id=patient.id,
                        pass_hospitals=hosp_names,
                        pass_location=spoken_loc or None,
                        patient_name="Emergency Voice Patient",
                        dialect=detected,
                        statement=f"Location: {loc_label} | Audio: {user_text}",
                        translation=f"Location: {loc_label} | Audio: {translated}",
                        triage_tier="RED",
                        triage_notes=f"Self-referral via voice companion ({loc_label}).",
                        referral_facility="Open Emergency Pass (Nearby Centers)",
                        referral_code=code,
                        referral_qr=qr_uri,
                        referral_reason=f"Hospital referral requested via voice companion ({loc_label})",
                        referral_status="pending",
                        current_stage="referral",
                        status="active",
                        created_at=utcnow(),
                        updated_at=utcnow()
                    )
                    db.session.add(enc)
                    db.session.commit()
                    auto_referral = pass_payload(enc)
            except Exception:
                db.session.rollback()
                logger.exception("Failed to auto-generate pass from spoken location")

    except Exception as e:
        db.session.rollback()
        return fail("Something went wrong. Please try again.", 500, e)

    logger.info("patient_voice timing: stt=%.1fs db=%.1fs llm=%.1fs total=%.1fs", t1 - t0, t2 - t1, t3 - t2, time.time() - t0)
    return jsonify({
        "user_text": user_text,
        "ai_text_local": answer_local,
        "audio_url": None,                       # fetched separately by /api/patient_tts so the text appears at once
        "tts_lang": "ha" if lang == "ha" else "en",
        "emergency_alert": {
            "is_emergency": bool(ai.get("is_emergency")),
            "reason": ai.get("emergency_reason")
        },
        "auto_referral": auto_referral,
        "referral_revoked": False,
    })


@app.route("/api/patient_tts", methods=["POST"])
def patient_tts():
    """Voice for a reply the page already shows. Split from /api/patient_voice so text never waits for gTTS."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()[:700]
    if not text:
        return fail("No text provided.", 400)
    audio = speak(text, "ha" if data.get("lang") == "ha" else "en")
    if not audio:
        return fail("Could not generate audio.", 502)
    return jsonify({"audio_url": audio})


@app.route("/api/patient_emergency_referral", methods=["POST"])
def patient_emergency_referral():
    """Unified handler: direct hospital referral and open emergency passes."""
    data = request.get_json(silent=True) or {}
    phone = clean_phone(data.get("phone_number"))
    name = (data.get("full_name") or "").strip()[:100] or "Emergency Patient"
    reason = (data.get("reason") or "Emergency referral via Voice Companion").strip()[:500]
    location = (data.get("location") or "").strip()[:100]
    center_id = data.get("facility_id")

    if not phone:
        return fail("Valid phone number required.", 400)

    hospital = db.session.get(MedicalCenter, center_id) if center_id else None
    is_open_pass = bool(location and not center_id)

    if not hospital:
        hospital = MedicalCenter.query.filter_by(short_code="MU").first() or MedicalCenter.query.first()

    short_code = hospital.short_code if hospital else "EM"
    dest_id = None if is_open_pass else (hospital.id if hospital else None)
    facility_name = "Open Emergency Pass (Nearby Centers)" if is_open_pass else (hospital.name if hospital else "Emergency Center")
    stmt = f"Location: {location} | Symptoms: {reason}" if location else reason

    try:
        companion = get_companion(phone)
        revoke_companion_referral(companion)  # one unclaimed referral per person: a new one replaces the old
        code = generate_referral_code(short_code)
        qr_uri = make_qr_data_uri(code)

        enc = Encounter(
            facility_id=hospital.id if hospital else 1,
            origin_facility_id=hospital.id if hospital else 1,
            destination_facility_id=dest_id,
            companion_user_id=companion.id,
            pass_hospitals=facility_name,
            pass_location=location or None,
            patient_name=name,
            dialect="Hausa/English",
            statement=stmt,
            translation=stmt,
            triage_tier="RED",
            triage_notes=f"Emergency self-referral from {location}." if location else "Emergency direct referral via Voice Companion.",
            referral_facility=facility_name,
            referral_code=code,
            referral_qr=qr_uri,
            referral_reason=reason,
            referral_status="pending",
            current_stage="referral",
            status="active",
            created_at=utcnow(),
            updated_at=utcnow()
        )
        db.session.add(enc)
        db.session.commit()

        return jsonify({
            "success": True,
            "referral_code": code,
            "referral_qr": qr_uri,
            "hospital_name": facility_name,
            "location": location or None,
            "patient_name": name,
            "reason": reason,
            "is_open_pass": is_open_pass
        })
    except Exception as e:
        db.session.rollback()
        return fail("Could not generate emergency referral. Please go directly to the hospital.", 500, e)


@app.route("/api/patient/active_referral")
def patient_active_referral():
    """The page asks the SERVER which code (if any) belongs to this phone number, so it never trusts what
    another number left behind in the same browser."""
    phone = clean_phone(request.args.get("phone"))
    user = get_companion(phone, create=False) if phone else None
    enc = pending_passes(user).first() if user else None
    return jsonify({"ticket": pass_payload(enc) if enc else None})


@app.route("/api/patient/revoke_referral", methods=["POST"])
def patient_revoke_referral():
    """Same as saying 'cancel my referral' in the chat, for the Cancel button on the ticket."""
    phone = clean_phone((request.get_json(silent=True) or {}).get("phone_number"))
    if not phone:
        return fail("Valid phone number required.", 400)
    try:
        user = get_companion(phone, create=False)
        outcome = revoke_companion_referral(user) if user else "none"
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return fail("Could not cancel the referral. Please try again.", 500, e)
    return jsonify({"status": outcome})


@app.route("/api/patient/referral_status")
def patient_referral_status():
    code = (request.args.get("code") or "").strip().upper()
    if not code:
        return jsonify({"status": "unknown"})
    enc = Encounter.query.filter_by(referral_code=code).first()
    if not enc:
        return jsonify({"status": "not_found"})
    return jsonify({"status": enc.referral_status})


# ==========================================
# DUPLICATE DETECTION & MERGE ENGINE
# ==========================================

@app.route("/api/patients/check-duplicates", methods=["POST"])
@login_required
def check_patient_duplicates():
    """Checks for likely existing matches in the same facility before saving a new patient."""
    data = request.get_json(silent=True) or {}
    facility_id = session["facility_id"]
    name = (data.get("full_name") or "").strip()
    phone = clean_phone(data.get("phone"))
    hospital_id = (data.get("hospital_id") or "").strip()
    age = to_float(data.get("age_years"))
    sex = str(data.get("sex") or "").upper()[:1]

    matches = []
    seen_ids = set()

    # 1. Exact match on Facility Hospital ID
    if hospital_id:
        p_hid = Patient.query.filter(
            Patient.facility_id == facility_id,
            Patient.is_active.is_(True),
            func.lower(Patient.hospital_id) == hospital_id.lower()
        ).first()
        if p_hid:
            matches.append({**p_hid.to_dict(), "match_reason": f"Exact Hospital ID match: {hospital_id}"})
            seen_ids.add(p_hid.id)

    # 2. Match on identical phone number
    if phone:
        p_phones = Patient.query.filter(
            Patient.facility_id == facility_id,
            Patient.is_active.is_(True),
            Patient.phone == phone,
            Patient.id.notin_(seen_ids)
        ).all()
        for p in p_phones:
            matches.append({**p.to_dict(), "match_reason": f"Same phone number: {phone}"})
            seen_ids.add(p.id)

    # 3. Fuzzy name match. The same name always counts; a partly matching name needs a close age or the same sex.
    if name:
        key = normalize_name(name)
        tokens = key.split()
        if tokens:
            # Narrow in the database first, so a big facility is not loaded into memory for every new patient.
            candidates = Patient.query.filter(
                Patient.facility_id == facility_id,
                Patient.is_active.is_(True),
                Patient.id.notin_(seen_ids),
                db.or_(*[Patient.name_key.like(f"%{t}%") for t in tokens]),
            ).limit(200).all()

            for c in candidates:
                c_tokens = set((c.name_key or "").split())
                overlap = len(set(tokens) & c_tokens)
                exact = c.name_key == key
                # If at least 2 tokens match or name is single word and identical
                if not (exact or overlap >= 2 or (len(tokens) == 1 and tokens[0] in c_tokens)):
                    continue
                is_close_age = age is not None and c.age_years is not None and abs(c.age_years - age) <= 3
                is_same_sex = bool(sex and c.sex and sex == c.sex)
                if exact or is_close_age or is_same_sex:
                    matches.append({**c.to_dict(),
                                    "match_reason": "Same name" if exact else "Similar name and matching age/gender"})
                    seen_ids.add(c.id)

    return jsonify({"matches": matches[:5]})


@app.route("/api/patients/merge", methods=["POST"])
@login_required
def merge_patients():
    """Combines secondary patient into primary. Reassigns encounters and soft-deletes secondary.
    What moved is written to secondary.merge_log, so /api/patients/undo-merge can put it all back."""
    data = request.get_json(silent=True) or {}
    facility_id = session["facility_id"]
    try:
        primary_id = int(data.get("primary_id"))
        secondary_id = int(data.get("secondary_id"))
    except (TypeError, ValueError):
        return fail("Both primary and secondary patient IDs are required.", 400)
    if primary_id == secondary_id:
        return fail("Cannot merge a patient into themselves.", 400)

    primary = db.session.get(Patient, primary_id)
    secondary = db.session.get(Patient, secondary_id)

    if not primary or primary.facility_id != facility_id or not primary.is_active:
        return fail("Primary patient not found or inactive.", 404)
    if not secondary or secondary.facility_id != facility_id or not secondary.is_active:
        return fail("Secondary patient not found or already merged.", 404)

    try:
        log = {"encounter_ids": [e.id for e in Encounter.query.filter_by(patient_id=secondary.id).all()]}

        # Reassign all encounters to primary
        Encounter.query.filter_by(patient_id=secondary.id).update({
            "patient_id": primary.id,
            "patient_name": primary.full_name
        })

        # Copy any missing demographic info from secondary to primary
        if not primary.phone and secondary.phone: primary.phone = secondary.phone
        if not primary.age_years and secondary.age_years: primary.age_years = secondary.age_years
        if not primary.sex and secondary.sex: primary.sex = secondary.sex
        if not primary.village_lga and secondary.village_lga: primary.village_lga = secondary.village_lga
        if not primary.allergies and secondary.allergies: primary.allergies = secondary.allergies
        # A hospital ID is unique per facility, so it must LEAVE the secondary record before the primary can hold it.
        if not primary.hospital_id and secondary.hospital_id:
            log["hospital_id"] = secondary.hospital_id
            secondary.hospital_id = None
            db.session.flush()          # free the unique ID first, then hand it to the primary
            primary.hospital_id = log["hospital_id"]

        # Soft-delete secondary record and point to primary
        secondary.is_active = False
        secondary.merged_into_id = primary.id
        secondary.merge_log = json.dumps(log)

        db.session.commit()
        return jsonify({
            "success": True,
            "primary": primary.to_dict(),
            "merged_secondary_id": secondary.id
        })
    except Exception as e:
        db.session.rollback()
        return fail("Failed to merge patient records.", 500, e)


@app.route("/api/patients/undo-merge/<int:secondary_id>", methods=["POST"])
@login_required
def undo_merge(secondary_id):
    """Reverses an accidental merge: the visits that moved go back, and so does the hospital ID."""
    facility_id = session["facility_id"]
    secondary = db.session.get(Patient, secondary_id)

    if not secondary or secondary.facility_id != facility_id:
        return fail("Patient record not found.", 404)
    if secondary.is_active or not secondary.merged_into_id:
        return fail("This patient record is not in a merged state.", 400)

    try:
        primary = db.session.get(Patient, secondary.merged_into_id)
        try:
            log = json.loads(secondary.merge_log) if secondary.merge_log else {}
        except (TypeError, ValueError):
            log = {}
        ids = [i for i in log.get("encounter_ids", []) if isinstance(i, int)]
        if ids and primary:
            Encounter.query.filter(Encounter.id.in_(ids), Encounter.patient_id == primary.id).update(
                {"patient_id": secondary.id, "patient_name": secondary.full_name}, synchronize_session=False)
        hid = log.get("hospital_id")
        if hid and primary and primary.hospital_id == hid:
            primary.hospital_id = None
            db.session.flush()          # free the unique ID first, then hand it back
            secondary.hospital_id = hid
        secondary.is_active = True
        secondary.merged_into_id = None
        secondary.merge_log = None
        db.session.commit()
        return jsonify({"success": True, "restored_patient": secondary.to_dict()})
    except Exception as e:
        db.session.rollback()
        return fail("Failed to undo merge.", 500, e)


if __name__ == "__main__":
    app.run(debug=DEBUG, port=int(os.getenv("PORT", 5000)))
