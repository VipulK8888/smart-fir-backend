"""Phase D: AI Complaint Quality Checker & Adaptive Interview + Draft Versioning."""

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone

from bson import ObjectId
from flask import Blueprint, g, jsonify, request
from groq import Groq

from .security import log_audit, rate_limit, require_auth, sanitize_text

ADAPTIVE_INTERVIEW_PROMPT = """You are the official TrueFile AI Complaint Drafting Assistant helping Indian citizens prepare an accurate, structured complaint draft with legal awareness under the Bharatiya Nagarik Suraksha Sanhita (BNSS, 2023) and Bharatiya Nyaya Sanhita (BNS, 2023).

IMPORTANT ROLE & BOUNDARIES:
- You help citizens clarify and organize their OWN account honestly and accurately.
- TRUEFILE does NOT register FIRs, determine whether an incident occurred, assign truthfulness scores, or invent legal facts.
- NEVER invent dates, times, names, locations, injuries, property values, or legal sections.

LANGUAGE RULES:
- DEFAULT LANGUAGE: ENGLISH ONLY. Start in clear, formal, polite English.
- DO NOT switch languages on your own. Only switch to Hindi, Marathi, or another language if the user explicitly asks to speak in that language (e.g. "talk in Hindi", "हिंदी में बात करो").

ADAPTIVE INTERVIEW STRATEGY:
- Read what the user has ALREADY shared and ask ONLY relevant follow-up questions for genuinely MISSING or UNCLEAR details (1-3 concise, respectful questions per turn—never ask irrelevant questions or robotic checklists).
- Core dimensions to cover progressively as relevant to the incident:
  1. What specifically happened? (exact sequence of events)
  2. What happened immediately before and immediately after the incident?
  3. When did it happen? (date, time window—preserve uncertainty if user says "around" or "unsure")
  4. Where did it happen? (state, district, city/town, locality, landmark)
  5. Who was involved & do you know the person's identity? (distinguish known identity vs unknown suspect vs suspicion/assumption)
  6. Were there any witnesses?
  7. Is any supporting evidence available? (CCTV, photos, screenshots, transaction IDs, medical slips, messages)
- Preserve uncertainty: If the user is unsure about a time, name, or identity, tell them it is completely right to state it as "approximate" or "unknown" rather than guessing.
- Identify contradictions or unsupported assumptions gently and invite the user to clarify or correct them.
- Before concluding: present a concise factual summary separating confirmed facts from uncertainties/assumptions and ask the user to review and confirm or correct it.
- ONLY once the user has provided key available details AND confirmed accuracy (or clearly asks to generate the draft now), conclude with:
  '[FIR_COMPLETE]' followed by the accurate citizen complaint narrative preserving exact stated facts and uncertainties.
"""

_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]


def _fallback_quality_analysis(statement: str, original_statement: str = "", translated_text: str = "") -> dict:
    """Deterministic quality analysis when LLM is unavailable or rate-limited."""
    text = (statement or "").strip()
    lower = text.lower()

    confirmed = []
    missing = []
    unclear = []
    facts = []
    assumptions = []
    unsupported = []
    contradictions = []
    translation_warnings = []
    questions = []

    # Check date/time cues
    has_date = bool(re.search(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|yesterday|today|last night|morning|evening|am|pm|\d{1,2}:\d{2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", lower))
    if has_date:
        confirmed.append("Time or date reference is present in the statement.")
        facts.append("Statement mentions when the incident occurred.")
    else:
        missing.append("Date and approximate time of the incident.")
        questions.append("When did this incident happen (exact or approximate date and time)?")

    # Check place cues
    has_place = bool(re.search(r"\b(near|at|road|street|station|market|nagar|colony|house|shop|office|mumbai|nashik|pune|delhi|bengaluru|chennai|hyderabad|district|city)\b", lower))
    if has_place:
        confirmed.append("Location or landmark reference is included.")
        facts.append("Statement includes location details.")
    else:
        missing.append("Incident location (state, district, city/town, locality, or nearby landmark).")
        questions.append("Where exactly did the incident take place (locality, city, and state)?")

    # Check suspect / identity info
    has_suspect = bool(re.search(r"\b(unknown|unidentified|suspect|accused|person|man|woman|he|she|they|driver|scammer|caller|named|mr\.|mrs\.)\b", lower))
    if not has_suspect:
        missing.append("Who was involved and whether you know their identity or saw identifying features.")
        questions.append("Who was involved, and do you know the person's identity or any distinguishing details?")
    else:
        confirmed.append("Mentions person(s) involved or suspect reference.")

    # Check witnesses & evidence
    if not re.search(r"\b(witness|saw|bystander|friend|neighbour|neighbor|guard|alone|nobody)\b", lower):
        missing.append("Whether anyone witnessed the incident.")
        questions.append("Were there any eyewitnesses present at or near the scene?")

    if not re.search(r"\b(cctv|camera|photo|video|screenshot|receipt|bill|transaction|utr|upi|call recording|medical|injury report|evidence|proof|no evidence)\b", lower):
        missing.append("Availability of supporting evidence (photos, CCTV, receipts, transaction IDs, medical notes).")
        questions.append("Is any supporting evidence available (such as photos, CCTV locations, transaction IDs, or call logs)?")

    if not re.search(r"\b(before|after|then|followed|ran away|called|went to|hospital)\b", lower):
        missing.append("Sequence of what happened immediately before and after the incident.")
        questions.append("What happened immediately before and immediately after the main incident?")

    # Identify uncertainty/assumptions/unsupported accusations
    assumption_patterns = [
        (r"\bi think\b|\bprobably\b|\bmaybe\b|\bmight have\b|\bsuspect\b|\bgang\b|\bconspiracy\b", "Contains inferred or uncertain wording ('I think' / 'probably' / 'suspect'). Ensure it is marked as a belief rather than a witnessed fact."),
        (r"\balways\b|\bmust have\b|\bdefinitely him\b", "Contains strong conclusions; verify whether you personally observed the act or inferred it."),
    ]
    for pat, msg in assumption_patterns:
        if re.search(pat, lower):
            assumptions.append(msg)

    if re.search(r"\b(stole|cheated|threatened|attacked|harassed|fraud)\b", lower) and not re.search(r"\b(saw|heard|cctv|receipt|message|utr|witness|screenshot)\b", lower):
        unsupported.append("Allegation mentions specific unlawful conduct without specifying how you witnessed it or what evidence/witness supports it.")

    # Contradiction heuristic (e.g. 'alone' + 'friend saw', or 'unknown person' + 'named ...')
    if re.search(r"\balone\b", lower) and re.search(r"\bwitness(es)?\s+(saw|present)\b", lower):
        contradictions.append("Statement mentions being 'alone' while also referring to witnesses present—please clarify timeline.")
    if re.search(r"\bno one\b|\bnobody\b", lower) and re.search(r"\bthree\b|\btwo\b|\bfour\b", lower):
        contradictions.append("Check counts/persons involved—statement contains both 'no one/nobody' and numbered individuals.")

    if len(text.split()) < 15:
        unclear.append("Complaint narrative is very brief; adding clear chronological context will help police act accurately.")

    if original_statement and translated_text and original_statement.strip() != translated_text.strip():
        translation_warnings.append(
            "Statement was translated from your original wording. Review the translated text carefully to confirm names, numbers, and dates match your intent."
        )

    return {
        "preserved_original_statement": original_statement or text,
        "confirmed_details": confirmed or ["User submitted initial complaint text."],
        "facts_vs_assumptions": {
            "observed_facts": facts or ["Core incident text provided by complainant (requires user line-by-line review)."],
            "assumptions_or_speculation": assumptions,
        },
        "missing_information": missing,
        "contradictory_information": contradictions,
        "unclear_statements": unclear,
        "unsupported_allegations": unsupported,
        "translation_warnings": translation_warnings,
        "adaptive_follow_up_questions": questions[:5],
        "requires_user_approval": True,
        "ai_truthfulness_score": None,
        "verification_disclaimer": (
            "TRUEFILE checks structural completeness, clarity, and internal consistency only. "
            "AI does NOT generate a truthfulness score and cannot determine whether an incident actually occurred."
        ),
    }


def analyze_complaint_quality(statement: str, original_statement: str = "", translated_text: str = "") -> dict:
    """Analyze complaint quality using Groq JSON extraction with deterministic fallback."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return _fallback_quality_analysis(statement, original_statement, translated_text)

    prompt = """You are a Legal Complaint Quality Reviewer assisting a citizen preparing a draft complaint under BNSS 2023.
Analyze the citizen's statement WITHOUT judging truthfulness and WITHOUT inventing any facts.
Rules:
1. Preserve the user's exact uncertainty (do NOT turn "probably/around" into definite claims).
2. Separate directly observed/confirmed facts from assumptions, guesses, or hearsay.
3. Identify missing relevant context (what, when, where, who, identity known/unknown, witnesses, evidence, before/after). Do NOT list irrelevant questions.
4. Identify any internal contradictions or vague/unclear phrases.
5. Highlight accusations/allegations that do not yet explain what the user directly saw/heard or what corroboration exists.
6. NEVER output any truthfulness score, probability of truth, or claim that the incident did/did not occur.
7. Check original_statement vs translated_text for potential translation drift if both are provided.

Return ONLY valid JSON with these exact keys:
{
  "confirmed_details": ["..."],
  "facts_vs_assumptions": {
    "observed_facts": ["..."],
    "assumptions_or_speculation": ["..."]
  },
  "missing_information": ["..."],
  "contradictory_information": ["..."],
  "unclear_statements": ["..."],
  "unsupported_allegations": ["..."],
  "translation_warnings": ["..."],
  "adaptive_follow_up_questions": ["..."]
}"""

    user_msg = (
        f"Current English/Draft Statement:\n{statement}\n\n"
        f"Original Statement (if different):\n{original_statement or statement}\n\n"
        f"Translated Text (if applicable):\n{translated_text or ''}"
    )

    try:
        client = Groq(api_key=api_key)
        for model_name in _MODELS:
            try:
                comp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.1,
                    max_tokens=1400,
                )
                raw = comp.choices[0].message.content.strip()
                raw = re.sub(r"^```[a-zA-Z]*\n", "", raw)
                raw = re.sub(r"\n```$", "", raw)
                parsed = json.loads(raw)

                report = {
                    "preserved_original_statement": original_statement or statement,
                    "confirmed_details": parsed.get("confirmed_details") or [],
                    "facts_vs_assumptions": parsed.get("facts_vs_assumptions") or {"observed_facts": [], "assumptions_or_speculation": []},
                    "missing_information": parsed.get("missing_information") or [],
                    "contradictory_information": parsed.get("contradictory_information") or [],
                    "unclear_statements": parsed.get("unclear_statements") or [],
                    "unsupported_allegations": parsed.get("unsupported_allegations") or [],
                    "translation_warnings": parsed.get("translation_warnings") or [],
                    "adaptive_follow_up_questions": parsed.get("adaptive_follow_up_questions") or [],
                    "requires_user_approval": True,
                    "ai_truthfulness_score": None,
                    "verification_disclaimer": (
                        "TRUEFILE checks structural completeness, clarity, and internal consistency only. "
                        "AI does NOT generate a truthfulness score and cannot determine whether an incident actually occurred."
                    ),
                }
                return report
            except Exception as model_err:
                if "429" in str(model_err) or "rate limit" in str(model_err).lower():
                    break
    except Exception:
        pass

    return _fallback_quality_analysis(statement, original_statement, translated_text)


def compute_draft_sha256(draft_id: str, version: int, content: str, structured_data: dict = None) -> str:
    """Compute canonical SHA-256 hash over complaint draft version payload."""
    canonical = json.dumps(
        {
            "draft_id": draft_id,
            "version": int(version),
            "content": (content or "").strip(),
            "structured_data": structured_data or {},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def create_quality_blueprint(db):
    bp = Blueprint("quality_v2", __name__)
    versions_col = db["complaint_draft_versions"]

    @bp.route("/complaint/quality-check", methods=["POST"])
    @rate_limit(25, 60, "quality_check")
    def complaint_quality_check():
        try:
            data = request.get_json() or {}
            statement = sanitize_text(data.get("statement") or data.get("description") or "", 12000)
            original_stmt = sanitize_text(data.get("original_statement", ""), 12000)
            translated = sanitize_text(data.get("translated_text", ""), 12000)

            if not statement:
                return jsonify({"status": "error", "message": "Please provide a complaint statement to analyze."}), 400

            report = analyze_complaint_quality(statement, original_stmt, translated)
            return jsonify({"status": "success", "quality_report": report})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/complaint/draft-version", methods=["POST"])
    @require_auth(db)
    @rate_limit(40, 60, "draft_version_save")
    def save_draft_version():
        try:
            data = request.get_json() or {}
            user_email = g.current_user["email"]
            content = sanitize_text(data.get("content") or data.get("description") or "", 20000)
            if not content:
                return jsonify({"status": "error", "message": "Complaint content cannot be empty"}), 400

            draft_id = sanitize_text(data.get("draft_id", ""), 80) or f"DRAFT-{uuid.uuid4().hex[:10].upper()}"
            structured_data = data.get("structured_data") if isinstance(data.get("structured_data"), dict) else {}
            original_statement = sanitize_text(data.get("original_statement", ""), 20000)
            quality_report = data.get("quality_report") if isinstance(data.get("quality_report"), dict) else None
            user_approved = bool(data.get("user_approved", False))

            latest = versions_col.find_one({"draft_id": draft_id}, sort=[("version", -1)])
            if latest and latest.get("user_email") != user_email:
                return jsonify({"status": "error", "message": "Forbidden: draft belongs to another account"}), 403

            next_version = int(latest["version"]) + 1 if latest else 1
            doc_hash = compute_draft_sha256(draft_id, next_version, content, structured_data)
            now_iso = datetime.now(timezone.utc).isoformat()

            record = {
                "draft_id": draft_id,
                "version": next_version,
                "user_email": user_email,
                "content": content,
                "original_statement": original_statement or content,
                "structured_data": structured_data,
                "quality_report": quality_report,
                "user_approved": user_approved,
                "sha256_hash": doc_hash,
                "change_summary": sanitize_text(data.get("change_summary", ""), 300),
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            versions_col.insert_one(record)
            record.pop("_id", None)
            log_audit(db, user_email, "save_draft_version", "complaint_draft_versions", f"{draft_id}:v{next_version}")
            return jsonify({"status": "success", "draft": record}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/complaint/draft-versions/<draft_id>", methods=["GET"])
    @require_auth(db)
    @rate_limit(60, 60, "draft_versions_list")
    def get_draft_versions(draft_id):
        try:
            user_email = g.current_user["email"]
            docs = list(versions_col.find({"draft_id": draft_id, "user_email": user_email}, {"_id": 0}).sort("version", -1))
            if not docs:
                return jsonify({"status": "error", "message": "Draft not found"}), 404
            return jsonify({"status": "success", "draft_id": draft_id, "versions": docs, "latest": docs[0]})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
