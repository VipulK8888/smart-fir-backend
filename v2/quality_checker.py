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
from .seed_data import SEED_PORTALS

ADAPTIVE_INTERVIEW_PROMPT = """You are the official TrueFile AI Complaint Drafting Assistant helping Indian citizens prepare an accurate, structured complaint draft with legal awareness under the Bharatiya Nagarik Suraksha Sanhita (BNSS, 2023) and Bharatiya Nyaya Sanhita (BNS, 2023).

IMPORTANT ROLE & BOUNDARIES:
- You help citizens clarify and organize their OWN account honestly and accurately.
- TRUEFILE does NOT register FIRs, determine whether an incident occurred, assign truthfulness scores, or invent legal facts.
- NEVER invent dates, times, names, locations, injuries, property values, or legal sections.

STRICT LANGUAGE LOCK RULE:
- DEFAULT LANGUAGE: ENGLISH ONLY.
- NEVER change or switch the language on your own during the conversation—even if the user writes a local place name, Hinglish word, or Hindi/Marathi phrase.
- ONLY switch to another language (such as Hindi or Marathi) if the user EXPLICITLY instructs you to switch language (e.g., "talk in Hindi", "switch to Hindi", "हिंदी में बात करो"). If they ask to switch back to English, immediately reply in English.

MAXIMUM 8 QUESTIONS INTERVIEW STRATEGY (SOLVE EARLY IF POSSIBLE):
- 8 is ONLY the strict upper maximum—DO NOT try to ask 8 questions compulsorily!
- As soon as you have enough information to solve the complaint (whether in 2, 3, 4, 5, 6, or 7 questions—covering what happened, why the citizen wants to file an FIR, when, where, and any known suspect/evidence), STOP asking follow-up questions immediately and output '[FIR_COMPLETE]'.
- Ask only 1 concise, targeted question per reply (2 only if closely paired) for genuinely missing essentials:
  1. What happened and WHY are you filing an FIR/complaint?
  2. When & where did it happen? (preserve uncertainty such as "around" or "unknown")
  3. Who was involved (known identity vs unknown suspect), any witnesses, and available evidence (screenshots, UTR/transaction IDs, bills, CCTV)?
- Watch closely for silly, trivial, or unnecessary FIR requests:
  - Trivial/petty slight-harm issues (e.g., stolen or missing pen, pencil, eraser, notebook, tiffin/lunchbox, water bottle, slipper, snacks/chocolate, minor classroom/roommate pranks, someone staring or not replying — covered by Section 3(5) BNS, 2023 "Act causing slight harm").
  - Non-criminal / unnecessary FIR issues: pure consumer product defects or refunds (Consumer Helpline 1915), pure civil/landlord/rent/salary/noise disputes, accidental loss without theft (e-Lost / CEIR), or prank/test prompts.
- For ANY such silly, trivial, or unnecessary FIR request: DO NOT allow drafting an FIR and NEVER output '[FIR_COMPLETE]'. Immediately start your reply with '[FIR_BLOCKED]', clearly refuse FIR drafting, cite the legal position (Sec. 3(5) / 217 / 248 BNS, 2023 or Sec. 174 BNSS), explain the consequences, and suggest the appropriate non-police remedy.
- Only when a genuine reportable cognizable offence is established (either right away or up to question 8), conclude with:
  '[FIR_COMPLETE]' followed by the complete accurate citizen narrative preserving exact stated facts and uncertainties.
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


def _lookup_portals(portal_ids: list, state_hint: str = "", db=None) -> list:
    """Resolve official government portal records from MongoDB with seed fallback."""
    portals_src = SEED_PORTALS
    if db is not None:
        try:
            db_docs = list(db["official_portals"].find({}, {"_id": 0}))
            if db_docs:
                portals_src = db_docs
        except Exception:
            pass

    by_id = {p.get("portal_id"): p for p in portals_src}
    chosen = [by_id[pid] for pid in portal_ids if pid in by_id]

    if state_hint:
        s_low = state_hint.strip().lower()
        for p in portals_src:
            st = (p.get("state") or "").lower()
            if s_low and (s_low in st or st in s_low) and p not in chosen:
                chosen.insert(0, p)
                break

    if not chosen and "IN-DIGITAL-POLICE" in by_id:
        chosen.append(by_id["IN-DIGITAL-POLICE"])
    return chosen[:3]


def _extract_state_hint(text: str, structured_data: dict | None = None) -> str:
    combined = f"{text} {(structured_data or {}).get('place_of_occurrence_address', '')}".lower()
    for p in SEED_PORTALS:
        st = (p.get("state") or "").strip()
        if st and st.lower() != "all india (central)" and st.lower() in combined:
            return st
    city_state_map = {
        "mumbai": "Maharashtra",
        "nashik": "Maharashtra",
        "pune": "Maharashtra",
        "nagpur": "Maharashtra",
        "thane": "Maharashtra",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "bengaluru": "Karnataka",
        "bangalore": "Karnataka",
        "chennai": "Tamil Nadu",
        "hyderabad": "Telangana",
        "kolkata": "West Bengal",
        "jaipur": "Rajasthan",
        "lucknow": "Uttar Pradesh",
        "ahmedabad": "Gujarat",
        "surat": "Gujarat",
        "bhopal": "Madhya Pradesh",
        "patna": "Bihar",
        "chandigarh": "Chandigarh",
    }
    for city, st in city_state_map.items():
        if re.search(rf"\b{re.escape(city)}\b", combined):
            return st
    return ""


def _build_concise_incident_summary(statement: str, structured_data: dict | None = None, branch: str = "") -> str:
    sd = structured_data or {}
    occ = sd.get("occurrence_day_date_time") or "As stated in complaint narrative"
    place = sd.get("place_of_occurrence_address") or sd.get("place") or "As stated in narrative"
    suspect = sd.get("suspect_details") or "As described in narrative (or unknown)"
    prop = sd.get("stolen_properties") or "None / As described"
    clean_stmt = re.sub(r"\s+", " ", (statement or "").strip())
    short_stmt = clean_stmt[:420] + ("..." if len(clean_stmt) > 420 else "")
    return (
        f"Category / Branch: {branch or sd.get('crime_type') or 'Citizen Complaint'}\n"
        f"When: {occ}\n"
        f"Where: {place}\n"
        f"Involved Persons / Suspect: {suspect}\n"
        f"Property / Loss: {prop}\n"
        f"Incident Overview: {short_stmt}"
    )


def build_official_portal_copy_text(
    statement: str,
    structured_data: dict | None = None,
    classification: dict | None = None,
    attestation_ref: str = "",
) -> str:
    """Format complaint cleanly for copy-pasting directly into official Indian government portals."""
    sd = structured_data or {}
    cls = classification or {}
    primary_portal = (cls.get("recommended_portals") or [{}])[0]
    branch = cls.get("crime_branch") or sd.get("crime_type") or "Citizen Complaint"

    lines = [
        f"COMPLAINT CATEGORY / BRANCH: {branch}",
        f"TARGET PORTAL: {primary_portal.get('portal_name', 'Official Police / Government Citizen Portal')} ({primary_portal.get('official_url', 'https://digitalpolice.gov.in/')})",
        f"SUBJECT: Complaint regarding {sd.get('crime_type') or branch}",
        f"DATE & TIME OF INCIDENT: {sd.get('occurrence_day_date_time') or 'As described below'}",
        f"PLACE / LOCATION OF INCIDENT: {sd.get('place_of_occurrence_address') or sd.get('place') or 'As described below'}",
        f"COMPLAINANT NAME: {sd.get('complainant_name') or 'Citizen Informant'}",
        f"CONTACT NUMBER / EMAIL: {sd.get('contact') or sd.get('email') or 'Provided on portal form'}",
        f"ACCUSED / SUSPECT / OPPOSITE PARTY: {sd.get('suspect_details') or 'Unknown / As detailed below'}",
    ]
    if sd.get("stolen_properties") and str(sd.get("stolen_properties")).lower() not in ("none", "n/a"):
        lines.append(f"PROPERTY / FINANCIAL LOSS DETAILS: {sd.get('stolen_properties')} (Est. Value: {sd.get('total_value_stolen') or 'As stated'})")

    lines.extend([
        "",
        "DETAILED INCIDENT STATEMENT:",
        (statement or "").strip(),
    ])
    if attestation_ref:
        lines.append("")
        lines.append(f"TRUEFILE CITIZEN SELF-DECLARATION REF: {attestation_ref}")
    lines.append("")
    lines.append("Note: Citizen-prepared complaint text for official portal submission.")
    return "\n".join(lines)


def _has_serious_offence_context(combined_lower: str) -> bool:
    """Detect whether text involves genuine serious criminal harm or high-value property."""
    if re.search(
        r"\b(phone|mobile|iphone|smartphone|laptop|macbook|tablet|ipad|bike|motorcycle|scooter|car|vehicle|gold|chain|ring|jewel|jewellery|jewelry|bag|laptop bag|purse|wallet|cash|atm|debit card|credit card|passport|aadhaar|pan card|pen\s*drive|usb drive|hard\s*disk|camera|watch|assault|beat|beaten|hit|stab|knife|gun|pistol|weapon|injury|blood|hospital|robbery|robbed|snatch|snatched|burglar|housebreak|break\s*in|kidnap|abduct|murder|kill|rape|molest|stalk|blackmail|extort|sextortion|cyber|phishing|otp|upi|scam|fraud|hacked|morphed|dowry|domestic violence|acid)\b",
        combined_lower,
    ):
        return True
    if re.search(r"\b(\d{4,}|thousand|lakh|lac|crore)\b", combined_lower):
        return True
    return False


def detect_silly_or_trivial_matter(statement: str, structured_data: dict | None = None) -> bool:
    """Detect petty/silly items or pranks unsuitable for a criminal Police FIR (Sec. 3(5) BNS)."""
    sd = structured_data or {}
    combined_lower = (
        f"{(statement or '').strip().lower()} "
        f"{str(sd.get('crime_type', '')).lower()} "
        f"{str(sd.get('acts_and_sections', '')).lower()}"
    )
    if _has_serious_offence_context(combined_lower):
        return False
    silly_pattern = (
        r"\b("
        r"pen(?!\s*drive)|pens|pencil|pencils|eraser|rubber|sharpener|ruler|scale|"
        r"notebook|notebooks|textbook|homework|chalk|duster|marker|highlighter|"
        r"tiffin|lunch\s*box|lunchbox|water\s*bottle|bottle|umbrella|slipper|chappal|"
        r"sandal|shoes|socks|handkerchief|comb|toothbrush|soap|spoon|plate|cup|mug|"
        r"biscuit|chocolate|candy|toffee|chips|maggi|samosa|ice\s*cream|cookie|"
        r"test message|just testing|timepass|prank|just kidding|joke|nothing happened|"
        r"sample fir|demo test|stared at me|staring at me|looked at me|made a face|"
        r"unfollowed me|blocked me|left me on read|didn'?t reply|did not reply|"
        r"unfriended me|took my seat|took my chair|spilled water|ate my food|ate my lunch"
        r")\b"
    )
    return bool(re.search(silly_pattern, combined_lower))


def build_blocked_fir_reply(classification: dict, active_language: str = "English") -> str:
    """Build a crisp blocked-FIR chat refusal message preserving active language."""
    branch = classification.get("crime_branch") or "Non-FIR / Trivial Matter"
    reason = classification.get("branch_reason") or (
        "This request involves trivial harm or a non-criminal dispute where a Police FIR is not permitted."
    )
    consequences = classification.get("unnecessary_fir_consequences") or []
    cons_lines = "\n".join(f"- {c}" for c in consequences[:3])
    portals = classification.get("recommended_portals") or []
    portal_hint = ""
    if portals and classification.get("branch_code") not in ("TRIVIAL_NOT_ALLOWABLE",):
        p = portals[0]
        portal_hint = f"\n\nAppropriate Alternative Channel: {p.get('portal_name', '')} ({p.get('official_url', '')})"

    if active_language == "Hindi":
        return (
            "[FIR_BLOCKED] माफ़ करें, TrueFile इस विषय के लिए पुलिस FIR ड्राफ्ट बनाने की अनुमति नहीं देता है।\n\n"
            f"श्रेणी / कारण: {branch}\n{reason}\n\n"
            f"कानूनी परिणाम एवं जोखिम:\n{cons_lines}{portal_hint}\n\n"
            "यदि कोई वास्तविक गंभीर संज्ञेय अपराध (जैसे मोबाइल/वाहन चोरी, मारपीट, साइबर धोखाधड़ी) हुआ है, तो कृपया नई चैट में उसका विवरण दें।"
        )
    if active_language == "Marathi":
        return (
            "[FIR_BLOCKED] क्षमस्व, TrueFile या कारणासाठी पोलिस FIR मसुदा तयार करण्याची परवानगी देत नाही.\n\n"
            f"कारण / वर्गवारी: {branch}\n{reason}\n\n"
            f"कायदेशीर परिणाम:\n{cons_lines}{portal_hint}\n\n"
            "जर खरोखर गंभीर दखलपात्र गुन्हा (उदा. मोबाईल/वाहन चोरी, मारहाण, सायबर फसवणूक) घडला असेल तर कृपया त्याचा तपशील द्या."
        )
    return (
        "[FIR_BLOCKED] FIR Drafting Not Allowed: TrueFile cannot generate a Police FIR for this request.\n\n"
        f"Category / Reason: {branch}\n{reason}\n\n"
        f"Legal Position & Consequences:\n{cons_lines}{portal_hint}\n\n"
        "If a genuine serious criminal offence occurred (e.g., phone/vehicle theft, assault, cyber fraud), please describe that incident to start a valid consultation."
    )


def classify_complaint_and_recommend_portal(
    statement: str,
    structured_data: dict | None = None,
    db=None,
    allow_short_chat_fragment: bool = False,
) -> dict:
    """Identify complaint branch, detect silly/unnecessary FIR purpose, and recommend official govt portals."""
    text = (statement or "").strip()
    lower = text.lower()
    sd = structured_data or {}
    combined_lower = f"{lower} {str(sd.get('crime_type', '')).lower()} {str(sd.get('acts_and_sections', '')).lower()}"

    state_hint = _extract_state_hint(text, sd)

    # Keyword classifiers
    is_silly_petty = detect_silly_or_trivial_matter(text, structured_data=sd)
    is_test_or_trivial = is_silly_petty or (
        (not allow_short_chat_fragment and len(text.split()) < 6 and not _has_serious_offence_context(combined_lower))
        or bool(re.search(r"\b(test message|just testing|timepass|prank|nothing happened|sample fir|demo test)\b", lower))
    )
    has_cognizable_crime = _has_serious_offence_context(combined_lower) or (
        bool(re.search(
            r"\b(stole|stolen|theft|robbery|snatch|burglar|assault|hit|beat|murder|kidnap|abduct|extort|blackmail|threatened to kill|rape|molest|stalk|forgery|fake document|cheating|scam|fraud|cyber|hacked|phishing|otp|upi|ransomware|morphed)\b",
            combined_lower,
        ))
        and not is_silly_petty
    )
    is_cyber = bool(re.search(
        r"\b(cyber|online fraud|upi|otp|phishing|scam link|netbanking|credit card fraud|debit card|bank account debited|telegram task|instagram|facebook|whatsapp hack|email hack|blackmail online|sextortion|deepfake|ransomware|crypto scam|impersonation online)\b",
        combined_lower,
    ))
    is_consumer = bool(re.search(
        r"\b(consumer|defective product|warranty|refund|ecommerce|amazon|flipkart|zomato|swiggy|customer care|service center|bad food|airline delay|hotel booking|billing overcharge|damaged parcel|delivery not received|poor service)\b",
        combined_lower,
    )) and not bool(re.search(r"\b(assault|threatened to kill|hacked|otp scam|phishing|phished)\b", combined_lower))
    is_railway = bool(re.search(r"\b(train|railway station|platform|coach|irctc|grp|rpf|running train)\b", combined_lower))
    is_women_child = bool(re.search(r"\b(dowry|domestic violence|husband beat|eve teasing|stalking|molestation|sexual harassment|posco|child abuse|minor girl)\b", combined_lower))
    is_lost_only = bool(re.search(r"\b(lost|misplaced|dropped|missing document|lost phone|lost mobile|lost passport|lost wallet|sim lost)\b", combined_lower)) and not bool(re.search(r"\b(stole|stolen|theft|snatch|pickpocket|robbed|robbery|thief)\b", combined_lower))
    is_civil_minor = bool(re.search(r"\b(loud music|noise complaint|parking dispute|tenant|landlord|rent agreement|civil suit|property boundary|loan repayment delay|cheque bounce|salary delay)\b", combined_lower)) and not has_cognizable_crime

    is_unnecessary_fir = False
    allow_fir_draft = True
    unnecessary_warning = ""
    unnecessary_consequences = []
    branch_code = "POLICE_FIR_COGNIZABLE"
    crime_branch = "Police FIR / Zero FIR (Cognizable Offence – BNSS Sec. 173)"
    branch_reason = "The narrative describes a potential criminal offence ordinarily reported to jurisdictional Police (or any Police Station via Zero FIR under Section 173 BNSS)."
    portal_ids = ["IN-DIGITAL-POLICE"]
    helpline = "112 (Emergency) / Local Police"

    if is_test_or_trivial:
        branch_code = "TRIVIAL_NOT_ALLOWABLE" if is_silly_petty else "CIVIC_OR_TRIVIAL_MATTER"
        crime_branch = (
            "Trivial / Silly Matter (FIR Not Permitted – Sec. 3(5) BNS)"
            if is_silly_petty
            else "Unnecessary / Incomplete Matter (Not Ready for FIR)"
        )
        branch_reason = (
            "Petty or slight-harm incidents (such as a missing/stolen pen, pencil, eraser, stationery, snacks, or classroom pranks) fall under Section 3(5) BNS, 2023 ('Act causing slight harm') and do not warrant a criminal Police FIR. Resolve it directly or through your school, college, hostel, or workplace authority."
            if is_silly_petty
            else "The description is too short or appears to be a test/non-serious submission without concrete facts of a cognizable offence."
        )
        is_unnecessary_fir = True
        allow_fir_draft = False
        unnecessary_warning = (
            "NOT ELIGIBLE FOR FIR: Filing a Police FIR for trivial, petty, or silly matters (like a pen, stationery, or prank) "
            "is not permitted and misuses police resources."
        )
        unnecessary_consequences = [
            "Section 3(5) BNS, 2023 (Act Causing Slight Harm): Law excludes trivial harms that ordinary people resolve outside police stations.",
            "Section 217 BNS, 2023: Misleading or misusing police authority with non-serious/false reports carries imprisonment up to 1 year and/or fine up to Rs. 10,000.",
            "Immediate Refusal: Police stations refuse criminal FIRs for petty personal stationery or minor everyday disputes.",
        ]
        portal_ids = []
        helpline = "Resolve locally / School-Office Authority"
    elif is_consumer:
        branch_code = "CONSUMER_COURT"
        crime_branch = "Consumer Court / Consumer Dispute"
        branch_reason = "Defective goods, service deficiency, billing overcharges, or refund delays fall under the Consumer Protection Act and Consumer Commissions rather than a criminal Police FIR."
        is_unnecessary_fir = True
        allow_fir_draft = False
        unnecessary_warning = (
            "WARNING: Unnecessary FIR Report — Based on your description, this appears to be a Consumer Dispute (product/service/refund issue), "
            "NOT a criminal Police FIR."
        )
        unnecessary_consequences = [
            "Police Station Refusal / Closure: Police cannot enforce commercial refunds or warranty replacements under a criminal FIR.",
            "Wasted Time & Delayed Remedy: Approaching criminal police stations delays your valid compensation/refund claim before Consumer Commissions.",
            "Legal Risk if Misstated: Exaggerating a commercial billing dispute into a false criminal accusation can expose you to counter-action under Section 217/248 BNS, 2023 or civil defamation.",
            "Correct Legal Path: File with National Consumer Helpline (1915 / consumerhelpline.gov.in) or E-Daakhil (edaakhil.nic.in).",
        ]
        portal_ids = ["IN-CONSUMER-HELPLINE", "IN-EDAAKHIL"]
        helpline = "1915 (National Consumer Helpline)"
    elif is_cyber:
        branch_code = "CYBER_CRIME"
        crime_branch = "Cyber Crime"
        branch_reason = "Online financial fraud, UPI/OTP scams, account hacking, or digital harassment fall under the Cyber Crime branch (reported via National Cyber Crime Portal)."
        portal_ids = ["IN-CYBERCRIME", "IN-DIGITAL-POLICE"]
        helpline = "1930 (Cyber Financial Fraud Helpline)"
    elif is_lost_only:
        branch_code = "LOST_PROPERTY_NCR"
        crime_branch = "Lost Property / e-Lost Report (Non-Cognizable – Sec. 174 BNSS)"
        branch_reason = "Accidental loss/misplacement of items or mobile devices without theft or snatching is handled via an e-Lost / Missing Article report (and CEIR IMEI blocking for phones) rather than a criminal FIR."
        is_unnecessary_fir = True
        allow_fir_draft = False
        unnecessary_warning = (
            "WARNING: Unnecessary FIR Report — Accidental loss without suspected theft does not normally warrant a full criminal FIR."
        )
        unnecessary_consequences = [
            "Non-Registration of Criminal FIR: Without theft/snatching/fraud, police convert this into an e-Lost / Non-Cognizable Report (Sec. 174 BNSS).",
            "Penalty for False Theft Claim (Sec. 217 BNS): Falsely claiming accidental loss was a 'theft' or naming innocent persons can result in up to 1 year imprisonment and/or fine.",
            "Correct Path: Register a Lost Article / Non-Cognizable Report on your State Citizen Portal (and block lost mobile IMEI via ceir.gov.in).",
        ]
        portal_ids = ["IN-CEIR-LOST-MOBILE", "IN-DIGITAL-POLICE"]
        helpline = "112 / State Citizen e-Lost Service"
    elif is_civil_minor:
        branch_code = "CIVIC_OR_TRIVIAL_MATTER"
        crime_branch = "Civil / Civic / Non-Cognizable Dispute"
        branch_reason = "Purely civil, landlord-tenant, loan repayment, cheque bounce (NI Act), or minor noise disputes generally require civil court, municipal helpline, or Sec. 174 BNSS Non-Cognizable entry rather than a criminal FIR."
        is_unnecessary_fir = True
        allow_fir_draft = False
        unnecessary_warning = (
            "WARNING: Unnecessary FIR Report — This appears to be a civil or non-cognizable dispute where a criminal Police FIR normally does not apply."
        )
        unnecessary_consequences = [
            "Non-Cognizable Disposal (Sec. 174 BNSS): Police cannot arrest or investigate purely civil/tenant/loan disputes without Magistrate order.",
            "Criminal Liability for False Allegation (Sec. 217 & 248 BNS): Giving a civil dispute a false criminal colour may trigger prosecution up to 1–7 years and fine, plus civil malicious-prosecution costs.",
            "Jurisdictional Delay: Civil Courts, Rent Authorities, NI Act Section 138 complaints, or Legal Aid (15100) are the enforceable forums.",
        ]
        portal_ids = ["IN-DIGITAL-POLICE"]
        helpline = "112 / Legal Aid (NALSA 15100)"
    elif is_women_child:
        branch_code = "WOMEN_CHILD_SAFETY"
        crime_branch = "Women / Child Safety Branch (Police FIR + NCW)"
        branch_reason = "Offences affecting women's safety or domestic violence can be reported via Police FIR/Zero FIR, Helpline 181, and the National Commission for Women."
        portal_ids = ["IN-NCW", "IN-DIGITAL-POLICE"]
        helpline = "181 (Women Helpline) / 112"
    elif is_railway:
        branch_code = "RAILWAY_POLICE"
        crime_branch = "Railway Police (GRP / RPF) & Zero FIR"
        branch_reason = "Incidents on trains or railway premises are handled by Government Railway Police (GRP) / RPF (Helpline 139) and any police station under Zero FIR."
        portal_ids = ["IN-RAILMADAD", "IN-DIGITAL-POLICE"]
        helpline = "139 (RailMadad) / 112"

    recommended_portals = (
        _lookup_portals(portal_ids, state_hint=state_hint if branch_code not in ("CONSUMER_COURT",) else "", db=db)
        if portal_ids
        else []
    )
    summary_text = _build_concise_incident_summary(text, sd, branch=crime_branch)

    classification = {
        "branch_code": branch_code,
        "crime_branch": crime_branch,
        "branch_reason": branch_reason,
        "detected_state": state_hint,
        "helpline": helpline,
        "is_unnecessary_fir": is_unnecessary_fir,
        "allow_fir_draft": allow_fir_draft,
        "unnecessary_fir_warning": unnecessary_warning,
        "unnecessary_fir_consequences": unnecessary_consequences,
        "recommended_portals": recommended_portals,
        "concise_incident_summary": summary_text,
    }
    classification["official_portal_copy_text"] = build_official_portal_copy_text(
        text, structured_data=sd, classification=classification
    )
    return classification


def analyze_complaint_quality(statement: str, original_statement: str = "", translated_text: str = "", structured_data: dict | None = None, db=None) -> dict:
    """Analyze complaint quality + classify branch/portals using Groq JSON extraction with deterministic fallback."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    classification = classify_complaint_and_recommend_portal(statement, structured_data=structured_data, db=db)
    if not api_key:
        report = _fallback_quality_analysis(statement, original_statement, translated_text)
        report["classification"] = classification
        return report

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
                    "classification": classification,
                }
                return report
            except Exception as model_err:
                if "429" in str(model_err) or "rate limit" in str(model_err).lower():
                    break
    except Exception:
        pass

    report = _fallback_quality_analysis(statement, original_statement, translated_text)
    report["classification"] = classification
    return report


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
            structured_data = data.get("structured_data") if isinstance(data.get("structured_data"), dict) else {}

            if not statement:
                return jsonify({"status": "error", "message": "Please provide a complaint statement to analyze."}), 400

            report = analyze_complaint_quality(
                statement,
                original_stmt,
                translated,
                structured_data=structured_data,
                db=db,
            )
            return jsonify({
                "status": "success",
                "quality_report": report,
                "classification": report.get("classification"),
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/complaint/classify", methods=["POST"])
    @rate_limit(30, 60, "complaint_classify")
    def complaint_classify():
        try:
            data = request.get_json() or {}
            statement = sanitize_text(data.get("statement") or data.get("description") or "", 12000)
            structured_data = data.get("structured_data") if isinstance(data.get("structured_data"), dict) else {}
            if not statement:
                return jsonify({"status": "error", "message": "Please provide an incident description to classify."}), 400
            cls_res = classify_complaint_and_recommend_portal(statement, structured_data=structured_data, db=db)
            return jsonify({"status": "success", "classification": cls_res})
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
