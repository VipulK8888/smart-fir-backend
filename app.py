import os
import uuid
import re
import threading
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory, send_file, make_response
from flask_cors import CORS, cross_origin
from pymongo import MongoClient
import gridfs
from bson import ObjectId
import io
import base64

# NOTE: Job results are stored in MongoDB (not memory)
# so they survive Gunicorn worker restarts on Render free tier.

# Image processing for document verification pipeline
from PIL import Image, ImageEnhance, ImageFilter

from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

from deep_translator import GoogleTranslator
import spacy
import subprocess
from groq import Groq
from werkzeug.utils import secure_filename

from v2 import register_v2_modules
from v2.exports import MANDATORY_DRAFT_DISCLAIMER, generate_citizen_draft_pdf
from v2.quality_checker import (
    ADAPTIVE_INTERVIEW_PROMPT,
    build_blocked_fir_reply,
    classify_complaint_and_recommend_portal,
)
from v2.security import (
    ALLOWED_MEDIA_EXTENSIONS,
    MAX_MEDIA_UPLOAD_BYTES,
    create_access_token,
    hash_password,
    is_hashed_password,
    log_audit,
    rate_limit,
    sanitize_text,
    validate_upload_file,
    verify_password,
)

# Google Generative AI has been removed entirely; Groq will handle the chatbot.
SYSTEM_PROMPT = ADAPTIVE_INTERVIEW_PROMPT

# Load SpaCy model, download if missing
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading SpaCy NLP model...")
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

app = Flask(__name__)

# ── CORS — allow Flutter Web (any origin) to POST multipart/form-data ──
CORS(app,
     resources={r"/*": {"origins": "*"}},
     allow_headers=["Content-Type", "Authorization", "Accept"],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
     supports_credentials=False)

# Handle OPTIONS preflight for every route explicitly
@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        res = app.make_default_options_response()
        res.headers["Access-Control-Allow-Origin"]  = "*"
        res.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        res.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, Accept"
        return res

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, Accept"
    return response

# ==================================================
# 🔗 MongoDB Connection
# ==================================================
# Use a default fallback URI for local development if the environment variable isn't set
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    db = client["fir_database"]
    users_col = db["users"]
    firs_col = db["confirmed_firs"]
    ai_chats_col = db["ai_chats"]
    fs = gridfs.GridFS(db)
    print("Successfully connected to MongoDB and GridFS.")
    register_v2_modules(app, db, fs)
except Exception as e:
    print(f"Failed to connect to MongoDB: {e}")

# ==================================================
# 🌍 TRANSLATION FUNCTION (SAFE)
# ==================================================
def translate_to_english(text):
    try:
        if not text.strip():
            return ""
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        return translated
    except Exception as e:
        print("Translation Error:", e)
        return text   # fallback

# ==================================================
# 🌍 TRANSLATE API
# ==================================================
@app.route('/translate', methods=['POST'])
def translate():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "Missing request data"}), 400
            
        text = data.get("text", "")
        english_text = translate_to_english(text)

        return jsonify({
            "status": "success",
            "translated_text": english_text
        })
    except Exception as e:
        print("Translate API Error:", e)
        # Using "error" instead of "failed" to match the Dart frontend checks
        return jsonify({
            "status": "error",
            "message": "Translation failed",
            "translated_text": ""
        }), 500

# ==================================================
# 🔍 NLP DETECTION & BNS (2023) LEGAL MAPPING
# ==================================================
CRIME_KEYWORDS = {
    "Snatching / Robbery": ["snatch", "snatched", "snatching", "robbery", "robbed", "loot", "looted", "gunpoint", "knifepoint", "dacoity"],
    "Theft / Burglary": ["theft", "stolen", "steal", "chori", "pickpocket", "burgle", "burglary", "housebreak"],
    "Cyber Crime / Online Fraud": ["hack", "hacked", "fraud", "scam", "online", "phishing", "bank", "otp", "upi", "cyber", "card fraud"],
    "Assault / Grievous Hurt": ["assault", "assaulted", "attack", "attacked", "hit", "beat", "beaten", "punch", "stab", "stabbed", "violence", "fight", "injured", "fracture"],
    "Harassment / Sexual Offense": ["harass", "harassment", "rape", "molest", "molestation", "touch", "outrage", "stalk", "stalking", "eve teasing"],
    "Criminal Intimidation / Threats": ["threat", "threaten", "threatened", "kill you", "extort", "extortion", "blackmail", "ransom"],
    "Rash Driving / Hit & Run": ["accident", "rash driving", "run over", "hit and run", "car hit", "bike hit", "speeding", "negligent driving"],
    "Kidnapping / Abduction": ["kidnap", "kidnapped", "abduct", "abducted", "missing child", "ransom demand"]
}

BNS_FALLBACK_MAPPING = {
    "Snatching / Robbery": "Section 304(1) & 309(4) BNS, 2023 (Snatching & Robbery)",
    "Theft / Burglary": "Section 303(2) BNS, 2023 (Theft) / Section 331(4) BNS, 2023 (Lurking House-trespass)",
    "Cyber Crime / Online Fraud": "Section 318(4) BNS, 2023 (Cheating) r/w Section 66C & 66D Information Technology Act, 2000",
    "Assault / Grievous Hurt": "Section 115(2) & 117(2) BNS, 2023 (Voluntarily Causing Hurt / Grievous Hurt)",
    "Harassment / Sexual Offense": "Section 74 & 75 BNS, 2023 (Assault or criminal force to woman / Sexual Harassment)",
    "Criminal Intimidation / Threats": "Section 351(2) & 308(2) BNS, 2023 (Criminal Intimidation & Extortion)",
    "Rash Driving / Hit & Run": "Section 281 & 106(1) BNS, 2023 (Rash Driving on Public Way & Negligent Act)",
    "Kidnapping / Abduction": "Section 137(2) BNS, 2023 (Kidnapping)",
    "General Complaint": "Applicable provisions of Bharatiya Nyaya Sanhita (BNS, 2023)"
}

def detect_crime_type(text):
    text = text.lower()
    for crime, keywords in CRIME_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return crime
    return "General Complaint"

def extract_entities(text):
    doc = nlp(text)
    names = [ent.text.title() for ent in doc.ents if ent.label_ == "PERSON"]
    places = [ent.text.title() for ent in doc.ents if ent.label_ in ["GPE", "LOC", "FAC"]]
    
    # Exclude basic stop words that spacy sometimes misidentifies
    stop_words = ["i", "me", "my", "he", "she", "they", "we", "us", "him", "her", "unknown", "some"]
    names = [n for n in names if n.lower() not in stop_words]
    
    name = names[0] if len(names) > 0 else "Unknown"
    respondent = names[1] if len(names) > 1 else "Unknown"
    place = ", ".join(set(places)) if places else "Unknown"

    contact_match = re.search(r'\b\d{10}\b', text)
    contact = contact_match.group(0) if contact_match else "Unknown"

    age_match = re.search(r'\b(\d{1,3})\s*(?:years|yrs)\s*(?:old|of age)?\b|\bage(?:d)?\s*(?:is)?\s*(\d{1,3})\b', text, re.IGNORECASE)
    age = "Unknown"
    if age_match:
        age = age_match.group(1) or age_match.group(2) or "Unknown"

    height_match = re.search(r'\b(\d{1,3}(?:\.\d{1,2})?)\s*(cm|m|feet|ft|inches|in)\b', text, re.IGNORECASE)
    height = f"{height_match.group(1)} {height_match.group(2)}" if height_match else "Unknown"
    
    return {
        "name": name,
        "respondent": respondent,
        "place": place,
        "address": place,
        "contact": contact,
        "age": age,
        "height": height,
        "demographic": "Unknown"
    }

# ==================================================
# 🆔 FIR ID GENERATOR
# ==================================================
def generate_fir_id():
    count = firs_col.count_documents({}) + 1
    year = datetime.now().year
    return f"FIR-{year}-{count:04d}"

# ==================================================
# 📄 PDF GENERATION
# ==================================================
def add_watermark(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 45)
    canvas.setFillColor(colors.Color(0.85, 0.85, 0.85, alpha=0.3))
    canvas.translate(300, 400)
    canvas.rotate(45)
    canvas.drawCentredString(0, 0, "SYSTEM GENERATED DRAFT")
    canvas.restoreState()

def generate_pdf(fir_data, fir_id):
    os.makedirs("pdfs", exist_ok=True)
    file_name = os.path.join("pdfs", f"{fir_id}.pdf")
    payload = dict(fir_data or {})
    payload.setdefault("draft_id", fir_id)
    generate_citizen_draft_pdf(payload, file_name, language="en", variant="detailed", include_declaration=True, include_evidence_index=True)
    return file_name


# ==================================================
# 👤 REGISTER USER
# ==================================================
@app.route('/register_user', methods=['POST'])
@rate_limit(15, 60, "register_user")
def register_user():
    try:
        data = request.get_json()
        if not data or not all(k in data for k in ("name", "email", "password")):
             return jsonify({"status": "error", "message": "Missing name, email, or password"}), 400

        clean_email = sanitize_text(data["email"], 160).lower()
        clean_name = sanitize_text(data["name"], 120)
        raw_password = str(data["password"])
        if len(raw_password) < 4:
            return jsonify({"status": "error", "message": "Password must be at least 4 characters long"}), 400

        if users_col.find_one({"email": {"$in": [clean_email, data["email"].strip()]}}):
            return jsonify({
                "status": "error", # Changed from 'failed' to matched frontend logic
                "message": "User already exists"
            })

        user = {
            "name": clean_name,
            "email": clean_email,
            "password": hash_password(raw_password),
            "role": "user", # Matches flutter logic
            "created_at": datetime.now().isoformat(),
        }

        users_col.insert_one(user)
        token = create_access_token(clean_email, "user", db)
        log_audit(db, clean_email, "register_user", "users", clean_email)

        return jsonify({
            "status": "success",
            "message": "Registered successfully",
            "token": token,
            "email": clean_email,
            "name": clean_name,
            "role": "user",
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🔐 LOGIN
# ==================================================
@app.route('/login', methods=['POST'])
@rate_limit(20, 60, "login")
def login():
    try:
        data = request.get_json()
        if not data or not all(k in data for k in ("email", "password")):
             return jsonify({"status": "error", "message": "Missing email or password"}), 400

        raw_email = str(data.get("email", "")).strip()
        clean_email = raw_email.lower()
        password = str(data.get("password", ""))

        user = users_col.find_one({"email": clean_email}) or users_col.find_one({"email": raw_email})

        if user and verify_password(password, user.get("password", "")):
            # Upgrade legacy plaintext password transparently on valid sign-in
            if not is_hashed_password(user.get("password", "")):
                users_col.update_one(
                    {"_id": user["_id"]},
                    {"$set": {"password": hash_password(password), "email": user["email"].strip().lower()}},
                )
            resolved_email = user["email"].strip().lower()
            resolved_role = user.get("role", "user")
            token = create_access_token(resolved_email, resolved_role, db)
            log_audit(db, resolved_email, "login_success", "users", resolved_email, {"role": resolved_role})
            return jsonify({
                "status": "success",
                "name": user["name"],
                "email": resolved_email,
                "role": resolved_role,
                "token": token,
                "security_setup_done": bool(user.get("security_setup_done")),
                "security_settings": user.get("security_settings", {}),
                "profile_image": user.get("profile_image", "")
            })
        else:
            log_audit(db, clean_email or "unknown", "login_failed", "users", clean_email or "unknown")
            return jsonify({
                "status": "error", # Changed from 'failed'
                "message": "Invalid credentials"
            }), 401
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🔑 UPDATE / CHANGE PASSWORD (FOR EXISTING USERS)
# ==================================================
@app.route('/update_password', methods=['POST'])
@rate_limit(10, 60, "update_password")
def update_password():
    try:
        data = request.get_json()
        if not data or not all(k in data for k in ("email", "old_password", "new_password")):
            return jsonify({"status": "error", "message": "Missing email, old password, or new password"}), 400

        email = data.get("email", "").strip().lower()
        old_password = str(data.get("old_password", ""))
        new_password = str(data.get("new_password", ""))

        if not new_password or len(new_password) < 4:
            return jsonify({"status": "error", "message": "New password must be at least 4 characters long"}), 400

        user = users_col.find_one({"email": email})
        if not user or not verify_password(old_password, user.get("password", "")):
            return jsonify({"status": "error", "message": "Incorrect current password"}), 401

        users_col.update_one({"email": email}, {"$set": {"password": hash_password(new_password)}})
        log_audit(db, email, "update_password", "users", email)

        return jsonify({
            "status": "success",
            "message": "Password updated successfully"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🌐 GOOGLE AUTHENTICATION
# ==================================================
@app.route('/google_auth', methods=['POST'])
@rate_limit(20, 60, "google_auth")
def google_auth():
    try:
        data = request.get_json()
        if not data or "email" not in data:
            return jsonify({"status": "error", "message": "Missing email"}), 400

        email = data.get("email", "").strip().lower()
        name = sanitize_text(data.get("name", ""), 120) or email.split("@")[0].capitalize()
        google_id = sanitize_text(data.get("google_id", ""), 160)
        photo_url = sanitize_text(data.get("photo_url", ""), 500)

        existing_user = users_col.find_one({"email": email})

        if existing_user:
            has_password = bool(existing_user.get("password") and len(str(existing_user.get("password", "")).strip()) >= 4)
            role = existing_user.get("role", "user")
            token = create_access_token(existing_user["email"], role, db)
            log_audit(db, existing_user["email"], "google_auth_login", "users", existing_user["email"])
            return jsonify({
                "status": "success",
                "is_new_user": False,
                "has_password": has_password,
                "name": existing_user.get("name", name),
                "email": existing_user["email"],
                "role": role,
                "token": token,
                "auth_provider": existing_user.get("auth_provider", "google"),
                "security_setup_done": bool(existing_user.get("security_setup_done")),
                "security_settings": existing_user.get("security_settings", {}),
                "profile_image": existing_user.get("profile_image", photo_url)
            })
        else:
            new_user = {
                "name": name,
                "email": email,
                "google_id": google_id,
                "photo_url": photo_url,
                "auth_provider": "google",
                "password": "",
                "role": "user",
                "security_setup_done": False,
                "security_settings": {},
                "created_at": datetime.now().isoformat()
            }
            users_col.insert_one(new_user)
            token = create_access_token(email, "user", db)
            log_audit(db, email, "google_auth_register", "users", email)

            return jsonify({
                "status": "success",
                "is_new_user": True,
                "has_password": False,
                "name": name,
                "email": email,
                "role": "user",
                "token": token,
                "auth_provider": "google",
                "security_setup_done": False,
                "security_settings": {},
                "message": "User registered via Google. Password setup required."
            })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🔑 SET GOOGLE ACCOUNT PASSWORD
# ==================================================
@app.route('/set_google_password', methods=['POST'])
@cross_origin()
@rate_limit(10, 60, "set_google_password")
def set_google_password():
    try:
        data = request.get_json()
        if not data or not all(k in data for k in ("email", "password")):
            return jsonify({"status": "error", "message": "Missing email or password"}), 400

        email = data.get("email", "").strip().lower()
        password = str(data.get("password", "")).strip()

        if not password or len(password) < 4:
            return jsonify({"status": "error", "message": "Password must be at least 4 characters long"}), 400

        existing_user = users_col.find_one({"email": email})
        if not existing_user:
            return jsonify({"status": "error", "message": "User not found"}), 404

        users_col.update_one({"email": email}, {"$set": {"password": hash_password(password)}})
        role = existing_user.get("role", "user")
        token = create_access_token(email, role, db)
        log_audit(db, email, "set_google_password", "users", email)

        return jsonify({
            "status": "success",
            "token": token,
            "email": email,
            "role": role,
            "message": "Password set successfully"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🔐 UPDATE USER SECURITY SETTINGS (PERSIST IN DB)
# ==================================================
@app.route('/update_security_settings', methods=['POST'])
@cross_origin()
def update_security_settings():
    try:
        data = request.get_json()
        if not data or "email" not in data:
            return jsonify({"status": "error", "message": "Missing email"}), 400

        email = data.get("email", "").strip().lower()
        settings = data.get("security_settings", {})


        users_col.update_one(
            {"email": email},
            {"$set": {
                "security_settings": settings,
                "security_setup_done": True,
                "updated_at": datetime.now().isoformat()
            }}
        )

        return jsonify({
            "status": "success",
            "message": "Security settings saved to database"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/get_security_settings/<email>', methods=['GET'])
@cross_origin()
def get_security_settings(email):
    try:
        email = email.strip().lower()
        user = users_col.find_one({"email": email})
        if not user:
            return jsonify({"status": "error", "message": "User not found"}), 404

        return jsonify({
            "status": "success",
            "has_password": bool(user.get("password")),
            "security_setup_done": bool(user.get("security_setup_done")),
            "security_settings": user.get("security_settings", {})
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 📸 UPLOAD PROFILE IMAGE
# ==================================================
@app.route('/upload_profile_image', methods=['POST'])
@cross_origin()
def upload_profile_image():
    try:
        data = request.get_json()
        if not data or "email" not in data or "image" not in data:
            return jsonify({"status": "error", "message": "Missing email or image data"}), 400

        email = data.get("email", "").strip().lower()
        image_data = data.get("image", "")

        users_col.update_one(
            {"email": email},
            {"$set": {"profile_image": image_data}}
        )

        return jsonify({
            "status": "success",
            "message": "Profile image uploaded successfully"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 CREATE ADMIN (RUN ONCE)
# ==================================================
@app.route('/create_admin')
@rate_limit(5, 60, "create_admin")
def create_admin():
    admin_pw = os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin")
    admin = {
        "name": "Admin",
        "email": "admin@police.com",
        "password": hash_password(admin_pw),
        "role": "admin"
    }

    if not users_col.find_one({"email": admin["email"]}):
        users_col.insert_one(admin)
        return "Admin Created Successfully"
    
    return "Admin already exists"

# ==================================================
# 📝 GENERATE FIR DRAFT
# ==================================================
@app.route('/generate_fir', methods=['POST'])
def generate_fir():
    try:
        data = request.get_json()
        if not data or "description" not in data:
             return jsonify({"status": "error", "message": "Missing description"}), 400
             
        original_text = data["description"]
        english_text = translate_to_english(original_text)

        # 🚀 Groq LLM Pass to formalize text into IF-1 schema
        current_time = datetime.now().strftime('%A, %d-%m-%Y %I:%M %p')
        system_prompt = f"""You are an elite Indian Legal AI Prosecutor and Police Station House Officer (SHO) expert specializing in the Bharatiya Nyaya Sanhita (BNS, 2023) and Bharatiya Nagarik Suraksha Sanhita (BNSS, 2023).
Your job is to rigorously extract, analyze, and formalize the provided incident statement into a strict JSON payload mapping exactly to the official Indian Police FIR Form-IF1 under Section 173 B.N.S.S., 2023.

CRITICAL LEGAL DIRECTIVE (BNS 2023 REPLACES IPC):
The Indian Penal Code (IPC, 1860) and Section 154 Cr.P.C. are fully repealed and replaced by BNS 2023 and BNSS 2023. You MUST cite the exact Bharatiya Nyaya Sanhita (BNS, 2023) sections.
Reference BNS Sections to apply accurately:
- Theft of property/goods/vehicle: Section 303(2) BNS, 2023
- Snatching (snatching chain, mobile, purse by sudden force): Section 304(1) & 304(2) BNS, 2023
- Robbery (theft accompanied by violence, restraint, or threat of hurt): Section 309(4) BNS, 2023
- Dacoity (robbery committed by 5 or more persons): Section 310(2) BNS, 2023
- Extortion (demanding money/property under threat): Section 308(2) BNS, 2023
- Cheating, Fraud, Financial deception: Section 318(4) BNS, 2023
- Cyber Fraud / Online Bank Scam / Identity Theft: Section 318(4) BNS, 2023 read with Section 66C & Section 66D Information Technology Act, 2000
- Criminal Breach of Trust: Section 316(2) BNS, 2023
- Forgery (fraudulent documents/signatures): Section 336(3) / 338 BNS, 2023
- Criminal Trespass / Housebreaking / Burglary: Section 329(3) / 331(4) BNS, 2023
- Voluntarily Causing Hurt (simple injury/assault): Section 115(2) BNS, 2023
- Grievous Hurt (fracture, severe injury, permanent disfiguration): Section 117(2) BNS, 2023
- Wrongful Restraint / Confinement: Section 126(2) / 127(2) BNS, 2023
- Criminal Intimidation / Threats to kill or harm: Section 351(2) or Section 351(3) BNS, 2023
- Outraging Modesty of Woman / Sexual Harassment: Section 74 / Section 75 BNS, 2023
- Stalking: Section 78 BNS, 2023
- Murder: Section 103(1) BNS, 2023 | Attempt to Murder: Section 109 BNS, 2023
- Culpable Homicide not amounting to murder: Section 105 BNS, 2023
- Rash & Negligent Driving: Section 281 BNS, 2023
- Causing Death by Negligence: Section 106(1) BNS, 2023
- Hit and Run (causing death by rash/negligent driving and escaping): Section 106(2) BNS, 2023
- Mischief / Property Damage: Section 324(4) BNS, 2023
- Common Intention (two or more persons acting together): Section 3(5) BNS, 2023
- Criminal Conspiracy: Section 61(2) BNS, 2023
- Kidnapping / Abduction: Section 137(2) BNS, 2023

CRITICAL EXTRACTION & FORMALIZATION RULES:
1. Return ONLY a valid JSON string. Do not wrap in markdown (e.g. ```json). Do not provide conversational text before or after the JSON.
2. CURRENT ACTUAL DATE AND TIME IS: {current_time}. MUST mathematically calculate any relative time expressions (e.g., 'yesterday', 'last night', '3 days ago', 'this morning at 10 AM') into exact DD-MM-YYYY dates and precise time windows for 'occurrence_day_date_time'!
3. 'acts_and_sections': State all relevant sections with their specific titles, e.g. "Section 304(1), 309(4) BNS, 2023 r/w Section 3(5) BNS (Snatching, Robbery & Common Intention)".
4. 'fir_contents': MUST be a comprehensive, third-person police narrative expanding upon the user's description (e.g., 'The complainant approached the Police Station and submitted a written statement to the effect that on [Date] at about [Time]...'). Detail the sequence of events, specific actions and weapons of the accused, injuries inflicted, exact items and cash stolen, reasons for delay (if any), and concluding prayer for registration of FIR under Section 173 B.N.S.S., 2023.
5. If specific complainant or suspect details are not in the prompt, write appropriate formal entries ('Citizen Informant', 'Unknown person aged approx 25-30 years', 'Approx 2 km North from PS', 'Reported promptly without delay').

Return exactly this JSON schema:
{{
  "acts_and_sections": "(Exact BNS 2023 sections and acts)",
  "occurrence_day_date_time": "(Exact calculated DD-MM-YYYY, Day, and Time window)",
  "place_of_occurrence_direction_distance": "(Direction and distance from Police Station, e.g. 'Approx 2.0 km North-East from PS')",
  "place_of_occurrence_address": "(Full detailed location / landmark)",
  "complainant_name": "(Full Name or 'Citizen Informant')",
  "complainant_father_husband_name": "(Father / Husband / Guardian Name or 'Not Specified')",
  "complainant_dob_year": "(DOB or Age in years, e.g. '30 Years')",
  "complainant_nationality": "Indian",
  "complainant_passport": "(Passport No or 'Not Specified')",
  "complainant_occupation": "(Occupation or 'Not Specified')",
  "complainant_address": "(Full residential address or 'Not Specified')",
  "suspect_details": "(Suspect description, weapons, vehicle info, or 'Unknown persons')",
  "reasons_for_delay": "(Reason for delay or 'Reported promptly without delay')",
  "stolen_properties": "(Itemized list of stolen/involved properties or 'None')",
  "total_value_stolen": "(Estimated amount in ₹ or 'N/A')",
  "inquest_report_ud_case": "(Inquest/UD case reference or 'Not Applicable')",
  "fir_contents": "(Comprehensive, highly formal 3rd-person legal FIR narrative)",
  "crime_type": "(Crisp category e.g. 'Snatching & Robbery (BNS Sec 304/309)')"
}}
"""

        try:
            groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
            models_to_try = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]
            raw_json_str = None
            
            for model_name in models_to_try:
                try:
                    response = groq_client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": f"Incident Description:\n{english_text}"}
                        ],
                        model=model_name,
                        temperature=0.2,
                        max_tokens=2048
                    )
                    raw_json_str = response.choices[0].message.content.strip()
                    break # Success
                except Exception as e:
                    print(f"Model {model_name} failed: {e}")
                    if "429" in str(e) or "rate limit" in str(e).lower():
                        break # Stop trying if rate limited
                        
            if not raw_json_str:
                raise Exception("All Groq models failed or rate limit exceeded.")
            
            # Remove markdown backticks if Groq ignored the instruction
            if raw_json_str.startswith("```"):
                raw_json_str = re.sub(r'^```[a-zA-Z]*\n', '', raw_json_str)
                raw_json_str = re.sub(r'\n```$', '', raw_json_str)
            
            import json
            fir_form_data = json.loads(raw_json_str)
            
        except Exception as e:
            print("Groq Extract Error:", e)
            # Fallback to older basic extraction
            crime = detect_crime_type(english_text)
            entities = extract_entities(english_text)
            bns_act = BNS_FALLBACK_MAPPING.get(crime, "Applicable provisions of Bharatiya Nyaya Sanhita (BNS, 2023)")
            fir_form_data = {
                "acts_and_sections": bns_act,
                "occurrence_day_date_time": "Date & Time under verification",
                "place_of_occurrence_direction_distance": "Local Jurisdiction",
                "place_of_occurrence_address": entities.get("address", "Unknown Location"),
                "complainant_name": entities.get("name", "Citizen Informant"),
                "complainant_father_husband_name": "Not Specified",
                "complainant_dob_year": entities.get("age", "Not Specified"),
                "complainant_nationality": "Indian",
                "complainant_passport": "Not Specified",
                "complainant_occupation": "Not Specified",
                "complainant_address": "Not Specified",
                "suspect_details": entities.get("respondent", "Unknown Persons"),
                "reasons_for_delay": "Reported promptly without delay",
                "stolen_properties": "Under Investigation",
                "total_value_stolen": "N/A",
                "inquest_report_ud_case": "Not Applicable",
                "fir_contents": english_text,
                "crime_type": crime
            }

        date_today = datetime.now().strftime("%d-%m-%Y")
        fir_form_data["contact"] = extract_entities(english_text).get("contact", "Unknown") # preserve contact
        fir_form_data["date"] = date_today

        # Create a nice plaintext digest for the Flutter app preview screen
        fir_text_preview = f"""{MANDATORY_DRAFT_DISCLAIMER}
**Citizen Complaint Draft Preview**
*Prepared for consideration under Section 173 B.N.S.S., 2023 (BNS 2023)*

**Suggested Acts & Sections (BNS 2023):** {fir_form_data.get('acts_and_sections')}
**Occurrence:** {fir_form_data.get('occurrence_day_date_time')}
**Place:** {fir_form_data.get('place_of_occurrence_address')}

**Complainant:** {fir_form_data.get('complainant_name')} (Father: {fir_form_data.get('complainant_father_husband_name')})
**Suspect Details:** {fir_form_data.get('suspect_details')}
**Stolen Properties:** {fir_form_data.get('stolen_properties')} (Est. Value: {fir_form_data.get('total_value_stolen')})
**Reasons for Delay:** {fir_form_data.get('reasons_for_delay')}

**Complaint Statement:**
{fir_form_data.get('fir_contents')}
"""

        return jsonify({
            "status": "success",
            "fir_draft": fir_text_preview.strip(),
            "fir_data": fir_form_data,
            "translated_text": english_text,
            "disclaimer": MANDATORY_DRAFT_DISCLAIMER,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# ✅ CONFIRM FIR
# ==================================================
@app.route('/confirm_fir', methods=['POST'])
@rate_limit(20, 60, "confirm_fir")
def confirm_fir():
    try:
        # Support both JSON (original) and Form Data (with file)
        if request.is_json:
            data = request.get_json()
            description = data.get("description")
            email = data.get("email", "guest")
            fir_data_payload = data.get("fir_data", {})
            declaration_reference = sanitize_text(data.get("declaration_reference", ""), 80)
            draft_id = sanitize_text(data.get("draft_id", ""), 80)
            draft_version = data.get("draft_version")
            jurisdiction_info = data.get("jurisdiction_info")
        else:
            description = request.form.get("description")
            email = request.form.get("email", "guest")
            fir_data_payload_str = request.form.get("fir_data", "{}")
            import json
            fir_data_payload = json.loads(fir_data_payload_str)
            declaration_reference = sanitize_text(request.form.get("declaration_reference", ""), 80)
            draft_id = sanitize_text(request.form.get("draft_id", ""), 80)
            draft_version = request.form.get("draft_version")
            j_str = request.form.get("jurisdiction_info", "")
            jurisdiction_info = json.loads(j_str) if j_str else None
            
        if not description:
             return jsonify({"status": "error", "message": "Missing description"}), 400

        # Optional Evidence Processing with file validation
        evidence_id = None
        evidence_filename = None
        if 'evidence' in request.files:
            file = request.files['evidence']
            if file and file.filename != '':
                clean_name, file_bytes, err = validate_upload_file(
                    file,
                    allowed_extensions=ALLOWED_MEDIA_EXTENSIONS,
                    max_bytes=MAX_MEDIA_UPLOAD_BYTES,
                )
                if err:
                    return jsonify({"status": "error", "message": f"Invalid evidence file: {err}"}), 400
                evidence_id = str(fs.put(file_bytes, filename=clean_name, content_type=file.content_type))
                evidence_filename = clean_name

        fir_id = generate_fir_id()

        date_today = datetime.now().strftime("%d-%m-%Y (Time: %I:%M %p)")

        fir_record = fir_data_payload.copy()
        
        # Override with verified User Profile data ONLY if available (optional KYC in V2)
        clean_email = str(email).strip().lower()
        user = users_col.find_one({"email": clean_email}) or users_col.find_one({"email": email})
        if user:
            if user.get("dob"):
                fir_record["complainant_dob_year"] = user.get("dob")
            if user.get("name") and not fir_record.get("complainant_name"):
                fir_record["complainant_name"] = user.get("name")
        
        # Merge system fields cleanly preserving backward compatibility
        fir_record.update({
            "fir_id": fir_id,
            "email": clean_email,
            "description": description,
            "evidence_id": evidence_id,
            "evidence_filename": evidence_filename,
            "date": date_today,
            "status": "Pending",
            "crime_type": detect_crime_type(description),
            "document_classification": "citizen_prepared_draft",
            "is_officially_registered_fir": False,
            "declaration_reference": declaration_reference or None,
            "draft_id": draft_id or fir_id,
            "draft_version": draft_version,
            "jurisdiction_info": jurisdiction_info,
        })

        firs_col.insert_one(fir_record)

        pdf_file = generate_pdf(fir_record, fir_id)
        log_audit(db, clean_email, "confirm_citizen_draft", "confirmed_firs", fir_id, {"has_evidence": bool(evidence_id), "declaration_reference": declaration_reference})

        return jsonify({
            "status": "success",
            "fir_id": fir_id,
            "pdf_file": pdf_file,
            "disclaimer": MANDATORY_DRAFT_DISCLAIMER,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 ADMIN → UPDATE FIR STATUS
# ==================================================
@app.route('/update_fir_status', methods=['POST'])
def update_fir_status():
    try:
        data = request.get_json()
        if not data or not all(k in data for k in ("fir_id", "status")):
            return jsonify({"status": "error", "message": "Missing fir_id or status"}), 400
            
        fir_id = data["fir_id"]
        status = data["status"] # 'Approved' or 'Rejected'
        
        update_doc = {"status": status}
        if "remarks" in data and data["remarks"]:
            update_doc["admin_remarks"] = data["remarks"]
        if "officer" in data and data["officer"]:
            update_doc["investigating_officer"] = data["officer"]
        
        result = firs_col.update_one(
            {"fir_id": fir_id},
            {"$set": update_doc}
        )
        
        if result.modified_count > 0 or result.matched_count > 0:
            return jsonify({"status": "success", "message": f"FIR marked as {status}"})
        else:
            return jsonify({"status": "error", "message": "FIR not found"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 ADMIN → ALL FIRS
# ==================================================
@app.route('/get_all_firs')
def get_all_firs():
    try:
        firs = list(firs_col.find({}, {"_id": 0}).sort("_id", -1)) # Add sort by newest
        return jsonify(firs)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 ADMIN → AGGREGATED METRICS & STATS
# ==================================================
@app.route('/admin/stats')
def admin_stats():
    try:
        total = firs_col.count_documents({})
        pending = firs_col.count_documents({"status": {"$in": ["Pending", "pending", None]}})
        approved = firs_col.count_documents({"status": {"$in": ["Approved", "approved"]}})
        rejected = firs_col.count_documents({"status": {"$in": ["Rejected", "rejected"]}})
        users_count = users_col.count_documents({"role": {"$ne": "admin"}})
        
        # Crime type counts
        pipeline = [
            {"$group": {"_id": "$crime_type", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}}
        ]
        crime_types = list(firs_col.aggregate(pipeline))
        
        return jsonify({
            "status": "success",
            "total_firs": total,
            "pending_firs": pending,
            "approved_firs": approved,
            "rejected_firs": rejected,
            "total_citizens": users_count,
            "crime_types": [{"type": c.get("_id") or "Uncategorized", "count": c.get("count", 0)} for c in crime_types]
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 ADMIN → REGISTERED CITIZENS DIRECTORY
# ==================================================
@app.route('/admin/users')
def admin_users():
    try:
        users = list(users_col.find(
            {"role": {"$ne": "admin"}},
            {"_id": 0, "password": 0}
        ).sort("_id", -1))
        return jsonify(users)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👮 ADMIN → DELETE / DISCARD FIR
# ==================================================
@app.route('/admin/delete_fir/<fir_id>', methods=['POST', 'DELETE'])
def admin_delete_fir(fir_id):
    try:
        result = firs_col.delete_one({"fir_id": fir_id})
        if result.deleted_count > 0:
            return jsonify({"status": "success", "message": f"FIR {fir_id} deleted successfully"})
        return jsonify({"status": "error", "message": "FIR not found"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 👤 GUEST → MY FIRS
# ==================================================
@app.route('/get_my_firs/<email>')
def get_my_firs(email):
    try:
        firs = list(firs_col.find({"email": email}, {"_id": 0}).sort("_id", -1))
        return jsonify(firs)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🔎 FIR DETAIL
# ==================================================
@app.route('/get_fir/<fir_id>')
def get_fir(fir_id):
    try:
        fir = firs_col.find_one({"fir_id": fir_id}, {"_id": 0})
        if fir:
             return jsonify(fir)
        return jsonify({"status": "error", "message": "unfound"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🛠️ DOCUMENT VERIFICATION — OpenCV + Regex + Gemini AI
# 3-Stage Pipeline (EasyOCR removed — too heavy for Render free tier):
#   Stage 1 → OpenCV Image Enhancement + Quality Check
#   Stage 2 → Gemini AI extracts text + validates document
#   Stage 3 → Regex validates Gemini's extracted number / DOB
# ==================================================
import cv2
import numpy as np
import json
from PIL import Image, ImageEnhance

# ── HELPERS ──────────────────────────────────────────────────────

def _normalize_dob(dob_str):
    """Normalises any date string (including month names) to DD/MM/YYYY."""
    if not dob_str:
        return ""
    import dateutil.parser as dparser
    try:
        parsed_date = dparser.parse(dob_str, dayfirst=True)
        return parsed_date.strftime("%d/%m/%Y")
    except Exception:
        dob_str = dob_str.strip().replace("-", "/").replace(".", "/")
        match = re.search(r'(\d{1,2})/(\d{1,2})/(\d{4})', dob_str)
        if match:
            return f"{match.group(1).zfill(2)}/{match.group(2).zfill(2)}/{match.group(3)}"
        return dob_str

# Regex patterns for post-AI validation
_AADHAAR_RE = re.compile(r'\b(\d{4}[\s\-]?\d{4}[\s\-]?\d{4})\b')
_PAN_RE     = re.compile(r'\b([A-Z]{5}[0-9]{4}[A-Z])\b')
_DOB_RE     = re.compile(
    r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4})'
    r'|\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b',
    re.IGNORECASE,
)

def _regex_validate(number, dob, document_type):
    """
    Cross-checks Gemini's extracted number and DOB against Regex patterns.
    Returns (number, dob) — corrected or original.
    """
    if number:
        if "aadhaar" in document_type.lower():
            m = _AADHAAR_RE.search(number)
            if m:
                number = re.sub(r'[\s\-]', '', m.group(1))
                print(f"  [Regex] Aadhaar number validated: {number}")
            else:
                print(f"  [Regex] ⚠️ Aadhaar number format mismatch: {number}")
        elif "pan" in document_type.lower():
            m = _PAN_RE.search(number.upper())
            if m:
                number = m.group(1)
                print(f"  [Regex] PAN number validated: {number}")
            else:
                print(f"  [Regex] ⚠️ PAN number format mismatch: {number}")

    if dob:
        dob_match = _DOB_RE.search(dob)
        if dob_match:
            raw = dob_match.group(1) or dob_match.group(2)
            dob = _normalize_dob(raw)
            print(f"  [Regex] DOB validated: {dob}")
        else:
            # Try normalising as-is
            dob = _normalize_dob(dob)
            print(f"  [Regex] DOB normalised: {dob}")

    return number, dob

# ── STAGE 1: OPENCV IMAGE ENHANCEMENT ───────────────────────────

def preprocess_document_image(image_bytes):
    """
    OpenCV pipeline:
    - EXIF auto-rotation
    - Upscaling for low-res images
    - Resize large images to max 1600px (saves Gemini bandwidth)
    - Grayscale → Bilateral denoising → Adaptive thresholding
    Returns (enhanced_bytes, original_cv, (width, height))
    """
    try:
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img_cv = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_cv is None:
            return image_bytes, None, (0, 0)

        # Auto-rotate using EXIF orientation tag
        try:
            from PIL import ExifTags
            pil_img = Image.open(io.BytesIO(image_bytes))
            orient_key = next(
                (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None
            )
            exif = pil_img._getexif() if hasattr(pil_img, "_getexif") else None
            if exif and orient_key and orient_key in exif:
                rot_map = {
                    3: cv2.ROTATE_180,
                    6: cv2.ROTATE_90_CLOCKWISE,
                    8: cv2.ROTATE_90_COUNTERCLOCKWISE,
                }
                if exif[orient_key] in rot_map:
                    img_cv = cv2.rotate(img_cv, rot_map[exif[orient_key]])
        except Exception:
            pass

        h, w = img_cv.shape[:2]

        # Upscale if too small
        if max(h, w) < 1000:
            scale  = 1000 / max(h, w)
            img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)),
                                interpolation=cv2.INTER_CUBIC)
            h, w = img_cv.shape[:2]

        # Downscale if too large (saves Gemini API bandwidth & speeds up response)
        if max(h, w) > 1600:
            scale  = 1600 / max(h, w)
            img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)),
                                interpolation=cv2.INTER_AREA)
            h, w = img_cv.shape[:2]

        original_cv = img_cv.copy()

        # Encode back to JPEG bytes for Gemini
        _, buf = cv2.imencode(".jpg", img_cv, [cv2.IMWRITE_JPEG_QUALITY, 90])
        enhanced_bytes = buf.tobytes()

        return enhanced_bytes, original_cv, (w, h)
    except Exception as e:
        print(f"  [OpenCV] Preprocess error: {e}")
        return image_bytes, None, (0, 0)

# ── STAGE 1b: QUALITY / FRAUD CHECK ─────────────────────────────

def run_fraud_checks(original_img):
    """Rejects obviously blurry images before spending Gemini API credits."""
    if original_img is None:
        return True, "Check skipped"
    gray          = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 5: # Drastically lowered to 5 to avoid false positives on valid cards
        return False, (
            f"Image too blurry (sharpness score: {laplacian_var:.0f}). "
            "Please retake with better lighting."
        )
    return True, "Quality OK"

# ── STAGE 2: GEMINI AI EXTRACTION + VALIDATION ───────────────────

def verify_document_with_ocr(image_bytes, document_type, filename="document.jpg"):
    """
    NEW ARCHITECTURE: Bypasses Google Gemini entirely!
    Stage 1 → OpenCV enhancement + quality check
    Stage 2 → Sends image to OCR.space (Specialized FREE Cloud OCR)
    Stage 3 → High-Accuracy Python Regex extracts Aadhaar/PAN and DOB from the raw text layout
    Returns (is_valid: bool, message: str, dob: str)
    """
    import requests
    
    print(f"\n{'='*55}")
    print(f"  📄 Verifying: {document_type} [{filename}]")
    print(f"{'='*55}")

    # Stage 1 — OpenCV Quality Check
    enhanced_bytes, original_cv, dimensions = preprocess_document_image(image_bytes)
    if original_cv is None:
        print("  [Stage 1] ⚠️ OpenCV failed — using raw bytes")
        enhanced_bytes = image_bytes
    else:
        print(f"  [Stage 1] OpenCV ✅ — size: {dimensions}")

    quality_ok, quality_msg = run_fraud_checks(original_cv)
    if not quality_ok:
        return False, quality_msg, ""
    print(f"  [Stage 1] Quality check ✅")

    # Stage 2 — OCR.space Text Extraction
    print(f"  [OCR.space] Reading text from {document_type}…")
    b64_image = base64.b64encode(enhanced_bytes).decode("utf-8")
    b64_string = f"data:image/jpeg;base64,{b64_image}"
    
    # Use environment key or the default free-tier fallback key 'helloworld'
    api_key = os.environ.get("OCR_SPACE_API_KEY", "helloworld")
    
    payload = {
        'apikey': api_key,
        'base64Image': b64_string,
        'language': 'eng',
        'isOverlayRequired': False,
        'OCREngine': 2, # Engine 2 is much more accurate for reading numbers on ID cards!
        'scale': True
    }
    
    try:
        response = requests.post('https://api.ocr.space/parse/image', data=payload, timeout=25)
        result = response.json()
        
        if result.get('IsErroredOnProcessing'):
            err = result.get('ErrorMessage', ['Unknown Error'])[0]
            print(f"  ❌ [OCR.space] Error: {err}")
            return False, f"OCR Error: {err}", ""
            
        parsed_results = result.get('ParsedResults', [])
        if not parsed_results:
            print("  ❌ [OCR.space] No text extracted")
            return False, "Could not extract any text from the provided image.", ""
            
        raw_text = parsed_results[0].get('ParsedText', '')
        print("  [OCR] Raw Text Extracted from ID:")
        print(f"    {repr(raw_text)}")
        
        # Stage 3 — Deterministic Regex Extraction
        number_found = ""
        dob_found = ""
        
        if "aadhaar" in document_type.lower():
            m = _AADHAAR_RE.search(raw_text)
            if m: number_found = re.sub(r'[\s\-]', '', m.group(1))
        elif "pan" in document_type.lower():
            m = _PAN_RE.search(raw_text.upper())
            if m: number_found = m.group(1)
            
        # CRITICAL FIX: Find ALL dates in the OCR text
        all_dates = _DOB_RE.findall(raw_text)
        valid_date_objs = []
        
        from datetime import datetime
        
        for match_tuple in all_dates:
            raw_d = match_tuple[0] or match_tuple[1]
            if not raw_d: continue
            
            norm_str = _normalize_dob(raw_d)
            try:
                # Attempt to parse into a strict datetime object to compare historical age
                dt = datetime.strptime(norm_str, "%d/%m/%Y")
                valid_date_objs.append((dt, norm_str))
            except Exception:
                pass
                
        if valid_date_objs:
            # The Date of Birth is mathematically ALWAYS older than the Date of Issue!
            # We sort all found dates from oldest to newest, and pick the absolute oldest one.
            valid_date_objs.sort(key=lambda x: x[0])
            dob_found = valid_date_objs[0][1]
            
        if number_found:
            msg = f"Verified: {number_found}"
            print(f"  ✅ [Regex] Passed! ID: {number_found} | DOB: {dob_found}")
            print(f"{'='*55}\n")
            return True, msg, dob_found
        else:
            print(f"  ❌ [Regex] Failed: Could not locate valid {document_type} pattern in text.")
            print(f"{'='*55}\n")
            return False, f"Invalid: Could not find valid {document_type} format in image", ""
            
    except requests.exceptions.RequestException as e:
        print(f"  ⚠️ [OCR.space] Connection Error: {e}")
        return False, "OCR Server connection failed. Ensure you have internet access.", ""
    except Exception as e:
        print(f"  ⚠️ [OCR.space] Unexpected Error: {e}")
        return False, str(e), ""


# ==================================================
# 👤 SAVE / UPDATE USER PROFILE (Async — avoids Render 30s timeout)
# Job results stored in MongoDB so they survive worker restarts.
# Flutter should poll /verification_status/<job_id> every 4 seconds.
# ==================================================
@app.route('/save_profile', methods=['POST'])
@cross_origin()
def save_profile():
    try:
        email = request.form.get("email", "").strip().lower()
        if not email:
            return jsonify({"status": "error", "message": "Email is required"}), 400

        # Read ALL file bytes NOW — request context closes after this function returns
        aadhaar_bytes = request.files["aadhaar_image"].read() if "aadhaar_image" in request.files else None
        pan_bytes     = request.files["pan_image"].read()     if "pan_image"     in request.files else None
        name          = request.form.get("name", "")
        dob           = request.form.get("dob", "")
        phone         = request.form.get("phone", "")

        job_id = email  # use email as unique job key

        # Store job status in MongoDB — survives Gunicorn worker restarts
        db["verification_jobs"].update_one(
            {"job_id": job_id},
            {"$set": {"job_id": job_id, "status": "processing", "updated_at": datetime.utcnow()}},
            upsert=True
        )

        def run_verification():
            try:
                print(f"🔄 [Thread] Starting verification for {email}")
                existing_profile = users_col.find_one({"email": email}) or {}
                update_doc = {
                    "name":  name  or existing_profile.get("name", ""),
                    "dob":   dob   or existing_profile.get("dob", ""),
                    "phone": phone or existing_profile.get("phone", ""),
                }

                # --- Process Aadhaar Image ---
                if aadhaar_bytes:
                    if existing_profile.get("aadhaar_id"):
                        try: fs.delete(ObjectId(existing_profile["aadhaar_id"]))
                        except: pass
                    aadhaar_id = fs.put(aadhaar_bytes, filename="aadhaar.jpg", content_type="image/jpeg")
                    aadhaar_verified, _, aadhaar_dob = verify_document_with_ocr(aadhaar_bytes, "Aadhaar Card")
                    update_doc["aadhaar_id"]       = str(aadhaar_id)
                    update_doc["aadhaar_verified"] = aadhaar_verified
                    update_doc["aadhaar_dob"]      = aadhaar_dob

                # --- Process PAN Image ---
                if pan_bytes:
                    if existing_profile.get("pan_id"):
                        try: fs.delete(ObjectId(existing_profile["pan_id"]))
                        except: pass
                    pan_id = fs.put(pan_bytes, filename="pan.jpg", content_type="image/jpeg")
                    pan_verified, _, pan_dob = verify_document_with_ocr(pan_bytes, "PAN Card")
                    update_doc["pan_id"]       = str(pan_id)
                    update_doc["pan_verified"] = pan_verified
                    update_doc["pan_dob"]      = pan_dob

                # ---- Cross-Document DOB Matching ----
                final_aadhaar_dob = update_doc.get("aadhaar_dob", existing_profile.get("aadhaar_dob", ""))
                final_pan_dob     = update_doc.get("pan_dob",     existing_profile.get("pan_dob", ""))
                if final_aadhaar_dob and final_pan_dob:
                    if final_aadhaar_dob != final_pan_dob:
                        print(f"❌ DOB Mismatch! '{final_aadhaar_dob}' vs '{final_pan_dob}'")
                        update_doc["aadhaar_verified"] = False
                        update_doc["pan_verified"]     = False
                        update_doc["verification_failure_reason"] = (
                            f"DOB mismatch: Aadhaar ({final_aadhaar_dob}) != PAN ({final_pan_dob})."
                        )
                    else:
                        print(f"✅ DOB Match: {final_aadhaar_dob}")
                        update_doc["verification_failure_reason"] = None

                users_col.update_one({"email": email}, {"$set": update_doc}, upsert=True)
                profile = users_col.find_one({"email": email}, {"_id": 0, "password": 0})

                # Save result to MongoDB
                db["verification_jobs"].update_one(
                    {"job_id": job_id},
                    {"$set": {
                        "status": "done",
                        "profile": profile,
                        "updated_at": datetime.utcnow()
                    }},
                    upsert=True
                )
                print(f"✅ Verification job complete for {email}")

            except Exception as e:
                print(f"❌ Verification job error for {email}: {e}")
                db["verification_jobs"].update_one(
                    {"job_id": job_id},
                    {"$set": {
                        "status": "error",
                        "message": str(e),
                        "updated_at": datetime.utcnow()
                    }},
                    upsert=True
                )

        # Launch in background thread — returns 202 instantly to Flutter
        threading.Thread(target=run_verification, daemon=True).start()
        return jsonify({"status": "processing", "job_id": job_id}), 202

    except Exception as e:
        print(f"save_profile error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ==================================================
# 🔄 VERIFICATION STATUS POLL ENDPOINT
# Flutter calls this every 4s after receiving "processing"
# Results fetched from MongoDB — survives worker restarts
# ==================================================
@app.route('/verification_status/<job_id>', methods=['GET'])
@cross_origin()
def verification_status(job_id):
    try:
        job = db["verification_jobs"].find_one({"job_id": job_id}, {"_id": 0})
        if not job:
            return jsonify({"status": "processing"}), 200  # Still starting up
        # Return "success" instead of "done" for Flutter compatibility
        if job.get("status") == "done":
            job["status"] = "success"
        return jsonify(job)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ==================================================
# 👤 GET USER PROFILE
# ==================================================
@app.route('/get_profile/<email>')
@cross_origin()
def get_profile(email):
    try:
        profile = users_col.find_one({"email": email}, {"_id": 0, "password": 0})
        if profile:
            return jsonify({"status": "success", "profile": profile})
        return jsonify({"status": "not_found", "profile": {}})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 📷 SERVE EVIDENCE FILE (GRIDFS)
# ==================================================
@app.route('/evidence/<evidence_id>')
def serve_evidence(evidence_id):
    try:
        if not evidence_id or evidence_id == "None":
            return "No evidence attached", 404
            
        file_data = fs.get(ObjectId(evidence_id))
        response = make_response(file_data.read())
        response.headers.set('Content-Type', file_data.content_type)
        response.headers.set('Content-Disposition', 'inline', filename=file_data.filename)
        return response
    except Exception as e:
        print(f"Error serving evidence {evidence_id}: {e}")
        return "Evidence not found", 404

# ==================================================
# 📥 SERVE OR REGENERATE PDF
# ==================================================
@app.route('/pdfs/<filename>')
@cross_origin()
def serve_pdf(filename):
    try:
        safe_name = secure_filename(filename)
        if not safe_name or not safe_name.lower().endswith(".pdf"):
            return jsonify({"status": "error", "message": "Invalid PDF filename"}), 400

        # Check if the file exists locally first
        if os.path.exists(os.path.join("pdfs", safe_name)):
            return send_from_directory('pdfs', safe_name, as_attachment=True)
            
        # If it doesn't exist (due to server restart), regenerate it from MongoDB
        fir_id = safe_name.replace(".pdf", "")
        fir = firs_col.find_one({"fir_id": fir_id})
        
        if not fir:
            return jsonify({"status": "error", "message": "FIR draft not found"}), 404
            
        # Regenerate the PDF physically
        generate_pdf(fir, fir_id)
        
        # Serve the newly generated file
        if os.path.exists(os.path.join("pdfs", safe_name)):
            return send_from_directory('pdfs', safe_name, as_attachment=True)
        else:
            return jsonify({"status": "error", "message": "Failed to generate PDF on the fly"}), 500
            
    except Exception as e:
        return jsonify({"status": "error", "message": f"Server Error: {str(e)}"}), 500
# ==================================================
# 🤖 CHATBOT API (GROQ LLAMA-3 GUIDED FIR WITH PERSISTENT SESSIONS)
# ==================================================
@app.route('/chat/sessions/<email>', methods=['GET'])
def get_chat_sessions(email):
    try:
        clean_email = email.strip().lower()
        sessions = list(ai_chats_col.find(
            {"user_email": clean_email},
            {"_id": 0, "chat_id": 1, "title": 1, "updated_at": 1, "created_at": 1, "messages": {"$slice": -1}}
        ).sort("updated_at", -1))
        
        results = []
        for s in sessions:
            last_msg = ""
            if s.get("messages") and len(s["messages"]) > 0:
                last_msg = s["messages"][-1].get("text", "")
            
            up_at = s.get("updated_at")
            cr_at = s.get("created_at")
            results.append({
                "chat_id": s.get("chat_id"),
                "title": s.get("title") or "FIR Consultation",
                "last_message": last_msg[:90],
                "updated_at": up_at.isoformat() if hasattr(up_at, "isoformat") else str(up_at or ""),
                "created_at": cr_at.isoformat() if hasattr(cr_at, "isoformat") else str(cr_at or ""),
            })
        return jsonify({"status": "success", "sessions": results})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to fetch chat sessions: {str(e)}"}), 500

@app.route('/chat/session/<chat_id>', methods=['GET'])
def get_chat_session(chat_id):
    try:
        session = ai_chats_col.find_one({"chat_id": chat_id}, {"_id": 0})
        if not session:
            return jsonify({"status": "error", "message": "Chat session not found"}), 404
        
        if hasattr(session.get("updated_at"), "isoformat"):
            session["updated_at"] = session["updated_at"].isoformat()
        if hasattr(session.get("created_at"), "isoformat"):
            session["created_at"] = session["created_at"].isoformat()
            
        return jsonify({"status": "success", "session": session})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to fetch session: {str(e)}"}), 500

@app.route('/chat/session/<chat_id>', methods=['DELETE', 'POST'])
def delete_chat_session(chat_id):
    try:
        res = ai_chats_col.delete_one({"chat_id": chat_id})
        if res.deleted_count > 0:
            return jsonify({"status": "success", "message": "Chat session deleted successfully"})
        return jsonify({"status": "error", "message": "Chat session not found"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to delete session: {str(e)}"}), 500

@app.route('/chat/session/<chat_id>/rename', methods=['POST'])
def rename_chat_session(chat_id):
    try:
        data = request.get_json() or {}
        new_title = (data.get("title") or "").strip()
        if not new_title:
            return jsonify({"status": "error", "message": "Title cannot be empty"}), 400
        
        ai_chats_col.update_one(
            {"chat_id": chat_id},
            {"$set": {"title": new_title, "updated_at": datetime.utcnow()}}
        )
        return jsonify({"status": "success", "title": new_title})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to rename session: {str(e)}"}), 500

def _detect_explicit_language_request(text: str):
    """Detect ONLY explicit user instructions to switch the AI assistant's language."""
    low = (text or "").strip().lower()
    if not low:
        return None
    if re.search(r"\b(switch to|talk in|speak in|reply in|use|change to|write in|translate to|baat karo|boliye|bola)\b.*\bhindi\b|\bhindi\s+(mein|me|m|please|pls)\b|हिंदी\s*में", low):
        return "Hindi"
    if re.search(r"\b(switch to|talk in|speak in|reply in|use|change to|write in|translate to|bola)\b.*\bmarathi\b|\bmarathi\s+(madhe|mein|me|please|pls)\b|मराठी\s*(मध्ये|मधे)", low):
        return "Marathi"
    if re.search(r"\b(switch to|back to|talk in|speak in|reply in|use|change to|write in)\b.*\benglish\b|\benglish\s+(please|pls|mein|me)\b", low):
        return "English"
    return None


def _persist_chat_turn(user_email, chat_id, existing_doc, active_title, active_language, messages, reply_text):
    """Persist chat turn to MongoDB ai_chats collection and return (chat_id, title)."""
    active_chat_id = chat_id
    resolved_title = active_title
    if not user_email:
        return active_chat_id, resolved_title

    now = datetime.utcnow()
    if not existing_doc:
        active_chat_id = str(uuid.uuid4())
        if not resolved_title:
            first_user_text = ""
            for m in messages:
                if m.get("role") == "user" and m.get("text"):
                    first_user_text = m.get("text", "").strip()
                    break
            if first_user_text:
                clean_t = re.sub(r'\[.*?\]', '', first_user_text).strip()
                resolved_title = clean_t[:36].strip() + ("..." if len(clean_t) > 36 else "")
            else:
                resolved_title = "FIR Consultation"

        formatted_msgs = [
            {
                "role": m.get("role", "user"),
                "text": m.get("text", ""),
                "timestamp": m.get("timestamp") or now.isoformat(),
            }
            for m in messages
        ]
        formatted_msgs.append({
            "role": "model",
            "text": reply_text,
            "timestamp": now.isoformat(),
        })
        ai_chats_col.insert_one({
            "chat_id": active_chat_id,
            "user_email": user_email,
            "title": resolved_title,
            "active_language": active_language,
            "messages": formatted_msgs,
            "created_at": now,
            "updated_at": now,
        })
    else:
        resolved_title = existing_doc.get("title") or resolved_title or "FIR Consultation"
        last_user_msg = messages[-1] if messages else {"role": "user", "text": ""}
        new_msgs = [
            {
                "role": "user",
                "text": last_user_msg.get("text", ""),
                "timestamp": last_user_msg.get("timestamp") or now.isoformat(),
            },
            {
                "role": "model",
                "text": reply_text,
                "timestamp": now.isoformat(),
            },
        ]
        ai_chats_col.update_one(
            {"chat_id": active_chat_id},
            {
                "$push": {"messages": {"$each": new_msgs}},
                "$set": {"updated_at": now, "active_language": active_language},
            },
        )
    return active_chat_id, resolved_title


@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        if not data or "messages" not in data:
            return jsonify({"status": "error", "message": "Missing messages array"}), 400
             
        messages = data["messages"]
        user_email = (data.get("user_email") or "").strip().lower()
        chat_id = data.get("chat_id")
        custom_title = data.get("title")
        revise_mode = bool(data.get("revise_mode", False))
        max_questions = 8

        existing_doc = ai_chats_col.find_one({"chat_id": chat_id}) if (user_email and chat_id) else None

        # Strict language lock: default English; switch ONLY if explicitly requested
        active_language = (data.get("language") or (existing_doc or {}).get("active_language") or "English").strip()
        if active_language not in ("English", "Hindi", "Marathi"):
            active_language = "English"
        for m in messages:
            if m.get("role") == "user":
                explicit_lang = _detect_explicit_language_request(m.get("text", ""))
                if explicit_lang:
                    active_language = explicit_lang
        if messages and messages[-1].get("role") == "user":
            latest_explicit = _detect_explicit_language_request(messages[-1].get("text", ""))
            if latest_explicit:
                active_language = latest_explicit

        # Count follow-up questions already asked after the initial greeting
        followups_asked = sum(1 for m in messages[1:] if m.get("role") != "user")
        force_complete = (not revise_mode) and (followups_asked >= max_questions)

        # Hard pre-check: refuse silly, trivial (e.g., stolen pen), or non-FIR requests immediately
        user_texts_joined = "\n".join(
            m.get("text", "").strip()
            for m in messages
            if m.get("role") == "user" and m.get("text", "").strip()
        )
        pre_cls = (
            classify_complaint_and_recommend_portal(
                user_texts_joined,
                db=db,
                allow_short_chat_fragment=True,
            )
            if user_texts_joined
            else None
        )
        if pre_cls and not pre_cls.get("allow_fir_draft", True):
            blocked_reply = build_blocked_fir_reply(pre_cls, active_language=active_language)
            active_chat_id, active_title = _persist_chat_turn(
                user_email, chat_id, existing_doc, custom_title, active_language, messages, blocked_reply
            )
            return jsonify({
                "status": "success",
                "reply": blocked_reply,
                "fir_blocked": True,
                "classification": pre_cls,
                "chat_id": active_chat_id,
                "title": active_title,
                "active_language": active_language,
                "questions_asked": followups_asked,
                "max_questions": max_questions,
            })

        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
        if not GROQ_API_KEY:
            return jsonify({"status": "error", "message": "Backend is missing GROQ_API_KEY environment variable. Chatbot is offline."}), 500
        
        # Using high performance Groq models with robust fallbacks
        chat_model_names = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.6-27b"]
        
        groq_messages = []
        # Inject adaptive system prompt into history
        groq_messages.append({"role": "system", "content": SYSTEM_PROMPT})
        groq_messages.append({"role": "assistant", "content": "Hello! I am your TrueFile AI Assistant. Tell me what happened and why you want to file an FIR/complaint. I will ask at most 8 quick questions in English (and only switch language if you tell me to)."})
        
        for msg in messages:
            role = "user" if msg["role"] == "user" else "assistant"
            groq_messages.append({"role": role, "content": msg["text"]})

        # Post-history system guard to prevent unwanted mid-chat language flips & block silly/unnecessary FIRs
        if force_complete:
            turn_instruction = (
                f"MANDATORY FINALIZATION (8/8 MAX QUESTIONS REACHED): Do NOT ask another question. "
                f"First verify this is a real serious reportable offence: if it is trivial/silly (like stolen pen/pencil/snacks/prank) or unnecessary non-FIR (consumer refund, pure civil/rent dispute, accidental loss), start with '[FIR_BLOCKED]' and refuse FIR drafting with legal consequences. "
                f"Otherwise output '[FIR_COMPLETE]' at the very start, followed cleanly in English by the structured complaint narrative summarizing all stated facts, why the citizen is reporting, dates/times/locations/suspects/evidence provided (preserving 'unknown' or 'approximate' details). "
                f"Reply in {active_language} if non-complete commentary is needed."
            )
        else:
            turn_instruction = (
                f"STRICT TURN CONTROL: Active locked language is {active_language} ONLY. "
                f"NEVER switch languages on your own (even if user types regional place names or words) unless the user explicitly tells you to change language. "
                f"Question budget used: {followups_asked} of {max_questions} MAX (8 is an upper limit, NOT mandatory!). "
                f"If this request is silly, trivial (e.g., pen/pencil/stationery/tiffin/snack stolen or minor prank under Sec. 3(5) BNS) or unnecessary non-FIR (consumer defect/refund, pure civil/rent/parking/noise dispute, accidental loss without theft, test/joke), DO NOT allow filing an FIR and DO NOT ask follow-up questions: immediately start your reply with '[FIR_BLOCKED]', refuse FIR drafting, state the consequences (Sec. 3(5)/217/248 BNS, Sec. 174 BNSS), and suggest the appropriate non-FIR path. "
                f"If a genuine reportable criminal incident is already clear (even in 2, 3, 4, 5, 6, or 7 questions—covering what happened, why filing, when, and where), immediately output '[FIR_COMPLETE]' followed by the complaint narrative! "
                f"Only if essential facts of a genuine offence are still missing, ask 1 concise question (at most 2 closely paired)."
            )
        groq_messages.append({"role": "system", "content": turn_instruction})
            
        reply_text = None
        last_error = ""

        try:
            client = Groq(api_key=GROQ_API_KEY)
            for chat_model_name in chat_model_names:
                try:
                    print(f"[Chatbot] Trying Groq AI Model: {chat_model_name}...")
                    
                    completion = client.chat.completions.create(
                        model=chat_model_name,
                        messages=groq_messages,
                        temperature=0.4 if force_complete else 0.6,
                        max_completion_tokens=1024,
                        top_p=1,
                        stream=False,
                        stop=None,
                    )
                    
                    reply_text = completion.choices[0].message.content
                    print(f"[Chatbot] Success using {chat_model_name}!")
                    break
                except Exception as e:
                    error_str = str(e)
                    print(f"[Chatbot] Model {chat_model_name} failed: {error_str}")
                    last_error = error_str
                    if "429" in error_str or "rate limit" in error_str.lower() or "limit" in error_str.lower():
                        break
        except Exception as e:
            last_error = str(e)
        
        if reply_text is not None:
            stripped_reply = reply_text.strip()
            is_blocked_now = stripped_reply.startswith("[FIR_BLOCKED]")
            blocked_cls = pre_cls

            if (not is_blocked_now) and (force_complete or stripped_reply.startswith("[FIR_COMPLETE]")):
                if pre_cls and not pre_cls.get("allow_fir_draft", True):
                    is_blocked_now = True
                    reply_text = build_blocked_fir_reply(pre_cls, active_language=active_language)
                elif force_complete and not stripped_reply.startswith("[FIR_COMPLETE]"):
                    reply_text = f"[FIR_COMPLETE] {user_texts_joined}"

            is_complete_now = (not is_blocked_now) and reply_text.strip().startswith("[FIR_COMPLETE]")
            questions_asked_now = min(max_questions, followups_asked + (0 if (is_complete_now or is_blocked_now) else 1))

            active_chat_id, active_title = _persist_chat_turn(
                user_email, chat_id, existing_doc, custom_title, active_language, messages, reply_text
            )

            resp_payload = {
                "status": "success",
                "reply": reply_text,
                "fir_blocked": is_blocked_now,
                "chat_id": active_chat_id,
                "title": active_title,
                "active_language": active_language,
                "questions_asked": questions_asked_now,
                "max_questions": max_questions,
            }
            if is_blocked_now and blocked_cls:
                resp_payload["classification"] = blocked_cls
            return jsonify(resp_payload)
        else:
            if "429" in last_error or "rate limit" in last_error.lower() or "limit" in last_error.lower():
                return jsonify({
                    "status": "error", 
                    "message": "AI Rate Limit Exceeded: Groq's quotas are temporarily maxed out. Please wait exactly 1 minute before sending another message."
                }), 429
            return jsonify({"status": "error", "message": f"Server Error: {last_error}"}), 500
    except Exception as general_e:
        return jsonify({"status": "error", "message": f"Server Error: {str(general_e)}"}), 500

# ==================================================
# 🏠 HOME
# ==================================================
@app.route('/')
def home():
    return "Smart FIR Backend Running 🚔"

# ==================================================
# 🔍 VERSION CHECK — confirms which code is deployed
# ==================================================
@app.route('/version')
def version():
    return jsonify({
        "version": "2.0-v2",
        "llm_provider": "groq",
        "v2_modules": True,
        "job_store": "mongodb",
        "status": "ok"
    })

@app.route('/api-docs')
def api_docs():
    return jsonify({
        "service": "TrueFile V2 API",
        "version": "2.0",
        "v2_endpoints": [
            {"method": "POST", "path": "/jurisdiction/check", "auth": False},
            {"method": "GET", "path": "/jurisdiction/stations", "auth": False},
            {"method": "GET", "path": "/jurisdiction/states", "auth": False},
            {"method": "GET", "path": "/zero-fir/guide", "auth": False},
            {"method": "GET/POST", "path": "/zero-fir/records", "auth": "Bearer JWT"},
            {"method": "PUT/DELETE", "path": "/zero-fir/records/<record_id>", "auth": "Bearer JWT"},
            {"method": "POST", "path": "/complaint/quality-check", "auth": False},
            {"method": "POST", "path": "/complaint/draft-version", "auth": "Bearer JWT"},
            {"method": "GET", "path": "/complaint/draft-versions/<draft_id>", "auth": "Bearer JWT"},
            {"method": "POST", "path": "/attestation/upload", "auth": "Bearer JWT (Fernet Encrypted)"},
            {"method": "POST", "path": "/attestation/create", "auth": "Bearer JWT"},
            {"method": "GET/DELETE", "path": "/attestation/<reference>", "auth": "Owner Bearer JWT Only"},
            {"method": "GET", "path": "/official-portals", "auth": False},
            {"method": "GET", "path": "/official-portals/<state>", "auth": False},
            {"method": "POST", "path": "/official-portals/<portal_id>/check-health", "auth": "Optional Bearer JWT"},
            {"method": "GET", "path": "/legal-awareness", "auth": False},
            {"method": "GET", "path": "/legal-awareness/<provision>", "auth": False},
            {"method": "POST", "path": "/legal-awareness/ask", "auth": False},
            {"method": "POST", "path": "/complaint/export", "auth": "Optional Bearer JWT"},
            {"method": "GET", "path": "/privacy/policy", "auth": False},
            {"method": "GET/POST", "path": "/privacy/consent", "auth": "Bearer JWT"},
            {"method": "GET", "path": "/privacy/audit-logs", "auth": "Bearer JWT"},
            {"method": "DELETE", "path": "/privacy/kyc", "auth": "Bearer JWT"},
            {"method": "DELETE", "path": "/privacy/account", "auth": "Bearer JWT"},
            {"method": "POST/PUT/DELETE", "path": "/admin/v2/portals|jurisdiction|legal-awareness", "auth": "Admin Bearer JWT"},
            {"method": "GET", "path": "/admin/v2/audit-logs", "auth": "Admin Bearer JWT"},
        ],
    })

# ==================================================
# 🧹 CLEAR STALE VERIFICATION JOB (call once if stuck)
# Usage: GET /clear_job/<email>
# ==================================================
@app.route('/clear_job/<job_id>', methods=['GET'])
@cross_origin()
def clear_job(job_id):
    try:
        result = db["verification_jobs"].delete_one({"job_id": job_id})
        if result.deleted_count > 0:
            return jsonify({"status": "success", "message": f"Job cleared for {job_id}"})
        return jsonify({"status": "success", "message": "No job found to clear"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# 🧹 CLEAR STALE PROFILE VERIFICATION DATA
# Usage: GET /clear_profile_verification/<email>
# Resets aadhaar/pan verification fields in user profile
# ==================================================
@app.route('/clear_profile_verification/<email>', methods=['GET'])
@cross_origin()
def clear_profile_verification(email):
    try:
        result = users_col.update_one(
            {"email": email},
            {"$unset": {
                "aadhaar_verified": "",
                "aadhaar_dob": "",
                "aadhaar_message": "",
                "aadhaar_id": "",
                "pan_verified": "",
                "pan_dob": "",
                "pan_message": "",
                "pan_id": "",
                "verification_failure_reason": ""
            }}
        )
        # Also clear the job
        db["verification_jobs"].delete_one({"job_id": email})
        return jsonify({
            "status": "success",
            "message": f"Profile verification data cleared for {email}"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ==================================================
# RUN
# ==================================================
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)