"""Phase H: Citizen-Prepared Complaint Draft Export System (PDF & Text, En/Hi/Mr, Detailed/Concise)."""

import os
import re
import uuid
from datetime import datetime, timezone
from html import escape

from deep_translator import GoogleTranslator
from flask import Blueprint, g, jsonify, request, send_file
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .attestation import DEFAULT_DECLARATION_STATEMENT
from .quality_checker import build_official_portal_copy_text, classify_complaint_and_recommend_portal
from .security import log_audit, rate_limit, require_auth, sanitize_text

MANDATORY_DRAFT_DISCLAIMER = "CITIZEN-PREPARED COMPLAINT DRAFT – NOT AN OFFICIALLY REGISTERED FIR."

_FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\Nirmala.ttc", 0),
    ("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf", None),
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf", None),
    ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None),
]

_LABELS = {
    "en": {
        "title": "CITIZEN COMPLAINT DRAFT FOR POLICE SUBMISSION",
        "subtitle": "Prepared for presentation under Section 173 / 174 B.N.S.S., 2023 (BNS, 2023)",
        "incident_details": "1. Incident & Legal Reference Details",
        "location_details": "2. Incident Location & Reporting Jurisdiction Info",
        "complainant_details": "3. Complainant Contact & Profile Details",
        "suspect_property": "4. Involved Persons, Suspects & Property/Injury Summary",
        "narrative": "5. Citizen Statement of Incident",
        "concise_summary": "Concise Incident Summary",
        "declaration": "6. Citizen Attestation & Self-Declaration",
        "evidence_index": "7. Supporting Documents & Evidence Index",
        "date_prepared": "Draft Prepared Date",
        "draft_ref": "Local Draft Reference",
        "suggested_sections": "Indicative BNS/BNSS References",
        "occurrence": "Occurrence Date & Time",
        "incident_addr": "Incident Location",
        "intended_station": "Intended Reporting Location",
        "recommended_station": "Indicative Competent Station",
        "complainant": "Complainant Name",
        "contact": "Contact Phone / Email",
        "address": "Address",
        "suspects": "Persons / Suspects Involved",
        "property_loss": "Property Involved / Value",
        "witnesses": "Witnesses Mentioned",
        "signature": "Complainant / Informant Signature (When Presenting at Police Station)",
        "footer_note": "Note: Only an authorized Police Station Officer can officially register an FIR.",
    },
    "hi": {
        "title": "पुलिस में प्रस्तुति हेतु नागरिक शिकायत मसौदा (ड्राफ्ट)",
        "subtitle": "बी.एन.एस.एस. 2023 (धारा 173 / 174) एवं बी.एन.एस. 2023 के अंतर्गत संदर्भ हेतु तैयार",
        "incident_details": "1. घटना एवं विधिक संदर्भ विवरण",
        "location_details": "2. घटना स्थल एवं क्षेत्राधिकार जानकारी",
        "complainant_details": "3. शिकायतकर्ता का विवरण",
        "suspect_property": "4. संलिप्त व्यक्ति, संदिग्ध एवं संपत्ति/चोट विवरण",
        "narrative": "5. घटना का नागरिक कथन",
        "concise_summary": "संक्षिप्त घटना सारांश",
        "declaration": "6. नागरिक स्व-घोषणा एवं सत्यापन विवरण",
        "evidence_index": "7. सहायक दस्तावेज़ एवं साक्ष्य सूची",
        "date_prepared": "मसौदा तैयार तिथि",
        "draft_ref": "ड्राफ्ट संदर्भ संख्या",
        "suggested_sections": "संभावित बी.एन.एस./बी.एन.एस.एस. धाराएँ",
        "occurrence": "घटना दिनांक व समय",
        "incident_addr": "घटना स्थान",
        "intended_station": "प्रस्तावित रिपोर्टिंग थाना",
        "recommended_station": "संभावित क्षेत्राधिकार थाना",
        "complainant": "शिकायतकर्ता का नाम",
        "contact": "संपर्क मोबाइल / ईमेल",
        "address": "पता",
        "suspects": "संदिग्ध / व्यक्ति विवरण",
        "property_loss": "संबंधित संपत्ति / अनुमानित मूल्य",
        "witnesses": "गवाह विवरण",
        "signature": "शिकायतकर्ता के हस्ताक्षर (थाने में प्रस्तुत करते समय)",
        "footer_note": "सूचना: आधिकारिक एफ.आई.आर. केवल अधिकृत पुलिस अधिकारी द्वारा ही दर्ज की जाती है।",
    },
    "mr": {
        "title": "पोलीस ठाण्यात सादर करण्यासाठी नागरिक तक्रार मसुदा",
        "subtitle": "बी.एन.एस.एस. २०२३ (कलम १७३ / १७४) व बी.एन.एस. २०२३ अंतर्गत संदर्भासाठी तयार",
        "incident_details": "१. घटना आणि कायदेशीर संदर्भ तपशील",
        "location_details": "२. घटनास्थळ आणि कार्यक्षेत्र माहिती",
        "complainant_details": "३. तक्रारदाराची माहिती",
        "suspect_property": "४. संबंधित व्यक्ती, संशयित आणि मालमत्ता तपशील",
        "narrative": "५. घटनेचे नागरिक निवेदन",
        "concise_summary": "संक्षिप्त घटना सारांश",
        "declaration": "६. नागरिक स्वयं-घोषणा व पडताळणी तपशील",
        "evidence_index": "७. सहाय्यक कागदपत्रे व पुरावा सूची",
        "date_prepared": "मसुदा दिनांक",
        "draft_ref": "मसुदा संदर्भ क्रमांक",
        "suggested_sections": "संभाव्य बी.एन.एस./बी.एन.एस.एस. कलमे",
        "occurrence": "घटनेचा दिनांक व वेळ",
        "incident_addr": "घटनास्थळ",
        "intended_station": "नियोजित तक्रार पोलीस ठाणे",
        "recommended_station": "अंदाजित कार्यक्षेत्र पोलीस ठाणे",
        "complainant": "तक्रारदाराचे नाव",
        "contact": "संपर्क क्रमांक / ईमेल",
        "address": "पत्ता",
        "suspects": "संशयित / व्यक्ती तपशील",
        "property_loss": "संबंधित मालमत्ता / अंदाजे मूल्य",
        "witnesses": "साक्षीदार माहिती",
        "signature": "तक्रारदाराची स्वाक्षरी (पोलीस ठाण्यात सादर करताना)",
        "footer_note": "टीप: अधिकृत एफ.आय.आर. केवळ अधिकृत पोलीस अधिकाऱ्यामार्फतच नोंदवली जाते.",
    },
}


def _resolve_pdf_font() -> str:
    """Register a Unicode/Devanagari capable font if available, else Helvetica."""
    registered = pdfmetrics.getRegisteredFontNames()
    if "TrueFileDeva" in registered:
        return "TrueFileDeva"
    for path, sub_idx in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                kwargs = {"subfontIndex": sub_idx} if sub_idx is not None else {}
                pdfmetrics.registerFont(TTFont("TrueFileDeva", path, **kwargs))
                return "TrueFileDeva"
            except Exception:
                continue
    return "Helvetica"


def _translate_safe(text: str, target_lang: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned or target_lang == "en":
        return cleaned
    try:
        return GoogleTranslator(source="auto", target=target_lang).translate(cleaned)
    except Exception:
        return cleaned


def _build_concise_summary(payload: dict) -> str:
    occ = payload.get("occurrence_day_date_time") or "Date/time as stated"
    place = payload.get("place_of_occurrence_address") or payload.get("incident_location_text") or "Location as stated"
    crime = payload.get("crime_type") or "Incident Report"
    suspects = payload.get("suspect_details") or "Persons involved/unknown as described"
    raw_content = payload.get("fir_contents") or payload.get("description") or ""
    sentences = re.split(r"(?<=[.!?])\s+", raw_content.strip())
    short_body = " ".join(sentences[:3]).strip()
    return (
        f"Category: {crime}\n"
        f"When: {occ}\n"
        f"Where: {place}\n"
        f"Who: {suspects}\n"
        f"Summary: {short_body}"
    )


def render_complaint_text(payload: dict, language: str = "en", variant: str = "detailed", include_declaration: bool = True, include_evidence_index: bool = True) -> str:
    lang = language if language in ("en", "hi", "mr") else "en"
    lbl = _LABELS[lang]

    body_en = _build_concise_summary(payload) if variant == "concise" else (payload.get("fir_contents") or payload.get("description") or "")
    translated_body = _translate_safe(body_en, lang)

    occ = _translate_safe(str(payload.get("occurrence_day_date_time") or "Not specified"), lang)
    inc_addr = _translate_safe(str(payload.get("place_of_occurrence_address") or payload.get("incident_location_text") or "Not specified"), lang)
    suspects = _translate_safe(str(payload.get("suspect_details") or "Not specified"), lang)
    stolen = _translate_safe(str(payload.get("stolen_properties") or "None"), lang)
    acts = str(payload.get("acts_and_sections") or "Subject to police classification")

    lines = [
        "================================================================",
        MANDATORY_DRAFT_DISCLAIMER,
        "================================================================",
        f"{lbl['title']}",
        f"{lbl['subtitle']}",
        "",
        f"{lbl['date_prepared']}: {payload.get('date') or datetime.now().strftime('%d-%m-%Y')}",
        f"{lbl['draft_ref']}: {payload.get('draft_id') or payload.get('fir_id') or 'UNSAVED-DRAFT'}",
        f"{lbl['suggested_sections']}: {acts}",
        f"{lbl['occurrence']}: {occ}",
        f"{lbl['incident_addr']}: {inc_addr}",
    ]

    if payload.get("intended_reporting_station"):
        lines.append(f"{lbl['intended_station']}: {payload['intended_reporting_station']}")
    if payload.get("recommended_station"):
        lines.append(f"{lbl['recommended_station']}: {payload['recommended_station']}")

    lines.extend([
        "",
        f"--- {lbl['complainant_details']} ---",
        f"{lbl['complainant']}: {payload.get('complainant_name') or 'Citizen Informant'}",
        f"{lbl['contact']}: {payload.get('contact') or payload.get('email') or 'Not provided'}",
        f"{lbl['address']}: {_translate_safe(str(payload.get('complainant_address') or 'Not provided'), lang)}",
        "",
        f"--- {lbl['suspect_property']} ---",
        f"{lbl['suspects']}: {suspects}",
        f"{lbl['property_loss']}: {stolen} ({payload.get('total_value_stolen') or 'N/A'})",
        "",
        f"--- {lbl['concise_summary'] if variant == 'concise' else lbl['narrative']} ---",
        translated_body,
    ])

    att = payload.get("attestation")
    if include_declaration and isinstance(att, dict) and att:
        lines.extend([
            "",
            f"--- {lbl['declaration']} ---",
            f"Declaration Reference: {att.get('declaration_reference', 'N/A')}",
            f"Draft Version: v{att.get('draft_version', 1)}",
            f"SHA-256 Document Hash: {att.get('document_hash', 'N/A')}",
            f"Declaration Type: {att.get('declaration_type', 'text')}",
            f"Timestamp (UTC): {att.get('timestamp', 'N/A')}",
            f"Statement: {att.get('declaration_statement') or DEFAULT_DECLARATION_STATEMENT}",
        ])

    ev_list = payload.get("evidence_index") or []
    if include_evidence_index and ev_list:
        lines.extend(["", f"--- {lbl['evidence_index']} ---"])
        for idx, item in enumerate(ev_list, 1):
            if isinstance(item, dict):
                lines.append(f"{idx}. {item.get('title', 'Attachment')} ({item.get('type', 'file')}) - {item.get('notes', '')}")
            else:
                lines.append(f"{idx}. {item}")

    lines.extend([
        "",
        f"{lbl['signature']}: ___________________________",
        "",
        lbl["footer_note"],
        MANDATORY_DRAFT_DISCLAIMER,
    ])
    return "\n".join(lines)


def _draft_watermark(canvas, _doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 24)
    canvas.setFillColor(colors.Color(0.82, 0.25, 0.25, alpha=0.16))
    canvas.translate(300, 420)
    canvas.rotate(38)
    canvas.drawCentredString(0, 16, "CITIZEN-PREPARED COMPLAINT DRAFT")
    canvas.drawCentredString(0, -16, "NOT AN OFFICIALLY REGISTERED FIR")
    canvas.restoreState()


def generate_citizen_draft_pdf(
    payload: dict,
    output_path: str,
    language: str = "en",
    variant: str = "detailed",
    include_declaration: bool = True,
    include_evidence_index: bool = True,
) -> str:
    """Render a clearly labeled non-official Citizen Complaint Draft PDF without police emblems/seals."""
    os.makedirs(os.path.dirname(output_path) or "pdfs", exist_ok=True)
    lang = language if language in ("en", "hi", "mr") else "en"
    lbl = _LABELS[lang]

    font_name = _resolve_pdf_font()
    styles = getSampleStyleSheet()

    banner_style = ParagraphStyle(
        "DraftBanner", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=9.5, textColor=colors.HexColor("#991B1B"), alignment=1, leading=13
    )
    title_style = ParagraphStyle(
        "DraftTitle", parent=styles["Normal"], fontName=font_name,
        fontSize=13, leading=18, alignment=1, spaceAfter=4, textColor=colors.HexColor("#0F172A")
    )
    sub_style = ParagraphStyle(
        "DraftSub", parent=styles["Normal"], fontName=font_name,
        fontSize=9.5, leading=14, alignment=1, spaceAfter=12, textColor=colors.HexColor("#475569")
    )
    sec_style = ParagraphStyle(
        "DraftSection", parent=styles["Normal"], fontName=font_name,
        fontSize=10.5, leading=15, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#0B0F19")
    )
    body_style = ParagraphStyle(
        "DraftBody", parent=styles["Normal"], fontName=font_name,
        fontSize=9.5, leading=14, spaceAfter=4, textColor=colors.HexColor("#1E293B")
    )

    elements = []

    # Prominent non-FIR banner box (NO official police emblems or seals)
    banner_tbl = Table([[Paragraph(escape(MANDATORY_DRAFT_DISCLAIMER), banner_style)]], colWidths=[510])
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEE2E2")),
        ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#DC2626")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    elements.append(banner_tbl)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph(escape(lbl["title"]), title_style))
    elements.append(Paragraph(escape(lbl["subtitle"]), sub_style))

    def row_p(k, v):
        val_txt = escape(str(v or "Not specified"))
        return Paragraph(f"<b>{escape(k)}:</b> {val_txt}", body_style)

    elements.append(Paragraph(escape(lbl["incident_details"]), sec_style))
    elements.append(row_p(lbl["date_prepared"], payload.get("date") or datetime.now().strftime("%d-%m-%Y")))
    elements.append(row_p(lbl["draft_ref"], payload.get("draft_id") or payload.get("fir_id") or "UNSAVED-DRAFT"))
    elements.append(row_p(lbl["suggested_sections"], payload.get("acts_and_sections") or "Subject to police officer verification"))
    elements.append(row_p(lbl["occurrence"], _translate_safe(str(payload.get("occurrence_day_date_time") or "Not specified"), lang)))

    elements.append(Paragraph(escape(lbl["location_details"]), sec_style))
    elements.append(row_p(lbl["incident_addr"], _translate_safe(str(payload.get("place_of_occurrence_address") or payload.get("incident_location_text") or "Not specified"), lang)))
    if payload.get("recommended_station"):
        elements.append(row_p(lbl["recommended_station"], payload["recommended_station"]))
    if payload.get("intended_reporting_station"):
        elements.append(row_p(lbl["intended_reporting_station"], payload["intended_reporting_station"]))

    elements.append(Paragraph(escape(lbl["complainant_details"]), sec_style))
    elements.append(row_p(lbl["complainant"], payload.get("complainant_name") or "Citizen Informant"))
    elements.append(row_p(lbl["contact"], payload.get("contact") or payload.get("email") or "Not provided"))
    elements.append(row_p(lbl["address"], _translate_safe(str(payload.get("complainant_address") or "Not provided"), lang)))

    elements.append(Paragraph(escape(lbl["suspect_property"]), sec_style))
    elements.append(row_p(lbl["suspects"], _translate_safe(str(payload.get("suspect_details") or "Not specified"), lang)))
    elements.append(row_p(lbl["property_loss"], f"{_translate_safe(str(payload.get('stolen_properties') or 'None'), lang)} ({payload.get('total_value_stolen') or 'N/A'})"))

    elements.append(Paragraph(escape(lbl["concise_summary"] if variant == "concise" else lbl["narrative"]), sec_style))
    raw_body = _build_concise_summary(payload) if variant == "concise" else (payload.get("fir_contents") or payload.get("description") or "")
    translated_body = _translate_safe(raw_body, lang)
    elements.append(Paragraph(escape(translated_body).replace("\n", "<br/>"), body_style))

    att = payload.get("attestation")
    if include_declaration and isinstance(att, dict) and att:
        elements.append(Paragraph(escape(lbl["declaration"]), sec_style))
        elements.append(row_p("Declaration Reference", att.get("declaration_reference", "N/A")))
        elements.append(row_p("Draft Version", f"v{att.get('draft_version', 1)}"))
        elements.append(row_p("SHA-256 Document Hash", att.get("document_hash", "N/A")))
        elements.append(row_p("Declaration Type", att.get("declaration_type", "text")))
        elements.append(row_p("Timestamp (UTC)", att.get("timestamp", "N/A")))
        elements.append(Paragraph(escape(att.get("declaration_statement") or DEFAULT_DECLARATION_STATEMENT), body_style))

    ev_list = payload.get("evidence_index") or []
    if include_evidence_index and ev_list:
        elements.append(Paragraph(escape(lbl["evidence_index"]), sec_style))
        for idx, item in enumerate(ev_list, 1):
            if isinstance(item, dict):
                line = f"{idx}. {item.get('title', 'Attachment')} ({item.get('type', 'file')}) - {item.get('notes', '')}"
            else:
                line = f"{idx}. {item}"
            elements.append(Paragraph(escape(line), body_style))

    elements.append(Spacer(1, 22))
    elements.append(Paragraph(f"<b>{escape(lbl['signature'])}:</b> ________________________", body_style))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(f"<i>{escape(lbl['footer_note'])}</i>", body_style))
    elements.append(Paragraph(f"<b>{escape(MANDATORY_DRAFT_DISCLAIMER)}</b>", banner_style))

    doc = SimpleDocTemplate(output_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=38, bottomMargin=38)
    doc.build(elements, onFirstPage=_draft_watermark, onLaterPages=_draft_watermark)
    return output_path


def create_exports_blueprint(db):
    bp = Blueprint("exports_v2", __name__)
    attest_col = db["citizen_attestations"]

    @bp.route("/complaint/export", methods=["POST"])
    @require_auth(db, optional=True)
    @rate_limit(30, 60, "complaint_export")
    def export_complaint_draft():
        try:
            data = request.get_json() or {}
            fmt = (data.get("format") or "pdf").lower()
            language = (data.get("language") or "en").lower()
            variant = (data.get("variant") or "detailed").lower()
            include_declaration = bool(data.get("include_declaration", True))
            include_evidence_index = bool(data.get("include_evidence_index", True))

            if fmt not in ("pdf", "text", "portal_ready"):
                return jsonify({"status": "error", "message": "format must be 'pdf', 'text', or 'portal_ready'"}), 400
            if language not in ("en", "hi", "mr"):
                return jsonify({"status": "error", "message": "language must be 'en', 'hi', or 'mr'"}), 400
            if variant not in ("detailed", "concise"):
                return jsonify({"status": "error", "message": "variant must be 'detailed' or 'concise'"}), 400

            payload = dict(data.get("fir_data") or {})
            payload["description"] = sanitize_text(data.get("description") or payload.get("fir_contents") or "", 20000)
            payload["draft_id"] = sanitize_text(data.get("draft_id") or payload.get("draft_id") or data.get("fir_id") or "", 80)
            payload["intended_reporting_station"] = sanitize_text(data.get("intended_reporting_station", ""), 200)
            payload["recommended_station"] = sanitize_text(data.get("recommended_station", ""), 200)
            payload["evidence_index"] = data.get("evidence_index") or []
            if not payload.get("fir_contents") and payload["description"]:
                payload["fir_contents"] = payload["description"]

            # Attach verified attestation summary if caller owns draft_id & requested it
            decl_ref = sanitize_text(data.get("declaration_reference", ""), 80)
            caller_email = g.current_user["email"] if getattr(g, "current_user", None) else sanitize_text(data.get("email", ""), 160).lower()
            if include_declaration and (decl_ref or payload["draft_id"]) and caller_email:
                q = {"user_email": caller_email}
                if decl_ref:
                    q["declaration_reference"] = decl_ref
                else:
                    q["draft_id"] = payload["draft_id"]
                att = attest_col.find_one(q, {"_id": 0, "recording_reference": 0}, sort=[("timestamp", -1)])
                if att:
                    payload["attestation"] = att

            if fmt == "portal_ready":
                desc_for_cls = payload.get("fir_contents") or payload.get("description") or ""
                cls_info = classify_complaint_and_recommend_portal(desc_for_cls, structured_data=payload, db=db)
                att_ref = (payload.get("attestation") or {}).get("declaration_reference", decl_ref)
                portal_text = build_official_portal_copy_text(
                    desc_for_cls,
                    structured_data=payload,
                    classification=cls_info,
                    attestation_ref=att_ref,
                )
                actor = caller_email or "citizen_export"
                log_audit(db, actor, "export_portal_copy_text", "exports", payload["draft_id"], {"branch": cls_info.get("branch_code")})
                return jsonify({
                    "status": "success",
                    "disclaimer": MANDATORY_DRAFT_DISCLAIMER,
                    "format": "portal_ready",
                    "classification": cls_info,
                    "content": portal_text,
                })

            if fmt == "text":
                text_out = render_complaint_text(
                    payload,
                    language=language,
                    variant=variant,
                    include_declaration=include_declaration,
                    include_evidence_index=include_evidence_index,
                )
                actor = caller_email or "citizen_export"
                log_audit(db, actor, "export_complaint_text", "exports", payload["draft_id"], {"language": language, "variant": variant})
                return jsonify({
                    "status": "success",
                    "disclaimer": MANDATORY_DRAFT_DISCLAIMER,
                    "language": language,
                    "variant": variant,
                    "content": text_out,
                })

            os.makedirs("pdfs", exist_ok=True)
            safe_ref = re.sub(r"[^A-Za-z0-9_-]", "", payload["draft_id"] or f"draft_{uuid.uuid4().hex[:8]}")
            fname = f"DRAFT_{safe_ref}_{variant}_{language}.pdf"
            out_path = os.path.join("pdfs", fname)
            generate_citizen_draft_pdf(
                payload,
                out_path,
                language=language,
                variant=variant,
                include_declaration=include_declaration,
                include_evidence_index=include_evidence_index,
            )
            actor = caller_email or "citizen_export"
            log_audit(db, actor, "export_complaint_pdf", "exports", fname, {"language": language, "variant": variant})
            return send_file(os.path.abspath(out_path), as_attachment=True, download_name=fname)
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
