"""Phase C: Zero FIR Assistant guide & personal tracker backend module."""

import uuid
from datetime import datetime, timezone

from flask import Blueprint, g, jsonify, request

from .seed_data import BNSS_INDIACODE_URL, DIGITAL_POLICE_SOURCE
from .security import log_audit, rate_limit, require_auth, sanitize_text

ZERO_FIR_GUIDE_PAYLOAD = {
    "title": "Zero FIR Rights & Step-by-Step Guide (BNSS, 2023)",
    "disclaimer": (
        "IMPORTANT: TRUEFILE provides informational guidance and a personal record tracker only. "
        "TRUEFILE does NOT register, approve, assign, or transfer an official FIR."
    ),
    "workflow_steps": [
        {
            "step": 1,
            "title": "Citizen reports incident",
            "detail": "Informant/victim presents written or oral statement at any police station (even outside the incident area).",
        },
        {
            "step": 2,
            "title": "Receiving police station",
            "detail": "Station records information regarding the cognizable offence without turning the citizen away on jurisdiction grounds.",
        },
        {
            "step": 3,
            "title": "Official Zero FIR registration",
            "detail": "Logged under Serial No. '0' under Section 173 BNSS, 2023; informant receives a free copy forthwith.",
        },
        {
            "step": 4,
            "title": "Transfer to competent police station",
            "detail": "Receiving station forwards Zero FIR and initial record to the police station holding territorial jurisdiction.",
        },
        {
            "step": 5,
            "title": "Further police processing and investigation",
            "detail": "The competent station re-numbers the FIR in its register and conducts formal investigation under BNSS 2023.",
        },
    ],
    "sections": [
        {
            "id": "simple_explanation",
            "heading": "1. Simple Explanation of Zero FIR",
            "content": (
                "A Zero FIR allows a citizen to report a cognizable offence at any police station in India, regardless of where "
                "the incident took place. Instead of rejecting the report for being outside station limits, the police assign "
                "number '0' and transfer the case to the station with territorial jurisdiction."
            ),
        },
        {
            "id": "who_can_use",
            "heading": "2. Who Can Use Zero FIR",
            "content": (
                "Any victim, eyewitness, relative, or informant reporting a cognizable offence—for example while travelling on "
                "trains/highways, after shifting cities, or in urgent situations where reaching the incident-site station immediately is difficult."
            ),
        },
        {
            "id": "how_to_approach",
            "heading": "3. How to Approach a Different Police Station",
            "content": (
                "Carry two printed copies of your signed written complaint draft, identity details if requested, and a clear "
                "timeline/location description. Politely request registration under Section 173(1) BNSS ('irrespective of the area "
                "where the offence is committed') and obtain a stamped receipt or free copy."
            ),
        },
        {
            "id": "how_registration_works",
            "heading": "4. How Zero FIR Registration Works",
            "content": (
                "For cognizable offences, the Duty Officer / Station House Officer records your statement in writing, reads it over "
                "to you, takes your signature (Section 173(1)), registers it as FIR No. 0/Zero, and gives you a free copy immediately (Section 173(2))."
            ),
        },
        {
            "id": "how_transfer_works",
            "heading": "5. How Transfer to the Competent Station Works",
            "content": (
                "After logging Zero FIR (and conducting any urgent preliminary/medical steps if immediately necessary), the receiving "
                "police station transmits the FIR record via official police channels / CCTNS to the jurisdictional police station."
            ),
        },
        {
            "id": "after_transfer",
            "heading": "6. What Happens After Transfer",
            "content": (
                "The competent police station enters the transferred Zero FIR into its regular FIR register with a regular serial "
                "number, assigns an Investigating Officer (IO), and proceeds with investigation under Section 175 BNSS."
            ),
        },
        {
            "id": "bnss_provisions",
            "heading": "7. Relevant BNSS 2023 Legal Provisions",
            "content": (
                "• Section 173(1) BNSS: Statutory mandate to record cognizable information irrespective of area of offence.\n"
                "• Section 173(1)(ii) BNSS: Electronic communication (e-FIR) requires physical signature within 3 days.\n"
                "• Section 173(2) BNSS: Informant's right to receive a free copy forthwith.\n"
                "• Section 173(3) BNSS: Preliminary inquiry within 14 days for 3–7 year offences only with prior DSP permission.\n"
                "• Section 173(4) & 175(3) BNSS: Escalation to SP by post, and Magistrate affidavit application if refusal persists."
            ),
        },
        {
            "id": "faq",
            "heading": "8. Frequently Asked Questions",
            "content": (
                "• Does Zero FIR work for all complaints? It applies to cognizable offences; non-cognizable complaints are entered in the daily diary under Section 174 BNSS.\n"
                "• Does TRUEFILE file a Zero FIR automatically? No. You must submit your draft in person or via an official authorized portal.\n"
                "• Is there a fee? Under Section 173(2) BNSS, an FIR copy is provided free of cost."
            ),
        },
        {
            "id": "refusal_remedies",
            "heading": "9. What to Do If Police Refuse Procedure",
            "content": (
                "1. Request the officer politely to cite the written reason (or Daily Diary entry) if treated as non-cognizable.\n"
                "2. Under Section 173(4) BNSS, send the written complaint via Registered Post / Speed Post to the Superintendent of Police (SP) or DCP.\n"
                "3. Keep postal receipts, dates, and station visit notes.\n"
                "4. If no action follows, file an application supported by an affidavit before the jurisdictional Judicial Magistrate under Section 175(3) BNSS (or seek free legal aid via NALSA/DLSA)."
            ),
        },
        {
            "id": "official_references",
            "heading": "10. Official Government References",
            "content": (
                f"• Bharatiya Nagarik Suraksha Sanhita, 2023 (India Code): {BNSS_INDIACODE_URL}\n"
                f"• Ministry of Home Affairs Digital Police Directory: {DIGITAL_POLICE_SOURCE}\n"
                "• National Emergency Helpline: 112 | Cyber Financial Fraud Helpline: 1930 (https://cybercrime.gov.in/)"
            ),
        },
    ],
}


def create_zero_fir_blueprint(db):
    bp = Blueprint("zero_fir_v2", __name__)
    records_col = db["zero_fir_records"]

    @bp.route("/zero-fir/guide", methods=["GET"])
    @rate_limit(60, 60, "zero_fir_guide")
    def get_zero_fir_guide():
        return jsonify({"status": "success", "guide": ZERO_FIR_GUIDE_PAYLOAD})

    @bp.route("/zero-fir/records", methods=["GET"])
    @require_auth(db)
    @rate_limit(60, 60, "zero_fir_list")
    def list_zero_fir_records():
        try:
            user_email = g.current_user["email"]
            docs = list(
                records_col.find({"user_email": user_email}, {"_id": 0}).sort("updated_at", -1)
            )
            return jsonify({
                "status": "success",
                "records": docs,
                "verification_policy": (
                    "All user-entered tracker entries are flagged as 'manually_entered' unless replaced "
                    "by an authorised official integration."
                ),
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/zero-fir/records", methods=["POST"])
    @require_auth(db)
    @rate_limit(30, 60, "zero_fir_create")
    def create_zero_fir_record():
        try:
            data = request.get_json() or {}
            receiving_station = sanitize_text(data.get("receiving_police_station", ""), 200)
            if not receiving_station:
                return jsonify({"status": "error", "message": "Receiving police station is required"}), 400

            now_iso = datetime.now(timezone.utc).isoformat()
            record_id = f"ZFIR-LOG-{uuid.uuid4().hex[:10].upper()}"

            doc = {
                "record_id": record_id,
                "user_email": g.current_user["email"],
                "linked_draft_id": sanitize_text(data.get("linked_draft_id", ""), 80),
                "receiving_police_station": receiving_station,
                "zero_fir_number": sanitize_text(data.get("zero_fir_number", ""), 80),
                "date_of_registration": sanitize_text(data.get("date_of_registration", ""), 60),
                "transfer_destination": sanitize_text(data.get("transfer_destination", ""), 200),
                "transfer_reference": sanitize_text(data.get("transfer_reference", ""), 120),
                "acknowledgement_info": sanitize_text(data.get("acknowledgement_info", ""), 240),
                "current_status": sanitize_text(data.get("current_status", "Manually Logged"), 80),
                "notes": sanitize_text(data.get("notes", ""), 1500),
                # Explicit separation between manually entered and officially verified data
                "entry_source": "manually_entered",
                "officially_verified": False,
                "official_verification_label": "Manually Entered by Citizen (Not Officially Verified by Police API)",
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            records_col.insert_one(doc)
            doc.pop("_id", None)
            log_audit(db, g.current_user["email"], "create_zero_fir_record", "zero_fir_records", record_id)
            return jsonify({"status": "success", "record": doc}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/zero-fir/records/<record_id>", methods=["PUT", "DELETE"])
    @require_auth(db)
    @rate_limit(30, 60, "zero_fir_modify")
    def modify_zero_fir_record(record_id):
        try:
            user_email = g.current_user["email"]
            existing = records_col.find_one({"record_id": record_id, "user_email": user_email})
            if not existing:
                return jsonify({"status": "error", "message": "Zero FIR tracker record not found"}), 404

            if request.method == "DELETE":
                records_col.delete_one({"record_id": record_id, "user_email": user_email})
                log_audit(db, user_email, "delete_zero_fir_record", "zero_fir_records", record_id)
                return jsonify({"status": "success", "message": "Record deleted"})

            data = request.get_json() or {}
            updates = {"updated_at": datetime.now(timezone.utc).isoformat()}
            editable = (
                "receiving_police_station",
                "zero_fir_number",
                "date_of_registration",
                "transfer_destination",
                "transfer_reference",
                "acknowledgement_info",
                "current_status",
                "notes",
            )
            for field in editable:
                if field in data:
                    max_len = 1500 if field == "notes" else 240
                    updates[field] = sanitize_text(data[field], max_len)

            # Citizens updating manually cannot mark it officially verified
            updates["entry_source"] = "manually_entered"
            updates["officially_verified"] = False

            records_col.update_one({"record_id": record_id, "user_email": user_email}, {"$set": updates})
            updated = records_col.find_one({"record_id": record_id}, {"_id": 0})
            log_audit(db, user_email, "update_zero_fir_record", "zero_fir_records", record_id)
            return jsonify({"status": "success", "record": updated})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
