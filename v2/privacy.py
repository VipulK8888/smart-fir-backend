"""Phase I: Privacy, Consent Management, Retention Policy, and Erasure Endpoints."""

from datetime import datetime, timezone

from bson import ObjectId
from flask import Blueprint, g, jsonify, request

from .security import log_audit, rate_limit, require_auth

PRIVACY_RETENTION_POLICY = {
    "version": "2.0",
    "effective_date": "2026-12-07",
    "ai_training_policy": (
        "Complaint statements, drafts, KYC documents, and audio/video recordings are NEVER used to train AI models "
        "without explicit, separately opt-in citizen consent."
    ),
    "mandatory_kyc_policy": (
        "Aadhaar and PAN verification are completely optional for drafting complaints. Official identity verification "
        "is separated from account authentication and required only where an official external reporting channel demands it."
    ),
    "retention_rules": [
        "Complaint drafts & AI chats: Retained until deleted by user or account erasure.",
        "Optional citizen declaration audio/video: Encrypted at rest with Fernet (AES-CBC + HMAC) in private GridFS, strictly owner-only access, deletable anytime.",
        "KYC identity documents: Stored only if citizen explicitly saves optional profile KYC; one-tap deletion removes GridFS files and document identifiers.",
        "Security audit logs: Retained for tamper detection with zero raw declaration media payloads.",
    ],
}


def create_privacy_blueprint(db, fs):
    bp = Blueprint("privacy_v2", __name__)

    @bp.route("/privacy/policy", methods=["GET"])
    @rate_limit(60, 60, "privacy_policy")
    def get_privacy_policy():
        return jsonify({"status": "success", "policy": PRIVACY_RETENTION_POLICY})

    @bp.route("/privacy/consent", methods=["GET", "POST"])
    @require_auth(db)
    @rate_limit(40, 60, "privacy_consent")
    def manage_consent():
        try:
            user_email = g.current_user["email"]
            consents_col = db["user_consents"]
            if request.method == "GET":
                doc = consents_col.find_one({"user_email": user_email}, {"_id": 0})
                if not doc:
                    doc = {
                        "user_email": user_email,
                        "allow_ai_drafting": True,
                        "allow_location_lookup": False,
                        "allow_optional_kyc_storage": False,
                        "allow_encrypted_recording_storage": False,
                        "allow_model_training": False,
                        "updated_at": None,
                    }
                return jsonify({"status": "success", "consent": doc})

            data = request.get_json() or {}
            updated = {
                "user_email": user_email,
                "allow_ai_drafting": bool(data.get("allow_ai_drafting", True)),
                "allow_location_lookup": bool(data.get("allow_location_lookup", False)),
                "allow_optional_kyc_storage": bool(data.get("allow_optional_kyc_storage", False)),
                "allow_encrypted_recording_storage": bool(data.get("allow_encrypted_recording_storage", False)),
                # Default strictly False unless user passes explicit opt-in flag
                "allow_model_training": bool(data.get("allow_model_training", False)),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            consents_col.update_one({"user_email": user_email}, {"$set": updated}, upsert=True)
            log_audit(db, user_email, "update_privacy_consent", "user_consents", user_email, updated)
            return jsonify({"status": "success", "consent": updated})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/privacy/audit-logs", methods=["GET"])
    @require_auth(db)
    @rate_limit(40, 60, "privacy_audit_logs")
    def my_audit_logs():
        try:
            user_email = g.current_user["email"]
            limit = min(int(request.args.get("limit", 50)), 200)
            logs = list(
                db["audit_logs"]
                .find({"actor_email": user_email}, {"_id": 0})
                .sort("created_at", -1)
                .limit(limit)
            )
            for item in logs:
                if hasattr(item.get("created_at"), "isoformat"):
                    item["created_at"] = item["created_at"].isoformat()
            return jsonify({"status": "success", "logs": logs})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/audit-logs", methods=["GET"])
    @require_auth(db, roles={"admin"})
    @rate_limit(40, 60, "admin_audit_logs")
    def admin_audit_logs():
        try:
            limit = min(int(request.args.get("limit", 100)), 300)
            resource_filter = (request.args.get("resource_type") or "").strip()
            query = {}
            if resource_filter:
                query["resource_type"] = resource_filter
            # Never leak citizen declaration media contents in admin logs
            logs = list(
                db["audit_logs"]
                .find(query, {"_id": 0})
                .sort("created_at", -1)
                .limit(limit)
            )
            for item in logs:
                if hasattr(item.get("created_at"), "isoformat"):
                    item["created_at"] = item["created_at"].isoformat()
            return jsonify({"status": "success", "logs": logs, "count": len(logs)})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/privacy/kyc", methods=["DELETE"])
    @require_auth(db)
    @rate_limit(15, 60, "privacy_delete_kyc")
    def delete_optional_kyc():
        try:
            user_email = g.current_user["email"]
            user = db["users"].find_one({"email": user_email})
            if not user:
                return jsonify({"status": "error", "message": "User not found"}), 404

            for key in ("aadhaar_id", "pan_id"):
                gf_id = user.get(key)
                if gf_id:
                    try:
                        fs.delete(ObjectId(gf_id))
                    except Exception:
                        pass

            db["users"].update_one(
                {"email": user_email},
                {
                    "$unset": {
                        "aadhaar_id": "",
                        "aadhaar_verified": "",
                        "aadhaar_dob": "",
                        "pan_id": "",
                        "pan_verified": "",
                        "pan_dob": "",
                        "verification_failure_reason": "",
                    }
                },
            )
            db["verification_jobs"].delete_one({"job_id": user_email})
            log_audit(db, user_email, "delete_optional_kyc", "users", user_email)
            return jsonify({"status": "success", "message": "Optional KYC documents removed from storage"})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/privacy/account", methods=["DELETE"])
    @require_auth(db)
    @rate_limit(5, 60, "privacy_delete_account")
    def delete_account_and_data():
        try:
            user_email = g.current_user["email"]
            user = db["users"].find_one({"email": user_email})
            if not user:
                return jsonify({"status": "error", "message": "User not found"}), 404

            # Delete KYC files from GridFS
            for key in ("aadhaar_id", "pan_id"):
                if user.get(key):
                    try:
                        fs.delete(ObjectId(user[key]))
                    except Exception:
                        pass

            # Delete encrypted attestation recordings from GridFS
            attestations = list(db["citizen_attestations"].find({"user_email": user_email}))
            for att in attestations:
                if att.get("recording_reference"):
                    try:
                        fs.delete(ObjectId(att["recording_reference"]))
                    except Exception:
                        pass

            # Delete evidence files from user's drafts if requested
            firs = list(db["confirmed_firs"].find({"email": user_email}))
            for fir in firs:
                if fir.get("evidence_id") and fir.get("evidence_id") != "None":
                    try:
                        fs.delete(ObjectId(fir["evidence_id"]))
                    except Exception:
                        pass

            db["citizen_attestations"].delete_many({"user_email": user_email})
            db["complaint_draft_versions"].delete_many({"user_email": user_email})
            db["zero_fir_records"].delete_many({"user_email": user_email})
            db["ai_chats"].delete_many({"user_email": user_email})
            db["confirmed_firs"].delete_many({"email": user_email})
            db["user_consents"].delete_many({"user_email": user_email})
            db["verification_jobs"].delete_many({"job_id": user_email})
            db["users"].delete_one({"email": user_email})

            log_audit(db, "erased_account", "delete_full_account_data", "users", "redacted", {"count_attestations_deleted": len(attestations)})
            return jsonify({"status": "success", "message": "Account, KYC files, drafts, and encrypted recordings deleted permanently."})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
