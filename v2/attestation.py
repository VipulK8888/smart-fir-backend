"""Phase E: Citizen Attestation System (CAS) backend module."""

import hashlib
import secrets
from datetime import datetime, timezone

from bson import ObjectId
from flask import Blueprint, g, jsonify, make_response, request

from .quality_checker import compute_draft_sha256
from .security import (
    ALLOWED_MEDIA_EXTENSIONS,
    MAX_MEDIA_UPLOAD_BYTES,
    decrypt_bytes,
    encrypt_bytes,
    log_audit,
    rate_limit,
    require_auth,
    sanitize_text,
    validate_upload_file,
)

DEFAULT_DECLARATION_STATEMENT = (
    "I have reviewed the complaint draft and confirm that the information provided represents my account "
    "of the incident to the best of my knowledge and belief. I understand that knowingly providing false "
    "information may have legal consequences."
)


def create_attestation_blueprint(db, fs):
    bp = Blueprint("attestation_v2", __name__)
    attest_col = db["citizen_attestations"]
    versions_col = db["complaint_draft_versions"]

    @bp.route("/attestation/upload", methods=["POST"])
    @require_auth(db)
    @rate_limit(15, 60, "attestation_upload")
    def upload_attestation_recording():
        try:
            user_email = g.current_user["email"]
            consent = str(request.form.get("consent_given", "")).lower() == "true"
            if not consent:
                return jsonify({"status": "error", "message": "Explicit consent is required to upload recording."}), 400

            media_kind = sanitize_text(request.form.get("declaration_type", "audio"), 20).lower()
            if media_kind not in ("audio", "video"):
                return jsonify({"status": "error", "message": "declaration_type must be 'audio' or 'video'"}), 400

            file_storage = request.files.get("recording")
            clean_name, raw_bytes, err = validate_upload_file(
                file_storage,
                allowed_extensions=ALLOWED_MEDIA_EXTENSIONS,
                max_bytes=MAX_MEDIA_UPLOAD_BYTES,
            )
            if err:
                return jsonify({"status": "error", "message": err}), 400

            # Encrypt recording bytes with Fernet before GridFS persistence
            encrypted_payload = encrypt_bytes(raw_bytes, db)
            rec_sha256 = hashlib.sha256(raw_bytes).hexdigest()

            rec_id = fs.put(
                encrypted_payload,
                filename=f"enc_{clean_name}",
                content_type=file_storage.content_type or "application/octet-stream",
                metadata={
                    "encrypted": True,
                    "owner_email": user_email,
                    "declaration_type": media_kind,
                    "plaintext_sha256": rec_sha256,
                    "plaintext_size": len(raw_bytes),
                    "uploaded_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            ref_id = str(rec_id)
            log_audit(
                db,
                user_email,
                "upload_encrypted_attestation_recording",
                "gridfs",
                ref_id,
                {"media_kind": media_kind, "size_bytes": len(raw_bytes)},
            )
            return jsonify({
                "status": "success",
                "recording_reference": ref_id,
                "encrypted": True,
                "recording_sha256": rec_sha256,
                "disclaimer": (
                    "Recording is encrypted at rest and restricted to your account. "
                    "It records your declaration only and does not independently prove incident facts or legal identity."
                ),
            }), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/attestation/create", methods=["POST"])
    @require_auth(db)
    @rate_limit(25, 60, "attestation_create")
    def create_attestation():
        try:
            data = request.get_json() or {}
            user_email = g.current_user["email"]

            consent_given = bool(data.get("consent_given", False))
            if not consent_given:
                return jsonify({"status": "error", "message": "Explicit consent confirmation is required."}), 400

            declaration_type = sanitize_text(data.get("declaration_type", "text"), 20).lower()
            if declaration_type not in ("text", "audio", "video"):
                return jsonify({"status": "error", "message": "declaration_type must be 'text', 'audio', or 'video'"}), 400

            draft_id = sanitize_text(data.get("draft_id", ""), 80)
            draft_version = int(data.get("draft_version") or 1)
            draft_content = sanitize_text(data.get("draft_content", ""), 20000)
            structured_data = data.get("structured_data") if isinstance(data.get("structured_data"), dict) else {}
            incident_summary = sanitize_text(data.get("incident_summary", ""), 4000)
            declaration_statement = sanitize_text(data.get("declaration_statement") or DEFAULT_DECLARATION_STATEMENT, 2000)
            recording_ref = sanitize_text(data.get("recording_reference", ""), 100)

            if not draft_id:
                return jsonify({"status": "error", "message": "draft_id is required to bind attestation to exact draft version"}), 400

            if declaration_type in ("audio", "video"):
                if not recording_ref:
                    return jsonify({"status": "error", "message": f"recording_reference is required for {declaration_type} declaration"}), 400
                try:
                    gf = fs.get(ObjectId(recording_ref))
                    meta = gf.metadata or {}
                    if meta.get("owner_email") != user_email:
                        return jsonify({"status": "error", "message": "Forbidden: recording belongs to a different user"}), 403
                except Exception:
                    return jsonify({"status": "error", "message": "Referenced recording not found"}), 404

            # Verify draft version exists or persist initial canonical snapshot
            version_doc = versions_col.find_one({"draft_id": draft_id, "version": draft_version})
            if version_doc:
                if version_doc.get("user_email") != user_email:
                    return jsonify({"status": "error", "message": "Forbidden: draft belongs to another user"}), 403
                canonical_text = version_doc.get("content", draft_content)
                canonical_struct = version_doc.get("structured_data") or structured_data
                doc_hash = version_doc.get("sha256_hash") or compute_draft_sha256(draft_id, draft_version, canonical_text, canonical_struct)
                # Ensure caller isn't attesting stale text against mismatched content
                if draft_content and draft_content != canonical_text:
                    return jsonify({
                        "status": "error",
                        "message": "Draft text changed since last saved version. Save new draft version before confirming.",
                        "re_confirmation_required": True,
                    }), 409
            else:
                if not draft_content:
                    return jsonify({"status": "error", "message": "draft_content is required when registering version v1"}), 400
                doc_hash = compute_draft_sha256(draft_id, draft_version, draft_content, structured_data)
                now_iso = datetime.now(timezone.utc).isoformat()
                versions_col.insert_one({
                    "draft_id": draft_id,
                    "version": draft_version,
                    "user_email": user_email,
                    "content": draft_content,
                    "original_statement": draft_content,
                    "structured_data": structured_data,
                    "user_approved": True,
                    "sha256_hash": doc_hash,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                })

            now_utc = datetime.now(timezone.utc)
            date_tag = now_utc.strftime("%Y%m%d")
            decl_ref = f"CAS-{date_tag}-{secrets.token_hex(3).upper()}"

            att_record = {
                "declaration_reference": decl_ref,
                "user_id": user_email,
                "user_email": user_email,
                "draft_id": draft_id,
                "draft_version": draft_version,
                "document_hash": doc_hash,
                "declaration_type": declaration_type,
                "declaration_statement": declaration_statement,
                "incident_summary": incident_summary,
                "recording_reference": recording_ref or None,
                "timestamp": now_utc.isoformat(),
                "consent_status": "explicit_consent_granted",
                "evidential_disclaimer": (
                    "Self-attested draft acknowledgement linked to exact draft SHA-256 hash. "
                    "Optional audio/video declaration does not prove the incident or verify identity independently."
                ),
            }
            attest_col.insert_one(att_record)
            att_record.pop("_id", None)
            log_audit(
                db,
                user_email,
                "create_citizen_attestation",
                "citizen_attestations",
                decl_ref,
                {"draft_id": draft_id, "draft_version": draft_version, "declaration_type": declaration_type},
            )
            return jsonify({"status": "success", "attestation": att_record}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/attestation/by-draft/<draft_id>", methods=["GET"])
    @require_auth(db)
    @rate_limit(60, 60, "attestation_by_draft")
    def get_attestation_for_draft(draft_id):
        try:
            user_email = g.current_user["email"]
            latest_att = attest_col.find_one(
                {"draft_id": draft_id, "user_email": user_email},
                {"_id": 0},
                sort=[("draft_version", -1), ("timestamp", -1)],
            )
            latest_ver = versions_col.find_one(
                {"draft_id": draft_id, "user_email": user_email},
                {"_id": 0},
                sort=[("version", -1)],
            )
            valid_for_latest = False
            re_confirm_needed = False
            if latest_att and latest_ver:
                valid_for_latest = (
                    int(latest_att.get("draft_version", 0)) == int(latest_ver.get("version", 0))
                    and latest_att.get("document_hash") == latest_ver.get("sha256_hash")
                )
                re_confirm_needed = not valid_for_latest

            return jsonify({
                "status": "success",
                "attestation": latest_att,
                "latest_draft_version": latest_ver.get("version") if latest_ver else None,
                "valid_for_latest_draft": valid_for_latest,
                "re_confirmation_required": re_confirm_needed,
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/attestation/<reference>", methods=["GET"])
    @require_auth(db)
    @rate_limit(60, 60, "attestation_get")
    def get_attestation(reference):
        try:
            user_email = g.current_user["email"]
            record = attest_col.find_one({"declaration_reference": reference}, {"_id": 0})
            if not record:
                return jsonify({"status": "error", "message": "Declaration reference not found"}), 404

            # Strict privacy rule: even admins cannot view citizen declaration metadata/recordings by default
            if record.get("user_email") != user_email:
                log_audit(db, user_email, "unauthorized_attestation_access_denied", "citizen_attestations", reference)
                return jsonify({"status": "error", "message": "Forbidden: citizen attestations are private to the declaring citizen"}), 403

            log_audit(db, user_email, "read_citizen_attestation", "citizen_attestations", reference)
            return jsonify({"status": "success", "attestation": record})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/attestation/<reference>/recording", methods=["GET"])
    @require_auth(db)
    @rate_limit(30, 60, "attestation_recording_stream")
    def stream_attestation_recording(reference):
        try:
            user_email = g.current_user["email"]
            record = attest_col.find_one({"declaration_reference": reference})
            if not record:
                return jsonify({"status": "error", "message": "Declaration reference not found"}), 404
            if record.get("user_email") != user_email:
                log_audit(db, user_email, "unauthorized_recording_access_denied", "citizen_attestations", reference)
                return jsonify({"status": "error", "message": "Forbidden: declaration recordings are strictly owner-only"}), 403

            rec_ref = record.get("recording_reference")
            if not rec_ref:
                return jsonify({"status": "error", "message": "No media recording attached to this declaration"}), 404

            gf = fs.get(ObjectId(rec_ref))
            ciphertext = gf.read()
            plaintext = decrypt_bytes(ciphertext, db)
            log_audit(db, user_email, "stream_decrypted_attestation_recording", "citizen_attestations", reference)

            resp = make_response(plaintext)
            resp.headers["Content-Type"] = gf.content_type or "application/octet-stream"
            resp.headers["Content-Disposition"] = "inline"
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            return resp
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/attestation/<reference>", methods=["DELETE"])
    @require_auth(db)
    @rate_limit(20, 60, "attestation_delete")
    def delete_attestation(reference):
        try:
            user_email = g.current_user["email"]
            record = attest_col.find_one({"declaration_reference": reference})
            if not record:
                return jsonify({"status": "error", "message": "Declaration reference not found"}), 404
            if record.get("user_email") != user_email:
                return jsonify({"status": "error", "message": "Forbidden: only the owner can delete their declaration"}), 403

            rec_ref = record.get("recording_reference")
            if rec_ref:
                try:
                    fs.delete(ObjectId(rec_ref))
                except Exception:
                    pass

            attest_col.delete_one({"declaration_reference": reference, "user_email": user_email})
            log_audit(db, user_email, "delete_citizen_attestation", "citizen_attestations", reference, {"deleted_recording": bool(rec_ref)})
            return jsonify({"status": "success", "message": "Declaration and encrypted recording deleted permanently"})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
