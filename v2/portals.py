"""Phase F: Regional Official Police Portal Finder backend module."""

import re
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from flask import Blueprint, g, jsonify, request

from .seed_data import DIGITAL_POLICE_SOURCE, VERIFIED_DATE
from .security import log_audit, rate_limit, require_auth, sanitize_text

ALLOWED_GOV_DOMAINS = (".gov.in", ".nic.in", "ppsaanjh.in")


def _is_verified_gov_domain(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
        return any(host == d.lstrip(".") or host.endswith(d) for d in ALLOWED_GOV_DOMAINS)
    except Exception:
        return False


def create_portals_blueprint(db):
    bp = Blueprint("portals_v2", __name__)
    portals_col = db["official_portals"]

    @bp.route("/official-portals", methods=["GET"])
    @rate_limit(60, 60, "portals_list")
    def list_portals():
        try:
            state = (request.args.get("state") or "").strip()
            category = (request.args.get("category") or "").strip()
            service = (request.args.get("service") or "").strip().lower()
            q = (request.args.get("q") or "").strip().lower()

            query = {}
            if state:
                query["state"] = {"$regex": re.escape(state), "$options": "i"}
            if category:
                query["portal_category"] = {"$regex": re.escape(category), "$options": "i"}

            docs = list(portals_col.find(query, {"_id": 0}).sort("state", 1))
            if service:
                docs = [
                    d for d in docs
                    if any(service in s.lower() for s in (d.get("supported_services") or []))
                ]
            if q:
                docs = [
                    d for d in docs
                    if q in d.get("state", "").lower()
                    or q in d.get("district", "").lower()
                    or q in d.get("portal_name", "").lower()
                    or q in d.get("portal_category", "").lower()
                    or q in d.get("official_url", "").lower()
                ]

            return jsonify({
                "status": "success",
                "portals": docs,
                "count": len(docs),
                "primary_discovery_source": DIGITAL_POLICE_SOURCE,
                "important_notice": (
                    "Online portal complaints, e-Lost reports, and petitions do not automatically constitute an "
                    "officially registered FIR under Section 173 BNSS. Service scope varies by State/UT."
                ),
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/official-portals/<path:state_name>", methods=["GET"])
    @rate_limit(60, 60, "portals_by_state")
    def get_portals_by_state(state_name):
        try:
            clean_state = sanitize_text(state_name, 120)
            state_docs = list(
                portals_col.find(
                    {"state": {"$regex": re.escape(clean_state), "$options": "i"}},
                    {"_id": 0},
                )
            )
            national_docs = list(
                portals_col.find({"state": "All India (Central)"}, {"_id": 0})
            )
            return jsonify({
                "status": "success",
                "state": clean_state,
                "state_portals": state_docs,
                "national_portals": national_docs,
                "primary_discovery_source": DIGITAL_POLICE_SOURCE,
                "important_notice": (
                    "Not every State/UT offers full online FIR registration. Verify eligible e-FIR categories on "
                    "the respective State portal or visit a police station under Section 173 BNSS."
                ),
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/official-portals/<portal_id>/check-health", methods=["POST"])
    @require_auth(db, optional=True)
    @rate_limit(15, 60, "portal_health_check")
    def check_portal_accessibility(portal_id):
        try:
            doc = portals_col.find_one({"portal_id": portal_id})
            if not doc:
                return jsonify({"status": "error", "message": "Portal not found"}), 404

            url = doc.get("official_url", "")
            if not _is_verified_gov_domain(url):
                return jsonify({"status": "error", "message": "URL is not an authorized government portal domain"}), 400

            is_accessible = False
            http_status = None
            check_note = ""
            try:
                resp = requests.head(url, timeout=6, allow_redirects=True, headers={"User-Agent": "TrueFile-PortalCheck/2.0"})
                http_status = resp.status_code
                if http_status in (405, 403, 501):
                    resp = requests.get(url, timeout=6, allow_redirects=True, stream=True, headers={"User-Agent": "TrueFile-PortalCheck/2.0"})
                    http_status = resp.status_code
                is_accessible = 200 <= http_status < 400
                check_note = f"HTTP {http_status}"
            except Exception as net_err:
                check_note = f"Check failed or timed out: {type(net_err).__name__}"

            now_iso = datetime.now(timezone.utc).isoformat()
            portals_col.update_one(
                {"portal_id": portal_id},
                {
                    "$set": {
                        "last_checked_at": now_iso,
                        "last_http_status": http_status,
                        "is_accessible": is_accessible,
                        "accessibility_note": check_note,
                    }
                },
            )
            actor = g.current_user["email"] if getattr(g, "current_user", None) else "citizen_check"
            log_audit(db, actor, "check_portal_accessibility", "official_portals", portal_id, {"http_status": http_status, "accessible": is_accessible})
            return jsonify({
                "status": "success",
                "portal_id": portal_id,
                "official_url": url,
                "is_accessible": is_accessible,
                "http_status": http_status,
                "last_checked_at": now_iso,
                "note": check_note,
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/portals", methods=["POST"])
    @require_auth(db, roles={"admin"})
    @rate_limit(30, 60, "admin_portal_upsert")
    def admin_upsert_portal():
        try:
            data = request.get_json() or {}
            required = ("portal_id", "state", "portal_name", "official_url", "portal_category")
            if not all(data.get(k) for k in required):
                return jsonify({"status": "error", "message": f"Missing required fields: {', '.join(required)}"}), 400

            url = sanitize_text(data["official_url"], 500)
            if not _is_verified_gov_domain(url):
                return jsonify({
                    "status": "error",
                    "message": "Official portal URL must belong to an approved government domain (.gov.in / .nic.in / ppsaanjh.in).",
                }), 400

            pid = sanitize_text(data["portal_id"], 80).upper()
            doc = {
                "portal_id": pid,
                "state": sanitize_text(data["state"], 120),
                "district": sanitize_text(data.get("district", "All Districts"), 160),
                "portal_name": sanitize_text(data["portal_name"], 200),
                "official_url": url,
                "portal_category": sanitize_text(data["portal_category"], 120),
                "supported_services": [sanitize_text(x, 120) for x in (data.get("supported_services") or []) if str(x).strip()],
                "source_reference": sanitize_text(data.get("source_reference", DIGITAL_POLICE_SOURCE), 300),
                "last_verified_date": sanitize_text(data.get("last_verified_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"), 40),
                "verified_status": sanitize_text(data.get("verified_status", "verified"), 40),
                "note": sanitize_text(data.get("note", ""), 500),
                "updated_by": g.current_user["email"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            portals_col.update_one({"portal_id": pid}, {"$set": doc}, upsert=True)
            log_audit(db, g.current_user["email"], "upsert_official_portal", "official_portals", pid, {"state": doc["state"], "url": url})
            return jsonify({"status": "success", "portal": doc}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/portals/<portal_id>", methods=["PUT", "DELETE"])
    @require_auth(db, roles={"admin"})
    @rate_limit(30, 60, "admin_portal_edit")
    def admin_modify_portal(portal_id):
        try:
            pid = sanitize_text(portal_id, 80).upper()
            if request.method == "DELETE":
                res = portals_col.delete_one({"portal_id": pid})
                if res.deleted_count == 0:
                    return jsonify({"status": "error", "message": "Portal not found"}), 404
                log_audit(db, g.current_user["email"], "delete_official_portal", "official_portals", pid)
                return jsonify({"status": "success", "message": "Portal removed"})

            data = request.get_json() or {}
            updates = {}
            if "official_url" in data:
                url = sanitize_text(data["official_url"], 500)
                if not _is_verified_gov_domain(url):
                    return jsonify({"status": "error", "message": "Official URL must use a verified .gov.in / .nic.in domain"}), 400
                updates["official_url"] = url

            for field in ("state", "district", "portal_name", "portal_category", "source_reference", "last_verified_date", "verified_status", "note"):
                if field in data:
                    updates[field] = sanitize_text(data[field], 500)
            if "supported_services" in data and isinstance(data["supported_services"], list):
                updates["supported_services"] = [sanitize_text(x, 120) for x in data["supported_services"] if str(x).strip()]

            updates["updated_by"] = g.current_user["email"]
            updates["updated_at"] = datetime.now(timezone.utc).isoformat()
            updates.setdefault("last_verified_date", VERIFIED_DATE)

            res = portals_col.update_one({"portal_id": pid}, {"$set": updates})
            if res.matched_count == 0:
                return jsonify({"status": "error", "message": "Portal not found"}), 404
            log_audit(db, g.current_user["email"], "update_official_portal", "official_portals", pid, updates)
            updated = portals_col.find_one({"portal_id": pid}, {"_id": 0})
            return jsonify({"status": "success", "portal": updated})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
