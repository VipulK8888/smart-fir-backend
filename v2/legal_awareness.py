"""Phase G: Verified Legal Awareness Engine backend module (BNSS 2023 & BNS 2023)."""

import os
import re
from datetime import datetime, timezone

from flask import Blueprint, g, jsonify, request
from groq import Groq

from .seed_data import BNSS_INDIACODE_URL, VERIFIED_DATE
from .security import log_audit, rate_limit, require_auth, sanitize_text

_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]


def create_legal_blueprint(db):
    bp = Blueprint("legal_v2", __name__)
    legal_col = db["legal_knowledge"]

    @bp.route("/legal-awareness", methods=["GET"])
    @rate_limit(60, 60, "legal_list")
    def list_legal_knowledge():
        try:
            act = (request.args.get("act") or "").strip()
            topic = (request.args.get("topic") or "").strip()
            q = (request.args.get("q") or "").strip().lower()

            query = {}
            if act:
                query["act"] = {"$regex": re.escape(act), "$options": "i"}
            if topic:
                query["topic"] = {"$regex": re.escape(topic), "$options": "i"}

            docs = list(legal_col.find(query, {"_id": 0}))
            if q:
                docs = [
                    d for d in docs
                    if q in d.get("title", "").lower()
                    or q in d.get("section", "").lower()
                    or q in d.get("simple_explanation", "").lower()
                    or q in d.get("approved_summary", "").lower()
                    or q in d.get("topic", "").lower()
                ]

            return jsonify({
                "status": "success",
                "provisions": docs,
                "count": len(docs),
                "legal_notice": (
                    "Legal summaries are for public education only and do not constitute formal legal advice. "
                    "An honest mistake, uncertain recollection, or lack of evidence does not automatically mean a complaint is false."
                ),
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/legal-awareness/<path:provision>", methods=["GET"])
    @rate_limit(60, 60, "legal_detail")
    def get_legal_provision(provision):
        try:
            key = sanitize_text(provision, 80)
            doc = legal_col.find_one(
                {
                    "$or": [
                        {"provision_code": {"$regex": f"^{re.escape(key)}$", "$options": "i"}},
                        {"section": {"$regex": re.escape(key), "$options": "i"}},
                    ]
                },
                {"_id": 0},
            )
            if not doc:
                return jsonify({"status": "error", "message": "Verified legal provision not found"}), 404
            return jsonify({"status": "success", "provision": doc})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/legal-awareness/ask", methods=["POST"])
    @rate_limit(20, 60, "legal_ask")
    def ask_legal_question():
        try:
            data = request.get_json() or {}
            question = sanitize_text(data.get("question", ""), 1000)
            if not question:
                return jsonify({"status": "error", "message": "Question is required"}), 400

            all_provs = list(legal_col.find({}, {"_id": 0}))
            q_words = set(re.findall(r"[a-zA-Z0-9]{3,}", question.lower()))

            scored = []
            for p in all_provs:
                hay = f"{p.get('title', '')} {p.get('section', '')} {p.get('topic', '')} {p.get('simple_explanation', '')} {p.get('approved_summary', '')}".lower()
                overlap = sum(1 for w in q_words if w in hay)
                scored.append((overlap, p))
            scored.sort(key=lambda item: item[0], reverse=True)

            top_provs = [item[1] for item in scored[:4] if item[0] > 0] or all_provs[:3]
            citations = [
                {
                    "provision_code": p["provision_code"],
                    "act": p["act"],
                    "section": p["section"],
                    "title": p["title"],
                    "source_url": p["source_url"],
                    "last_verified_date": p["last_verified_date"],
                }
                for p in top_provs
            ]

            answer = None
            api_key = os.environ.get("GROQ_API_KEY", "").strip()
            if api_key:
                context_block = "\n\n".join(
                    f"[{p['provision_code']}] {p['act']} - {p['section']} ({p['title']})\n"
                    f"Summary: {p['approved_summary']}\n"
                    f"Conditions: {', '.join(p.get('applicable_conditions') or [])}\n"
                    f"Exceptions: {', '.join(p.get('exceptions') or [])}\n"
                    f"Source: {p['source_url']}"
                    for p in top_provs
                )
                sys_prompt = (
                    "You are TrueFile's Verified Legal Awareness Assistant for India.\n"
                    "STRICT RULES:\n"
                    "- Answer ONLY using the verified legal knowledge entries provided in CONTEXT.\n"
                    "- NEVER invent legal sections, penalties, punishments, or case citations.\n"
                    "- Explicitly remind the user when relevant that an honest mistake, unproven allegation, or lack of evidence does NOT automatically make a complaint false.\n"
                    "- Cite exact provision codes/sections and source URLs from CONTEXT."
                )
                try:
                    client = Groq(api_key=api_key)
                    for m in _MODELS:
                        try:
                            comp = client.chat.completions.create(
                                model=m,
                                messages=[
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": f"CONTEXT:\n{context_block}\n\nCITIZEN QUESTION:\n{question}"},
                                ],
                                temperature=0.1,
                                max_tokens=700,
                            )
                            answer = comp.choices[0].message.content.strip()
                            break
                        except Exception:
                            continue
                except Exception:
                    answer = None

            if not answer:
                bullets = "\n\n".join(
                    f"• {p['act']} – {p['section']} ({p['title']}):\n  {p['simple_explanation']}\n  Source: {p['source_url']}"
                    for p in top_provs
                )
                answer = (
                    "Based on verified statutory references in TrueFile's legal knowledge base:\n\n"
                    f"{bullets}\n\n"
                    "Note: Honest mistakes or lack of immediate evidence do not automatically mean a complaint is false."
                )

            return jsonify({
                "status": "success",
                "question": question,
                "answer": answer,
                "citations": citations,
                "grounded_only": True,
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/legal-awareness", methods=["POST"])
    @require_auth(db, roles={"admin"})
    @rate_limit(25, 60, "admin_legal_upsert")
    def admin_upsert_legal():
        try:
            data = request.get_json() or {}
            required = ("provision_code", "act", "section", "title", "approved_summary", "simple_explanation", "source_url")
            if not all(data.get(k) for k in required):
                return jsonify({"status": "error", "message": f"Missing required fields: {', '.join(required)}"}), 400

            code = sanitize_text(data["provision_code"], 60).upper()
            doc = {
                "provision_code": code,
                "act": sanitize_text(data["act"], 200),
                "section": sanitize_text(data["section"], 120),
                "topic": sanitize_text(data.get("topic", "general"), 100),
                "title": sanitize_text(data["title"], 240),
                "approved_summary": sanitize_text(data["approved_summary"], 3000),
                "simple_explanation": sanitize_text(data["simple_explanation"], 3000),
                "applicable_conditions": [sanitize_text(x, 400) for x in (data.get("applicable_conditions") or []) if str(x).strip()],
                "exceptions": [sanitize_text(x, 400) for x in (data.get("exceptions") or []) if str(x).strip()],
                "source_url": sanitize_text(data.get("source_url", BNSS_INDIACODE_URL), 500),
                "last_verified_date": sanitize_text(data.get("last_verified_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"), 40),
                "updated_by": g.current_user["email"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            legal_col.update_one({"provision_code": code}, {"$set": doc}, upsert=True)
            log_audit(db, g.current_user["email"], "upsert_legal_knowledge", "legal_knowledge", code, {"section": doc["section"]})
            return jsonify({"status": "success", "provision": doc}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/legal-awareness/<provision_code>", methods=["PUT"])
    @require_auth(db, roles={"admin"})
    @rate_limit(25, 60, "admin_legal_update")
    def admin_update_legal(provision_code):
        try:
            code = sanitize_text(provision_code, 60).upper()
            data = request.get_json() or {}
            updates = {}
            for field in ("act", "section", "topic", "title", "approved_summary", "simple_explanation", "source_url", "last_verified_date"):
                if field in data:
                    updates[field] = sanitize_text(data[field], 3000)
            for list_field in ("applicable_conditions", "exceptions"):
                if list_field in data and isinstance(data[list_field], list):
                    updates[list_field] = [sanitize_text(x, 400) for x in data[list_field] if str(x).strip()]
            updates.setdefault("last_verified_date", VERIFIED_DATE)
            updates["updated_by"] = g.current_user["email"]
            updates["updated_at"] = datetime.now(timezone.utc).isoformat()

            res = legal_col.update_one({"provision_code": code}, {"$set": updates})
            if res.matched_count == 0:
                return jsonify({"status": "error", "message": "Legal entry not found"}), 404
            log_audit(db, g.current_user["email"], "update_legal_knowledge", "legal_knowledge", code, updates)
            updated = legal_col.find_one({"provision_code": code}, {"_id": 0})
            return jsonify({"status": "success", "provision": updated})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp
