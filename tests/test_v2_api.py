"""Automated API, Security & Functional Verification Suite for TrueFile V2."""

import copy
import io
import os
import re
import sys
import types
import unittest
from unittest.mock import patch

from bson import ObjectId

# Ensure fir_backend package root is importable
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


# ---------------------------------------------------------------------------
# Lightweight In-Memory MongoDB + GridFS Test Doubles
# ---------------------------------------------------------------------------
class _UpdateResult:
    def __init__(self, matched_count=0, modified_count=0):
        self.matched_count = matched_count
        self.modified_count = modified_count


class _DeleteResult:
    def __init__(self, deleted_count=0):
        self.deleted_count = deleted_count


def _match_condition(doc_val, cond):
    if isinstance(cond, dict):
        if "$regex" in cond:
            flags = re.IGNORECASE if "i" in cond.get("$options", "") else 0
            return re.search(cond["$regex"], str(doc_val or ""), flags) is not None
        if "$in" in cond:
            return doc_val in cond["$in"]
        return doc_val == cond
    return doc_val == cond


def _matches_query(doc: dict, query: dict) -> bool:
    if not query:
        return True
    for key, cond in query.items():
        if key == "$or":
            if not any(_matches_query(doc, sub) for sub in cond):
                return False
        elif key == "$and":
            if not all(_matches_query(doc, sub) for sub in cond):
                return False
        else:
            if not _match_condition(doc.get(key), cond):
                return False
    return True


def _apply_projection(doc: dict, projection: dict | None) -> dict:
    out = copy.deepcopy(doc)
    if not projection:
        return out
    includes = {k for k, v in projection.items() if v and k != "_id"}
    excludes = {k for k, v in projection.items() if not v}
    if includes:
        res = {k: out[k] for k in includes if k in out}
        if projection.get("_id", 1) and "_id" in out:
            res["_id"] = out["_id"]
        return res
    for k in excludes:
        out.pop(k, None)
    return out


class FakeCursor:
    def __init__(self, docs, projection=None):
        self._docs = docs
        self._projection = projection

    def sort(self, key_or_list, direction=1):
        pairs = key_or_list if isinstance(key_or_list, list) else [(key_or_list, direction)]
        for k, d in reversed(pairs):
            self._docs.sort(key=lambda x: str(x.get(k, "") or ""), reverse=(d < 0))
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        for d in self._docs:
            yield _apply_projection(d, self._projection)


class FakeCollection:
    def __init__(self):
        self.docs = []

    def create_index(self, *args, **kwargs):
        return "idx"

    def count_documents(self, query=None):
        q = query or {}
        return sum(1 for d in self.docs if _matches_query(d, q))

    def find(self, query=None, projection=None):
        q = query or {}
        matched = [copy.deepcopy(d) for d in self.docs if _matches_query(d, q)]
        return FakeCursor(matched, projection)

    def find_one(self, query=None, projection=None, sort=None):
        items = list(self.find(query, None).sort(sort)) if sort else list(self.find(query, None))
        if not items:
            return None
        return _apply_projection(items[0], projection)

    def insert_one(self, doc: dict):
        stored = copy.deepcopy(doc)
        if "_id" not in stored:
            stored["_id"] = ObjectId()
            doc["_id"] = stored["_id"]
        self.docs.append(stored)
        return types.SimpleNamespace(inserted_id=stored["_id"])

    def update_one(self, query: dict, update: dict, upsert: bool = False):
        for idx, d in enumerate(self.docs):
            if _matches_query(d, query):
                if "$set" in update:
                    d.update(copy.deepcopy(update["$set"]))
                if "$unset" in update:
                    for k in update["$unset"]:
                        d.pop(k, None)
                self.docs[idx] = d
                return _UpdateResult(matched_count=1, modified_count=1)
        if upsert:
            base = {k: copy.deepcopy(v) for k, v in query.items() if not isinstance(v, dict)}
            if "$setOnInsert" in update:
                base.update(copy.deepcopy(update["$setOnInsert"]))
            if "$set" in update:
                base.update(copy.deepcopy(update["$set"]))
            self.insert_one(base)
            return _UpdateResult(matched_count=0, modified_count=1)
        return _UpdateResult(matched_count=0, modified_count=0)

    def delete_one(self, query: dict):
        for idx, d in enumerate(self.docs):
            if _matches_query(d, query):
                self.docs.pop(idx)
                return _DeleteResult(1)
        return _DeleteResult(0)

    def delete_many(self, query: dict):
        before = len(self.docs)
        self.docs = [d for d in self.docs if not _matches_query(d, query)]
        return _DeleteResult(before - len(self.docs))


class FakeDatabase:
    def __init__(self):
        self._cols = {}

    def __getitem__(self, name):
        if name not in self._cols:
            self._cols[name] = FakeCollection()
        return self._cols[name]


class FakeGridOut:
    def __init__(self, file_id, data: bytes, filename="", content_type="application/octet-stream", metadata=None):
        self._id = file_id
        self._data = data
        self.filename = filename
        self.content_type = content_type
        self.metadata = metadata or {}

    def read(self):
        return self._data


class FakeGridFS:
    def __init__(self, _db=None):
        self._files = {}

    def put(self, data: bytes, **kwargs):
        fid = ObjectId()
        self._files[str(fid)] = FakeGridOut(
            fid,
            bytes(data),
            filename=kwargs.get("filename", ""),
            content_type=kwargs.get("content_type", "application/octet-stream"),
            metadata=kwargs.get("metadata", {}),
        )
        return fid

    def get(self, fid):
        key = str(fid)
        if key not in self._files:
            raise FileNotFoundError(key)
        return self._files[key]

    def delete(self, fid):
        self._files.pop(str(fid), None)


class FakeMongoClient:
    def __init__(self, *args, **kwargs):
        self._dbs = {}

    def __getitem__(self, name):
        if name not in self._dbs:
            self._dbs[name] = FakeDatabase()
        return self._dbs[name]


# Patch pymongo.MongoClient & gridfs.GridFS before importing backend app
_FAKE_CLIENT_INSTANCE = FakeMongoClient()
with patch("pymongo.MongoClient", return_value=_FAKE_CLIENT_INSTANCE), patch("gridfs.GridFS", side_effect=FakeGridFS):
    import app as backend_app  # noqa: E402
    from v2.security import hash_password, is_hashed_password, _RATE_BUCKETS  # noqa: E402


class TrueFileV2TestCase(unittest.TestCase):
    def setUp(self):
        _RATE_BUCKETS.clear()
        self.client = backend_app.app.test_client()
        self.db = backend_app.db
        self.fs = backend_app.fs

        # Clear test user-mutable collections between tests while keeping seeded data
        for cname in (
            "users",
            "confirmed_firs",
            "ai_chats",
            "citizen_attestations",
            "zero_fir_records",
            "complaint_draft_versions",
            "audit_logs",
            "user_consents",
        ):
            self.db[cname].delete_many({})
        self.fs._files.clear()

    def _register_and_login(self, email="citizen@example.com", password="StrongPass!123", role="user"):
        if role == "admin":
            self.db["users"].insert_one({
                "name": "Admin Officer",
                "email": email,
                "password": hash_password(password),
                "role": "admin",
                "auth_method": "email",
            })
        else:
            res = self.client.post(
                "/register_user",
                json={"name": "Asha Citizen", "email": email, "password": password},
            )
            self.assertEqual(res.status_code, 200)
        login_res = self.client.post("/login", json={"email": email, "password": password})
        self.assertEqual(login_res.status_code, 200)
        body = login_res.get_json()
        self.assertTrue(body.get("token"))
        return body["token"]

    # ------------------------------------------------------------------
    # 1. Auth Security (PBKDF2 + Legacy Upgrade + JWT)
    # ------------------------------------------------------------------
    def test_pbkdf2_password_hashing_and_legacy_migration(self):
        token = self._register_and_login("secuser@example.com", "MySecret!99")
        user_doc = self.db["users"].find_one({"email": "secuser@example.com"})
        self.assertTrue(is_hashed_password(user_doc["password"]))
        self.assertNotEqual(user_doc["password"], "MySecret!99")
        self.assertTrue(len(token) > 20)

        # Legacy plaintext account auto-upgrades on first login
        self.db["users"].insert_one({
            "name": "Legacy User",
            "email": "legacy@example.com",
            "password": "LegacyPlainPassword",
            "role": "user",
        })
        res = self.client.post("/login", json={"email": "legacy@example.com", "password": "LegacyPlainPassword"})
        self.assertEqual(res.status_code, 200)
        migrated = self.db["users"].find_one({"email": "legacy@example.com"})
        self.assertTrue(is_hashed_password(migrated["password"]))

    # ------------------------------------------------------------------
    # 2. Smart Jurisdiction Assistant (Phase B)
    # ------------------------------------------------------------------
    def test_jurisdiction_mumbai_incident_nashik_reporting_mismatch_and_no_gps_inference(self):
        resp = self.client.post(
            "/jurisdiction/check",
            json={
                "incident_location": {
                    "state": "Maharashtra",
                    "district": "Mumbai Suburban",
                    "city_town": "Mumbai",
                    "locality": "Andheri West",
                    "full_address": "Near Link Road, Andheri West, Mumbai",
                    "incident_date_time": "2026-12-06 18:30",
                },
                "current_user_location": {
                    "lat": 28.6139,
                    "lng": 77.2090,
                    "address": "New Delhi GPS",
                },
                "reporting_station": {
                    "state": "Maharashtra",
                    "district": "Nashik",
                    "intended_reporting_location": "Nashik",
                    "police_station": "Sarkarwada Police Station, Nashik",
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "success")
        self.assertTrue(data["current_user_location_ignored_for_incident"])
        self.assertTrue(data["mismatch_detected"])
        self.assertTrue(data["can_continue_drafting"])
        self.assertTrue(data["zero_fir_applicable"])
        self.assertIn("Mumbai", data["informational_warning"])
        self.assertIn("Zero FIR", data["informational_warning"])
        self.assertIn("Mumbai", data["recommended_competent_station"]["city_town"])

    def test_jurisdiction_states_and_stations_lookup(self):
        r1 = self.client.get("/jurisdiction/states")
        self.assertEqual(r1.status_code, 200)
        self.assertGreaterEqual(r1.get_json()["station_count"], 15)

        r2 = self.client.get("/jurisdiction/stations?state=Maharashtra")
        self.assertEqual(r2.status_code, 200)
        stations = r2.get_json()["stations"]
        self.assertTrue(any("Mumbai" in s["city_town"] for s in stations))

    # ------------------------------------------------------------------
    # 3. Zero FIR Guide & Tracker (Phase C)
    # ------------------------------------------------------------------
    def test_zero_fir_guide_and_manual_tracker(self):
        g_res = self.client.get("/zero-fir/guide")
        self.assertEqual(g_res.status_code, 200)
        guide = g_res.get_json()["guide"]
        self.assertEqual(len(guide["workflow_steps"]), 5)
        self.assertEqual(len(guide["sections"]), 10)
        self.assertIn("NOT register", guide["disclaimer"])

        # Unauthenticated creation blocked
        unauth = self.client.post("/zero-fir/records", json={"receiving_police_station": "Sarkarwada PS"})
        self.assertEqual(unauth.status_code, 401)

        token = self._register_and_login("zuser@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        c_res = self.client.post(
            "/zero-fir/records",
            headers=headers,
            json={
                "receiving_police_station": "Sarkarwada Police Station, Nashik",
                "zero_fir_number": "0/2026",
                "date_of_registration": "2026-12-07",
                "transfer_destination": "DN Nagar Police Station, Mumbai",
                "transfer_reference": "CCTNS-TX-99",
                "current_status": "Transferred",
            },
        )
        self.assertEqual(c_res.status_code, 201)
        rec = c_res.get_json()["record"]
        self.assertEqual(rec["entry_source"], "manually_entered")
        self.assertFalse(rec["officially_verified"])

        # Update & delete
        u_res = self.client.put(f"/zero-fir/records/{rec['record_id']}", headers=headers, json={"current_status": "Re-registered"})
        self.assertEqual(u_res.status_code, 200)
        self.assertEqual(u_res.get_json()["record"]["current_status"], "Re-registered")

        d_res = self.client.delete(f"/zero-fir/records/{rec['record_id']}", headers=headers)
        self.assertEqual(d_res.status_code, 200)

    # ------------------------------------------------------------------
    # 4. Quality Checker & Draft Versioning (Phase D)
    # ------------------------------------------------------------------
    def test_quality_checker_no_truthfulness_score_and_preserves_uncertainty(self):
        # Ensure deterministic offline fallback runs cleanly when GROQ_API_KEY is absent
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            q_res = self.client.post(
                "/complaint/quality-check",
                json={
                    "statement": "I was robbed near Andheri metro station around 9 PM and it looks like the same person might have cheated my friend last month.",
                    "original_statement": "Mujhe Andheri metro ke paas loota gaya",
                    "translated_text": "I was robbed near Andheri metro station around 9 PM",
                },
            )
        self.assertEqual(q_res.status_code, 200)
        rep = q_res.get_json()["quality_report"]
        self.assertIsNone(rep["ai_truthfulness_score"])
        self.assertTrue(rep["requires_user_approval"])
        self.assertTrue(len(rep["facts_vs_assumptions"]["assumptions_or_speculation"]) >= 1)
        self.assertEqual(rep["preserved_original_statement"], "Mujhe Andheri metro ke paas loota gaya")

    # ------------------------------------------------------------------
    # 5. Citizen Attestation System + Fernet Encryption + Owner-Only RBAC (Phase E)
    # ------------------------------------------------------------------
    def test_attestation_encryption_reconfirm_and_admin_isolation(self):
        citizen_token = self._register_and_login("cas_user@example.com")
        admin_token = self._register_and_login("admin@police.gov.in", role="admin")
        c_headers = {"Authorization": f"Bearer {citizen_token}"}
        a_headers = {"Authorization": f"Bearer {admin_token}"}

        # Create Draft v1
        v1 = self.client.post(
            "/complaint/draft-version",
            headers=c_headers,
            json={
                "draft_id": "DRAFT-TEST-01",
                "content": "My phone was snatched outside Dadar station at 18:10 on 06-12-2026.",
                "structured_data": {"crime_type": "Snatching"},
                "user_approved": True,
            },
        )
        self.assertEqual(v1.status_code, 201)
        v1_doc = v1.get_json()["draft"]

        # Reject spoofed executable disguised as .mp4
        bad_upload = self.client.post(
            "/attestation/upload",
            headers=c_headers,
            data={
                "consent_given": "true",
                "declaration_type": "video",
                "recording": (io.BytesIO(b"MZ_FAKE_WINDOWS_EXE_BYTES"), "spoof.mp4"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_upload.status_code, 400)

        # Accept valid MP4 ftyp header & verify encrypted GridFS storage
        sample_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isomSECRET_CITIZEN_VIDEO"
        ok_upload = self.client.post(
            "/attestation/upload",
            headers=c_headers,
            data={
                "consent_given": "true",
                "declaration_type": "video",
                "recording": (io.BytesIO(sample_mp4), "decl.mp4"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_upload.status_code, 201)
        rec_ref = ok_upload.get_json()["recording_reference"]
        raw_gridfs_bytes = self.fs.get(rec_ref).read()
        self.assertNotIn(b"SECRET_CITIZEN_VIDEO", raw_gridfs_bytes)

        # Create Citizen Attestation bound to v1
        att_res = self.client.post(
            "/attestation/create",
            headers=c_headers,
            json={
                "draft_id": "DRAFT-TEST-01",
                "draft_version": 1,
                "draft_content": v1_doc["content"],
                "structured_data": v1_doc["structured_data"],
                "incident_summary": "Phone snatching outside Dadar station.",
                "declaration_type": "video",
                "recording_reference": rec_ref,
                "consent_given": True,
            },
        )
        self.assertEqual(att_res.status_code, 201)
        att_ref = att_res.get_json()["attestation"]["declaration_reference"]

        # Strict isolation: Admin CANNOT view attestation or stream citizen recording
        self.assertEqual(self.client.get(f"/attestation/{att_ref}", headers=a_headers).status_code, 403)
        self.assertEqual(self.client.get(f"/attestation/{att_ref}/recording", headers=a_headers).status_code, 403)

        # Owner CAN stream decrypted recording and matches original bytes
        stream_res = self.client.get(f"/attestation/{att_ref}/recording", headers=c_headers)
        self.assertEqual(stream_res.status_code, 200)
        self.assertEqual(stream_res.data, sample_mp4)

        # Editing draft (v2) invalidates previous attestation confirmation
        v2 = self.client.post(
            "/complaint/draft-version",
            headers=c_headers,
            json={
                "draft_id": "DRAFT-TEST-01",
                "content": "My iPhone 15 was snatched outside Dadar West exit at 18:10 on 06-12-2026.",
                "structured_data": {"crime_type": "Snatching"},
                "user_approved": True,
            },
        )
        self.assertEqual(v2.status_code, 201)
        status_check = self.client.get("/attestation/by-draft/DRAFT-TEST-01", headers=c_headers).get_json()
        self.assertFalse(status_check["valid_for_latest_draft"])
        self.assertTrue(status_check["re_confirmation_required"])

        # Owner deletes declaration & encrypted file
        del_res = self.client.delete(f"/attestation/{att_ref}", headers=c_headers)
        self.assertEqual(del_res.status_code, 200)
        with self.assertRaises(FileNotFoundError):
            self.fs.get(rec_ref)

    # ------------------------------------------------------------------
    # 6. Official Portals + Legal Awareness + Exports + Privacy + Admin RBAC
    # ------------------------------------------------------------------
    def test_portals_legal_export_privacy_and_rbac(self):
        citizen_token = self._register_and_login("portal_user@example.com")
        admin_token = self._register_and_login("admin2@police.gov.in", role="admin")
        c_headers = {"Authorization": f"Bearer {citizen_token}"}
        a_headers = {"Authorization": f"Bearer {admin_token}"}

        # Portals list contains 40 entries across India
        p_res = self.client.get("/official-portals")
        self.assertEqual(p_res.status_code, 200)
        self.assertGreaterEqual(p_res.get_json()["count"], 39)

        # Citizen blocked from admin endpoints
        self.assertEqual(self.client.get("/admin/v2/audit-logs", headers=c_headers).status_code, 403)
        self.assertEqual(self.client.post("/admin/v2/portals", headers=c_headers, json={}).status_code, 403)

        # Admin portal domain validation rejects non-gov URLs
        bad_portal = self.client.post(
            "/admin/v2/portals",
            headers=a_headers,
            json={
                "portal_id": "TEST-NON-GOV",
                "state": "Goa",
                "portal_name": "Unofficial Site",
                "official_url": "https://example.com/fir",
                "portal_category": "Test",
            },
        )
        self.assertEqual(bad_portal.status_code, 400)

        # Legal awareness ask (offline deterministic mode)
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            ask = self.client.post("/legal-awareness/ask", json={"question": "Can police refuse Zero FIR under BNSS 173?"})
        self.assertEqual(ask.status_code, 200)
        ask_json = ask.get_json()
        self.assertTrue(ask_json["grounded_only"])
        self.assertTrue(any("173" in c["section"] for c in ask_json["citations"]))
        self.assertIn("Honest mistakes", ask_json["answer"])

        # Text export contains mandatory non-FIR disclaimer
        txt_exp = self.client.post(
            "/complaint/export",
            headers=c_headers,
            json={
                "format": "text",
                "language": "en",
                "variant": "concise",
                "description": "Chain snatched on MG Road at 14:00.",
                "fir_data": {"crime_type": "Chain Snatching", "complainant_name": "Asha"},
            },
        )
        self.assertEqual(txt_exp.status_code, 200)
        txt_body = txt_exp.get_json()["content"]
        self.assertIn("CITIZEN-PREPARED COMPLAINT DRAFT", txt_body)
        self.assertNotIn("Signature of Officer-in-Charge", txt_body)

        # PDF export produces valid %PDF output
        pdf_exp = self.client.post(
            "/complaint/export",
            headers=c_headers,
            json={
                "format": "pdf",
                "language": "hi",
                "variant": "detailed",
                "description": "My bicycle was stolen from Pune railway station.",
                "fir_data": {"crime_type": "Theft", "complainant_name": "Asha"},
            },
        )
        self.assertEqual(pdf_exp.status_code, 200)
        self.assertTrue(pdf_exp.data.startswith(b"%PDF"))
        pdf_exp.close()
        # Clean up temporary exported test PDF directory if empty after test
        pdfs_dir = os.path.join(os.getcwd(), "pdfs")
        if os.path.isdir(pdfs_dir):
            for fn in os.listdir(pdfs_dir):
                if fn.startswith("DRAFT_"):
                    try:
                        os.remove(os.path.join(pdfs_dir, fn))
                    except OSError:
                        pass
            if not os.listdir(pdfs_dir):
                try:
                    os.rmdir(pdfs_dir)
                except OSError:
                    pass

        # Privacy consent defaults model training to False & supports deletion
        c_get = self.client.get("/privacy/consent", headers=c_headers).get_json()["consent"]
        self.assertFalse(c_get["allow_model_training"])

        erasure = self.client.delete("/privacy/account", headers=c_headers)
        self.assertEqual(erasure.status_code, 200)
        self.assertIsNone(self.db["users"].find_one({"email": "portal_user@example.com"}))

        # Admin audit logs accessible to admin
        audit_res = self.client.get("/admin/v2/audit-logs", headers=a_headers)
        self.assertEqual(audit_res.status_code, 200)
        self.assertGreaterEqual(audit_res.get_json()["count"], 1)

    def test_rate_limit_triggers_429(self):
        # /attestation/upload rate_limit is 15 req/60s, /privacy/policy is 60 req/60s
        for _ in range(60):
            r = self.client.get("/privacy/policy")
            self.assertEqual(r.status_code, 200)
        blocked = self.client.get("/privacy/policy")
        self.assertEqual(blocked.status_code, 429)

    def test_chat_language_lock_and_max_8_questions_cap(self):
        class _DummyCompletion:
            def __init__(self, txt):
                self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=txt))]

        captured_messages = []

        class _DummyGroq:
            def __init__(self, api_key=None):
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self._create)
                )

            def _create(self, model=None, messages=None, **kwargs):
                captured_messages.append(messages)
                # Simulate stubborn model returning non-complete text even on turn 9
                return _DummyCompletion("Follow up question text")

        with patch.dict(os.environ, {"GROQ_API_KEY": "dummy-key"}, clear=False), patch.object(backend_app, "Groq", _DummyGroq):
            # 1. User mentions a Hindi place word without asking to switch language -> MUST lock English
            r1 = self.client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "model", "text": "Hello! Tell me what happened."},
                        {"role": "user", "text": "My mobile was stolen near Andheri gali yesterday."},
                    ]
                },
            )
            self.assertEqual(r1.status_code, 200)
            b1 = r1.get_json()
            self.assertEqual(b1["active_language"], "English")
            self.assertEqual(b1["max_questions"], 8)
            self.assertEqual(b1["questions_asked"], 1)
            self.assertIn("English ONLY", captured_messages[-1][-1]["content"])

            # 2. User explicitly asks to talk in Hindi -> switches language cleanly
            r2 = self.client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "model", "text": "Hello! Tell me what happened."},
                        {"role": "user", "text": "Please talk in Hindi"},
                    ]
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.get_json()["active_language"], "Hindi")

            # 3. 8 AI follow-ups already asked -> 9th turn forces [FIR_COMPLETE] even if model stubbornly asks Q9
            msgs_after_8 = [{"role": "model", "text": "Greeting"}]
            for i in range(1, 9):
                msgs_after_8.append({"role": "user", "text": f"Detail answer {i}"})
                msgs_after_8.append({"role": "model", "text": f"Question {i}?"})
            msgs_after_8.append({"role": "user", "text": "Final answer 8"})

            r_cap = self.client.post("/chat", json={"messages": msgs_after_8})
            self.assertEqual(r_cap.status_code, 200)
            cap_json = r_cap.get_json()
            self.assertTrue(cap_json["reply"].startswith("[FIR_COMPLETE]"))
            self.assertEqual(cap_json["questions_asked"], 8)

    def test_branch_classification_unnecessary_fir_and_portal_ready_export(self):
        # Consumer court dispute -> unnecessary criminal FIR warning + consumer portals
        c_res = self.client.post(
            "/complaint/classify",
            json={
                "statement": "I ordered a defective phone on Flipkart and customer care refused my refund after 10 days.",
            },
        )
        self.assertEqual(c_res.status_code, 200)
        cls_con = c_res.get_json()["classification"]
        self.assertEqual(cls_con["branch_code"], "CONSUMER_COURT")
        self.assertTrue(cls_con["is_unnecessary_fir"])
        self.assertIn("Unnecessary FIR", cls_con["unnecessary_fir_warning"])
        self.assertTrue(len(cls_con["unnecessary_fir_consequences"]) >= 3)
        self.assertTrue(any("217" in c for c in cls_con["unnecessary_fir_consequences"]))
        self.assertTrue(any("consumerhelpline.gov.in" in p["official_url"] for p in cls_con["recommended_portals"]))

        # Cybercrime -> CYBER_CRIME branch + cybercrime.gov.in + not unnecessary
        cy_res = self.client.post(
            "/complaint/classify",
            json={
                "statement": "Unknown scammer sent a phishing UPI link and debited Rs 45,000 using OTP fraud on 07-12-2026.",
            },
        )
        self.assertEqual(cy_res.status_code, 200)
        cls_cy = cy_res.get_json()["classification"]
        self.assertEqual(cls_cy["branch_code"], "CYBER_CRIME")
        self.assertFalse(cls_cy["is_unnecessary_fir"])
        self.assertTrue(any("cybercrime.gov.in" in p["official_url"] for p in cls_cy["recommended_portals"]))

        # Portal-ready export format
        p_exp = self.client.post(
            "/complaint/export",
            json={
                "format": "portal_ready",
                "description": "Online UPI phishing fraud of Rs 45,000 on 07-12-2026.",
                "declaration_reference": "CAS-20261208-XYZ123",
                "fir_data": {"crime_type": "Cyber Fraud", "complainant_name": "Rohan"},
            },
        )
        self.assertEqual(p_exp.status_code, 200)
        p_json = p_exp.get_json()
        self.assertEqual(p_json["format"], "portal_ready")
        self.assertIn("COMPLAINT CATEGORY / BRANCH:", p_json["content"])
        self.assertIn("https://cybercrime.gov.in/", p_json["content"])
        self.assertIn("CAS-20261208-XYZ123", p_json["content"])

    def test_chatbot_blocks_silly_trivial_and_unnecessary_firs(self):
        # 1. Silly / trivial complaint ("pen stolen") MUST be refused cleanly
        r_pen = self.client.post(
            "/chat",
            json={
                "messages": [
                    {"role": "model", "text": "Hello! Tell me what happened."},
                    {"role": "user", "text": "My pen was stolen in school today, please file an FIR."},
                ]
            },
        )
        self.assertEqual(r_pen.status_code, 200)
        pen_json = r_pen.get_json()
        self.assertTrue(pen_json["fir_blocked"])
        self.assertTrue(pen_json["reply"].startswith("[FIR_BLOCKED]"))
        self.assertFalse(pen_json["reply"].startswith("[FIR_COMPLETE]"))
        self.assertFalse(pen_json["classification"]["allow_fir_draft"])
        self.assertEqual(pen_json["classification"]["branch_code"], "TRIVIAL_NOT_ALLOWABLE")

        # 2. Pen drive + laptop theft is a real serious crime -> NOT blocked
        class _DummyCompletion:
            def __init__(self, txt):
                self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=txt))]

        class _DummyGroq:
            def __init__(self, api_key=None):
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=lambda **kwargs: _DummyCompletion("Where in Pune did this happen?"))
                )

        with patch.dict(os.environ, {"GROQ_API_KEY": "dummy-key"}, clear=False), patch.object(backend_app, "Groq", _DummyGroq):
            r_usb = self.client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "model", "text": "Hello! Tell me what happened."},
                        {"role": "user", "text": "Someone stole my pen drive and laptop from my bag at Pune station."},
                    ]
                },
            )
            self.assertEqual(r_usb.status_code, 200)
            usb_json = r_usb.get_json()
            self.assertFalse(usb_json.get("fir_blocked", False))
            self.assertIn("Pune", usb_json["reply"])

        # 3. Direct /complaint/classify on stolen pen marks allow_fir_draft False
        c_pen = self.client.post("/complaint/classify", json={"statement": "Someone stole my blue pen from desk."})
        self.assertEqual(c_pen.status_code, 200)
        cls_pen = c_pen.get_json()["classification"]
        self.assertFalse(cls_pen["allow_fir_draft"])
        self.assertTrue(cls_pen["is_unnecessary_fir"])
        self.assertEqual(cls_pen["branch_code"], "TRIVIAL_NOT_ALLOWABLE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
