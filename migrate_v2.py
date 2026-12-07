"""Database migration & idempotent seeding script for TrueFile V2."""

import os
from pymongo import MongoClient

from v2.db import ensure_indexes, ensure_v2_seeded
from v2.security import hash_password, is_hashed_password


def run_migration():
    mongo_uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
    client = MongoClient(mongo_uri)
    db = client["fir_database"]

    print("[Migration] Creating V1 & V2 MongoDB indexes...")
    ensure_indexes(db)

    print("[Migration] Seeding authoritative portals, legal knowledge, and jurisdiction records...")
    ensure_v2_seeded(db)

    print("[Migration] Upgrading legacy plaintext user passwords to PBKDF2-HMAC-SHA256...")
    migrated_users = 0
    for user in db["users"].find({}):
        pw = user.get("password") or ""
        if pw and not is_hashed_password(pw):
            db["users"].update_one(
                {"_id": user["_id"]},
                {"$set": {"password": hash_password(pw)}},
            )
            migrated_users += 1

    print(f"[Migration] Upgraded {migrated_users} user password(s).")

    print("[Migration] Tagging legacy confirmed_firs entries without breaking backwards compatibility...")
    db["confirmed_firs"].update_many(
        {"document_classification": {"$exists": False}},
        {"$set": {"document_classification": "legacy_citizen_draft", "is_officially_registered_fir": False}},
    )
    print("[Migration] TrueFile V2 migration complete.")


if __name__ == "__main__":
    run_migration()
