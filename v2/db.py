"""V2 database initialization, indexes, and idempotent seeding for TrueFile."""

from datetime import datetime, timezone


def utc_now():
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def get_v2_collections(db):
    """Return handles to all existing and V2 MongoDB collections."""
    return {
        # Existing collections
        "users": db["users"],
        "confirmed_firs": db["confirmed_firs"],
        "ai_chats": db["ai_chats"],
        "verification_jobs": db["verification_jobs"],
        # New V2 collections
        "jurisdiction_data": db["jurisdiction_data"],
        "police_station_directory": db["police_station_directory"],
        "official_portals": db["official_portals"],
        "legal_knowledge": db["legal_knowledge"],
        "citizen_attestations": db["citizen_attestations"],
        "zero_fir_records": db["zero_fir_records"],
        "complaint_draft_versions": db["complaint_draft_versions"],
        "audit_logs": db["audit_logs"],
        "user_consents": db["user_consents"],
        "system_config": db["system_config"],
    }


def ensure_indexes(db):
    """Create indexes on V1 and V2 collections safely (non-fatal if offline)."""
    try:
        cols = get_v2_collections(db)

        cols["users"].create_index("email", unique=True)
        cols["confirmed_firs"].create_index("fir_id", unique=True)
        cols["confirmed_firs"].create_index([("email", 1), ("_id", -1)])
        cols["ai_chats"].create_index("chat_id", unique=True)
        cols["ai_chats"].create_index([("user_email", 1), ("updated_at", -1)])

        cols["police_station_directory"].create_index("station_code", unique=True)
        cols["police_station_directory"].create_index([("state", 1), ("district", 1), ("city_town", 1)])
        cols["jurisdiction_data"].create_index([("state", 1), ("district", 1), ("city_town", 1), ("locality", 1)])

        cols["official_portals"].create_index("portal_id", unique=True)
        cols["official_portals"].create_index([("state", 1), ("category", 1)])

        cols["legal_knowledge"].create_index("provision_code", unique=True)
        cols["legal_knowledge"].create_index([("act", 1), ("topic", 1)])

        cols["citizen_attestations"].create_index("declaration_reference", unique=True)
        cols["citizen_attestations"].create_index([("user_email", 1), ("draft_id", 1), ("draft_version", -1)])

        cols["zero_fir_records"].create_index("record_id", unique=True)
        cols["zero_fir_records"].create_index([("user_email", 1), ("updated_at", -1)])

        cols["complaint_draft_versions"].create_index([("draft_id", 1), ("version", -1)], unique=True)
        cols["complaint_draft_versions"].create_index([("user_email", 1), ("updated_at", -1)])

        cols["audit_logs"].create_index([("actor_email", 1), ("created_at", -1)])
        cols["audit_logs"].create_index([("action", 1), ("created_at", -1)])
        cols["user_consents"].create_index("user_email", unique=True)
    except Exception as exc:
        print(f"[V2 DB] Note while ensuring indexes: {exc}")


def ensure_v2_seeded(db):
    """Idempotently seed authoritative V2 datasets when collections are empty."""
    from .seed_data import (
        SEED_JURISDICTIONS,
        SEED_LEGAL_KNOWLEDGE,
        SEED_PORTALS,
        SEED_STATIONS,
    )

    try:
        cols = get_v2_collections(db)

        for station in SEED_STATIONS:
            cols["police_station_directory"].update_one(
                {"station_code": station["station_code"]},
                {"$setOnInsert": station},
                upsert=True,
            )

        if cols["jurisdiction_data"].count_documents({}) == 0:
            for item in SEED_JURISDICTIONS:
                cols["jurisdiction_data"].update_one(
                    {"jurisdiction_id": item["jurisdiction_id"]},
                    {"$setOnInsert": item},
                    upsert=True,
                )

        for portal in SEED_PORTALS:
            cols["official_portals"].update_one(
                {"portal_id": portal["portal_id"]},
                {"$setOnInsert": portal},
                upsert=True,
            )

        for entry in SEED_LEGAL_KNOWLEDGE:
            cols["legal_knowledge"].update_one(
                {"provision_code": entry["provision_code"]},
                {"$setOnInsert": entry},
                upsert=True,
            )
    except Exception as exc:
        print(f"[V2 DB] Seed skipped or partial (offline?): {exc}")
