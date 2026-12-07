"""TrueFile V2 Blueprint registry and initialization."""

from .attestation import create_attestation_blueprint
from .db import ensure_indexes, ensure_v2_seeded
from .exports import create_exports_blueprint
from .jurisdiction import create_jurisdiction_blueprint
from .legal_awareness import create_legal_blueprint
from .portals import create_portals_blueprint
from .privacy import create_privacy_blueprint
from .quality_checker import create_quality_blueprint
from .zero_fir import create_zero_fir_blueprint


def register_v2_modules(app, db, fs):
    """Ensure DB indexes/seeds and register all V2 Blueprints on the Flask app."""
    ensure_indexes(db)
    ensure_v2_seeded(db)

    app.register_blueprint(create_jurisdiction_blueprint(db))
    app.register_blueprint(create_zero_fir_blueprint(db))
    app.register_blueprint(create_quality_blueprint(db))
    app.register_blueprint(create_attestation_blueprint(db, fs))
    app.register_blueprint(create_portals_blueprint(db))
    app.register_blueprint(create_legal_blueprint(db))
    app.register_blueprint(create_exports_blueprint(db))
    app.register_blueprint(create_privacy_blueprint(db, fs))
    print("[V2] Registered all 8 TrueFile V2 API modules successfully.")
