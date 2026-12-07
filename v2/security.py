"""Security helpers for TrueFile V2: password hashing, JWT, Fernet, rate limiting, and audit logs."""

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import wraps

import jwt
from cryptography.fernet import Fernet, InvalidToken
from flask import g, jsonify, request
from werkzeug.utils import secure_filename

_PASSWORD_SCHEME = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 120_000
_JWT_ALGORITHM = "HS256"
_JWT_EXPIRY_HOURS = 24 * 7

# Thread-safe in-memory sliding window store for rate limiting
_RATE_BUCKETS = defaultdict(list)
_RATE_LOCK = threading.Lock()

# Runtime fallbacks when env vars are omitted in local dev; persisted in DB system_config when DB is reachable
_EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(48)
_EPHEMERAL_FERNET_KEY = Fernet.generate_key().decode("ascii")

# Allowed upload magic signatures (extension whitelist + header checks)
MAX_DOC_UPLOAD_BYTES = 10 * 1024 * 1024       # 10 MB
MAX_MEDIA_UPLOAD_BYTES = 25 * 1024 * 1024     # 25 MB

ALLOWED_DOC_EXTENSIONS = {"jpg", "jpeg", "png", "pdf", "txt"}
ALLOWED_MEDIA_EXTENSIONS = {"mp4", "mov", "3gp", "webm", "m4a", "aac", "mp3", "wav", "ogg", "jpg", "jpeg", "png", "pdf"}


def hash_password(plain_password: str) -> str:
    """Hash a password using salted PBKDF2-HMAC-SHA256."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    )
    digest = base64.b64encode(dk).decode("ascii")
    return f"{_PASSWORD_SCHEME}${_PBKDF2_ITERATIONS}${salt}${digest}"


def is_hashed_password(stored_password: str) -> bool:
    """Return True if stored password already uses PBKDF2 format."""
    return isinstance(stored_password, str) and stored_password.startswith(f"{_PASSWORD_SCHEME}$")


def verify_password(plain_password: str, stored_password: str) -> bool:
    """Verify password against salted PBKDF2 hash or legacy plaintext password."""
    if not stored_password or plain_password is None:
        return False
    if is_hashed_password(stored_password):
        try:
            _, iter_s, salt, expected_b64 = stored_password.split("$", 3)
            dk = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt.encode("utf-8"),
                int(iter_s),
            )
            actual_b64 = base64.b64encode(dk).decode("ascii")
            return hmac.compare_digest(actual_b64, expected_b64)
        except Exception:
            return False
    return hmac.compare_digest(str(plain_password), str(stored_password))


def _get_or_create_config_secret(db, key_name: str, generator_fn) -> str:
    """Resolve secret from environment first, then MongoDB system_config, then process fallback."""
    env_val = os.environ.get(key_name, "").strip()
    if env_val:
        return env_val
    if db is not None:
        try:
            doc = db["system_config"].find_one({"_id": key_name})
            if doc and doc.get("value"):
                return str(doc["value"])
            new_val = generator_fn()
            db["system_config"].update_one(
                {"_id": key_name},
                {"$setOnInsert": {"value": new_val, "created_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
            saved = db["system_config"].find_one({"_id": key_name})
            if saved and saved.get("value"):
                return str(saved["value"])
        except Exception:
            pass
    return _EPHEMERAL_JWT_SECRET if key_name == "JWT_SECRET" else _EPHEMERAL_FERNET_KEY


def get_jwt_secret(db=None) -> str:
    return _get_or_create_config_secret(db, "JWT_SECRET", lambda: _EPHEMERAL_JWT_SECRET)


def get_fernet(db=None) -> Fernet:
    raw = _get_or_create_config_secret(db, "ATTESTATION_ENCRYPTION_KEY", lambda: _EPHEMERAL_FERNET_KEY)
    try:
        return Fernet(raw.encode("ascii"))
    except Exception:
        # Derive a deterministic valid 32-byte Fernet key from arbitrary string secret
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw.encode("utf-8")).digest())
        return Fernet(derived)


def encrypt_bytes(data: bytes, db=None) -> bytes:
    """Encrypt binary payload before writing sensitive recordings to GridFS."""
    return get_fernet(db).encrypt(data)


def decrypt_bytes(token_data: bytes, db=None) -> bytes:
    """Decrypt binary payload stored with encrypt_bytes."""
    try:
        return get_fernet(db).decrypt(token_data)
    except InvalidToken as exc:
        raise ValueError("Unable to decrypt recording payload with active server key") from exc


def create_access_token(email: str, role: str = "user", db=None) -> str:
    """Issue a signed JWT session token."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": email.strip().lower(),
        "role": role or "user",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=_JWT_EXPIRY_HOURS)).timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(db), algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str, db=None) -> dict:
    """Decode and verify a signed JWT session token."""
    return jwt.decode(token, get_jwt_secret(db), algorithms=[_JWT_ALGORITHM])


def _extract_bearer_token() -> str:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    token_q = request.args.get("token", "").strip()
    return token_q


def require_auth(db=None, roles=None, optional=False):
    """Decorator enforcing JWT Bearer auth and optional role authorization."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            token = _extract_bearer_token()
            if not token:
                if optional:
                    g.current_user = None
                    return fn(*args, **kwargs)
                return jsonify({"status": "error", "message": "Authentication token required"}), 401
            try:
                claims = decode_access_token(token, db)
            except jwt.ExpiredSignatureError:
                return jsonify({"status": "error", "message": "Session expired. Please sign in again."}), 401
            except Exception:
                return jsonify({"status": "error", "message": "Invalid authentication token"}), 401

            user_role = claims.get("role", "user")
            if roles and user_role not in roles:
                return jsonify({"status": "error", "message": "Forbidden: insufficient permissions"}), 403

            g.current_user = {"email": claims.get("sub", "").lower(), "role": user_role}
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def rate_limit(max_requests: int = 30, window_seconds: int = 60, key_prefix: str = "global"):
    """Sliding-window per-IP rate limiter."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
            bucket_key = f"{key_prefix}:{client_ip}"
            now = time.monotonic()
            cutoff = now - window_seconds

            with _RATE_LOCK:
                timestamps = [ts for ts in _RATE_BUCKETS[bucket_key] if ts > cutoff]
                if len(timestamps) >= max_requests:
                    _RATE_BUCKETS[bucket_key] = timestamps
                    return jsonify({
                        "status": "error",
                        "message": f"Rate limit exceeded ({max_requests} requests per {window_seconds}s). Please retry shortly.",
                    }), 429
                timestamps.append(now)
                _RATE_BUCKETS[bucket_key] = timestamps

            return fn(*args, **kwargs)

        return wrapper

    return decorator


def _looks_like_allowed_magic(data: bytes, ext: str) -> bool:
    """Validate file header magic bytes to prevent spoofed executables."""
    if not data:
        return False
    if ext in {"jpg", "jpeg"}:
        return data[:2] == b"\xff\xd8"
    if ext == "png":
        return data[:8] == b"\x89PNG\r\n\x1a\n"
    if ext == "pdf":
        return data[:4] == b"%PDF"
    if ext in {"mp4", "mov", "3gp", "m4a"}:
        return len(data) >= 8 and data[4:8] == b"ftyp"
    if ext == "webm":
        return data[:4] == b"\x1aE\xdf\xa3"
    if ext == "wav":
        return data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if ext == "ogg":
        return data[:4] == b"OggS"
    if ext in {"mp3", "aac"}:
        return data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    if ext == "txt":
        # Reject executable PE/ELF headers
        return not (data[:2] == b"MZ" or data[:4] == b"\x7fELF")
    return True


def validate_upload_file(file_storage, allowed_extensions=ALLOWED_MEDIA_EXTENSIONS, max_bytes=MAX_MEDIA_UPLOAD_BYTES):
    """Validate filename, extension, size, and magic bytes. Returns (clean_name, file_bytes, error_msg)."""
    if file_storage is None:
        return None, None, "No file provided"
    raw_name = file_storage.filename or ""
    clean_name = secure_filename(raw_name) or "upload.bin"
    if "." not in clean_name:
        return None, None, "File must include a valid extension"
    ext = clean_name.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        return None, None, f"Unsupported file extension '.{ext}'"

    data = file_storage.read()
    if not data:
        return None, None, "Uploaded file is empty"
    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        return None, None, f"File exceeds maximum allowed size of {limit_mb:.0f} MB"
    if not _looks_like_allowed_magic(data, ext):
        return None, None, f"File signature does not match declared '.{ext}' format"

    return clean_name, data, None


def sanitize_text(value: str, max_len: int = 5000) -> str:
    """Normalize whitespace cleanly without corrupting Unicode scripts."""
    if value is None:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
    return cleaned.strip()[:max_len]


def log_audit(db, actor_email: str, action: str, resource_type: str, resource_id: str = "", details=None):
    """Persist security and directory change audit logs into MongoDB."""
    if db is None:
        return
    try:
        client_ip = ""
        try:
            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()
        except RuntimeError:
            client_ip = "internal"
        db["audit_logs"].insert_one({
            "actor_email": (actor_email or "anonymous").strip().lower(),
            "action": action,
            "resource_type": resource_type,
            "resource_id": str(resource_id or ""),
            "details": details or {},
            "ip_address": client_ip,
            "created_at": datetime.now(timezone.utc),
        })
    except Exception as exc:
        print(f"[Audit Log] Non-fatal write error: {exc}")
