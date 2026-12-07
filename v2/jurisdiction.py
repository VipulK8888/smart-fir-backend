"""Phase B: Smart Jurisdiction Assistant backend module."""

import math
import re
from datetime import datetime, timezone

from flask import Blueprint, g, jsonify, request

from .security import log_audit, rate_limit, require_auth, sanitize_text


def _haversine_km(lat1, lng1, lat2, lng2) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlng / 2) ** 2
    )
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _norm(val: str) -> str:
    return re.sub(r"\s+", " ", (val or "").strip().lower())


def _score_station(station: dict, inc_state: str, inc_dist: str, inc_city: str, inc_loc: str, inc_addr: str, inc_lat, inc_lng):
    """Score verified police station entries against explicit INCIDENT location (never user GPS)."""
    s_state = _norm(station.get("state", ""))
    s_dist = _norm(station.get("district", ""))
    s_city = _norm(station.get("city_town", ""))
    s_name = _norm(station.get("police_station", ""))
    localities = [_norm(x) for x in (station.get("localities") or [])]

    combined_loc = f"{inc_loc} {inc_addr}".strip()
    score = 0
    reason_parts = []

    if inc_state and s_state == inc_state:
        score += 20
        reason_parts.append("state match")
    if inc_dist and (s_dist == inc_dist or inc_dist in s_dist or s_dist in inc_dist):
        score += 30
        reason_parts.append("district match")
    if inc_city and (s_city == inc_city or inc_city in s_city or inc_city in s_name):
        score += 35
        reason_parts.append("city/town match")

    locality_matched = False
    for loc in localities:
        if loc and (loc == inc_loc or (inc_loc and loc in inc_loc) or (combined_loc and loc in combined_loc)):
            score += 50
            locality_matched = True
            reason_parts.append(f"locality match ({loc})")
            break

    dist_km = None
    if inc_lat is not None and inc_lng is not None and station.get("lat") is not None and station.get("lng") is not None:
        try:
            dist_km = round(_haversine_km(float(inc_lat), float(inc_lng), float(station["lat"]), float(station["lng"])), 2)
            # Small tie-breaker ONLY when geographically close within same city/region; never sole claim of competence
            if dist_km <= 50:
                score += max(0, 15 - (dist_km / 4.0))
        except Exception:
            dist_km = None

    return score, locality_matched, dist_km, reason_parts


def create_jurisdiction_blueprint(db):
    bp = Blueprint("jurisdiction_v2", __name__)
    stations_col = db["police_station_directory"]
    jurisdictions_col = db["jurisdiction_data"]

    @bp.route("/jurisdiction/states", methods=["GET"])
    @rate_limit(60, 60, "jurisdiction_states")
    def list_jurisdiction_regions():
        try:
            stations = list(stations_col.find({}, {"_id": 0}))
            states_map = {}
            for s in stations:
                st = s.get("state", "").strip()
                dist = s.get("district", "").strip()
                if not st:
                    continue
                states_map.setdefault(st, set())
                if dist:
                    states_map[st].add(dist)
            formatted = [
                {"state": k, "districts": sorted(v)}
                for k, v in sorted(states_map.items())
            ]
            return jsonify({"status": "success", "regions": formatted, "station_count": len(stations)})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/jurisdiction/stations", methods=["GET"])
    @rate_limit(60, 60, "jurisdiction_stations")
    def list_stations():
        try:
            state = (request.args.get("state") or "").strip()
            district = (request.args.get("district") or "").strip()
            city = (request.args.get("city_town") or "").strip()
            q = (request.args.get("q") or "").strip().lower()

            query = {}
            if state:
                query["state"] = {"$regex": f"^{re.escape(state)}$", "$options": "i"}
            if district:
                query["district"] = {"$regex": re.escape(district), "$options": "i"}
            if city:
                query["city_town"] = {"$regex": re.escape(city), "$options": "i"}

            docs = list(stations_col.find(query, {"_id": 0}))
            if q:
                docs = [
                    d for d in docs
                    if q in (d.get("police_station", "").lower())
                    or q in (d.get("city_town", "").lower())
                    or q in (d.get("district", "").lower())
                    or q in (d.get("address", "").lower())
                    or any(q in x.lower() for x in (d.get("localities") or []))
                ]
            return jsonify({"status": "success", "stations": docs, "count": len(docs)})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/jurisdiction/check", methods=["POST"])
    @rate_limit(45, 60, "jurisdiction_check")
    def check_jurisdiction():
        try:
            data = request.get_json() or {}
            inc = data.get("incident_location") or {}
            cur = data.get("current_user_location") or {}
            rep = data.get("reporting_station") or {}

            inc_state = sanitize_text(inc.get("state", ""), 120)
            inc_dist = sanitize_text(inc.get("district", ""), 120)
            inc_city = sanitize_text(inc.get("city_town", ""), 120)
            inc_loc = sanitize_text(inc.get("locality", ""), 180)
            inc_addr = sanitize_text(inc.get("full_address", ""), 400)
            inc_dt = sanitize_text(inc.get("incident_date_time", ""), 120)
            inc_lat = inc.get("lat")
            inc_lng = inc.get("lng")

            if not any([inc_state, inc_dist, inc_city, inc_loc, inc_addr]):
                return jsonify({
                    "status": "error",
                    "message": "Please provide the incident location (state, district, city/town, or locality).",
                }), 400

            rep_state = sanitize_text(rep.get("state", ""), 120)
            rep_dist = sanitize_text(rep.get("district", ""), 120)
            rep_station = sanitize_text(rep.get("police_station", ""), 200)
            rep_addr = sanitize_text(rep.get("address", ""), 300)
            rep_city = sanitize_text(rep.get("intended_reporting_location", ""), 160)
            rep_lat = rep.get("lat")
            rep_lng = rep.get("lng")

            # Never infer incident location from current GPS!
            n_state = _norm(inc_state)
            n_dist = _norm(inc_dist)
            n_city = _norm(inc_city)
            n_loc = _norm(inc_loc)
            n_addr = _norm(inc_addr)

            all_stations = list(stations_col.find({}, {"_id": 0}))
            scored = []
            for st in all_stations:
                sc, loc_hit, dist_km, reasons = _score_station(
                    st, n_state, n_dist, n_city, n_loc, n_addr, inc_lat, inc_lng
                )
                if sc > 0:
                    scored.append((sc, loc_hit, dist_km, reasons, st))

            scored.sort(key=lambda item: item[0], reverse=True)

            recommended = None
            confidence = "unverified_boundary"
            confidence_label = "Authoritative boundary polygon unavailable"
            data_limitations = (
                "Official street-level police station jurisdiction boundary polygons are not publicly standardized across all districts. "
                "Verify final territorial competence directly with local police or via your State CCTNS portal before formal registration."
            )

            if scored:
                top_score, loc_hit, dist_km, reasons, top_st = scored[0]
                if loc_hit or (top_score >= 85):
                    confidence = "high_locality_match"
                    confidence_label = "Locality / City Directory Match (Verify exact beat boundary locally)"
                elif top_score >= 50:
                    confidence = "moderate_city_district_match"
                    confidence_label = "City / District Directory Match (Approximate)"
                else:
                    confidence = "low_state_portal_only"
                    confidence_label = "State-level reference only; nearest station is not assumed competent"

                recommended = dict(top_st)
                recommended["distance_from_incident_km"] = dist_km
                recommended["match_reasons"] = reasons

            # Resolve reporting station coordinates from directory if user typed a known station without coordinates
            resolved_rep_station = None
            if rep_station or rep_dist or rep_city:
                rep_norm = _norm(rep_station)
                rep_city_norm = _norm(rep_city or rep_dist)
                for st in all_stations:
                    if rep_norm and rep_norm in _norm(st.get("police_station", "")):
                        resolved_rep_station = st
                        break
                    if not resolved_rep_station and rep_city_norm and rep_city_norm == _norm(st.get("city_town", "")):
                        resolved_rep_station = st

                if rep_lat is None and resolved_rep_station:
                    rep_lat = resolved_rep_station.get("lat")
                    rep_lng = resolved_rep_station.get("lng")
                    if not rep_addr:
                        rep_addr = resolved_rep_station.get("address", "")

            # Detect mismatch between INCIDENT location and intended REPORTING location
            mismatch = False
            mismatch_reasons = []
            r_state = _norm(rep_state)
            r_dist = _norm(rep_dist)
            r_city = _norm(rep_city)
            r_station = _norm(rep_station)

            if r_state and n_state and r_state != n_state:
                mismatch = True
                mismatch_reasons.append(f"Incident state ({inc_state}) differs from reporting state ({rep_state}).")
            if r_dist and n_dist and (r_dist != n_dist and r_dist not in n_dist and n_dist not in r_dist):
                mismatch = True
                mismatch_reasons.append(f"Incident district ({inc_dist}) differs from reporting district ({rep_dist}).")
            if r_city and n_city and (r_city != n_city and r_city not in n_city and n_city not in r_city):
                mismatch = True
                mismatch_reasons.append(f"Incident city/town ({inc_city}) differs from intended reporting location ({rep_city}).")
            if not mismatch and recommended and r_station:
                rec_name = _norm(recommended.get("police_station", ""))
                rec_city = _norm(recommended.get("city_town", ""))
                if r_station not in rec_name and rec_name not in r_station:
                    if rec_city and rec_city not in r_station and r_station not in rec_city:
                        mismatch = True
                        mismatch_reasons.append(
                            f"Selected station ({rep_station}) may fall outside {recommended.get('police_station')} jurisdiction."
                        )

            place_label = inc_city or inc_dist or inc_state or "the incident area"
            warning_message = ""
            if mismatch:
                warning_message = (
                    "Your incident location and selected reporting location are different.\n\n"
                    "You may approach another police station for reporting a cognizable offence under the applicable Zero FIR provisions.\n\n"
                    f"Based on the incident location provided, TRUEFILE recommends identifying the competent police station in {place_label}.\n\n"
                    "You can continue with Zero FIR guidance."
                )

            # Incident pin coordinates (use explicit pin if provided, else reference station center ONLY if matched to city/locality)
            pin_lat = inc_lat if inc_lat is not None else (recommended.get("lat") if recommended else None)
            pin_lng = inc_lng if inc_lng is not None else (recommended.get("lng") if recommended else None)

            map_markers = {
                "incident_location": {
                    "label": f"Incident: {inc_locality_display(inc_loc, inc_city, inc_dist, inc_state)}",
                    "lat": pin_lat,
                    "lng": pin_lng,
                    "is_exact_pin": inc_lat is not None and inc_lng is not None,
                    "note": "Explicitly entered by user (never inferred from user's current GPS).",
                },
                "recommended_station": (
                    {
                        "label": recommended["police_station"],
                        "address": recommended.get("address", ""),
                        "lat": recommended.get("lat"),
                        "lng": recommended.get("lng"),
                        "station_code": recommended.get("station_code"),
                    }
                    if recommended
                    else None
                ),
                "reporting_station": (
                    {
                        "label": rep_station or rep_city or rep_dist or "Selected Reporting Location",
                        "address": rep_addr,
                        "lat": rep_lat,
                        "lng": rep_lng,
                    }
                    if any([rep_station, rep_city, rep_dist, rep_lat])
                    else None
                ),
            }

            return jsonify({
                "status": "success",
                "incident_location": {
                    "state": inc_state,
                    "district": inc_dist,
                    "city_town": inc_city,
                    "locality": inc_loc,
                    "full_address": inc_addr,
                    "incident_date_time": inc_dt,
                    "lat": inc_lat,
                    "lng": inc_lng,
                },
                "current_user_location_ignored_for_incident": True,
                "current_user_location_supplied": bool(cur.get("lat") or cur.get("address")),
                "recommended_competent_station": recommended,
                "candidate_stations": [item[4] for item in scored[:5]],
                "mismatch_detected": mismatch,
                "mismatch_reasons": mismatch_reasons,
                "informational_warning": warning_message,
                "can_continue_drafting": True,
                "zero_fir_applicable": mismatch,
                "confidence": confidence,
                "confidence_label": confidence_label,
                "nearest_station_disclaimer": (
                    "The geographically nearest police station is NOT assumed to hold territorial competence. "
                    "Police jurisdictions follow notified revenue/beat boundaries."
                ),
                "data_limitations": data_limitations,
                "map_markers": map_markers,
            })
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/jurisdiction", methods=["POST"])
    @require_auth(db, roles={"admin"})
    @rate_limit(30, 60, "admin_jurisdiction_create")
    def admin_add_station():
        try:
            data = request.get_json() or {}
            required = ("station_code", "police_station", "state", "district", "city_town", "address")
            if not all(data.get(k) for k in required):
                return jsonify({"status": "error", "message": f"Missing required fields: {', '.join(required)}"}), 400

            code = sanitize_text(data["station_code"], 60).upper()
            doc = {
                "station_code": code,
                "police_station": sanitize_text(data["police_station"], 200),
                "state": sanitize_text(data["state"], 120),
                "district": sanitize_text(data["district"], 120),
                "city_town": sanitize_text(data["city_town"], 120),
                "localities": [sanitize_text(x, 120).lower() for x in (data.get("localities") or []) if str(x).strip()],
                "address": sanitize_text(data["address"], 400),
                "zone": sanitize_text(data.get("zone", ""), 160),
                "helpline": sanitize_text(data.get("helpline", "112"), 40),
                "lat": float(data["lat"]) if data.get("lat") not in (None, "") else None,
                "lng": float(data["lng"]) if data.get("lng") not in (None, "") else None,
                "source": sanitize_text(data.get("source", "Admin Verified Entry"), 240),
                "boundary_precision": sanitize_text(data.get("boundary_precision", "locality_approximate"), 80),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            stations_col.update_one({"station_code": code}, {"$set": doc}, upsert=True)
            jurisdictions_col.update_one(
                {"jurisdiction_id": f"JUR-{code}"},
                {"$set": {**doc, "jurisdiction_id": f"JUR-{code}"}},
                upsert=True,
            )
            log_audit(db, g.current_user["email"], "upsert_jurisdiction_station", "police_station_directory", code, {"police_station": doc["police_station"]})
            return jsonify({"status": "success", "station": doc}), 201
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    @bp.route("/admin/v2/jurisdiction/<station_code>", methods=["PUT", "DELETE"])
    @require_auth(db, roles={"admin"})
    @rate_limit(30, 60, "admin_jurisdiction_update")
    def admin_modify_station(station_code):
        try:
            code = sanitize_text(station_code, 60).upper()
            if request.method == "DELETE":
                res = stations_col.delete_one({"station_code": code})
                jurisdictions_col.delete_one({"station_code": code})
                if res.deleted_count == 0:
                    return jsonify({"status": "error", "message": "Station not found"}), 404
                log_audit(db, g.current_user["email"], "delete_jurisdiction_station", "police_station_directory", code)
                return jsonify({"status": "success", "message": "Station deleted"})

            data = request.get_json() or {}
            updates = {}
            for key in ("police_station", "state", "district", "city_town", "address", "zone", "helpline", "source", "boundary_precision"):
                if key in data:
                    updates[key] = sanitize_text(data[key], 350)
            if "localities" in data and isinstance(data["localities"], list):
                updates["localities"] = [sanitize_text(x, 120).lower() for x in data["localities"] if str(x).strip()]
            if "lat" in data:
                updates["lat"] = float(data["lat"]) if data["lat"] not in (None, "") else None
            if "lng" in data:
                updates["lng"] = float(data["lng"]) if data["lng"] not in (None, "") else None
            updates["updated_at"] = datetime.now(timezone.utc).isoformat()

            res = stations_col.update_one({"station_code": code}, {"$set": updates})
            if res.matched_count == 0:
                return jsonify({"status": "error", "message": "Station not found"}), 404
            jurisdictions_col.update_one({"station_code": code}, {"$set": updates})
            log_audit(db, g.current_user["email"], "update_jurisdiction_station", "police_station_directory", code, updates)
            return jsonify({"status": "success", "station_code": code})
        except Exception as exc:
            return jsonify({"status": "error", "message": str(exc)}), 500

    return bp


def inc_locality_display(loc, city, dist, state):
    parts = [p for p in [loc, city, dist, state] if p]
    return ", ".join(parts) if parts else "Incident Site"
