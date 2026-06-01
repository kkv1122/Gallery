from __future__ import annotations
import os, io, time, pickle, threading, logging, json, random, zipfile, secrets, string
from urllib.parse import quote
import numpy as np
import cv2
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from drive_helper import DriveHelper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("hf-server")

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
STATIC_FOLDER  = os.path.join(BASE_DIR, "static")
DEFAULT_DATA   = "/data" if os.path.isdir("/data") else os.path.join(BASE_DIR, "data")
DATA_DIR       = os.environ.get("DATA_DIR", DEFAULT_DATA)
PKL_FOLDER     = os.path.join(DATA_DIR, "pkl_store")
THUMB_CACHE    = os.path.join(DATA_DIR, "thumb_cache")
DRIVE_CACHE    = os.path.join(DATA_DIR, "drive_cache")
EVENTS_FILE    = os.path.join(DATA_DIR, "events.json")
ANALYTICS_FILE = os.path.join(DATA_DIR, "analytics.json")

DRIVE_CACHE_TTL = 300   # 5 min — Drive folder listing cache

SIMILARITY_THRESHOLD = 0.45
MAX_UPLOAD_BYTES     = 10 * 1024 * 1024
EMBEDDING_DIM        = 512
ADMIN_KEY            = os.environ.get("ADMIN_KEY", "").strip()
BANNER_CACHE_TTL     = 600

for _d in (STATIC_FOLDER, DATA_DIR, PKL_FOLDER, THUMB_CACHE, DRIVE_CACHE):
    os.makedirs(_d, exist_ok=True)

if not ADMIN_KEY:
    log.warning("ADMIN_KEY is not set. Admin APIs will reject requests until the secret is configured.")

# ---------------------------------------------------------------------------
# EVENT REGISTRY
# ---------------------------------------------------------------------------
def load_events() -> dict:
    if not os.path.exists(EVENTS_FILE): return {}
    with open(EVENTS_FILE) as f: return json.load(f)

def save_events(events: dict):
    with open(EVENTS_FILE, "w") as f: json.dump(events, f, indent=2)

def get_event(event_id: str) -> dict:
    return load_events().get(str(event_id))

PUBLIC_ID_ALPHABET = string.ascii_uppercase + string.digits

def is_public_event_id(event_id: str) -> bool:
    return len(event_id) == 4 and all(ch in string.ascii_letters + string.digits for ch in event_id)

def generate_public_event_id(events: dict, length: int = 4) -> str:
    for _ in range(100):
        event_id = "".join(secrets.choice(PUBLIC_ID_ALPHABET) for _ in range(length))
        if event_id not in events:
            return event_id
    raise RuntimeError("Could not generate a unique event link code.")

def public_id_for_source_event(events: dict, source_event_id: str) -> str | None:
    for event_id, info in events.items():
        if str(info.get("source_event_id", "")) == str(source_event_id):
            return event_id
    return None

def migrate_public_event_ids():
    events = load_events()
    if not events:
        return

    migrated = {}
    changed = False
    for old_id, info in events.items():
        old_id = str(old_id)
        if is_public_event_id(old_id):
            migrated[old_id] = info
            continue

        new_id = generate_public_event_id({**events, **migrated})
        info = dict(info)
        info.setdefault("source_event_id", old_id)
        migrated[new_id] = info
        changed = True

        old_pkl = os.path.join(PKL_FOLDER, f"event_{old_id}.pkl")
        new_pkl = os.path.join(PKL_FOLDER, f"event_{new_id}.pkl")
        if os.path.exists(old_pkl) and not os.path.exists(new_pkl):
            os.replace(old_pkl, new_pkl)

        with _analytics_lock:
            analytics = load_analytics()
            if old_id in analytics and new_id not in analytics:
                analytics[new_id] = analytics.pop(old_id)
                save_analytics(analytics)

        log.info("Migrated public event link %s -> %s", old_id, new_id)

    if changed:
        save_events(migrated)

# ---------------------------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------------------------
_analytics_lock = threading.Lock()

def load_analytics() -> dict:
    if not os.path.exists(ANALYTICS_FILE):
        return {}
    try:
        with open(ANALYTICS_FILE) as f:
            return json.load(f)
    except Exception as e:
        log.error("Analytics load error: %s", e)
        return {}

def save_analytics(data: dict):
    tmp = ANALYTICS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, ANALYTICS_FILE)

def track_event(event_id: str, metric: str, amount: int = 1, detail: dict | None = None):
    if not event_id:
        return
    now = time.time()
    with _analytics_lock:
        data = load_analytics()
        evt = data.setdefault(str(event_id), {
            "checkins": 0,
            "banner_views": 0,
            "pin_unlocks": 0,
            "searches": 0,
            "matches": 0,
            "no_matches": 0,
            "downloads": 0,
            "thumb_views": 0,
            "last_activity": 0,
            "recent": [],
        })
        evt[metric] = int(evt.get(metric, 0)) + amount
        evt["last_activity"] = now
        if detail:
            recent = evt.setdefault("recent", [])
            recent.insert(0, {"at": now, "metric": metric, **detail})
            del recent[100:]
        save_analytics(data)

def analytics_for(event_id: str) -> dict:
    data = load_analytics().get(str(event_id), {})
    return {
        "checkins": int(data.get("checkins", 0)),
        "banner_views": int(data.get("banner_views", 0)),
        "pin_unlocks": int(data.get("pin_unlocks", 0)),
        "searches": int(data.get("searches", 0)),
        "matches": int(data.get("matches", 0)),
        "no_matches": int(data.get("no_matches", 0)),
        "downloads": int(data.get("downloads", 0)),
        "thumb_views": int(data.get("thumb_views", 0)),
        "last_activity": data.get("last_activity", 0),
        "recent": data.get("recent", [])[:10],
    }

# ---------------------------------------------------------------------------
# DRIVE FOLDER LISTING CACHE  (persistent on /data + in-memory TTL)
# ---------------------------------------------------------------------------
_drive_list_cache: dict[str, dict] = {}   # event_id -> {files, cached_at}
_drive_list_lock  = threading.Lock()

def _drive_cache_path(event_id: str) -> str:
    return os.path.join(DRIVE_CACHE, f"folder_{event_id}.json")

def get_drive_file_map(event_id: str, folder_id: str) -> dict[str, str]:
    """Return filename->file_id map. Memory cache → disk cache → Drive API."""
    now = time.time()
    with _drive_list_lock:
        mem = _drive_list_cache.get(event_id)
        if mem and now - mem["cached_at"] < DRIVE_CACHE_TTL:
            return mem["file_map"]

    # Try disk cache
    disk_path = _drive_cache_path(event_id)
    if os.path.exists(disk_path):
        try:
            with open(disk_path) as f:
                disk = json.load(f)
            if now - disk.get("cached_at", 0) < DRIVE_CACHE_TTL:
                file_map = disk["file_map"]
                with _drive_list_lock:
                    _drive_list_cache[event_id] = {"file_map": file_map, "cached_at": disk["cached_at"]}
                return file_map
        except Exception:
            pass

    # Hit Drive API
    drv = get_drive()
    files = drv.list_folder(folder_id)
    file_map = {f["name"]: f["id"] for f in files}
    cached_at = time.time()

    # Persist to disk
    try:
        with open(disk_path, "w") as f:
            json.dump({"file_map": file_map, "cached_at": cached_at}, f)
    except Exception as e:
        log.warning("Drive cache write error: %s", e)

    with _drive_list_lock:
        _drive_list_cache[event_id] = {"file_map": file_map, "cached_at": cached_at}

    log.info("Drive folder listed [event %s]: %d files", event_id, len(file_map))
    return file_map

def invalidate_drive_cache(event_id: str):
    with _drive_list_lock:
        _drive_list_cache.pop(event_id, None)
    disk_path = _drive_cache_path(event_id)
    if os.path.exists(disk_path):
        try: os.remove(disk_path)
        except Exception: pass


_pkl_cache  = {}
_cache_lock = threading.Lock()

def load_pkl_for_event(event_id: str) -> bool:
    pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
    if not os.path.exists(pkl_path): return False
    try:
        with open(pkl_path, "rb") as f: data = pickle.load(f)
        photos = data.get("photos", {})
        photo_ids, vecs, filenames = [], [], {}
        for photo_id, info in photos.items():
            embeddings = info.get("embeddings", [])
            filename   = info.get("filename", "")
            filenames[photo_id] = filename
            for emb in embeddings:
                if isinstance(emb, np.ndarray) and emb.shape[0] == EMBEDDING_DIM:
                    norm = np.linalg.norm(emb)
                    if norm > 0: emb = emb / norm
                    photo_ids.append(photo_id)
                    vecs.append(emb.astype(np.float32))
        matrix = np.stack(vecs, axis=0) if vecs else None
        with _cache_lock:
            _pkl_cache[str(event_id)] = {
                "matrix": matrix, "photo_ids": photo_ids,
                "filenames": filenames, "event_name": data.get("event_name", ""),
                "loaded_at": time.time(),
            }
        log.info("PKL loaded [event %s]: %d embeddings", event_id, len(photo_ids))
        return True
    except Exception as e:
        log.error("PKL load error [event %s]: %s", event_id, e)
        return False

def get_event_cache(event_id: str):
    with _cache_lock: return _pkl_cache.get(str(event_id))

def preload_all_pkls():
    """On startup: load all PKLs into memory, warm Drive cache, pre-build banners."""
    events = load_events()
    if not events:
        log.info("Preload: no events found.")
        return
    log.info("⏳ Preloading %d events from persistent storage …", len(events))
    for eid, info in events.items():
        eid = str(eid)
        # 1. Load PKL into memory
        load_pkl_for_event(eid)
        # 2. Warm Drive folder listing from disk cache (no API hit needed if fresh)
        folder_id = info.get("drive_folder_id", "")
        if folder_id:
            disk_path = _drive_cache_path(eid)
            if os.path.exists(disk_path):
                try:
                    with open(disk_path) as f:
                        disk = json.load(f)
                    if time.time() - disk.get("cached_at", 0) < DRIVE_CACHE_TTL:
                        with _drive_list_lock:
                            _drive_list_cache[eid] = {"file_map": disk["file_map"], "cached_at": disk["cached_at"]}
                        log.info("Drive cache warmed from disk [event %s]: %d files", eid, len(disk["file_map"]))
                except Exception as e:
                    log.warning("Drive cache warm error [event %s]: %s", eid, e)
        # 3. Pre-build banner if not cached
        if folder_id and eid not in _banner_cache:
            threading.Thread(target=_build_banner_bg, args=(eid, info), daemon=True).start()
    log.info("✅ Preload complete.")

# ---------------------------------------------------------------------------
# BANNER CACHE
# ---------------------------------------------------------------------------
_banner_cache    = {}
_banner_building = set()

def _build_banner_bg(event_id: str, event: dict):
    if event_id in _banner_building:
        log.info("Banner already building for event %s", event_id)
        return
    _banner_building.add(event_id)
    log.info("Banner build started [event %s]", event_id)
    try:
        folder_id = event.get("drive_folder_id", "")
        if not folder_id:
            log.warning("Banner build skipped [event %s]: no drive_folder_id", event_id)
            return

        drv = get_drive()
        if not drv.is_available():
            log.warning("Banner build skipped [event %s]: Drive not authenticated", event_id)
            # Still build with empty data so ready=True
            _banner_cache[event_id] = {
                "slideshow":   [],
                "side_photos": [],
                "cached_at":   time.time(),
            }
            return

        log.info("Banner build: listing folder %s", folder_id)
        all_files = drv.list_folder(folder_id)
        log.info("Banner build: found %d files in Drive", len(all_files))

        if not all_files:
            log.warning("Banner build: Drive folder empty or inaccessible")
            _banner_cache[event_id] = {
                "slideshow":   [],
                "side_photos": [],
                "cached_at":   time.time(),
            }
            return

        file_map = {f["name"]: f["id"] for f in all_files}

        # Slideshow — admin-selected filenames
        slideshow = []
        for fn in event.get("slideshow_photos", [])[:5]:
            fid = file_map.get(fn)
            if fid:
                slideshow.append({
                    "filename":  fn,
                    "thumb_url": f"/api/photo/{fid}?size=thumb&event_id={event_id}",
                    "display_url": f"/api/photo/{fid}?size=medium&event_id={event_id}",
                })
                log.info("Slideshow: added %s", fn)
            else:
                log.warning("Slideshow: %s not found in Drive", fn)

        # If no slideshow set, use first 5 photos
        if not slideshow:
            for f in all_files[:5]:
                slideshow.append({
                    "filename":  f["name"],
                    "thumb_url": f"/api/photo/{f['id']}?size=thumb&event_id={event_id}",
                    "display_url": f"/api/photo/{f['id']}?size=medium&event_id={event_id}",
                })

        # Random side photos — shuffle and pick 24
        shuffled = list(all_files)
        random.shuffle(shuffled)
        side_photos = [
            {"filename": f["name"], "thumb_url": f"/api/photo/{f['id']}?size=thumb&event_id={event_id}"}
            for f in shuffled[:24]
        ]

        _banner_cache[event_id] = {
            "slideshow":   slideshow,
            "side_photos": side_photos,
            "cached_at":   time.time(),
        }
        log.info("✅ Banner built [event %s]: %d slides, %d side photos", event_id, len(slideshow), len(side_photos))
    except Exception as e:
        log.error("Banner build error [event %s]: %s", event_id, e)
        import traceback
        log.error(traceback.format_exc())
        # Mark as ready with empty so it doesn't keep retrying rapidly
        _banner_cache[event_id] = {
            "slideshow":   [],
            "side_photos": [],
            "cached_at":   time.time(),
        }
    finally:
        _banner_building.discard(event_id)

# ---------------------------------------------------------------------------
# AI ENGINE (lazy load)
# ---------------------------------------------------------------------------
_face_app  = None
_model_lock = threading.Lock()
_inf_lock   = threading.Lock()

def _load_model_bg():
    global _face_app
    try:
        from insightface.app import FaceAnalysis
        log.info("⏳ Loading InsightFace …")
        fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=-1, det_size=(640, 640))
        with _model_lock: _face_app = fa
        log.info("✅ InsightFace ready.")
    except Exception as e:
        log.error("Model load failed: %s", e)

def get_model():
    with _model_lock: return _face_app

# ---------------------------------------------------------------------------
# GOOGLE DRIVE (lazy init)
# ---------------------------------------------------------------------------
_drive      = None
_drive_lock = threading.Lock()

def get_drive() -> DriveHelper:
    global _drive
    with _drive_lock:
        if _drive is None: _drive = DriveHelper()
    return _drive

# ---------------------------------------------------------------------------
# APP LIFECYCLE
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("🚀 Server starting …")
    migrate_public_event_ids()
    threading.Thread(target=_load_model_bg, daemon=True).start()
    threading.Thread(target=preload_all_pkls, daemon=True).start()
    log.info("✅ Server ready.")
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def require_admin(request: Request):
    if not ADMIN_KEY:
        raise HTTPException(status_code=503, detail="ADMIN_KEY secret is not configured.")
    if request.headers.get("X-Admin-Key", "") != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized.")

def readiness_for_event(event_id: str, include_drive_scan: bool = False) -> dict:
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")

    cache = get_event_cache(event_id)
    pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
    expired = bool(event.get("expiry", 0) and time.time() > event["expiry"])
    cached = _banner_cache.get(event_id)
    building = event_id in _banner_building

    checks = {
        "event_metadata": True,
        "pkl_file": os.path.exists(pkl_path),
        "embeddings_loaded": bool(cache and cache.get("matrix") is not None),
        "drive_folder": bool(event.get("drive_folder_id", "")),
        "pin_set": bool(event.get("pin", "")),
        "not_expired": not expired,
        "model_ready": get_model() is not None,
        "banner_ready": bool(cached),
    }

    drive_photo_count = None
    if include_drive_scan and checks["drive_folder"]:
        drv = get_drive()
        checks["drive_connected"] = drv.is_available()
        if checks["drive_connected"]:
            drive_photo_count = len(drv.list_folder(event.get("drive_folder_id", "")))
            checks["drive_has_photos"] = drive_photo_count > 0
        else:
            checks["drive_has_photos"] = False
    else:
        checks["drive_connected"] = None
        checks["drive_has_photos"] = None

    blocking = [
        key for key in ("pkl_file", "embeddings_loaded", "drive_folder", "not_expired", "model_ready")
        if checks.get(key) is False
    ]
    if checks.get("drive_connected") is False or checks.get("drive_has_photos") is False:
        blocking.append("drive_access")

    return {
        "event_id": event_id,
        "ready": not blocking,
        "blocking": blocking,
        "checks": checks,
        "drive_photo_count": drive_photo_count,
        "banner_building": building,
        "slideshow_count": len(cached["slideshow"]) if cached else 0,
        "side_count": len(cached["side_photos"]) if cached else 0,
    }

# ---------------------------------------------------------------------------
# GUEST — EVENT INFO
# ---------------------------------------------------------------------------
@app.get("/api/event/{event_id}")
async def get_event_info(event_id: str):
    event = get_event(event_id)
    if not event: raise HTTPException(status_code=404, detail="Event not found.")
    expiry = event.get("expiry", 0)
    if expiry and time.time() > expiry:
        return JSONResponse({"expired": True, "name": event.get("name", "")})
    # is_live defaults to True for backward compat with existing events
    if not event.get("is_live", True):
        return JSONResponse({"offline": True, "name": event.get("name", "")})
    cache = get_event_cache(event_id)
    if not cache:
        threading.Thread(target=load_pkl_for_event, args=(event_id,), daemon=True).start()
    track_event(event_id, "checkins", detail={"source": "event_info"})
    return {
        "event_id":    event_id,
        "name":        event.get("name", ""),
        "event_date":  event.get("event_date", ""),
        "expired":     False,
        "is_live":     event.get("is_live", True),
        "has_pin":     bool(event.get("pin", "")),
        "photo_count": len(set(cache["filenames"].values())) if cache else 0,
        "theme":       event.get("theme", "wedding"),
    }

# ---------------------------------------------------------------------------
# GUEST — BANNER PHOTOS
# ---------------------------------------------------------------------------
@app.get("/api/event/{event_id}/banner-photos")
async def get_banner_photos(event_id: str):
    event = get_event(event_id)
    if not event: raise HTTPException(status_code=404, detail="Event not found.")
    track_event(event_id, "banner_views")
    if not event.get("drive_folder_id"):
        return {"slideshow": [], "side_photos": [], "ready": False}
    cached = _banner_cache.get(event_id)
    if cached and (time.time() - cached["cached_at"]) < BANNER_CACHE_TTL:
        return {"slideshow": cached["slideshow"], "side_photos": cached["side_photos"], "ready": True}
    threading.Thread(target=_build_banner_bg, args=(event_id, event), daemon=True).start()
    return {"slideshow": [], "side_photos": [], "ready": False}

# ---------------------------------------------------------------------------
# GUEST — VERIFY PIN
# ---------------------------------------------------------------------------
class PinRequest(BaseModel):
    pin: str

@app.post("/api/event/{event_id}/verify-pin")
async def verify_pin(event_id: str, req: PinRequest):
    event = get_event(event_id)
    if not event: raise HTTPException(status_code=404, detail="Event not found.")
    correct = str(event.get("pin", "")).strip()
    if not correct: raise HTTPException(status_code=400, detail="No PIN set.")
    if req.pin.strip() != correct:
        return JSONResponse({"valid": False})
    track_event(event_id, "pin_unlocks")

    # Return all photos
    cache = get_event_cache(event_id)
    if not cache:
        load_pkl_for_event(event_id)
        cache = get_event_cache(event_id)

    drive_folder_id = event.get("drive_folder_id", "")
    photos = []
    if cache and drive_folder_id:
        drv = get_drive()
        file_map = {f["name"]: f["id"] for f in drv.list_folder(drive_folder_id)}
        seen = set()
        for photo_id, filename in cache["filenames"].items():
            if filename in seen: continue
            seen.add(filename)
            fid = file_map.get(filename)
            if fid:
                photos.append({
                    "filename":     filename,
                    "thumbnail":    f"/api/photo/{fid}?size=thumb&event_id={event_id}",
                    "display_url":  f"/api/photo/{fid}?size=medium&event_id={event_id}",
                    "download_url": f"/api/photo/{fid}?size=full&event_id={event_id}&filename={quote(filename)}",
                })
    return {"valid": True, "photos": photos}

# ---------------------------------------------------------------------------
# GUEST — SEARCH (face recognition)
# ---------------------------------------------------------------------------
@app.post("/api/event/{event_id}/search")
async def search_photos(event_id: str, request: Request, file: UploadFile = File(...)):
    event = get_event(event_id)
    if not event: raise HTTPException(status_code=404, detail="Event not found.")
    track_event(event_id, "searches")
    expiry = event.get("expiry", 0)
    if expiry and time.time() > expiry:
        return JSONResponse({"expired": True}, status_code=403)

    drive_folder_id = event.get("drive_folder_id", "")
    if not drive_folder_id:
        raise HTTPException(status_code=400, detail="Drive folder not configured.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "Image too large."}, status_code=413)

    nparr = np.frombuffer(contents, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "Invalid image."}, status_code=400)

    model = get_model()
    if model is None:
        return JSONResponse({"error": "AI model still loading. Please try again in 30 seconds."}, status_code=503)

    with _inf_lock: faces = model.get(img)

    if not faces:
        return JSONResponse({"error": "No face detected. Try better lighting or move closer."}, status_code=400)

    user_face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    query_vec = user_face.embedding.astype(np.float32)
    norm = np.linalg.norm(query_vec)
    if norm > 0: query_vec /= norm

    cache = get_event_cache(event_id)
    if not cache:
        load_pkl_for_event(event_id)
        cache = get_event_cache(event_id)
    if not cache or cache["matrix"] is None:
        return JSONResponse({"error": "No photos indexed yet."}, status_code=404)

    scores    = cache["matrix"] @ query_vec
    photo_ids = cache["photo_ids"]
    filenames = cache["filenames"]

    best = {}
    for pid, score in zip(photo_ids, scores.tolist()):
        if score > SIMILARITY_THRESHOLD:
            if pid not in best or score > best[pid]: best[pid] = score

    sorted_matches = sorted(best.items(), key=lambda x: x[1], reverse=True)
    drv = get_drive()
    file_map = get_drive_file_map(event_id, drive_folder_id)
    results = []
    for photo_id, score in sorted_matches:
        filename = filenames.get(photo_id, "")
        if not filename: continue
        fid = file_map.get(filename)
        if not fid: continue
        results.append({
            "filename":     filename,
            "thumbnail":    f"/api/photo/{fid}?size=thumb&event_id={event_id}",
            "display_url":  f"/api/photo/{fid}?size=medium&event_id={event_id}",
            "download_url": f"/api/photo/{fid}?size=full&event_id={event_id}&filename={quote(filename)}",
            "score":        round(float(score), 4),
        })

    if results:
        track_event(event_id, "matches", amount=len(results), detail={"results": len(results)})
    else:
        track_event(event_id, "no_matches", detail={"results": 0})
    log.info("✅ [event %s] %d matches", event_id, len(results))
    return {"count": len(results), "photos": results}

# ---------------------------------------------------------------------------
# PHOTO STREAMING FROM DRIVE
# ---------------------------------------------------------------------------
@app.get("/api/photo/{drive_file_id}")
async def stream_photo(drive_file_id: str, size: str = "full", event_id: str = "", filename: str = ""):
    try:
        drv = get_drive()
        headers = {"Cache-Control": "public, max-age=31536000, immutable"}

        # thumb + medium both use disk cache — Drive is only hit once per file per size
        if size in ("thumb", "medium"):
            suffix   = "med" if size == "medium" else "thumb"
            cache_path = os.path.join(THUMB_CACHE, f"{drive_file_id}_{suffix}.jpg")
            if os.path.exists(cache_path):
                track_event(event_id, "thumb_views")
                return FileResponse(cache_path, media_type="image/jpeg", headers=headers)
            # Cache miss — download + resize from Drive
            img_bytes, mime = drv.download_file(drive_file_id, size=size)
            tmp_path = cache_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(img_bytes)
            os.replace(tmp_path, cache_path)
            track_event(event_id, "thumb_views")
            return FileResponse(cache_path, media_type=mime, headers=headers)

        # full = original download, no cache
        img_bytes, mime = drv.download_file(drive_file_id, size=size)
        if size == "full":
            safe_name = filename or f"photo_{drive_file_id[:8]}.jpg"
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(safe_name)}"
            track_event(event_id, "downloads", detail={"drive_file_id": drive_file_id[:12]})
        return StreamingResponse(io.BytesIO(img_bytes), media_type=mime, headers=headers)
    except Exception as e:
        log.error("Drive stream error [%s]: %s", drive_file_id, e)
        raise HTTPException(status_code=404, detail="Photo not found.")

# ---------------------------------------------------------------------------
# ADMIN — UPLOAD PKL
# ---------------------------------------------------------------------------
@app.post("/api/admin/login")
async def admin_login(request: Request):
    require_admin(request)
    return {"ok": True, "message": "Authenticated."}

@app.post("/api/admin/upload-pkl")
async def upload_pkl(request: Request, file: UploadFile = File(...)):
    require_admin(request)
    contents = await file.read()
    try:
        data            = pickle.loads(contents)
        source_event_id = str(data.get("event_id", "")).strip()
        if not source_event_id: raise ValueError("PKL missing event_id.")
        events = load_events()
        event_id = public_id_for_source_event(events, source_event_id) or generate_public_event_id(events)
        pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
        with open(pkl_path, "wb") as f: f.write(contents)
        existing = events.get(event_id, {})
        events[event_id] = {
            "source_event_id":  source_event_id,
            "name":             data.get("event_name", existing.get("name", f"Event {source_event_id}")),
            "event_date":       data.get("event_date", ""),
            "expiry":           data.get("expiry", 0),
            "uploaded_at":      time.time(),
            "drive_folder_id":  existing.get("drive_folder_id", ""),
            "pin":              existing.get("pin", ""),
            "slideshow_photos": existing.get("slideshow_photos", []),
            "theme":            existing.get("theme", "wedding"),
        }
        save_events(events)
        load_pkl_for_event(event_id)
        cache     = get_event_cache(event_id)
        photo_cnt = len(set(cache["filenames"].values())) if cache else 0
        face_cnt  = len(cache["photo_ids"]) if cache else 0
        return {
            "event_id":   event_id,
            "name":       events[event_id]["name"],
            "photos":     photo_cnt,
            "embeddings": face_cnt,
            "guest_link": f"/event/{event_id}",
            "message":    "PKL uploaded. Set Drive folder ID next.",
        }
    except Exception as e:
        log.error("PKL upload error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))

# ---------------------------------------------------------------------------
# ADMIN — FORCE REBUILD BANNER
# ---------------------------------------------------------------------------
@app.post("/api/admin/events/{event_id}/rebuild-banner")
async def rebuild_banner(event_id: str, request: Request):
    try:
        require_admin(request)
        event = get_event(event_id)
        if not event:
            raise HTTPException(status_code=404, detail="Event not found.")
        _banner_cache.pop(event_id, None)
        _banner_building.discard(event_id)
        threading.Thread(target=_build_banner_bg, args=(event_id, event), daemon=True).start()
        return JSONResponse({"message": f"Banner rebuild started for event {event_id}."})
    except HTTPException:
        raise
    except Exception as e:
        log.error("rebuild_banner error: %s", e)
        return JSONResponse({"error": str(e)}, status_code=500)

# ---------------------------------------------------------------------------
# ADMIN — BANNER STATUS (debug)
# ---------------------------------------------------------------------------
@app.get("/api/admin/events/{event_id}/banner-status")
async def banner_status(event_id: str, request: Request):
    require_admin(request)
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")
    cached   = _banner_cache.get(event_id)
    building = event_id in _banner_building
    drv      = get_drive()
    return {
        "event_id":         event_id,
        "drive_folder_id":  event.get("drive_folder_id", ""),
        "slideshow_photos": event.get("slideshow_photos", []),
        "drive_connected":  drv.is_available(),
        "banner_building":  building,
        "banner_cached":    cached is not None,
        "slideshow_count":  len(cached["slideshow"]) if cached else 0,
        "side_count":       len(cached["side_photos"]) if cached else 0,
        "cached_at":        cached["cached_at"] if cached else None,
    }

# ---------------------------------------------------------------------------
# ADMIN — LIST EVENTS
# ---------------------------------------------------------------------------
@app.get("/api/admin/events")
async def admin_list_events(request: Request):
    require_admin(request)
    events = load_events()
    result = []
    for event_id, info in events.items():
        cache   = get_event_cache(event_id)
        expired = bool(info.get("expiry", 0) and time.time() > info["expiry"])
        result.append({
            "event_id":         event_id,
            "name":             info.get("name", ""),
            "event_date":       info.get("event_date", ""),
            "expiry":           info.get("expiry", 0),
            "expired":          expired,
            "is_live":          info.get("is_live", True),
            "uploaded_at":      info.get("uploaded_at", 0),
            "drive_folder_id":  info.get("drive_folder_id", ""),
            "pin":              info.get("pin", ""),
            "slideshow_photos": info.get("slideshow_photos", []),
            "theme":            info.get("theme", "wedding"),
            "photos":           len(set(cache["filenames"].values())) if cache else 0,
            "embeddings":       len(cache["photo_ids"]) if cache else 0,
            "guest_link":       f"/event/{event_id}",
            "analytics":        analytics_for(event_id),
            "readiness":        readiness_for_event(event_id, include_drive_scan=False),
        })
    result.sort(key=lambda x: x["uploaded_at"], reverse=True)
    return {"events": result}

@app.get("/api/admin/dashboard")
async def admin_dashboard(request: Request):
    require_admin(request)
    events = load_events()
    analytics = load_analytics()
    total_photos = total_embeddings = 0
    active = expired = ready = 0
    totals = {
        "checkins": 0,
        "searches": 0,
        "matches": 0,
        "no_matches": 0,
        "downloads": 0,
        "pin_unlocks": 0,
        "banner_views": 0,
    }
    for event_id, info in events.items():
        cache = get_event_cache(event_id)
        total_photos += len(set(cache["filenames"].values())) if cache else 0
        total_embeddings += len(cache["photo_ids"]) if cache else 0
        is_expired = bool(info.get("expiry", 0) and time.time() > info["expiry"])
        expired += 1 if is_expired else 0
        active += 0 if is_expired else 1
        if readiness_for_event(event_id, include_drive_scan=False)["ready"]:
            ready += 1
        evt_analytics = analytics.get(str(event_id), {})
        for key in totals:
            totals[key] += int(evt_analytics.get(key, 0))
    return {
        "storage": {
            "data_dir": DATA_DIR,
            "persistent_mount": os.path.ismount("/data") and os.path.abspath(DATA_DIR).startswith("/data"),
            "events_file": EVENTS_FILE,
            "pkl_folder": PKL_FOLDER,
        },
        "events": {
            "total": len(events),
            "active": active,
            "expired": expired,
            "ready": ready,
            "photos": total_photos,
            "embeddings": total_embeddings,
        },
        "traffic": totals,
        "model_ready": get_model() is not None,
    }

@app.get("/api/admin/events/{event_id}/readiness")
async def admin_event_readiness(event_id: str, request: Request):
    require_admin(request)
    return readiness_for_event(event_id, include_drive_scan=True)

@app.get("/api/admin/events/{event_id}/analytics")
async def admin_event_analytics(event_id: str, request: Request):
    require_admin(request)
    if not get_event(event_id):
        raise HTTPException(status_code=404, detail="Event not found.")
    return analytics_for(event_id)

@app.get("/api/admin/export")
async def admin_export_backup(request: Request):
    require_admin(request)
    buf = io.BytesIO()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.exists(EVENTS_FILE):
            zf.write(EVENTS_FILE, "events.json")
        if os.path.exists(ANALYTICS_FILE):
            zf.write(ANALYTICS_FILE, "analytics.json")
        for name in os.listdir(PKL_FOLDER):
            if name.endswith(".pkl"):
                zf.write(os.path.join(PKL_FOLDER, name), f"pkl_store/{name}")
        manifest = {
            "created_at": time.time(),
            "data_dir": DATA_DIR,
            "events_file": EVENTS_FILE,
            "analytics_file": ANALYTICS_FILE,
            "pkl_folder": PKL_FOLDER,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    buf.seek(0)
    headers = {"Content-Disposition": f'attachment; filename="kv-eventech-backup-{stamp}.zip"'}
    return StreamingResponse(buf, media_type="application/zip", headers=headers)

# ---------------------------------------------------------------------------
# ADMIN — DELETE EVENT
# ---------------------------------------------------------------------------
@app.delete("/api/admin/events/{event_id}")
async def admin_delete_event(event_id: str, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    events.pop(event_id); save_events(events)
    pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
    if os.path.exists(pkl_path): os.remove(pkl_path)
    with _cache_lock: _pkl_cache.pop(event_id, None)
    with _analytics_lock:
        analytics = load_analytics()
        analytics.pop(event_id, None)
        save_analytics(analytics)
    _banner_cache.pop(event_id, None)
    return {"message": f"Event {event_id} deleted."}

# ---------------------------------------------------------------------------
# ADMIN — SET DRIVE FOLDER
# ---------------------------------------------------------------------------
class SetDriveFolderRequest(BaseModel):
    drive_folder_id: str

@app.post("/api/admin/events/{event_id}/drive-folder")
async def set_drive_folder(event_id: str, req: SetDriveFolderRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["drive_folder_id"] = req.drive_folder_id
    save_events(events)
    # Rebuild banner cache
    _banner_cache.pop(event_id, None)
    threading.Thread(target=_build_banner_bg, args=(event_id, events[event_id]), daemon=True).start()
    return {"event_id": event_id, "message": "Drive folder linked. Building banner…"}

# ---------------------------------------------------------------------------
# ADMIN — SET PIN
# ---------------------------------------------------------------------------
class SetPinRequest(BaseModel):
    pin: str

@app.post("/api/admin/events/{event_id}/pin")
async def set_pin(event_id: str, req: SetPinRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["pin"] = req.pin.strip()
    save_events(events)
    return {"event_id": event_id, "message": "PIN updated."}

# ---------------------------------------------------------------------------
# ADMIN — SET SLIDESHOW PHOTOS
# ---------------------------------------------------------------------------
class SetSlideshowRequest(BaseModel):
    filenames: list

@app.post("/api/admin/events/{event_id}/slideshow")
async def set_slideshow(event_id: str, req: SetSlideshowRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["slideshow_photos"] = req.filenames[:5]
    save_events(events)
    # Rebuild banner cache
    _banner_cache.pop(event_id, None)
    threading.Thread(target=_build_banner_bg, args=(event_id, events[event_id]), daemon=True).start()
    return {"event_id": event_id, "filenames": req.filenames[:5], "message": "Slideshow updated. Rebuilding banner…"}

# ---------------------------------------------------------------------------
# ADMIN — SET EXPIRY
# ---------------------------------------------------------------------------
class SetExpiryRequest(BaseModel):
    expiry_days: int

@app.post("/api/admin/events/{event_id}/expiry")
async def set_expiry(event_id: str, req: SetExpiryRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    expiry_ts = (time.time() + req.expiry_days * 86400) if req.expiry_days > 0 else 0
    events[event_id]["expiry"] = expiry_ts
    save_events(events)
    return {"event_id": event_id, "expiry": expiry_ts, "message": "Expiry updated."}

# ---------------------------------------------------------------------------
# ADMIN — TOGGLE LIVE
# ---------------------------------------------------------------------------
class SetLiveRequest(BaseModel):
    is_live: bool

@app.post("/api/admin/events/{event_id}/live")
async def set_live(event_id: str, req: SetLiveRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events: raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["is_live"] = req.is_live
    save_events(events)
    state = "live" if req.is_live else "offline"
    log.info("Event %s set to %s", event_id, state)
    return {"event_id": event_id, "is_live": req.is_live, "message": f"Event is now {state}."}

# ---------------------------------------------------------------------------
# ADMIN — SET THEME
# ---------------------------------------------------------------------------
VALID_THEMES = {"wedding", "birthday", "corporate", "graduation"}

class SetThemeRequest(BaseModel):
    theme: str

@app.post("/api/admin/events/{event_id}/theme")
async def set_theme(event_id: str, req: SetThemeRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    theme = req.theme.strip().lower()
    if theme not in VALID_THEMES:
        raise HTTPException(status_code=400, detail=f"Invalid theme. Choose from: {', '.join(VALID_THEMES)}")
    events[event_id]["theme"] = theme
    save_events(events)
    log.info("Event %s theme set to %s", event_id, theme)
    return {"event_id": event_id, "theme": theme, "message": f"Theme set to {theme}."}

# ---------------------------------------------------------------------------
# HEALTH
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health():
    with _cache_lock:
        cached = {eid: len(c["photo_ids"]) for eid, c in _pkl_cache.items()}
    return {
        "status": "ok",
        "model_ready": get_model() is not None,
        "events": len(cached),
        "embeddings": cached,
        "storage": {
            "data_dir": DATA_DIR,
            "persistent_mount": os.path.ismount("/data") and os.path.abspath(DATA_DIR).startswith("/data"),
        },
    }

# ---------------------------------------------------------------------------
# PAGE ROUTES
# ---------------------------------------------------------------------------
@app.get("/event/{event_id}")
async def guest_portal(event_id: str):
    path = os.path.join(STATIC_FOLDER, "guest.html")
    if os.path.exists(path): return FileResponse(path)
    raise HTTPException(status_code=404, detail="Guest portal not found.")

@app.get("/admin")
async def admin_portal():
    path = os.path.join(STATIC_FOLDER, "hf_admin.html")
    if os.path.exists(path): return FileResponse(path)
    raise HTTPException(status_code=404, detail="Admin portal not found.")

app.mount("/", StaticFiles(directory=STATIC_FOLDER, html=True), name="static")
