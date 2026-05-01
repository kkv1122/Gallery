import os
import io
import time
import pickle
import threading
import logging
import json
import numpy as np
import cv2
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from insightface.app import FaceAnalysis
from drive_helper import DriveHelper

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hf-server")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
PKL_FOLDER    = os.path.join(BASE_DIR, "pkl_store")
EVENTS_FILE   = os.path.join(BASE_DIR, "events.json")

SIMILARITY_THRESHOLD = 0.45
MAX_UPLOAD_BYTES     = 10 * 1024 * 1024
EMBEDDING_DIM        = 512
ADMIN_KEY            = os.environ.get("ADMIN_KEY", "kveventech2024")

for _d in (STATIC_FOLDER, PKL_FOLDER):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# EVENT REGISTRY  (JSON file — no DB needed on HF)
# ---------------------------------------------------------------------------
def load_events() -> dict:
    if not os.path.exists(EVENTS_FILE):
        return {}
    with open(EVENTS_FILE) as f:
        return json.load(f)

def save_events(events: dict):
    with open(EVENTS_FILE, "w") as f:
        json.dump(events, f, indent=2)

def get_event(event_id: str) -> dict | None:
    return load_events().get(str(event_id))

# ---------------------------------------------------------------------------
# IN-MEMORY PKL CACHE
# ---------------------------------------------------------------------------
_pkl_cache  = {}
_cache_lock = threading.Lock()


def load_pkl_for_event(event_id: str) -> bool:
    pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
    if not os.path.exists(pkl_path):
        return False
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        photos    = data.get("photos", {})
        photo_ids, vecs, filenames = [], [], {}

        for photo_id, info in photos.items():
            embeddings = info.get("embeddings", [])
            filename   = info.get("filename", "")
            filenames[photo_id] = filename
            for emb in embeddings:
                if isinstance(emb, np.ndarray) and emb.shape[0] == EMBEDDING_DIM:
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        emb = emb / norm
                    photo_ids.append(photo_id)
                    vecs.append(emb.astype(np.float32))

        matrix = np.stack(vecs, axis=0) if vecs else None

        with _cache_lock:
            _pkl_cache[str(event_id)] = {
                "matrix":     matrix,
                "photo_ids":  photo_ids,
                "filenames":  filenames,
                "event_name": data.get("event_name", ""),
                "loaded_at":  time.time(),
            }

        log.info("PKL loaded [event %s]: %d embeddings, %d photos",
                 event_id, len(photo_ids), len(filenames))
        return True

    except Exception as e:
        log.error("PKL load error [event %s]: %s", event_id, e)
        return False


def get_event_cache(event_id: str):
    with _cache_lock:
        return _pkl_cache.get(str(event_id))


def preload_all_pkls():
    for event_id in load_events():
        load_pkl_for_event(str(event_id))
    log.info("Preloaded %d event PKL(s).", len(load_events()))

# ---------------------------------------------------------------------------
# AI ENGINE  (loaded in background — never blocks startup)
# ---------------------------------------------------------------------------
face_app        = None
_inference_lock = threading.Lock()
_model_ready    = False

def _load_model():
    global face_app, _model_ready
    try:
        log.info("⏳ Loading InsightFace model in background …")
        from insightface.app import FaceAnalysis as FA
        app = FA(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        face_app     = app
        _model_ready = True
        log.info("✅ InsightFace ready.")
    except Exception as e:
        log.error("InsightFace load failed: %s", e)

# Start loading immediately in background
threading.Thread(target=_load_model, daemon=True).start()

# ---------------------------------------------------------------------------
# GOOGLE DRIVE  (lazy singleton — never blocks startup)
# ---------------------------------------------------------------------------
_drive_instance = None

def get_drive() -> DriveHelper:
    global _drive_instance
    if _drive_instance is None:
        _drive_instance = DriveHelper()
    return _drive_instance

# Alias for convenience
drive = None  # replaced by get_drive() calls below

# ---------------------------------------------------------------------------
# APP LIFECYCLE
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting HF server …")
    preload_all_pkls()
    log.info("✅ Server ready.")
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# AUTH
# ---------------------------------------------------------------------------
def require_admin(request: Request):
    if request.headers.get("X-Admin-Key", "") != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized.")

# ---------------------------------------------------------------------------
# GUEST — EVENT INFO
# ---------------------------------------------------------------------------
@app.get("/api/event/{event_id}")
async def get_event_info(event_id: str):
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")
    expiry = event.get("expiry", 0)
    if expiry and time.time() > expiry:
        return JSONResponse({"expired": True, "name": event.get("name", "")})
    # Return basic info immediately — dont block on pkl load
    cache = get_event_cache(event_id)
    photo_count = len(set(cache["filenames"].values())) if cache else 0

    # Load pkl in background if not cached yet
    if not cache:
        t = threading.Thread(target=load_pkl_for_event, args=(event_id,), daemon=True)
        t.start()

    return {
        "event_id":    event_id,
        "name":        event.get("name", ""),
        "event_date":  event.get("event_date", ""),
        "expired":     False,
        "banner_url":  event.get("banner_url", ""),
        "has_pin":     bool(event.get("pin", "")),
        "photo_count": photo_count,
    }

# ---------------------------------------------------------------------------
# BANNER PHOTO CACHE
# ---------------------------------------------------------------------------
_banner_cache: dict = {}
_banner_building: set = set()   # events currently being built
BANNER_CACHE_TTL = 600          # 10 minutes

def _build_banner_cache_bg(event_id: str, event: dict):
    """Build banner cache in background thread — never blocks the page."""
    if event_id in _banner_building:
        return
    _banner_building.add(event_id)
    try:
        import random as rnd
        drive_folder_id = event.get("drive_folder_id", "")
        if not drive_folder_id:
            return

        all_files = get_drive().list_folder(drive_folder_id)
        file_map  = {f["name"]: f["id"] for f in all_files}

        slideshow_filenames = event.get("slideshow_photos", [])
        slideshow = []
        for filename in slideshow_filenames[:5]:
            fid = file_map.get(filename)
            if fid:
                slideshow.append({
                    "filename":  filename,
                    "thumb_url": f"/api/photo/{fid}?size=thumb",
                    "full_url":  f"/api/photo/{fid}?size=full",
                })

        shuffled = list(all_files)
        rnd.shuffle(shuffled)
        random_photos = [
            {"filename": f["name"], "thumb_url": f"/api/photo/{f['id']}?size=thumb"}
            for f in shuffled[:20]
        ]

        _banner_cache[event_id] = {
            "slideshow":  slideshow,
            "random":     random_photos,
            "cached_at":  time.time(),
        }
        log.info("Banner cache built for event %s: %d slides, %d randoms",
                 event_id, len(slideshow), len(random_photos))
    except Exception as e:
        log.error("Banner cache build error [event %s]: %s", event_id, e)
    finally:
        _banner_building.discard(event_id)

# ---------------------------------------------------------------------------
# GUEST — BANNER PHOTOS
# ---------------------------------------------------------------------------
@app.get("/api/event/{event_id}/banner-photos")
async def get_banner_photos(event_id: str):
    """
    Returns instantly from cache.
    If cache is empty, triggers background build and returns empty.
    Guest page polls this endpoint until data arrives.
    """
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")

    drive_folder_id = event.get("drive_folder_id", "")
    if not drive_folder_id:
        return {"slideshow": [], "random": [], "ready": False}

    cached = _banner_cache.get(event_id)
    if cached and (time.time() - cached["cached_at"]) < BANNER_CACHE_TTL:
        return {"slideshow": cached["slideshow"], "random": cached["random"], "ready": True}

    # Not cached yet — trigger background build and return empty immediately
    t = threading.Thread(target=_build_banner_cache_bg, args=(event_id, event), daemon=True)
    t.start()

    return {"slideshow": [], "random": [], "ready": False}


# ---------------------------------------------------------------------------
# GUEST — VERIFY PIN
# ---------------------------------------------------------------------------
class PinRequest(BaseModel):
    pin: str

@app.post("/api/event/{event_id}/verify-pin")
async def verify_pin(event_id: str, req: PinRequest):
    """Verify event PIN and return photo list if correct."""
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")

    correct_pin = str(event.get("pin", "")).strip()
    if not correct_pin:
        raise HTTPException(status_code=400, detail="No PIN set for this event.")

    if req.pin.strip() != correct_pin:
        return JSONResponse({"valid": False})

    # Return all photos for this event
    cache = get_event_cache(event_id)
    if not cache:
        load_pkl_for_event(event_id)
        cache = get_event_cache(event_id)

    drive_folder_id = event.get("drive_folder_id", "")
    photos = []

    if cache and drive_folder_id:
        seen = set()
        for photo_id, filename in cache["filenames"].items():
            if filename in seen:
                continue
            seen.add(filename)
            drive_file_id = get_drive().search_file_by_name(drive_folder_id, filename)
            if drive_file_id:
                photos.append({
                    "filename":     filename,
                    "thumbnail":    f"/api/photo/{drive_file_id}?size=thumb",
                    "download_url": f"/api/photo/{drive_file_id}?size=full",
                })

    return {"valid": True, "photos": photos}


# ---------------------------------------------------------------------------
# GUEST — SEARCH
# ---------------------------------------------------------------------------
@app.post("/api/event/{event_id}/search")
async def search_photos(event_id: str, request: Request, file: UploadFile = File(...)):

    # Validate event
    event = get_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found.")
    expiry = event.get("expiry", 0)
    if expiry and time.time() > expiry:
        return JSONResponse({"expired": True}, status_code=403)

    # Get Drive folder ID for this event
    drive_folder_id = event.get("drive_folder_id", "")
    if not drive_folder_id:
        raise HTTPException(status_code=400, detail="Drive folder not configured for this event.")

    # Read image
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "Image too large."}, status_code=413)

    nparr = np.frombuffer(contents, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "Invalid image."}, status_code=400)

    # Face detection — check model is ready
    if not _model_ready or face_app is None:
        return JSONResponse(
            {"error": "AI model is still loading. Please wait 30 seconds and try again."},
            status_code=503
        )
    with _inference_lock:
        faces = face_app.get(img)
    if not faces:
        return JSONResponse(
            {"error": "No face detected. Try better lighting or move closer."},
            status_code=400,
        )

    # Largest face → embedding
    user_face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    query_vec = user_face.embedding.astype(np.float32)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec /= norm

    # Load cache
    cache = get_event_cache(event_id)
    if cache is None:
        load_pkl_for_event(event_id)
        cache = get_event_cache(event_id)
    if cache is None or cache["matrix"] is None:
        return JSONResponse({"error": "No photos indexed for this event."}, status_code=404)

    # Vectorised search
    scores    = cache["matrix"] @ query_vec
    photo_ids = cache["photo_ids"]
    filenames = cache["filenames"]

    best: dict = {}
    for pid, score in zip(photo_ids, scores.tolist()):
        if score > SIMILARITY_THRESHOLD:
            if pid not in best or score > best[pid]:
                best[pid] = score

    sorted_matches = sorted(best.items(), key=lambda x: x[1], reverse=True)

    # Build results — resolve filename → Drive file_id
    results = []
    for photo_id, score in sorted_matches:
        filename = filenames.get(photo_id, "")
        if not filename:
            continue

        # Search Drive folder by filename
        drive_file_id = get_drive().search_file_by_name(drive_folder_id, filename)
        if not drive_file_id:
            log.warning("File not found in Drive: %s", filename)
            continue

        results.append({
            "filename":     filename,
            "thumbnail":    f"/api/photo/{drive_file_id}?size=thumb",
            "download_url": f"/api/photo/{drive_file_id}?size=full",
            "score":        round(float(score), 4),
        })

    log.info("✅ [event %s] %d matches found.", event_id, len(results))
    return {"count": len(results), "photos": results}

# ---------------------------------------------------------------------------
# PHOTO CACHE  (thumbnails only — avoid re-downloading)
# ---------------------------------------------------------------------------
_thumb_cache: dict = {}    # drive_file_id → bytes
THUMB_CACHE_MAX = 200      # max thumbnails to keep in memory

# ---------------------------------------------------------------------------
# PHOTO STREAMING FROM DRIVE
# ---------------------------------------------------------------------------
@app.get("/api/photo/{drive_file_id}")
async def stream_photo(drive_file_id: str, size: str = "full"):
    try:
        cache_key = f"{drive_file_id}_{size}"

        # Serve thumbnail from memory cache
        if size == "thumb" and cache_key in _thumb_cache:
            return StreamingResponse(
                io.BytesIO(_thumb_cache[cache_key]),
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=86400"}
            )

        img_bytes, mime = get_drive().download_file(drive_file_id, size=size)

        # Cache thumbnails in memory
        if size == "thumb":
            if len(_thumb_cache) >= THUMB_CACHE_MAX:
                # Evict oldest entry
                oldest = next(iter(_thumb_cache))
                del _thumb_cache[oldest]
            _thumb_cache[cache_key] = img_bytes

        headers = {"Cache-Control": "public, max-age=86400"}
        if size == "full":
            headers["Content-Disposition"] = f'attachment; filename="photo_{drive_file_id[:8]}.jpg"'

        return StreamingResponse(io.BytesIO(img_bytes), media_type=mime, headers=headers)

    except Exception as e:
        log.error("Drive stream error [%s]: %s", drive_file_id, e)
        raise HTTPException(status_code=404, detail="Photo not found.")

# ---------------------------------------------------------------------------
# ADMIN — UPLOAD PKL
# ---------------------------------------------------------------------------
@app.post("/api/admin/upload-pkl")
async def upload_pkl(request: Request, file: UploadFile = File(...)):
    require_admin(request)
    contents = await file.read()
    try:
        data     = pickle.loads(contents)
        event_id = str(data.get("event_id", ""))
        if not event_id:
            raise ValueError("PKL missing event_id.")

        pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
        with open(pkl_path, "wb") as f:
            f.write(contents)

        events = load_events()
        events[event_id] = {
            "name":            data.get("event_name", f"Event {event_id}"),
            "event_date":      data.get("event_date", ""),
            "expiry":          data.get("expiry", 0),
            "uploaded_at":     time.time(),
            "drive_folder_id": "",   # set separately by admin
        }
        save_events(events)

        load_pkl_for_event(event_id)
        cache     = get_event_cache(event_id)
        photo_cnt = len(cache["filenames"]) if cache else 0
        face_cnt  = len(cache["photo_ids"]) if cache else 0

        log.info("PKL uploaded: event %s, %d photos, %d embeddings", event_id, photo_cnt, face_cnt)
        return {
            "event_id":   event_id,
            "name":       events[event_id]["name"],
            "photos":     photo_cnt,
            "embeddings": face_cnt,
            "guest_link": f"/event/{event_id}",
            "message":    "PKL uploaded. Now set the Drive Folder ID.",
        }
    except Exception as e:
        log.error("PKL upload error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))

# ---------------------------------------------------------------------------
# ADMIN — SET DRIVE FOLDER ID
# ---------------------------------------------------------------------------
class SetDriveFolderRequest(BaseModel):
    drive_folder_id: str

@app.post("/api/admin/events/{event_id}/drive-folder")
async def set_drive_folder(event_id: str, req: SetDriveFolderRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["drive_folder_id"] = req.drive_folder_id
    save_events(events)
    log.info("Drive folder set for event %s: %s", event_id, req.drive_folder_id)
    return {"event_id": event_id, "drive_folder_id": req.drive_folder_id, "message": "Drive folder linked."}

# ---------------------------------------------------------------------------
# ADMIN — SET BANNER / SLIDESHOW PHOTOS
# ---------------------------------------------------------------------------
class SetBannerRequest(BaseModel):
    banner_url:       str = ""
    slideshow_photos: list[str] = []  # list of up to 5 filenames

@app.post("/api/admin/events/{event_id}/banner")
async def set_banner(event_id: str, req: SetBannerRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["banner_url"]       = req.banner_url
    events[event_id]["slideshow_photos"] = req.slideshow_photos[:5]
    save_events(events)
    return {"event_id": event_id, "message": "Banner updated."}

# ---------------------------------------------------------------------------
# ADMIN — SET PIN
# ---------------------------------------------------------------------------
class SetPinRequest(BaseModel):
    pin: str

@app.post("/api/admin/events/{event_id}/pin")
async def set_pin(event_id: str, req: SetPinRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    events[event_id]["pin"] = req.pin.strip()
    save_events(events)
    return {"event_id": event_id, "message": "PIN updated."}

# ---------------------------------------------------------------------------
# ADMIN — SET EXPIRY
# ---------------------------------------------------------------------------
class SetExpiryRequest(BaseModel):
    expiry_days: int

@app.post("/api/admin/events/{event_id}/expiry")
async def set_expiry(event_id: str, req: SetExpiryRequest, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    expiry_ts = (time.time() + req.expiry_days * 86400) if req.expiry_days > 0 else 0
    events[event_id]["expiry"] = expiry_ts
    save_events(events)
    return {"event_id": event_id, "expiry": expiry_ts, "message": "Expiry updated."}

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
            "event_id":        event_id,
            "name":            info.get("name", ""),
            "event_date":      info.get("event_date", ""),
            "expiry":          info.get("expiry", 0),
            "expired":         expired,
            "uploaded_at":     info.get("uploaded_at", 0),
            "drive_folder_id": info.get("drive_folder_id", ""),
            "photos":          len(cache["filenames"]) if cache else 0,
            "embeddings":      len(cache["photo_ids"]) if cache else 0,
            "guest_link":      f"/event/{event_id}",
            "banner_url":       info.get("banner_url", ""),
            "pin":              info.get("pin", ""),
            "slideshow_photos": info.get("slideshow_photos", []),
        })
    result.sort(key=lambda x: x["uploaded_at"], reverse=True)
    return {"events": result}

# ---------------------------------------------------------------------------
# ADMIN — DELETE EVENT
# ---------------------------------------------------------------------------
@app.delete("/api/admin/events/{event_id}")
async def admin_delete_event(event_id: str, request: Request):
    require_admin(request)
    events = load_events()
    if event_id not in events:
        raise HTTPException(status_code=404, detail="Event not found.")
    events.pop(event_id)
    save_events(events)
    pkl_path = os.path.join(PKL_FOLDER, f"event_{event_id}.pkl")
    if os.path.exists(pkl_path):
        os.remove(pkl_path)
    with _cache_lock:
        _pkl_cache.pop(event_id, None)
    return {"message": f"Event {event_id} deleted."}

# ---------------------------------------------------------------------------
# HEALTH
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health():
    with _cache_lock:
        cached = {eid: len(c["photo_ids"]) for eid, c in _pkl_cache.items()}
    return {"status": "ok", "events": len(cached), "embeddings": cached}

# ---------------------------------------------------------------------------
# GUEST PORTAL ROUTES
# ---------------------------------------------------------------------------
@app.get("/event/{event_id}")
async def guest_portal(event_id: str):
    path = os.path.join(STATIC_FOLDER, "guest.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Guest portal not found.")

@app.get("/admin")
async def admin_portal():
    path = os.path.join(STATIC_FOLDER, "hf_admin.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Admin portal not found.")

# ---------------------------------------------------------------------------
# STATIC
# ---------------------------------------------------------------------------
app.mount("/", StaticFiles(directory=STATIC_FOLDER, html=True), name="static")
