import os, io, time, pickle, threading, logging, json
import numpy as np
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("kv")

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
STATIC_FOLDER = os.path.join(BASE_DIR, "static")
PKL_FOLDER    = os.path.join(BASE_DIR, "pkl_store")
EVENTS_FILE   = os.path.join(BASE_DIR, "events.json")
ADMIN_KEY     = os.environ.get("ADMIN_KEY", "kveventech2024")
SIMILARITY    = 0.45
MAX_BYTES     = 10 * 1024 * 1024
EMBED_DIM     = 512

for _d in (STATIC_FOLDER, PKL_FOLDER):
    os.makedirs(_d, exist_ok=True)

# ── EVENTS ──────────────────────────────────────────────────────────────────
def load_events():
    if not os.path.exists(EVENTS_FILE): return {}
    with open(EVENTS_FILE) as f: return json.load(f)

def save_events(ev):
    with open(EVENTS_FILE, "w") as f: json.dump(ev, f, indent=2)

def get_event(eid):
    return load_events().get(str(eid))

# ── PKL CACHE ───────────────────────────────────────────────────────────────
_pkl   = {}
_pkllk = threading.Lock()

def load_pkl(eid):
    path = os.path.join(PKL_FOLDER, f"event_{eid}.pkl")
    if not os.path.exists(path): return False
    try:
        with open(path, "rb") as f: data = pickle.load(f)
        photos = data.get("photos", {})
        ids, vecs, fnames = [], [], {}
        for pid, info in photos.items():
            fn = info.get("filename", "")
            fnames[pid] = fn
            for emb in info.get("embeddings", []):
                if isinstance(emb, np.ndarray) and emb.shape[0] == EMBED_DIM:
                    n = np.linalg.norm(emb)
                    if n > 0: emb = emb / n
                    ids.append(pid)
                    vecs.append(emb.astype(np.float32))
        mat = np.stack(vecs) if vecs else None
        with _pkllk: _pkl[str(eid)] = {"matrix": mat, "ids": ids, "fnames": fnames}
        log.info("PKL [%s]: %d embeddings", eid, len(ids))
        return True
    except Exception as e:
        log.error("PKL [%s]: %s", eid, e)
        return False

def get_pkl(eid):
    with _pkllk: return _pkl.get(str(eid))

# ── FACE MODEL ──────────────────────────────────────────────────────────────
_face_app   = None
_face_ready = False
_face_lock  = threading.Lock()

def _load_face():
    global _face_app, _face_ready
    try:
        log.info("Loading InsightFace...")
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        with _face_lock:
            _face_app = app
            _face_ready = True
        log.info("InsightFace ready.")
    except Exception as e:
        log.error("InsightFace: %s", e)

# ── DRIVE ────────────────────────────────────────────────────────────────────
_drive_svc  = None
_drive_lock = threading.Lock()
_name_cache = {}
_thumb_mem  = {}

def _svc():
    global _drive_svc
    with _drive_lock:
        if _drive_svc is not None: return _drive_svc
        try:
            import json as _j
            from google.oauth2 import service_account
            from googleapiclient.discovery import build
            SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
            sa = os.environ.get("GOOGLE_SA_KEY", "").strip()
            if sa:
                creds = service_account.Credentials.from_service_account_info(
                    _j.loads(sa), scopes=SCOPES)
            elif os.path.exists("service_account.json"):
                creds = service_account.Credentials.from_service_account_file(
                    "service_account.json", scopes=SCOPES)
            else:
                log.warning("No Drive credentials")
                return None
            _drive_svc = build("drive", "v3", credentials=creds, cache_discovery=False)
            log.info("Drive authenticated.")
        except Exception as e:
            log.error("Drive auth: %s", e)
        return _drive_svc

def drive_list(folder_id):
    svc = _svc()
    if not svc: return []
    files, tok = [], None
    q = f"'{folder_id}' in parents and trashed=false and mimeType contains 'image/'"
    try:
        while True:
            r = svc.files().list(q=q, spaces="drive",
                fields="nextPageToken,files(id,name)",
                pageToken=tok, pageSize=1000).execute()
            files.extend(r.get("files", []))
            tok = r.get("nextPageToken")
            if not tok: break
    except Exception as e: log.error("Drive list: %s", e)
    return files

def drive_find(folder_id, filename):
    k = (folder_id, filename)
    if k in _name_cache: return _name_cache[k]
    svc = _svc()
    if not svc: return None
    try:
        safe = filename.replace("'", "\\'")
        r = svc.files().list(
            q=f"'{folder_id}' in parents and name='{safe}' and trashed=false",
            fields="files(id)", pageSize=1).execute()
        fid = r.get("files", [{}])[0].get("id") if r.get("files") else None
        _name_cache[k] = fid
        return fid
    except Exception as e:
        log.error("Drive find: %s", e)
        return None

def drive_download(file_id, size="full"):
    from googleapiclient.http import MediaIoBaseDownload
    from PIL import Image
    svc = _svc()
    if not svc: raise RuntimeError("Drive not available")
    req = svc.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    dl  = MediaIoBaseDownload(buf, req)
    done = False
    while not done: _, done = dl.next_chunk()
    buf.seek(0)
    if size == "thumb":
        img = Image.open(buf).convert("RGB")
        img.thumbnail((400, 400), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=72, optimize=True)
        return out.getvalue(), "image/jpeg"
    return buf.getvalue(), "image/jpeg"

# ── BANNER CACHE ─────────────────────────────────────────────────────────────
_banner   = {}
_bld_set  = set()

def _build_banner(eid, event):
    if eid in _bld_set: return
    _bld_set.add(eid)
    try:
        import random as rnd
        fid = event.get("drive_folder_id", "")
        if not fid: return
        files  = drive_list(fid)
        fm     = {f["name"]: f["id"] for f in files}
        slides = []
        for fn in event.get("slideshow_photos", [])[:5]:
            i = fm.get(fn)
            if i:
                slides.append({"filename": fn,
                    "thumb_url": f"/api/photo/{i}?size=thumb",
                    "full_url":  f"/api/photo/{i}?size=full"})
        shuf = list(files); rnd.shuffle(shuf)
        rands = [{"filename": f["name"],
                  "thumb_url": f"/api/photo/{f['id']}?size=thumb"}
                 for f in shuf[:24]]
        _banner[eid] = {"slideshow": slides, "random": rands, "at": time.time()}
        log.info("Banner [%s]: %d slides %d randoms", eid, len(slides), len(rands))
    except Exception as e:
        log.error("Banner [%s]: %s", eid, e)
    finally:
        _bld_set.discard(eid)

# ── LIFESPAN ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app):
    log.info("Server starting...")
    threading.Thread(target=_load_face, daemon=True).start()
    def _preload():
        for eid in load_events(): load_pkl(str(eid))
    threading.Thread(target=_preload, daemon=True).start()
    log.info("Server ready — accepting requests.")
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def chk_admin(req):
    if req.headers.get("X-Admin-Key","") != ADMIN_KEY:
        raise HTTPException(401, "Unauthorized")

# ── GUEST ENDPOINTS ───────────────────────────────────────────────────────────
@app.get("/api/event/{eid}")
async def event_info(eid: str):
    ev = get_event(eid)
    if not ev: raise HTTPException(404, "Event not found")
    if ev.get("expiry") and time.time() > ev["expiry"]:
        return {"expired": True, "name": ev.get("name", "")}
    c = get_pkl(eid)
    if not c:
        threading.Thread(target=load_pkl, args=(eid,), daemon=True).start()
    return {
        "event_id":    eid,
        "name":        ev.get("name", ""),
        "event_date":  ev.get("event_date", ""),
        "expired":     False,
        "has_pin":     bool(ev.get("pin", "")),
        "photo_count": len(set(c["fnames"].values())) if c else 0,
    }

@app.get("/api/event/{eid}/banner-photos")
async def banner_photos(eid: str):
    ev = get_event(eid)
    if not ev: raise HTTPException(404)
    if not ev.get("drive_folder_id"):
        return {"slideshow": [], "random": [], "ready": False}
    b = _banner.get(eid)
    if b and (time.time() - b["at"]) < 600:
        return {"slideshow": b["slideshow"], "random": b["random"], "ready": True}
    threading.Thread(target=_build_banner, args=(eid, ev), daemon=True).start()
    return {"slideshow": [], "random": [], "ready": False}

class PinReq(BaseModel): pin: str

@app.post("/api/event/{eid}/verify-pin")
async def verify_pin(eid: str, req: PinReq):
    ev = get_event(eid)
    if not ev: raise HTTPException(404)
    if req.pin.strip() != str(ev.get("pin","")).strip():
        return {"valid": False}
    folder = ev.get("drive_folder_id", "")
    c = get_pkl(eid)
    photos = []
    if c and folder:
        files = drive_list(folder)
        fm    = {f["name"]: f["id"] for f in files}
        seen  = set()
        for _, fn in c["fnames"].items():
            if fn in seen or not fn: continue
            seen.add(fn)
            fid = fm.get(fn)
            if fid:
                photos.append({"filename": fn,
                    "thumbnail":    f"/api/photo/{fid}?size=thumb",
                    "download_url": f"/api/photo/{fid}?size=full"})
    return {"valid": True, "photos": photos}

@app.post("/api/event/{eid}/search")
async def search(eid: str, request: Request, file: UploadFile = File(...)):
    import cv2
    ev = get_event(eid)
    if not ev: raise HTTPException(404)
    if ev.get("expiry") and time.time() > ev["expiry"]:
        return JSONResponse({"expired": True}, 403)
    folder = ev.get("drive_folder_id", "")
    if not folder: raise HTTPException(400, "Drive folder not set")
    body = await file.read()
    if len(body) > MAX_BYTES: return JSONResponse({"error": "Too large"}, 413)
    arr = np.frombuffer(body, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None: return JSONResponse({"error": "Invalid image"}, 400)
    with _face_lock: fa = _face_app
    if fa is None:
        return JSONResponse({"error": "AI model loading, wait 60s and retry."}, 503)
    faces = fa.get(img)
    if not faces:
        return JSONResponse({"error": "No face detected. Use a clearer photo."}, 400)
    uf  = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    qv  = uf.embedding.astype(np.float32)
    n   = np.linalg.norm(qv)
    if n > 0: qv /= n
    c = get_pkl(eid)
    if not c or c["matrix"] is None:
        return JSONResponse({"error": "No photos indexed."}, 404)
    scores = c["matrix"] @ qv
    best   = {}
    for pid, sc in zip(c["ids"], scores.tolist()):
        if sc > SIMILARITY and (pid not in best or sc > best[pid]):
            best[pid] = sc
    matches = sorted(best.items(), key=lambda x: x[1], reverse=True)
    files = drive_list(folder)
    fm    = {f["name"]: f["id"] for f in files}
    out   = []
    for pid, sc in matches:
        fn = c["fnames"].get(pid, "")
        if not fn: continue
        fid = fm.get(fn)
        if fid:
            out.append({"filename": fn,
                "thumbnail":    f"/api/photo/{fid}?size=thumb",
                "download_url": f"/api/photo/{fid}?size=full",
                "score":        round(float(sc), 4)})
    log.info("[event %s] %d matches.", eid, len(out))
    return {"count": len(out), "photos": out}

@app.get("/api/photo/{fid}")
async def photo(fid: str, size: str = "full"):
    try:
        k = f"{fid}_{size}"
        if size == "thumb" and k in _thumb_mem:
            return StreamingResponse(io.BytesIO(_thumb_mem[k]),
                media_type="image/jpeg",
                headers={"Cache-Control": "public,max-age=86400"})
        data, mime = drive_download(fid, size)
        if size == "thumb":
            if len(_thumb_mem) >= 300:
                del _thumb_mem[next(iter(_thumb_mem))]
            _thumb_mem[k] = data
        h = {"Cache-Control": "public,max-age=86400"}
        if size == "full":
            h["Content-Disposition"] = 'attachment; filename="photo.jpg"'
        return StreamingResponse(io.BytesIO(data), media_type=mime, headers=h)
    except Exception as e:
        log.error("Photo [%s]: %s", fid, e)
        raise HTTPException(404)

# ── ADMIN ─────────────────────────────────────────────────────────────────────
@app.post("/api/admin/upload-pkl")
async def upload_pkl(request: Request, file: UploadFile = File(...)):
    chk_admin(request)
    body = await file.read()
    try:
        data = pickle.loads(body)
        eid  = str(data.get("event_id", ""))
        if not eid: raise ValueError("PKL missing event_id")
        with open(os.path.join(PKL_FOLDER, f"event_{eid}.pkl"), "wb") as f:
            f.write(body)
        evs = load_events()
        ex  = evs.get(eid, {})
        evs[eid] = {
            "name":             data.get("event_name", f"Event {eid}"),
            "event_date":       data.get("event_date", ""),
            "expiry":           data.get("expiry", 0),
            "uploaded_at":      time.time(),
            "drive_folder_id":  ex.get("drive_folder_id", ""),
            "pin":              ex.get("pin", ""),
            "slideshow_photos": ex.get("slideshow_photos", []),
        }
        save_events(evs)
        load_pkl(eid)
        c = get_pkl(eid)
        return {
            "event_id":   eid,
            "name":       evs[eid]["name"],
            "photos":     len(c["fnames"]) if c else 0,
            "embeddings": len(c["ids"]) if c else 0,
            "guest_link": f"/event/{eid}",
            "message":    "Uploaded! Set Drive Folder ID in Events tab.",
        }
    except Exception as e:
        raise HTTPException(400, str(e))

class DriveReq(BaseModel):  drive_folder_id: str
class BannerReq(BaseModel): slideshow_photos: list[str] = []
class PinSetReq(BaseModel): pin: str
class ExpiryReq(BaseModel): expiry_days: int

@app.post("/api/admin/events/{eid}/drive-folder")
async def set_drive(eid: str, req: DriveReq, request: Request):
    chk_admin(request)
    evs = load_events()
    if eid not in evs: raise HTTPException(404)
    evs[eid]["drive_folder_id"] = req.drive_folder_id
    save_events(evs)
    _banner.pop(eid, None)
    return {"message": "Drive folder linked."}

@app.post("/api/admin/events/{eid}/banner")
async def set_banner(eid: str, req: BannerReq, request: Request):
    chk_admin(request)
    evs = load_events()
    if eid not in evs: raise HTTPException(404)
    evs[eid]["slideshow_photos"] = req.slideshow_photos[:5]
    save_events(evs)
    _banner.pop(eid, None)
    return {"message": "Slideshow updated."}

@app.post("/api/admin/events/{eid}/pin")
async def set_pin(eid: str, req: PinSetReq, request: Request):
    chk_admin(request)
    evs = load_events()
    if eid not in evs: raise HTTPException(404)
    evs[eid]["pin"] = req.pin.strip()
    save_events(evs)
    return {"message": "PIN updated."}

@app.post("/api/admin/events/{eid}/expiry")
async def set_expiry(eid: str, req: ExpiryReq, request: Request):
    chk_admin(request)
    evs = load_events()
    if eid not in evs: raise HTTPException(404)
    evs[eid]["expiry"] = (time.time() + req.expiry_days*86400) if req.expiry_days > 0 else 0
    save_events(evs)
    return {"message": "Expiry updated."}

@app.get("/api/admin/events")
async def list_events_admin(request: Request):
    chk_admin(request)
    evs = load_events()
    out = []
    for eid, info in evs.items():
        c = get_pkl(eid)
        out.append({
            "event_id":        eid,
            "name":            info.get("name", ""),
            "event_date":      info.get("event_date", ""),
            "expiry":          info.get("expiry", 0),
            "expired":         bool(info.get("expiry",0) and time.time()>info["expiry"]),
            "uploaded_at":     info.get("uploaded_at", 0),
            "drive_folder_id": info.get("drive_folder_id", ""),
            "photos":          len(c["fnames"]) if c else 0,
            "embeddings":      len(c["ids"]) if c else 0,
            "guest_link":      f"/event/{eid}",
            "pin":             info.get("pin", ""),
            "slideshow_photos":info.get("slideshow_photos", []),
        })
    out.sort(key=lambda x: x["uploaded_at"], reverse=True)
    return {"events": out}

@app.delete("/api/admin/events/{eid}")
async def del_event(eid: str, request: Request):
    chk_admin(request)
    evs = load_events()
    if eid not in evs: raise HTTPException(404)
    evs.pop(eid); save_events(evs)
    p = os.path.join(PKL_FOLDER, f"event_{eid}.pkl")
    if os.path.exists(p): os.remove(p)
    with _pkllk: _pkl.pop(eid, None)
    _banner.pop(eid, None)
    return {"message": "Deleted."}

@app.get("/api/health")
async def health():
    with _face_lock: ready = _face_ready
    with _pkllk: cached = {e: len(c["ids"]) for e,c in _pkl.items()}
    return {"status": "ok", "model_ready": ready, "events": len(cached), "embeddings": cached}

@app.get("/event/{eid}")
async def guest_page(eid: str):
    p = os.path.join(STATIC_FOLDER, "guest.html")
    if os.path.exists(p): return FileResponse(p)
    raise HTTPException(404)

@app.get("/admin")
async def admin_page():
    p = os.path.join(STATIC_FOLDER, "hf_admin.html")
    if os.path.exists(p): return FileResponse(p)
    raise HTTPException(404)

app.mount("/", StaticFiles(directory=STATIC_FOLDER, html=True), name="static")
