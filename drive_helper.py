import io
import os
import logging
from PIL import Image, ImageOps

log = logging.getLogger("drive-helper")

SCOPES       = ["https://www.googleapis.com/auth/drive.readonly"]
THUMB_SIZE   = (320, 320)
MEDIUM_SIZE  = (1200, 1200)   # lightbox quality — sharp but fast (~200-400 KB)
MEDIUM_QUALITY = 82


class DriveHelper:
    def __init__(self):
        self._service    = None   # lazy — don't connect on startup
        self._name_cache = {}     # (folder_id, filename) → file_id
        self._auth_tried = False

    def _get_service(self):
        """Lazy auth — only connects when first needed."""
        if self._service:
            return self._service
        if self._auth_tried:
            return None  # already failed, don't retry every call
        self._auth_tried = True
        try:
            import json as _json
            from google.oauth2 import service_account
            from googleapiclient.discovery import build

            sa_json = os.environ.get("GOOGLE_SA_KEY", "").strip()
            if sa_json:
                # HF secret — JSON string
                info  = _json.loads(sa_json)
                creds = service_account.Credentials.from_service_account_info(
                    info, scopes=SCOPES
                )
            else:
                # Local file fallback
                key_file = "service_account.json"
                if not os.path.exists(key_file):
                    log.warning("No GOOGLE_SA_KEY env var and no service_account.json — Drive disabled.")
                    return None
                creds = service_account.Credentials.from_service_account_file(
                    key_file, scopes=SCOPES
                )

            self._service = build("drive", "v3", credentials=creds)
            log.info("✅ Google Drive authenticated.")
            return self._service

        except Exception as e:
            log.error("Drive auth failed: %s", e)
            return None

    def is_available(self) -> bool:
        return self._get_service() is not None

    def search_file_by_name(self, folder_id: str, filename: str) -> str | None:
        """Find file by name in folder. Cached."""
        cache_key = (folder_id, filename)
        if cache_key in self._name_cache:
            return self._name_cache[cache_key]

        svc = self._get_service()
        if not svc:
            return None

        try:
            safe  = filename.replace("'", "\\'")
            query = f"'{folder_id}' in parents and name='{safe}' and trashed=false"
            resp  = svc.files().list(
                q=query, spaces="drive",
                fields="files(id,name)", pageSize=1
            ).execute()
            fid = resp.get("files", [{}])[0].get("id") if resp.get("files") else None
            self._name_cache[cache_key] = fid
            return fid
        except Exception as e:
            log.error("Drive search error [%s/%s]: %s", folder_id, filename, e)
            return None

    def download_file(self, file_id: str, size: str = "full") -> tuple[bytes, str]:
        """Download file. size='thumb' returns resized preview."""
        from googleapiclient.http import MediaIoBaseDownload

        svc = self._get_service()
        if not svc:
            raise RuntimeError("Google Drive not available.")

        request = svc.files().get_media(fileId=file_id)
        buf     = io.BytesIO()
        dl      = MediaIoBaseDownload(buf, request)
        done    = False
        while not done:
            _, done = dl.next_chunk()
        buf.seek(0)

        if size in ("thumb", "medium"):
            raw = buf.read()
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            if size == "thumb":
                img.thumbnail(THUMB_SIZE, Image.LANCZOS)
                q = 68
            else:  # medium
                img.thumbnail(MEDIUM_SIZE, Image.LANCZOS)
                q = MEDIUM_QUALITY
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=q, optimize=True)
            return out.getvalue(), "image/jpeg"

        return buf.getvalue(), "image/jpeg"

    def list_folder(self, folder_id: str) -> list[dict]:
        """List all image files in a Drive folder."""
        svc = self._get_service()
        if not svc:
            return []

        files, token = [], None
        query = f"'{folder_id}' in parents and trashed=false and mimeType contains 'image/'"
        try:
            while True:
                resp = svc.files().list(
                    q=query, spaces="drive",
                    fields="nextPageToken, files(id, name, mimeType)",
                    pageToken=token, pageSize=1000
                ).execute()
                files.extend(resp.get("files", []))
                token = resp.get("nextPageToken")
                if not token:
                    break
        except Exception as e:
            log.error("Drive list_folder error [%s]: %s", folder_id, e)
        return files
